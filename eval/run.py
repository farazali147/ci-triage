
"""Run pass@1 evaluation over collected logs and manually reviewed labels.

Usage:
    python -m eval.run
"""

from __future__ import annotations

import json
import os
import time
import argparse
import hashlib
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from eval.metrics import calculate_metrics
from triage.agent import TriageAgent
from triage.llm import BedrockLLMClient, LLMResponse, MockLLMClient
from triage.groq import GroqLLMClient
from triage.gemini import GeminiLLMClient, DEFAULT_MODEL
from triage.preprocess import LogLimitError, preprocess_log
from triage.schemas import (
    SAFETY_LIMITS,
    BuildMeta,
    GoldLabel,
    ProcessedLog,
    RunOutcome,
)
from triage.validate import check_evidence


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
GOLD_DIR = ROOT / "data" / "gold"
REPORT_PATH = ROOT / "eval" / "last_report.json"


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_gold_labels() -> dict[str, GoldLabel]:
    labels: dict[str, GoldLabel] = {}
    for path in sorted(GOLD_DIR.glob("*.json")):
        try:
            data = _load_json(path)
            # Permit a list of labels in a single file as well as one label.
            items = data if isinstance(data, list) else [data]
            for item in items:
                label = GoldLabel.model_validate(item)
                if label.log_id in labels:
                    raise ValueError(f"Duplicate gold log_id: {label.log_id}")
                labels[label.log_id] = label
        except (OSError, json.JSONDecodeError, ValidationError, ValueError) as exc:
            raise ValueError(f"Could not load gold file {path}: {exc}") from exc
    return labels


def _load_log(log_path: Path) -> tuple[ProcessedLog, dict[str, Any]]:
    # Reject oversized files before reading them into memory.
    file_size = log_path.stat().st_size
    if file_size > SAFETY_LIMITS.max_log_bytes:
        raise LogLimitError(
            f"log file is {file_size} bytes; "
            f"max is {SAFETY_LIMITS.max_log_bytes}"
        )

    text = log_path.read_text(encoding="utf-8", errors="replace")

    meta_path = log_path.with_suffix(".meta.json")
    metadata: dict[str, Any] = {}

    if meta_path.exists():
        metadata = _load_json(meta_path)

    build_meta = BuildMeta(
        job_name=str(metadata.get("job_name", "unknown-job")),
        build_number=metadata.get("build_number", "unknown"),
        result=str(metadata.get("result", "FAILURE")),
        url=metadata.get("build_url") or metadata.get("job_url"),
        duration_ms=metadata.get("duration_ms"),
        node=metadata.get("node"),
    )

    # Use the same preprocessing implementation as the main triage pipeline.
    # This applies size/line limits, redaction, line numbering, and
    # failure-context window selection consistently.
    processed = preprocess_log(
        raw=text,
        meta=build_meta,
        log_id=log_path.stem,
    )

    return processed, metadata



def _scripted_mock_for_log(processed: ProcessedLog) -> MockLLMClient:
    """Build a deterministic, explicitly non-model-quality mock response.

    The mock only labels a log unknown. It does not infer a root cause.
    This verifies the harness and failure accounting, not diagnostic quality.
    """
    output = {
        "category": "unknown",
        "root_cause": "The mock backend does not infer root causes.",
        "evidence": [],
        "suggested_fix": "Review the log and assign a diagnosis manually.",
        "confidence": 0.1,
        "is_flaky": False,
    }
    return MockLLMClient([LLMResponse(content=json.dumps(output))])


def _build_llm_client(processed: ProcessedLog, provider: str | None = None) -> MockLLMClient | BedrockLLMClient | GroqLLMClient:
    """Build the LLM client based on environment configuration.

    Mock mode is the default.  Live Bedrock mode requires explicit opt-in via
    the ``USE_BEDROCK`` environment variable (set to ``true``) plus
    ``BEDROCK_MODEL_ID``.  No credentials are hardcoded; Bedrock credentials
    come from the standard AWS credential chain.
    """
    if provider == 'gemini':
        if not os.environ.get('GEMINI_API_KEY'):
            raise ValueError('GEMINI_API_KEY is required for Gemini evaluation')
        return GeminiLLMClient(lambda: os.environ['GEMINI_API_KEY'], model_id=os.environ.get('GEMINI_MODEL_ID', DEFAULT_MODEL))
    if provider == 'groq':
        if not os.environ.get('GROQ_API_KEY'):
            raise ValueError('GROQ_API_KEY is required for Groq evaluation')
        return GroqLLMClient(lambda: os.environ['GROQ_API_KEY'], model_id=os.environ.get('GROQ_MODEL_ID', 'openai/gpt-oss-120b'))
    if os.environ.get("USE_BEDROCK", "").lower() == "true":
        model_id = os.environ.get("BEDROCK_MODEL_ID", "")
        if not model_id:
            raise ValueError(
                "USE_BEDROCK=true but BEDROCK_MODEL_ID is not set. "
                "Set BEDROCK_MODEL_ID to a Bedrock model ID (e.g. "
                "anthropic.claude-3-sonnet-20240229-v1:0) or leave "
                "USE_BEDROCK unset for mock mode."
            )
        return BedrockLLMClient(model_id=model_id)
    return _scripted_mock_for_log(processed)


def _grounding_for_result(result: Any, processed: ProcessedLog) -> float | None:
    if result is None or not result.evidence:
        return None
    checks = [
        check_evidence(evidence, processed.lines)
        for evidence in result.evidence
    ]
    return sum(item.grounded for item in checks) / len(checks)


def _load_phase4a_dataset(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    manifest = _load_json(path)
    cases: list[dict[str, Any]] = manifest["cases"]
    for case in cases:
        log_path = path.parent / case["log"]
        content = log_path.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
        actual_hash = hashlib.sha256(content).hexdigest()
        if actual_hash != case["content_hash"]:
            raise ValueError(f"Content hash mismatch for {case['id']}")
    return manifest, cases


def _phase4a_evidence_metrics(
    result: Any,
    processed: ProcessedLog,
    evidence_lines: list[int],
) -> tuple[float | None, list[str]]:
    if result is None or not result.evidence:
        return None, [] if not evidence_lines else ["missing_evidence"]
    relevant = 0
    failures: list[str] = []
    line_map = {line.line_no: line.text for line in processed.lines}
    for evidence in result.evidence:
        line_no = evidence.line_no
        if line_no not in evidence_lines:
            failures.append("evidence_outside_labeled_range")
            continue
        line_text = line_map.get(line_no)
        if line_text is None or evidence.quote not in line_text:
            failures.append("evidence_quote_not_grounded")
            continue
        relevant += 1
    return relevant / len(result.evidence), sorted(set(failures))


def run_phase4a_evaluation(dataset_path: Path, provider: str | None = None, retry_report: Path | None = None) -> dict[str, Any]:
    if provider == 'gemini' and not os.environ.get('GEMINI_API_KEY'):
        raise ValueError('GEMINI_API_KEY is required for Gemini evaluation')
    if provider == 'groq' and not os.environ.get('GROQ_API_KEY'):
        raise ValueError('GROQ_API_KEY is required for Groq evaluation')
    manifest, cases = _load_phase4a_dataset(dataset_path)
    retry_metadata = None
    if retry_report is not None:
        if REPORT_PATH.resolve() == retry_report.resolve():
            raise ValueError('Retry output must differ from the original report')
        original_bytes = retry_report.read_bytes()
        original = json.loads(original_bytes)
        if original.get('provider') != provider or original.get('dataset') != manifest['dataset']:
            raise ValueError('Retry report provider/dataset mismatch')
        retry_ids = {row['log_id'] for row in original['results'] if row['outcome'] == 'llm_error'}
        if not retry_ids or not retry_ids <= {case['id'] for case in cases}:
            raise ValueError('Retry report has no matching failed cases')
        cases = [case for case in cases if case['id'] in retry_ids]
        retry_metadata = {'original_report': retry_report.name, 'original_sha256': hashlib.sha256(original_bytes).hexdigest(), 'selected_case_ids': sorted(retry_ids), 'combined_with_original': False}
    rows: list[dict[str, Any]] = []
    load_errors: list[dict[str, str]] = []
    splits = manifest["splits"]
    split_by_id = {
        case_id: split
        for split, case_ids in splits.items()
        for case_id in case_ids
    }

    for case_index, case in enumerate(sorted(cases, key=lambda item: item["id"])):
        if retry_report is not None and case_index:
            time.sleep(5)
        case_id = case["id"]
        log_path = dataset_path.parent / case["log"]
        started = time.monotonic()
        try:
            text = log_path.read_text(encoding="utf-8")
            processed = preprocess_log(
                raw=text,
                meta=BuildMeta(
                    job_name="authored-evaluation",
                    build_number=1,
                    result="FAILURE",
                ),
                log_id=case_id,
            )
            llm = _build_llm_client(processed, provider) if provider else _build_llm_client(processed)
            run = TriageAgent(llm).run(processed)
            elapsed_ms = int((time.monotonic() - started) * 1000)
            evidence_score, evidence_failures = _phase4a_evidence_metrics(
                run.result,
                processed,
                case["evidence_lines"],
            )
            rows.append({
                "log_id": case_id,
                "split": split_by_id.get(case_id),
                "gold_category": case["expected_category"],
                "acceptable_alternatives": case.get("acceptable_alternatives", []),
                "predicted_category": run.result.category.value if run.result else None,
                "outcome": run.outcome.value,
                "grounding_score": _grounding_for_result(run.result, processed),
                "evidence_relevance_score": evidence_score,
                "evidence_failure_reasons": evidence_failures,
                "latency_ms": elapsed_ms,
                "token_usage": run.token_usage,
                "backend": run.backend,
                "provider": getattr(llm, 'provider', 'unknown'),
                "model_id": run.model_id,
                "requested_model_id": run.requested_model_id,
                "returned_model_id": run.returned_model_id,
                "provider_diagnostic": llm.diagnostic() if isinstance(llm, GeminiLLMClient) else None,
                "tool_call_count": run.tool_call_count,
            })
        except Exception as exc:
            rows.append({
                "log_id": case_id,
                "split": split_by_id.get(case_id),
                "gold_category": case["expected_category"],
                "acceptable_alternatives": case.get("acceptable_alternatives", []),
                "predicted_category": None,
                "outcome": "load_error",
                "grounding_score": None,
                "evidence_relevance_score": None,
                "evidence_failure_reasons": ["load_error"],
                "latency_ms": None,
                "token_usage": None,
                "backend": "live" if provider in {'groq', 'gemini'} or os.environ.get("USE_BEDROCK", "").lower() == "true" else "mock",
                "provider": provider or ('bedrock' if os.environ.get('USE_BEDROCK', '').lower() == 'true' else 'mock'),
                "model_id": None,
            })
            load_errors.append({"log_id": case_id, "error": str(exc)})

    report = calculate_metrics(rows)
    is_live = provider in {'groq', 'gemini'} or os.environ.get("USE_BEDROCK", "").lower() == "true"
    report.update({
        "status": "completed",
        "dataset": manifest["dataset"],
        "run_kind": "failed_case_retry" if retry_metadata else "first_pass",
        "retry_of": retry_metadata,
        "dataset_source_type": manifest["source_type"],
        "dataset_provenance": manifest["provenance"],
        "provider": provider or ('bedrock' if is_live else 'mock'),
        "requested_model_id": os.environ.get("GEMINI_MODEL_ID", DEFAULT_MODEL) if provider == "gemini" else None,
        "returned_model_ids": sorted({row["returned_model_id"] for row in rows if row.get("returned_model_id")}),
        "model_id": os.environ.get("GEMINI_MODEL_ID", DEFAULT_MODEL) if provider == "gemini" else os.environ.get('GROQ_MODEL_ID', 'openai/gpt-oss-120b') if provider == 'groq' else (os.environ.get('BEDROCK_MODEL_ID') if is_live else None),
        "split_counts": {
            split: sum(case["id"] in case_ids for case in cases)
            for split, case_ids in splits.items()
        },
        "labeled_logs": len(cases),
        "evaluated_rows": len(rows),
        "load_errors": load_errors,
        "results": rows,
        "model_diagnostic_accuracy": "MEASURED" if is_live and any(row["outcome"] == "ok" for row in rows) else "NOT MEASURED",
        "cost": "NOT MEASURED",
        "message": (
            "This run uses a live model backend. Metrics measure the provider "
            "only for successful invocations and are still subject to this small sample."
            if is_live else
            "This run uses a scripted unknown-only mock. Model diagnostic accuracy "
            "is NOT MEASURED / NOT APPLICABLE."
        ),
    })
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def run_evaluation() -> dict[str, Any]:
    if not GOLD_DIR.exists():
        raise FileNotFoundError(f"Gold-label directory not found: {GOLD_DIR}")
    if not RAW_DIR.exists():
        raise FileNotFoundError(f"Raw-log directory not found: {RAW_DIR}")

    labels = _load_gold_labels()
    if not labels:
        return {
            "eval_kind": "mock_harness",
            "status": "blocked_no_gold_labels",
            "message": (
                "No gold labels found. Collect permitted logs and manually "
                "review labels before evaluating category accuracy."
            ),
            "labeled_logs": 0,
            "cost": None,
        }

    log_paths = sorted(RAW_DIR.glob("*.log"))
    by_id = {path.stem: path for path in log_paths}
    rows: list[dict[str, Any]] = []
    load_errors: list[dict[str, str]] = []

    for log_id, gold in sorted(labels.items()):
        log_path = by_id.get(log_id)
        if log_path is None:
            rows.append({
                "log_id": log_id,
                "gold_category": gold.category.value,
                "predicted_category": None,
                "outcome": "load_error",
                "grounding_score": None,
                "latency_ms": None,
                "backend": (
                    "live"
                    if os.environ.get("USE_BEDROCK", "").lower() == "true"
                    else "mock"
                ),
            })
            load_errors.append({
                "log_id": log_id,
                "error": "No matching .log file found in data/raw",
            })
            continue

        started = time.monotonic()
        try:
            processed, metadata = _load_log(log_path)
            llm = _build_llm_client(processed)
            run = TriageAgent(llm).run(processed)
            elapsed_ms = int((time.monotonic() - started) * 1000)

            rows.append({
                "log_id": log_id,
                "gold_category": gold.category.value,
                "predicted_category": (
                    run.result.category.value if run.result is not None else None
                ),
                "outcome": run.outcome.value,
                "grounding_score": _grounding_for_result(run.result, processed),
                "latency_ms": elapsed_ms,
                "backend": run.backend,
            })
        except Exception as exc:
            rows.append({
                "log_id": log_id,
                "gold_category": gold.category.value,
                "predicted_category": None,
                "outcome": "load_error",
                "grounding_score": None,
                "latency_ms": None,
                "backend": (
                    "live"
                    if os.environ.get("USE_BEDROCK", "").lower() == "true"
                    else "mock"
                ),
            })
            load_errors.append({"log_id": log_id, "error": str(exc)})

    report = calculate_metrics(rows)
    is_live = os.environ.get("USE_BEDROCK", "").lower() == "true"
    report.update({
        "status": "completed",
        "labeled_logs": len(labels),
        "evaluated_rows": len(rows),
        "load_errors": load_errors,
        "results": rows,
        "message": (
            "This run uses a live Bedrock backend. Metrics measure "
            "model diagnostic quality."
            if is_live else
            "This run uses a scripted unknown-only mock. Metrics measure "
            "harness behavior, not LLM diagnostic quality."
        ),
    })

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    return report


def main() -> None:
    global REPORT_PATH
    parser = argparse.ArgumentParser(description="Run CI triage evaluation")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Optional Phase 4A manifest JSON with separate model-visible logs",
    )
    parser.add_argument('--provider', choices=['groq', 'gemini'], default=None, help='Explicitly select a live provider for the authored dataset')
    parser.add_argument("--retry-report", type=Path, help="Retry only llm_error cases; preserve the original report")
    parser.add_argument("--output", type=Path, help="Write a new report without overwriting an existing report")
    args = parser.parse_args()
    if args.retry_report and (not args.output or not args.dataset or not args.provider):
        parser.error("--retry-report requires --output, --dataset and --provider")
    if args.output:
        if args.output.exists():
            parser.error("Output already exists; choose a new report path")
        REPORT_PATH = args.output
    try:
        if args.provider and not args.dataset:
            raise ValueError('--provider requires --dataset')
        report = (
            run_phase4a_evaluation(args.dataset, args.provider, args.retry_report)
            if args.dataset
            else run_evaluation()
        )
    except Exception as exc:
        print(f"Evaluation could not run: {exc}")
        raise SystemExit(1) from exc

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
