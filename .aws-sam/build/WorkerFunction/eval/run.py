
"""Run pass@1 evaluation over collected logs and manually reviewed labels.

Usage:
    python -m eval.run
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from eval.metrics import calculate_metrics
from triage.agent import TriageAgent
from triage.llm import BedrockLLMClient, LLMResponse, MockLLMClient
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


def _build_llm_client(processed: ProcessedLog) -> MockLLMClient | BedrockLLMClient:
    """Build the LLM client based on environment configuration.

    Mock mode is the default.  Live Bedrock mode requires explicit opt-in via
    the ``USE_BEDROCK`` environment variable (set to ``true``) plus
    ``BEDROCK_MODEL_ID``.  No credentials are hardcoded; Bedrock credentials
    come from the standard AWS credential chain.
    """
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
    try:
        report = run_evaluation()
    except Exception as exc:
        print(f"Evaluation could not run: {exc}")
        raise SystemExit(1) from exc

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
