"""SQS worker Lambda using the shared triage pipeline."""

from __future__ import annotations

import json
import os
import time
from typing import Any

from pydantic import ValidationError

from collect.jenkins import JenkinsCollectionError, _get
from service.aws_adapters import DynamoRunStore, S3RawLogStore
from service.contracts import QueueMessage
from triage.agent import TriageAgent
from triage.llm import BedrockLLMClient, MockLLMClient, LLMResponse
from triage.groq import GroqLLMClient
from triage.gemini import GeminiLLMClient, DEFAULT_MODEL
from service.aws_adapters import SsmSecretStore
from triage.preprocess import fingerprint, preprocess_log
from triage.schemas import BuildMeta
from service.observability import emit_metric, log_event


def _llm() -> Any:
    if os.environ.get('LLM_MODE', 'mock').lower() == 'gemini':
        return GeminiLLMClient(lambda: SsmSecretStore().get(os.environ['GEMINI_SECRET_PARAMETER']), model_id=os.environ.get('GEMINI_MODEL_ID', DEFAULT_MODEL))
    if os.environ.get('LLM_MODE', 'mock').lower() == 'groq':
        return GroqLLMClient(lambda: SsmSecretStore().get(os.environ['GROQ_SECRET_PARAMETER']), model_id=os.environ.get('GROQ_MODEL_ID', 'openai/gpt-oss-120b'))
    if os.environ.get("LLM_MODE", "mock").lower() != "bedrock":
        output = json.dumps({
            "category": "unknown",
            "root_cause": "Mock mode does not infer a root cause.",
            "evidence": [],
            "suggested_fix": "Review the build log.",
            "confidence": 0.1,
            "is_flaky": False,
        })
        return MockLLMClient([LLMResponse(content=output)])
    return BedrockLLMClient(
        model_id=os.environ.get("BEDROCK_MODEL_ID", "apac.amazon.nova-lite-v1:0"),
        region_name=os.environ.get("AWS_REGION", "ap-south-1"),
    )


def _default_dependencies() -> tuple[Any, Any]:
    return (
        DynamoRunStore(os.environ["RUN_TABLE_NAME"]),
        S3RawLogStore(os.environ["RAW_LOG_BUCKET"]),
    )


def _retrieve(message: QueueMessage, timeout_s: int = 15) -> tuple[str, dict[str, Any]]:
    build_url = (message.build_url or f"{message.job_url}/{message.build_number}").rstrip("/")
    _validate_allowed_jenkins_url(build_url)
    body = _get(f"{build_url}/consoleText", timeout_s, 5_000_000)
    return body.decode("utf-8", errors="replace"), {
        "job_name": message.job_name,
        "build_number": message.build_number,
        "result": message.result,
        "url": build_url,
    }


def _validate_allowed_jenkins_url(url: str) -> None:
    from urllib.parse import urlparse

    allowed = {
        host.strip().lower()
        for host in os.environ.get("JENKINS_ALLOWED_HOSTS", "").split(",")
        if host.strip()
    }
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("Jenkins URL must be an absolute HTTP(S) URL")
    if not allowed or parsed.hostname.lower() not in allowed:
        raise ValueError("Jenkins host is not allowlisted")
    if parsed.username or parsed.password:
        raise ValueError("Jenkins URL must not contain credentials")


def process_message(
    message: QueueMessage,
    *,
    run_store: Any,
    log_store: Any,
    retriever: Any = None,
    llm: Any = None,
    now: float | None = None,
) -> None:
    current = time.time() if now is None else now
    if not run_store.claim_processing(message.run_id, int(current), 540):
        return
    log_event("worker_processing_started", run_id=message.run_id)
    try:
        if message.console_log is not None:
            raw, metadata = message.console_log, {
                "job_name": message.job_name,
                "build_number": message.build_number,
                "result": message.result,
                "url": message.build_url,
                "source": "webhook",
            }
        else:
            raw, metadata = (
                retriever.retrieve(message) if retriever else _retrieve(message)
            )
        key = f"raw/{message.run_id}.log"
        log_store.put(key, raw)
        processed = preprocess_log(
            raw=raw,
            meta=BuildMeta(
                job_name=message.job_name,
                build_number=message.build_number,
                result=message.result,
                url=metadata.get("url"),
            ),
            log_id=message.run_id,
        )
        client = llm or _llm()
        run = TriageAgent(client).run(processed)
        result = run.result.model_dump(mode="json") if run.result else None
        run_store.update_owned(message.run_id, int(current), {
            "status": "completed",
            "outcome": run.outcome.value,
            "result": result,
            "job_name": message.job_name,
            "build_number": message.build_number,
            "build_result": message.result,
            "build_url": message.build_url,
            "fingerprint": fingerprint("\n".join(line.text for line in processed.lines)),
            "backend": run.backend.value,
            "provider": getattr(client, 'provider', 'unknown'),
            "model_id": run.model_id,
            "requested_model_id": run.requested_model_id,
            "returned_model_id": run.returned_model_id,
            "token_usage": run.token_usage,
            "latency_ms": int(run.latency_ms) if run.latency_ms is not None else None,
            "raw_log_s3_key": key,
            "completed_at_epoch": int(time.time() if now is None else now),
            "prompt_version": "v1",
        })
        emit_metric("TriageCompleted", 1, {"Outcome": run.outcome.value})
        if run.latency_ms is not None:
            emit_metric("TriageLatencyMs", float(run.latency_ms), {}, "Milliseconds")
        if run.token_usage:
            emit_metric(
                "TriageTokens",
                float(run.token_usage.get("total_tokens", 0)),
                {},
            )
        log_event(
            "worker_processing_completed",
            run_id=message.run_id,
            outcome=run.outcome.value,
        )
    except Exception as exc:
        run_store.update_owned(message.run_id, int(current), {
            "status": "failed",
            "error_type": type(exc).__name__,
            "error_message": str(exc)[:500],
        })
        emit_metric("ProcessingFailure", 1, {})
        log_event(
            "worker_processing_failed",
            run_id=message.run_id,
            error_type=type(exc).__name__,
        )
        raise


def handler(
    event: dict[str, Any],
    context: Any = None,
    *,
    run_store: Any = None,
    log_store: Any = None,
    retriever: Any = None,
    llm: Any = None,
) -> dict[str, list[dict[str, str]]]:
    run_store, log_store = (
        (run_store, log_store) if run_store and log_store else _default_dependencies()
    )
    failures: list[dict[str, str]] = []
    for record in event.get("Records", []):
        message_id = str(record.get("messageId", "unknown"))
        try:
            raw = record.get("body", "")
            message = QueueMessage.model_validate_json(raw)
            process_message(
                message,
                run_store=run_store,
                log_store=log_store,
                retriever=retriever,
                llm=llm,
            )
        except Exception:
            failures.append({"itemIdentifier": message_id})
    return {"batchItemFailures": failures}
