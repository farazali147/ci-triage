"""Slack notifier for completed DynamoDB triage records."""

from __future__ import annotations

import html
import math
import os
import time
from decimal import Decimal
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import boto3
from botocore.exceptions import ClientError
from boto3.dynamodb.types import TypeDeserializer


MAX_TEXT_CHARS = 500
MAX_EVIDENCE_CHARS = 120


class SlackWebhookError(RuntimeError):
    pass


def _safe_text(value: Any, limit: int = MAX_TEXT_CHARS) -> str:
    text = "" if value is None else str(value)
    text = "".join(char for char in text if char.isprintable() or char in "\n\t")
    text = html.escape(text, quote=True)
    text = text.replace("@", "@\u200b")
    text = text.replace("`", "\u200b`\u200b")
    if len(text) > limit:
        text = text[:limit].rstrip() + "..."
    return text


def _short_run_id(run_id: Any) -> str:
    text = _safe_text(run_id, 64)
    return text[:12] if text else "unknown"


def _trusted_build_link(item: dict[str, Any], allowed_hosts: set[str]) -> str | None:
    value = item.get("build_url")
    if not isinstance(value, str) or not value:
        return None
    if not allowed_hosts:
        return None
    from urllib.parse import urlparse

    parsed = urlparse(value)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return None
    if parsed.username or parsed.password:
        return None
    if allowed_hosts and parsed.hostname.lower() not in allowed_hosts:
        return None
    return value


def _confidence(value: Any) -> str:
    if isinstance(value, (float, Decimal, int)):
        number = float(value)
        if math.isfinite(number):
            return f"{number:.2f}".rstrip("0").rstrip(".")
    return "not available"


def render_notification(item: dict[str, Any]) -> dict[str, Any]:
    run_id = item.get("run_id")
    outcome = str(item.get("outcome") or "unknown")
    model_id = item.get("model_id")
    backend = str(item.get("backend") or item.get("llm_mode") or "").lower()
    provider_name = str(item.get('provider') or '').lower()

    if backend == "mock":
        provider = "mock (unvalidated)"
    elif backend == 'live' and provider_name == 'gemini':
        provider = f"Gemini requested {_safe_text(item.get('requested_model_id'), 100)} | returned {_safe_text(item.get('returned_model_id') or model_id or 'unavailable', 100)}"
    elif backend == 'live' and provider_name == 'groq':
        provider = f"Groq model {_safe_text(model_id, 100)}" if model_id else 'Groq model unavailable'
    elif backend == "live" and model_id and provider_name in {'', 'bedrock'}:
        provider = f"Bedrock model {_safe_text(model_id, 100)}"
    elif backend == "live":
        provider = "provider unknown"
    elif model_id and not provider_name:
        provider = f"Bedrock model {_safe_text(model_id, 100)}"
    else:
        notifier_mode = str(os.environ.get("LLM_MODE", "mock")).lower()
        provider = "mock (unvalidated)" if notifier_mode == "mock" else "provider unknown"

    job_name = _safe_text(item.get("job_name"), 100)
    build_number = _safe_text(item.get("build_number"), 30)
    build_result = _safe_text(item.get("build_result"), 30)
    result = item.get("result")
    short_id = _short_run_id(run_id)

    if outcome == "ok" and isinstance(result, dict):
        category = _safe_text(result.get("category") or "unknown", 40)
        root_cause = _safe_text(result.get("root_cause") or "No summary available.", 350)
        suggested_fix = _safe_text(result.get("suggested_fix") or "No suggested action available.", 350)
        confidence = _confidence(result.get("confidence"))
        evidence = result.get("evidence")
        evidence_lines: list[str] = []
        if isinstance(evidence, list):
            for entry in evidence[:3]:
                if not isinstance(entry, dict):
                    continue
                line_no = entry.get("line_no")
                quote = _safe_text(entry.get("quote"), MAX_EVIDENCE_CHARS)
                evidence_lines.append(f"- line { _safe_text(line_no, 20) }: {quote}")
        evidence_text = "\n".join(evidence_lines) if evidence_lines else "- No evidence supplied"

        title = f"CI triage: {category}"
        lines = [
            f"*{title}*",
            f"Run `{short_id}` | Job {job_name or 'unknown'} build {build_number or 'unknown'}",
            f"*Provider:* {provider}",
            f"*Confidence (self-reported):* {confidence}",
            f"*Summary:* {root_cause}",
            f"*Suggested action:* {suggested_fix}",
            "*Evidence:*",
            evidence_text,
        ]
    else:
        honest_messages = {
            "invalid_output": "The worker completed, but the model response was invalid.",
            "ungrounded": "The worker completed, but the result was not sufficiently grounded.",
            "timeout": "The worker completed in a timeout/degraded state.",
            "tool_limit": "The worker reached a tool-call limit before a validated result.",
            "llm_error": "The worker could not obtain a usable model response.",
            "load_error": "The worker could not load a usable triage result.",
            "skipped_not_failure": "The run was not classified as a failure.",
        }
        title = "CI triage degraded result"
        lines = [
            f"*{title}*",
            f"Run `{short_id}` | Job {job_name or 'unknown'} build {build_number or 'unknown'}",
            f"*Provider:* {provider}",
            f"*Status:* Degraded completion (`{_safe_text(outcome, 40)}`)",
            _safe_text(honest_messages.get(outcome, "The worker completed without a usable result."), 300),
        ]

    if build_result:
        lines.append(f"*Build result:* {build_result}")

    allowed_hosts = {
        host.strip().lower()
        for host in os.environ.get("JENKINS_ALLOWED_HOSTS", "").split(",")
        if host.strip()
    }
    link = _trusted_build_link(item, allowed_hosts)
    if link:
        lines.append(f"<{html.escape(link, quote=True)}|Trusted build link>")

    if item.get("fingerprint"):
        lines.append(f"*Fingerprint:* `{_safe_text(item['fingerprint'], 64)}`")

    text = "\n".join(lines)
    if len(text) > 2900:
        text = text[:2900].rstrip() + "..."
    return {"text": text, "blocks": [{"type": "section", "text": {"type": "mrkdwn", "text": text}}]}


class SlackWebhookClient:
    def __init__(self, timeout_s: float = 5.0) -> None:
        self.timeout_s = timeout_s

    def post(self, webhook_url: str, payload: dict[str, Any]) -> None:
        import json

        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = Request(
            webhook_url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout_s) as response:
                status = response.status
                if status not in {200, 204}:
                    raise SlackWebhookError(f"Slack returned HTTP {status}")
        except HTTPError as exc:
            if exc.code == 429:
                raise SlackWebhookError("Slack rate limit reached") from exc
            raise SlackWebhookError(f"Slack returned HTTP {exc.code}") from exc
        except (URLError, TimeoutError, OSError) as exc:
            raise SlackWebhookError("Slack webhook request timed out or failed") from exc


class SsmWebhookStore:
    def __init__(self, client: Any = None) -> None:
        self.client = client or boto3.client(
            "ssm", region_name=os.environ.get("AWS_REGION", "ap-south-1")
        )
        self._cache: dict[tuple[str, float], str] = {}

    def get(self, name: str) -> str:
        now = time.time()
        cached = self._cache.get((name, int(now // 300)))
        if cached:
            return cached
        response = self.client.get_parameter(Name=name, WithDecryption=True)
        value = response["Parameter"]["Value"]
        if not value:
            raise ValueError("Slack webhook parameter is empty")
        self._cache[(name, int(now // 300))] = value
        return value


def deserialize_stream_record(record: dict[str, Any]) -> dict[str, Any] | None:
    if record.get("eventName") not in {"INSERT", "MODIFY"}:
        return None
    new_image = record.get("dynamodb", {}).get("NewImage")
    if not isinstance(new_image, dict):
        return None
    deserializer = TypeDeserializer()
    item = {key: deserializer.deserialize(value) for key, value in new_image.items()}
    if item.get("status") != "completed":
        return None
    if item.get("slack_notified_at") is not None:
        return None
    outcome = item.get("outcome")
    eligible = {
        "ok",
        "invalid_output",
        "ungrounded",
        "timeout",
        "tool_limit",
        "llm_error",
        "load_error",
        "skipped_not_failure",
    }
    if outcome not in eligible:
        return None
    return item


def mark_notified(table: Any, run_id: str, notified_at: int) -> bool:
    try:
        table.update_item(
            Key={"run_id": run_id},
            UpdateExpression="SET slack_notified_at = :sent",
            ConditionExpression="attribute_exists(run_id) AND attribute_not_exists(slack_notified_at)",
            ExpressionAttributeValues={":sent": notified_at},
        )
        return True
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code") == "ConditionalCheckFailedException":
            return False
        raise


def handler(
    event: dict[str, Any],
    context: Any = None,
    *,
    webhook_store: Any = None,
    webhook_client: Any = None,
    table: Any = None,
    now: Any = None,
) -> dict[str, Any]:
    if os.environ.get("SLACK_NOTIFICATIONS_ENABLED", "true").lower() != "true":
        return {"processed": 0, "skipped": len(event.get("Records", []))}

    webhook_store = webhook_store or SsmWebhookStore()
    webhook_client = webhook_client or SlackWebhookClient()
    if table is None:
        table = boto3.resource(
            "dynamodb",
            region_name=os.environ.get("AWS_REGION", "ap-south-1"),
        ).Table(os.environ["RUN_TABLE_NAME"])

    parameter_name = os.environ.get(
        "SLACK_WEBHOOK_PARAMETER", "/ci-triage/dev/slack-webhook-url"
    )
    webhook_url = webhook_store.get(parameter_name)
    processed = 0
    skipped = 0
    for record in event.get("Records", []):
        item = deserialize_stream_record(record)
        if item is None:
            skipped += 1
            continue
        run_id = str(item.get("run_id") or "")
        if not run_id:
            skipped += 1
            continue
        payload = render_notification(item)
        webhook_client.post(webhook_url, payload)
        if mark_notified(table, run_id, int(time.time() if now is None else now)):
            processed += 1
        else:
            skipped += 1
    return {"processed": processed, "skipped": skipped}
