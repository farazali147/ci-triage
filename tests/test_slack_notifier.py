import os
import io
from decimal import Decimal
from urllib.error import HTTPError

import pytest
from boto3.dynamodb.types import TypeSerializer
from botocore.exceptions import ClientError

from service.slack_notifier import (
    SlackWebhookError,
    deserialize_stream_record,
    handler,
    mark_notified,
    render_notification,
)


def mock_item(**overrides):
    item = {
        "run_id": "1234567890abcdef",
        "status": "completed",
        "outcome": "ok",
        "job_name": "app",
        "build_number": 42,
        "build_result": "FAILURE",
        "build_url": "https://jenkins.internal.example/job/app/42/",
        "fingerprint": "abc123",
        "model_id": None,
        "llm_mode": "mock",
        "backend": "mock",
        "result": {
            "category": "test_failure",
            "root_cause": "TestUserService failed",
            "evidence": [{"line_no": 7, "quote": "ERROR: TestUserService failed"}],
            "suggested_fix": "Inspect the HTTP 500 response",
            "confidence": 0.9,
            "is_flaky": False,
        },
    }
    item.update(overrides)
    return item


def stream_record(item, event_name="MODIFY"):
    serializer = TypeSerializer()
    def to_dynamodb(value):
        if isinstance(value, float):
            return Decimal(str(value))
        if isinstance(value, dict):
            return {key: to_dynamodb(nested) for key, nested in value.items()}
        if isinstance(value, list):
            return [to_dynamodb(nested) for nested in value]
        return value
    old = {"status": {"S": "processing"}, "run_id": {"S": str(item["run_id"])}}
    new = {key: serializer.serialize(to_dynamodb(value)) for key, value in item.items()}
    return {
        "eventName": event_name,
        "dynamodb": {"OldImage": old, "NewImage": new},
    }


def test_mock_success_rendering_and_trusted_link(monkeypatch):
    monkeypatch.setenv("JENKINS_ALLOWED_HOSTS", "jenkins.internal.example")
    payload = render_notification(mock_item())
    text = payload["text"]
    assert "mock (unvalidated)" in text
    assert "self-reported" in text
    assert "test_failure" in text
    assert "line 7" in text
    assert "Trusted build link" in text
    assert "abc123" in text


def test_evidence_label_uses_real_newline_not_literal_backslash_n(monkeypatch):
    monkeypatch.setenv("JENKINS_ALLOWED_HOSTS", "")
    text = render_notification(mock_item())["text"]
    assert "*Evidence:*" in text
    assert "*Evidence:*\\n" not in text
    assert "*Evidence:*\n- line 7:" in text


def test_missing_fields_and_degraded_outcome_are_safe(monkeypatch):
    monkeypatch.setenv("JENKINS_ALLOWED_HOSTS", "")
    payload = render_notification({
        "run_id": None,
        "status": "completed",
        "outcome": "llm_error",
        "llm_mode": "mock",
    })
    assert "unknown" in payload["text"]
    assert "could not obtain a usable model response" in payload["text"]
    assert "llm_error" in payload["text"]


def test_live_provider_and_unknown_provider_rendering(monkeypatch):
    monkeypatch.setenv("LLM_MODE", "mock")
    live = mock_item(
        backend="live",
        llm_mode="live",
        model_id="apac.amazon.nova-lite-v1:0",
    )
    assert "Bedrock model" in render_notification(live)["text"]

    unknown = mock_item(backend="live", llm_mode="live", model_id=None)
    assert "provider unknown" in render_notification(unknown)["text"]


def test_markup_mentions_fences_and_truncation_are_neutralized(monkeypatch):
    monkeypatch.setenv("JENKINS_ALLOWED_HOSTS", "")
    item = mock_item()
    item["result"]["root_cause"] = "@everyone <!channel> ```danger``` " + ("x" * 5000)
    payload = render_notification(item)
    text = payload["text"]
    assert "@\u200beveryone" in text
    assert "&lt;!channel&gt;" in text
    assert "```" not in text
    assert len(text) <= 2900


def test_untrusted_build_url_is_not_linked(monkeypatch):
    monkeypatch.setenv("JENKINS_ALLOWED_HOSTS", "jenkins.internal.example")
    payload = render_notification(mock_item(
        build_url="https://evil.example/job/app/42/",
    ))
    assert "Trusted build link" not in payload["text"]


def test_empty_allowlist_suppresses_build_link(monkeypatch):
    monkeypatch.setenv("JENKINS_ALLOWED_HOSTS", "")
    payload = render_notification(mock_item())
    assert "Trusted build link" not in payload["text"]


class FakeWebhookStore:
    def __init__(self, url="https://hooks.slack.test/services/test"):
        self.url = url

    def get(self, name):
        return self.url


class FakeWebhookClient:
    def __init__(self, error=None):
        self.error = error
        self.payloads = []

    def post(self, url, payload):
        self.payloads.append((url, payload))
        if self.error:
            raise self.error


class FakeTable:
    def __init__(self, duplicate=False):
        self.duplicate = duplicate
        self.calls = []

    def update_item(self, **kwargs):
        self.calls.append(kwargs)
        if self.duplicate:
            raise ClientError(
                {"Error": {"Code": "ConditionalCheckFailedException"}},
                "UpdateItem",
            )
        return {}


def test_handler_posts_success_and_marks_notified(monkeypatch):
    monkeypatch.setenv("SLACK_NOTIFICATIONS_ENABLED", "true")
    monkeypatch.setenv("RUN_TABLE_NAME", "triage-runs")
    client = FakeWebhookClient()
    table = FakeTable()
    result = handler(
        {"Records": [stream_record(mock_item())]},
        webhook_store=FakeWebhookStore(),
        webhook_client=client,
        table=table,
        now=1700000000,
    )
    assert result == {"processed": 1, "skipped": 0}
    assert len(client.payloads) == 1
    assert table.calls[0]["ExpressionAttributeValues"] == {":sent": 1700000000}


def test_handler_guard_skips_failed_self_update_and_already_notified(monkeypatch):
    monkeypatch.setenv("SLACK_NOTIFICATIONS_ENABLED", "true")
    monkeypatch.setenv("RUN_TABLE_NAME", "triage-runs")
    client = FakeWebhookClient()
    table = FakeTable()
    failed = mock_item(status="failed", outcome=None)
    notified = mock_item(slack_notified_at=1700000000)
    self_trigger = stream_record(notified)
    result = handler(
        {"Records": [stream_record(failed), self_trigger]},
        webhook_store=FakeWebhookStore(),
        webhook_client=client,
        table=table,
    )
    assert result == {"processed": 0, "skipped": 2}
    assert client.payloads == []


def test_handler_duplicate_mark_after_post_is_skipped(monkeypatch):
    monkeypatch.setenv("SLACK_NOTIFICATIONS_ENABLED", "true")
    monkeypatch.setenv("RUN_TABLE_NAME", "triage-runs")
    client = FakeWebhookClient()
    table = FakeTable(duplicate=True)
    result = handler(
        {"Records": [stream_record(mock_item())]},
        webhook_store=FakeWebhookStore(),
        webhook_client=client,
        table=table,
    )
    assert result == {"processed": 0, "skipped": 1}
    assert len(client.payloads) == 1


def test_handler_disabled_and_status_failed(monkeypatch):
    monkeypatch.setenv("SLACK_NOTIFICATIONS_ENABLED", "false")
    client = FakeWebhookClient()
    result = handler(
        {"Records": [stream_record(mock_item(status="failed"))]},
        webhook_store=FakeWebhookStore(),
        webhook_client=client,
        table=FakeTable(),
    )
    assert result == {"processed": 0, "skipped": 1}
    assert client.payloads == []


def test_webhook_timeout_and_error_handling(monkeypatch):
    import service.slack_notifier as notifier

    monkeypatch.setattr(
        notifier,
        "urlopen",
        lambda *args, **kwargs: (_ for _ in ()).throw(TimeoutError()),
        raising=False,
    )
    client = notifier.SlackWebhookClient()
    with pytest.raises(SlackWebhookError, match="timed out or failed"):
        client.post("https://hooks.slack.test/test", {"text": "test"})


class FakeResponse:
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_webhook_success(monkeypatch):
    import service.slack_notifier as notifier

    monkeypatch.setattr(notifier, "urlopen", lambda *args, **kwargs: FakeResponse())
    notifier.SlackWebhookClient().post(
        "https://hooks.slack.test/test",
        {"text": "test"},
    )


@pytest.mark.parametrize(
    ("code", "message"),
    [(429, "rate limit"), (500, "HTTP 500")],
)
def test_webhook_rate_limit_and_error(monkeypatch, code, message):
    import service.slack_notifier as notifier

    def raise_http_error(*args, **kwargs):
        raise HTTPError(
            "https://hooks.slack.test/test",
            code,
            "error",
            {},
            io.BytesIO(b""),
        )

    monkeypatch.setattr(notifier, "urlopen", raise_http_error)
    with pytest.raises(SlackWebhookError, match=message):
        notifier.SlackWebhookClient().post(
            "https://hooks.slack.test/test",
            {"text": "test"},
        )


def test_mark_notified_conditional_duplicate():
    table = FakeTable(duplicate=True)
    assert mark_notified(table, "run", 1700000000) is False


def test_stream_deserializer_skips_failed_and_already_notified():
    assert deserialize_stream_record(stream_record(mock_item(status="failed"))) is None
    assert deserialize_stream_record(stream_record(mock_item(slack_notified_at=1))) is None
