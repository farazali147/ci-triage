import base64
import hashlib
import hmac
import json
import threading
from decimal import Decimal
from pathlib import Path

import pytest
from boto3.dynamodb.types import TypeSerializer

from service.contracts import QueueMessage, run_id_for
from service.aws_adapters import DynamoRunStore
from service.fakes import FakeJenkins, FakeQueue, FakeRawLogStore, FakeRunStore, FakeSecretStore
from service.ingest import handler as ingest_handler
from service.security import MAX_REQUEST_BYTES, WebhookError, authenticate_event
from service.worker import handler as worker_handler
from service.worker import _default_dependencies, _llm, _retrieve, process_message
from collect import bridge
from collect import jenkins
from service.observability import log_event
from triage.llm import LLMResponse, MockLLMClient
from triage.agent import TriageAgent
from triage.preprocess import preprocess_log
from triage.schemas import BuildMeta


SECRET = "test-only-secret"


def signed_event(payload: dict, *, encoded: bool = False, timestamp: int = 1_700_000_000) -> dict:
    raw = json.dumps(payload, separators=(",", ":")).encode()
    body = base64.b64encode(raw).decode() if encoded else raw.decode()
    signature = hmac.new(
        SECRET.encode(), str(timestamp).encode() + b"." + raw, hashlib.sha256
    ).hexdigest()
    return {
        "body": body,
        "isBase64Encoded": encoded,
        "headers": {
            "X-CI-Timestamp": str(timestamp),
            "X-CI-Signature": f"sha256={signature}",
        },
    }


def payload() -> dict:
    return {
        "job_url": "https://jenkins.example.test/job/app",
        "job_name": "app",
        "build_number": 7,
        "result": "FAILURE",
    }


def test_security_verifies_original_body_and_base64() -> None:
    event = signed_event(payload(), encoded=True)
    assert authenticate_event(event, SECRET, now=1_700_000_001)
    event["body"] = base64.b64encode(json.dumps(payload()).encode()).decode()
    try:
        authenticate_event(event, SECRET, now=1_700_000_001)
    except WebhookError:
        pass
    else:
        raise AssertionError("reserialized body must not verify")


def test_security_rejects_bad_and_stale_signatures() -> None:
    event = signed_event(payload())
    event["headers"]["X-CI-Signature"] = "sha256=bad"
    try:
        authenticate_event(event, SECRET, now=1_700_000_001)
    except WebhookError:
        pass
    else:
        raise AssertionError("bad signature accepted")
    stale = signed_event(payload(), timestamp=1_600_000_000)
    try:
        authenticate_event(stale, SECRET, now=1_700_000_001)
    except WebhookError:
        pass
    else:
        raise AssertionError("stale signature accepted")


def test_timestamp_replay_window_does_not_claim_nonce_protection() -> None:
    event = signed_event(payload(), timestamp=1_700_000_001)
    assert authenticate_event(event, SECRET, now=1_700_000_002)
    assert authenticate_event(event, SECRET, now=1_700_000_003)


def test_malformed_timestamp_and_bad_base64_are_rejected() -> None:
    bad_timestamp = signed_event(payload())
    bad_timestamp["headers"]["X-CI-Timestamp"] = "not-an-integer"
    try:
        authenticate_event(bad_timestamp, SECRET, now=1_700_000_001)
    except WebhookError:
        pass
    else:
        raise AssertionError("malformed timestamp accepted")

    bad_base64 = {"body": "%%%", "isBase64Encoded": True, "headers": {}}
    try:
        authenticate_event(bad_base64, SECRET, now=1_700_000_001)
    except WebhookError:
        pass
    else:
        raise AssertionError("malformed base64 accepted")


def test_ingest_accepts_duplicate_without_republishing() -> None:
    queue = FakeQueue()
    store = FakeRunStore()
    deps = {
        "secret_store": FakeSecretStore({"/ci-triage/dev/hmac-secret": SECRET}),
        "run_store": store,
        "publisher": queue,
        "now": 1_700_000_000,
    }
    event = signed_event(payload())
    first = ingest_handler(event, **deps)
    second = ingest_handler(event, **deps)
    assert first["statusCode"] == second["statusCode"] == 202
    assert json.loads(first["body"])["duplicate"] is False
    assert json.loads(second["body"])["duplicate"] is True
    assert len(queue.messages) == 1


@pytest.mark.parametrize("field", ["job_url", "build_url"])
def test_webhook_rejects_url_userinfo(field: str) -> None:
    from service.contracts import WebhookPayload
    from pydantic import ValidationError

    values = {"job_url": "https://jenkins.example/job/a", "build_number": 1}
    values[field] = "https://user:password@jenkins.example/job/a"
    with pytest.raises(ValidationError):
        WebhookPayload.model_validate(values)


def test_ingest_rejects_invalid_payload_and_oversized_body() -> None:
    bad = signed_event({"job_url": "not-url", "build_number": 0})
    result = ingest_handler(
        bad,
        secret_store=FakeSecretStore({"/ci-triage/dev/hmac-secret": SECRET}),
        run_store=FakeRunStore(),
        publisher=FakeQueue(),
        now=1_700_000_000,
    )
    assert result["statusCode"] == 400
    oversized = b"x" * (MAX_REQUEST_BYTES + 1)
    event = {"body": oversized.decode(), "headers": {}}
    result = ingest_handler(
        event,
        secret_store=FakeSecretStore({"/ci-triage/dev/hmac-secret": SECRET}),
        run_store=FakeRunStore(),
        publisher=FakeQueue(),
        now=1_700_000_000,
    )
    assert result["statusCode"] == 400


def test_ingest_validation_errors_do_not_echo_payload_secrets() -> None:
    event = signed_event({
        **payload(),
        "secret": "must-not-be-returned",
    })
    result = ingest_handler(
        event,
        secret_store=FakeSecretStore({"/ci-triage/dev/hmac-secret": SECRET}),
        run_store=FakeRunStore(),
        publisher=FakeQueue(),
        now=1_700_000_000,
    )

    assert result["statusCode"] == 400
    assert "must-not-be-returned" not in result["body"]
    assert json.loads(result["body"]) == {"error": "invalid request payload"}


def test_local_end_to_end_worker_is_idempotent() -> None:
    queue = FakeQueue()
    store = FakeRunStore()
    log_store = FakeRawLogStore()
    message = QueueMessage(
        run_id=run_id_for(payload()["job_url"], 7),
        job_url=payload()["job_url"],
        job_name="app",
        build_number=7,
        result="FAILURE",
        enqueued_at_epoch=1_700_000_000,
    )
    store.claim(message.run_id, {"status": "queued"})
    llm = MockLLMClient([LLMResponse(content=json.dumps({
        "category": "unknown",
        "root_cause": "insufficient evidence",
        "evidence": [],
        "suggested_fix": "collect more logs",
        "confidence": 0.1,
        "is_flaky": False,
    }))])
    event = {"Records": [{"messageId": "m1", "body": message.model_dump_json()}]}
    first = worker_handler(
        event,
        run_store=store,
        log_store=log_store,
        retriever=FakeJenkins("Build started\n"),
        llm=llm,
    )
    second = worker_handler(
        event,
        run_store=store,
        log_store=log_store,
        retriever=FakeJenkins("Build started\n"),
        llm=llm,
    )
    assert first == {"batchItemFailures": []}
    assert second == {"batchItemFailures": []}
    assert store.items[message.run_id]["status"] == "completed"
    assert len(log_store.objects) == 1
    assert llm.calls == 1


def test_worker_result_floats_serialize_through_dynamodb_boundary() -> None:
    class SerializerTable:
        def __init__(self) -> None:
            self.update_calls = []
            self.serializer = TypeSerializer()

        def update_item(self, **kwargs):
            kwargs = dict(kwargs)
            kwargs["ExpressionAttributeValues"] = {
                key: self.serializer.serialize(value)
                for key, value in kwargs["ExpressionAttributeValues"].items()
            }
            self.update_calls.append(kwargs)
            return {}

    class SerializerResource:
        def __init__(self, table):
            self.table = table

        def Table(self, table_name):
            return self.table

    table = SerializerTable()
    store = DynamoRunStore("triage-runs", SerializerResource(table))
    message = QueueMessage(
        run_id=run_id_for(payload()["job_url"], 10),
        job_url=payload()["job_url"],
        job_name="app",
        build_number=10,
        result="FAILURE",
        enqueued_at_epoch=1_700_000_000,
    )
    llm = MockLLMClient([LLMResponse(content=json.dumps({
        "category": "unknown",
        "root_cause": "insufficient evidence",
        "evidence": [],
        "suggested_fix": "collect more logs",
        "confidence": 0.1,
        "is_flaky": False,
    }))])

    process_message(
        message,
        run_store=store,
        log_store=FakeRawLogStore(),
        retriever=FakeJenkins("Build started\n"),
        llm=llm,
        now=1_700_000_001,
    )

    completion = table.update_calls[-1]
    result_map = next(
        value for key, value in completion["ExpressionAttributeValues"].items()
        if key.startswith(":v") and value.get("M", {}).get("category")
    )["M"]
    assert result_map["confidence"] == {"N": "0.1"}
    assert result_map["is_flaky"] == {"BOOL": False}
    assert result_map["evidence"] == {"L": []}


def test_dynamodb_boundary_rejects_non_finite_nested_floats() -> None:
    class RecordingTable:
        def __init__(self) -> None:
            self.update_called = False

        def update_item(self, **kwargs):
            self.update_called = True
            return {}

    class RecordingResource:
        def __init__(self, table):
            self.table = table

        def Table(self, table_name):
            return self.table

    table = RecordingTable()
    store = DynamoRunStore("triage-runs", RecordingResource(table))

    with pytest.raises(ValueError, match="Non-finite float values"):
        store.update_owned(
            "a" * 64,
            1_700_000_000,
            {"result": {"metrics": {"score": float("inf")}}},
        )
    assert table.update_called is False


def test_functional_mock_smoke_uses_actual_build_3_evidence() -> None:
    log_path = Path(__file__).parents[1] / "data" / "raw" / (
        "job_CI-CD_20Demo_20using_20jenkins-build-3.log"
    )
    raw_log = log_path.read_text(encoding="utf-8")
    evidence_line_no = next(
        index for index, line in enumerate(raw_log.splitlines(), start=1)
        if "ERROR: TestUserService failed" in line
    )
    processed = preprocess_log(
        raw_log,
        BuildMeta(
            job_name="CI-CD Demo using jenkins",
            build_number=3,
            result="FAILURE",
            url="http://localhost:8080/job/CI-CD%20Demo%20using%20jenkins/3/",
        ),
        "build-3-smoke",
    )
    response = {
        "category": "test_failure",
        "root_cause": "UserService returned HTTP 500 during the test stage.",
        "evidence": [{
            "line_no": evidence_line_no,
            "quote": "ERROR: TestUserService failed",
        }],
        "suggested_fix": "Inspect the UserService error path and its HTTP status handling.",
        "confidence": 0.9,
        "is_flaky": False,
    }
    run = TriageAgent(
        MockLLMClient([LLMResponse(content=json.dumps(response))])
    ).run(processed)

    assert run.backend == "mock"
    assert run.outcome == "ok"
    assert run.result is not None
    assert run.result.category == "test_failure"
    assert run.result.evidence[0].line_no == evidence_line_no
    assert run.result.evidence[0].quote in processed.lines[evidence_line_no - 1].text
    assert "localhost:8080" not in json.dumps(run.result.model_dump())


def test_local_collector_bridge_embeds_log_and_worker_avoids_jenkins(
    tmp_path, monkeypatch
) -> None:
    job_url = "http://localhost:8080/job/CI-CD%20Demo%20using%20jenkins"
    api_payload = {
        "name": "CI-CD Demo using jenkins",
        "lastFailedBuild": {
            "number": 3,
            "url": job_url + "/3/",
            "result": "FAILURE",
        },
    }
    console_log = "Build started\nERROR: TestUserService failed: HTTP 500\n"

    def fake_get(url, timeout_s, max_bytes):
        if url.endswith("/api/json?tree=name,url,lastFailedBuild[number,url,timestamp,result]"):
            return json.dumps(api_payload).encode()
        if url.endswith("/3/consoleText"):
            return console_log.encode()
        raise AssertionError(f"unexpected Jenkins URL: {url}")

    monkeypatch.setattr(jenkins, "_get", fake_get)
    monkeypatch.setattr(jenkins.time, "sleep", lambda _: None)
    collection = jenkins.collect_latest_failed_build(
        job_url, tmp_path, min_request_interval_s=0, force_refresh=True
    )
    raw_body, headers = bridge.build_signed_request(
        collection, SECRET, timestamp=1_700_000_000
    )
    event = {
        "body": raw_body.decode("utf-8"),
        "headers": headers,
        "isBase64Encoded": False,
    }
    assert authenticate_event(event, SECRET, now=1_700_000_001) == raw_body
    queue = FakeQueue()
    store = FakeRunStore()
    accepted = ingest_handler(
        event,
        secret_store=FakeSecretStore({"/ci-triage/dev/hmac-secret": SECRET}),
        run_store=store,
        publisher=queue,
        now=1_700_000_000,
    )

    assert accepted["statusCode"] == 202
    assert queue.messages[0].console_log == console_log
    duplicate = ingest_handler(
        event,
        secret_store=FakeSecretStore({"/ci-triage/dev/hmac-secret": SECRET}),
        run_store=store,
        publisher=queue,
        now=1_700_000_000,
    )
    assert json.loads(duplicate["body"])["duplicate"] is True
    assert len(queue.messages) == 1

    class NoJenkinsAccess:
        def retrieve(self, message):
            raise AssertionError("worker attempted Jenkins access")

    run_message = queue.messages[0]
    llm = MockLLMClient([LLMResponse(content=json.dumps({
        "category": "unknown",
        "root_cause": "mock result",
        "evidence": [],
        "suggested_fix": "review the failure",
        "confidence": 0.1,
        "is_flaky": False,
    }))])
    result = worker_handler(
        {"Records": [{"messageId": "bridge-1", "body": run_message.model_dump_json()}]},
        run_store=store,
        log_store=FakeRawLogStore(),
        retriever=NoJenkinsAccess(),
        llm=llm,
    )

    assert result == {"batchItemFailures": []}
    assert store.items[run_message.run_id]["status"] == "completed"
    assert llm.calls == 1


def test_worker_reports_partial_batch_failure() -> None:
    event = {"Records": [{"messageId": "bad", "body": '{"run_id":"bad"}'}]}
    result = worker_handler(
        event,
        run_store=FakeRunStore(),
        log_store=FakeRawLogStore(),
    )
    assert result == {"batchItemFailures": [{"itemIdentifier": "bad"}]}


class FailingQueue(FakeQueue):
    def __init__(self) -> None:
        super().__init__()
        self.fail = True

    def publish(self, message: QueueMessage) -> None:
        if self.fail:
            raise RuntimeError("queue unavailable")
        super().publish(message)


def test_publish_failure_can_be_retried_without_new_run() -> None:
    queue = FailingQueue()
    store = FakeRunStore()
    dependencies = {
        "secret_store": FakeSecretStore({"/ci-triage/dev/hmac-secret": SECRET}),
        "run_store": store,
        "publisher": queue,
        "now": 1_700_000_000,
    }
    event = signed_event(payload())
    failed = ingest_handler(event, **dependencies)
    assert failed["statusCode"] == 500
    assert len(store.items) == 1
    assert store.items[next(iter(store.items))]["status"] == "queue_error"
    queue.fail = False
    recovered = ingest_handler(event, **dependencies)
    assert recovered["statusCode"] == 202
    assert json.loads(recovered["body"])["duplicate"] is False
    assert len(store.items) == 1
    assert len(queue.messages) == 1


def test_completed_run_cannot_be_reopened_by_duplicate_submission() -> None:
    store = FakeRunStore()
    run_id = run_id_for(payload()["job_url"], 10)
    store.claim(
        run_id,
        {
            "status": "queued",
            "created_at_epoch": 100,
            "publish_lease_expires_at_epoch": 101,
        },
    )
    store.update(run_id, {"status": "completed"})

    assert not store.claim(
        run_id,
        {
            "status": "queued",
            "created_at_epoch": 10_000,
            "publish_lease_expires_at_epoch": 10_060,
        },
    )
    assert store.items[run_id]["status"] == "completed"


def test_ssm_secret_failure_is_not_exposed() -> None:
    result = ingest_handler(
        signed_event(payload()),
        secret_store=FakeSecretStore({}),
        run_store=FakeRunStore(),
        publisher=FakeQueue(),
        now=1_700_000_000,
    )

    assert result["statusCode"] == 500
    assert "secret" not in result["body"].lower()
    assert "internal ingestion failure" in result["body"]


def test_worker_missing_configuration_fails_explicitly(monkeypatch) -> None:
    monkeypatch.delenv("RUN_TABLE_NAME", raising=False)
    monkeypatch.delenv("RAW_LOG_BUCKET", raising=False)

    with pytest.raises(KeyError, match="RUN_TABLE_NAME"):
        _default_dependencies()


def test_worker_claim_is_atomic_for_concurrent_duplicates() -> None:
    store = FakeRunStore()
    message = QueueMessage(
        run_id=run_id_for(payload()["job_url"], 8),
        job_url=payload()["job_url"],
        job_name="app",
        build_number=8,
        result="FAILURE",
        enqueued_at_epoch=1_700_000_000,
    )
    store.claim(message.run_id, {"status": "queued"})
    claims: list[bool] = []

    def claim() -> None:
        claims.append(store.claim_processing(message.run_id, 1_700_000_001, 540))

    threads = [threading.Thread(target=claim) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert claims.count(True) == 1


def test_expired_worker_lease_can_be_recovered() -> None:
    store = FakeRunStore()
    run_id = run_id_for(payload()["job_url"], 9)
    store.claim(run_id, {"status": "queued"})
    assert store.claim_processing(run_id, 100, 10)
    assert not store.claim_processing(run_id, 105, 10)
    assert store.claim_processing(run_id, 111, 10)
    assert store.items[run_id]["attempts"] == 2


def test_worker_rejects_non_allowlisted_jenkins_host(monkeypatch) -> None:
    monkeypatch.setenv("JENKINS_ALLOWED_HOSTS", "jenkins.internal.example")
    message = QueueMessage(
        run_id=run_id_for("https://169.254.169.254", 1),
        job_url="https://169.254.169.254",
        job_name="ssrf",
        build_number=1,
        result="FAILURE",
        enqueued_at_epoch=1_700_000_000,
    )
    try:
        _retrieve(message)
    except ValueError as exc:
        assert "allowlisted" in str(exc)
    else:
        raise AssertionError("SSRF host was accepted")


def test_mock_mode_is_default(monkeypatch) -> None:
    monkeypatch.delenv("LLM_MODE", raising=False)
    assert isinstance(_llm(), MockLLMClient)


def test_structured_logging_redacts_sensitive_fields(caplog) -> None:
    with caplog.at_level("INFO", logger="ci-triage"):
        log_event(
            "test",
            authorization="Bearer secret",
            webhook_secret="value",
            run_id="safe-id",
        )
    message = caplog.records[-1].message
    assert "Bearer secret" not in message
    assert '"[REDACTED]"' in message
    assert "safe-id" in message


def test_template_uses_locked_bedrock_permissions_and_defaults() -> None:
    template = (Path(__file__).parents[1] / "template.yaml").read_text(
        encoding="utf-8"
    )
    assert "bedrock:InvokeModel" in template
    assert "bedrock:Converse" not in template
    assert "AWS_REGION: ap-south-1" not in template
    assert template.count("foundation-model/amazon.nova-lite-v1:0") == 6
    assert "apac.amazon.nova-lite-v1:0" in template


def test_template_configures_stream_notifier_with_bounded_retry() -> None:
    template = (Path(__file__).parents[1] / "template.yaml").read_text(
        encoding="utf-8"
    )
    assert "StreamSpecification:" in template
    assert "StreamViewType: NEW_AND_OLD_IMAGES" in template
    assert "SlackNotifierFunction:" in template
    assert "Type: DynamoDB" in template
    assert "StartingPosition: LATEST" in template
    assert "MaximumRetryAttempts: 2" in template
    assert "MaximumRecordAgeInSeconds: 86400" in template
    assert "SlackNotifierDlq:" in template
    assert "/ci-triage/dev/slack-webhook-url" in template
    assert "SLACK_NOTIFICATIONS_ENABLED" in template
    assert "DynamoDB" not in template.split("SlackNotifierFunction:", 1)[1].split("IngestLogGroup:", 1)[0].split("Policies:", 1)[0]
