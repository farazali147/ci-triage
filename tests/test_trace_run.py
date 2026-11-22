from decimal import Decimal

from scripts.trace_run import deserialize_dynamodb_item, summarize_item


def test_summarize_complete_mock_item():
    summary = summarize_item({
        "run_id": "opaque-run",
        "status": "completed",
        "attempts": 1,
        "outcome": "ok",
        "backend": "mock",
        "model_id": None,
        "result": {
            "category": "unknown",
            "confidence": Decimal("0.1"),
            "evidence": [],
        },
        "job_name": "synthetic",
        "build_number": 1,
        "raw_log_s3_key": "raw/opaque-run.log",
        "slack_notified_at": 1700000000,
    })
    assert summary["found"] is True
    assert summary["backend"] == "mock"
    assert summary["confidence"] == 0.1
    assert summary["evidence_count"] == 0


def test_summarize_missing_and_failed_fields():
    summary = summarize_item({
        "run_id": "opaque-run",
        "status": "failed",
        "attempts": 3,
        "error_type": "ValueError",
        "error_message": "Jenkins host is not allowlisted",
    })
    assert summary["outcome"] is None
    assert summary["category"] is None
    assert summary["evidence_count"] == 0
    assert summary["error_type"] == "ValueError"


def test_summarize_missing_item():
    assert summarize_item(None) == {"found": False}


def test_deserialize_nested_dynamodb_result():
    item = deserialize_dynamodb_item({
        "run_id": {"S": "opaque-run"},
        "status": {"S": "completed"},
        "attempts": {"N": "1"},
        "result": {"M": {
            "category": {"S": "unknown"},
            "confidence": {"N": "0.1"},
            "evidence": {"L": []},
            "is_flaky": {"BOOL": False},
        }},
    })
    assert item["status"] == "completed"
    assert str(item["attempts"]) == "1"
    assert item["result"]["confidence"] == Decimal("0.1")
