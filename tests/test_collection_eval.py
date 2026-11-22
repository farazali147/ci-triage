
import json
from pathlib import Path

import pytest

from collect import jenkins
from eval.metrics import calculate_metrics


def test_metrics_count_failed_runs_as_incorrect():
    rows = [
        {
            "log_id": "a",
            "gold_category": "test_failure",
            "predicted_category": "test_failure",
            "outcome": "ok",
            "grounding_score": 1.0,
            "latency_ms": 10,
            "backend": "mock",
        },
        {
            "log_id": "b",
            "gold_category": "compilation",
            "predicted_category": None,
            "outcome": "llm_error",
            "grounding_score": None,
            "latency_ms": 20,
            "backend": "mock",
        },
    ]

    report = calculate_metrics(rows)

    assert report["pass_at_1"]["correct"] == 1
    assert report["pass_at_1"]["total"] == 2
    assert report["pass_at_1"]["accuracy"] == 0.5
    assert report["failure_count"] == 1
    assert report["coverage"] == {
        "successful_runs": 1,
        "total": 2,
        "success_rate": 0.5,
    }


def test_metrics_empty_input_does_not_divide_by_zero():
    report = calculate_metrics([])

    assert report["pass_at_1"]["accuracy"] is None
    assert report["evidence_grounding"]["mean_score"] is None


def test_metrics_reports_completed_valid_and_unknown_separately():
    rows = [
        {
            "log_id": "a",
            "gold_category": "unknown",
            "predicted_category": "unknown",
            "outcome": "ok",
            "grounding_score": None,
            "latency_ms": 1,
            "backend": "mock",
            "acceptable_alternatives": [],
        },
        {
            "log_id": "b",
            "gold_category": "test_failure",
            "predicted_category": None,
            "outcome": "llm_error",
            "grounding_score": None,
            "latency_ms": 2,
            "backend": "mock",
            "acceptable_alternatives": [],
        },
    ]
    report = calculate_metrics(rows)
    assert report["pass_at_1"]["accuracy"] == 0.5
    assert report["completed_valid_accuracy"]["correct"] == 1
    assert report["completed_valid_accuracy"]["total"] == 1
    assert report["unknown_abstain"]["correct"] == 1
    assert report["unknown_abstain"]["total"] == 1
    assert report["known_case_abstentions"]["count"] == 0


def test_metrics_does_not_claim_model_quality_for_mock():
    report = calculate_metrics([
        {
            "log_id": "a",
            "gold_category": "unknown",
            "predicted_category": "unknown",
            "outcome": "ok",
            "grounding_score": None,
            "latency_ms": 1,
            "backend": "mock",
        }
    ])

    assert report["eval_kind"] == "mock_harness"


def test_jenkins_rejects_invalid_url():
    with pytest.raises(ValueError):
        jenkins.collect_latest_failed_build("not-a-url")


def test_jenkins_collects_and_caches_synthetic_build(tmp_path, monkeypatch):
    job_url = "https://jenkins.example.test/job/synthetic"
    api_payload = {
        "name": "synthetic",
        "url": job_url + "/",
        "lastFailedBuild": {
            "number": 7,
            "url": job_url + "/7/",
            "timestamp": 123456,
            "result": "FAILURE",
        },
    }

    calls = []

    def fake_get(url, timeout_s, max_bytes):
        calls.append(url)
        if url.endswith("/api/json?tree=name,url,lastFailedBuild[number,url,timestamp,result]"):
            return json.dumps(api_payload).encode("utf-8")
        if url.endswith("/7/consoleText"):
            return b"synthetic test failure\n"
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(jenkins, "_get", fake_get)
    monkeypatch.setattr(jenkins.time, "sleep", lambda _: None)

    first = jenkins.collect_latest_failed_build(
        job_url,
        tmp_path,
        min_request_interval_s=0,
    )
    second = jenkins.collect_latest_failed_build(
        job_url,
        tmp_path,
        min_request_interval_s=0,
    )

    assert first["status"] == "collected"
    assert second["status"] == "cached"
    assert len(calls) == 2  # API + console only; cache avoids later requests
    assert (tmp_path / "job_synthetic-build-7.log").exists()
    assert (tmp_path / "job_synthetic-build-7.meta.json").exists()


def test_jenkins_force_refresh_retrieves_latest_console_text(tmp_path, monkeypatch):
    job_url = "https://jenkins.example.test/job/synthetic"
    api_payload = {
        "name": "synthetic",
        "lastFailedBuild": {
            "number": 7,
            "url": job_url + "/7/",
            "result": "FAILURE",
        },
    }
    calls = []
    logs = iter([b"old log\n", b"latest log\n"])

    def fake_get(url, timeout_s, max_bytes):
        calls.append(url)
        if url.endswith("/api/json?tree=name,url,lastFailedBuild[number,url,timestamp,result]"):
            return json.dumps(api_payload).encode("utf-8")
        if url.endswith("/7/consoleText"):
            return next(logs)
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(jenkins, "_get", fake_get)
    monkeypatch.setattr(jenkins.time, "sleep", lambda _: None)

    jenkins.collect_latest_failed_build(job_url, tmp_path, min_request_interval_s=0)
    refreshed = jenkins.collect_latest_failed_build(
        job_url, tmp_path, min_request_interval_s=0, force_refresh=True
    )

    assert refreshed["status"] == "collected"
    assert refreshed["cached"] is False
    assert Path(refreshed["log_path"]).read_text(encoding="utf-8") == "latest log\n"
    assert len(calls) == 4


def test_jenkins_handles_job_without_failed_build(tmp_path, monkeypatch):
    def fake_get(url, timeout_s, max_bytes):
        return json.dumps({"name": "empty", "lastFailedBuild": None}).encode()

    monkeypatch.setattr(jenkins, "_get", fake_get)

    result = jenkins.collect_latest_failed_build(
        "https://jenkins.example.test/job/empty",
        tmp_path,
    )

    assert result["status"] == "no_failed_build"
    assert not list(tmp_path.glob("*.log"))
