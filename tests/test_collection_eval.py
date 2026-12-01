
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


@pytest.mark.parametrize("url", [
    "https://other.example/job/test/1/",
    "http://jenkins.example/job/test/1/",
    "https://jenkins.example:444/job/test/1/",
])
def test_collector_rejects_cross_origin_build_url(tmp_path, monkeypatch, url):
    calls = []
    def fake_get(address, timeout_s, max_bytes):
        calls.append(address)
        return json.dumps({"lastFailedBuild": {"number": 1, "url": url}}).encode()
    monkeypatch.setattr(jenkins, "_get", fake_get)
    with pytest.raises(jenkins.JenkinsCollectionError, match="changes origin"):
        jenkins.collect_latest_failed_build("https://jenkins.example/job/test", tmp_path, min_request_interval_s=0)
    assert len(calls) == 1


def test_real_http_redirects_keep_same_origin_and_block_other_port(monkeypatch):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from threading import Thread

    received = []
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            received.append((self.server.server_port, self.path, bool(self.headers.get("Authorization"))))
            if self.path == "/same":
                self.send_response(302)
                self.send_header("Location", "/ok")
                self.end_headers()
            elif self.path == "/cross":
                self.send_response(302)
                self.send_header("Location", f"http://127.0.0.1:{other.server_port}/ok")
                self.end_headers()
            else:
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ok")
        def log_message(self, *args):
            pass

    first = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    other = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threads = [Thread(target=server.serve_forever, daemon=True) for server in (first, other)]
    for thread in threads:
        thread.start()
    try:
        monkeypatch.setenv("JENKINS_USER", "test-user")
        monkeypatch.setenv("JENKINS_TOKEN", "test-token")
        base = f"http://127.0.0.1:{first.server_port}"
        assert jenkins._get(base + "/same", 3, 100) == b"ok"
        with pytest.raises(jenkins.JenkinsCollectionError, match="changes origin"):
            jenkins._get(base + "/cross", 3, 100)
        assert all(port != other.server_port for port, _, _ in received)
        assert any(path == "/ok" and authenticated for _, path, authenticated in received)
    finally:
        for server in (first, other):
            server.shutdown()
            server.server_close()
        for thread in threads:
            thread.join()


@pytest.mark.parametrize("destination", [
    "http://jenkins.example/path",
    "https://other.example/path",
    "https://jenkins.example:444/path",
])
def test_redirect_rejects_scheme_host_and_port_change(destination):
    from urllib.request import Request
    handler = jenkins._SameOriginRedirect()
    with pytest.raises(jenkins.JenkinsCollectionError, match="changes origin"):
        handler.redirect_request(Request("https://jenkins.example/path"), None, 302, "Found", {}, destination)
