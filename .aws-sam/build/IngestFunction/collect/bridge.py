"""Local Jenkins-to-API Gateway bridge.

The bridge collects the log on the Jenkins-reachable laptop, embeds it in the
signed webhook payload, and sends only that payload to API Gateway.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from collect.jenkins import collect_latest_failed_build
from service.contracts import MAX_EMBEDDED_LOG_CHARS

MAX_WEBHOOK_BYTES = 64 * 1024


def build_signed_request(
    collection: dict[str, Any],
    secret: str,
    *,
    timestamp: int | None = None,
) -> tuple[bytes, dict[str, str]]:
    """Build the exact raw body and headers expected by the ingest Lambda."""
    if not secret:
        raise ValueError("webhook secret is required")
    if collection.get("status") not in {"collected", "cached"}:
        raise ValueError("collection did not produce a failed build")
    metadata = collection.get("metadata")
    if not isinstance(metadata, dict):
        raise ValueError("collection metadata is missing")
    log_path = Path(str(collection.get("log_path", "")))
    if not log_path.is_file():
        raise ValueError("collected log file is missing")
    console_log = log_path.read_text(encoding="utf-8", errors="replace")
    if len(console_log) > MAX_EMBEDDED_LOG_CHARS:
        raise ValueError("collected log is too large for the webhook payload")
    payload = {
        "job_url": str(metadata["job_url"]),
        "job_name": str(metadata["job_name"]),
        "build_number": int(metadata["build_number"]),
        "build_url": str(metadata["build_url"]),
        "result": str(metadata["result"]),
        "console_log": console_log,
    }
    raw_body = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )
    if len(raw_body) > MAX_WEBHOOK_BYTES:
        raise ValueError("webhook payload exceeds 64 KiB")
    timestamp_value = int(time.time() if timestamp is None else timestamp)
    digest = hmac.new(
        secret.encode("utf-8"),
        str(timestamp_value).encode("ascii") + b"." + raw_body,
        hashlib.sha256,
    ).hexdigest()
    return raw_body, {
        "Content-Type": "application/json",
        "X-CI-Timestamp": str(timestamp_value),
        "X-CI-Signature": f"sha256={digest}",
    }


def send_signed_request(
    webhook_url: str,
    raw_body: bytes,
    headers: dict[str, str],
    *,
    timeout_s: int = 15,
) -> bytes:
    request = Request(webhook_url, data=raw_body, headers=headers, method="POST")
    try:
        with urlopen(request, timeout=timeout_s) as response:
            return response.read(64 * 1024)
    except HTTPError as exc:
        raise RuntimeError(f"API Gateway returned HTTP {exc.code}") from exc
    except (URLError, TimeoutError, OSError) as exc:
        raise RuntimeError("API Gateway request failed") from exc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-url", required=True)
    parser.add_argument("--webhook-url", required=True)
    parser.add_argument("--cache-dir", default="data/raw")
    parser.add_argument("--timeout-seconds", type=int, default=15)
    parser.add_argument("--force-refresh", action="store_true")
    args = parser.parse_args(argv)
    secret = os.environ.get("CI_TRIAGE_WEBHOOK_SECRET", "")
    collection = collect_latest_failed_build(
        args.job_url,
        args.cache_dir,
        timeout_s=args.timeout_seconds,
        force_refresh=args.force_refresh,
    )
    raw_body, headers = build_signed_request(collection, secret)
    response = send_signed_request(
        args.webhook_url, raw_body, headers, timeout_s=args.timeout_seconds
    )
    print(response.decode("utf-8", errors="replace"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
