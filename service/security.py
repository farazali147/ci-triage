"""Webhook authentication and bounded API Gateway request decoding."""

from __future__ import annotations

import base64
import hashlib
import hmac
import time
from dataclasses import dataclass
from typing import Any


MAX_REQUEST_BYTES = 64 * 1024
MAX_CLOCK_SKEW_SECONDS = 300


class WebhookError(ValueError):
    """A client-correctable webhook authentication or decoding error."""


def decode_request_body(event: dict[str, Any]) -> bytes:
    body = event.get("body")
    if not isinstance(body, str):
        raise WebhookError("request body is required")
    if event.get("isBase64Encoded", False):
        try:
            raw = base64.b64decode(body, validate=True)
        except (ValueError, base64.binascii.Error) as exc:
            raise WebhookError("request body is not valid base64") from exc
    else:
        raw = body.encode("utf-8")
    if len(raw) > MAX_REQUEST_BYTES:
        raise WebhookError("request body exceeds 64 KiB")
    return raw


def _header(event: dict[str, Any], name: str) -> str | None:
    headers = event.get("headers") or {}
    if not isinstance(headers, dict):
        return None
    for key, value in headers.items():
        if str(key).lower() == name.lower() and isinstance(value, str):
            return value
    return None


def verify_signature(
    raw_body: bytes,
    timestamp: str | None,
    signature: str | None,
    secret: str,
    *,
    now: float | None = None,
) -> None:
    if not timestamp or not signature:
        raise WebhookError("signature and timestamp headers are required")
    try:
        timestamp_value = int(timestamp)
    except ValueError as exc:
        raise WebhookError("timestamp header is invalid") from exc
    current = time.time() if now is None else now
    if abs(current - timestamp_value) > MAX_CLOCK_SKEW_SECONDS:
        raise WebhookError("timestamp is outside the allowed window")
    if not secret:
        raise WebhookError("webhook secret is not configured")
    expected = hmac.new(
        secret.encode("utf-8"),
        str(timestamp_value).encode("ascii") + b"." + raw_body,
        hashlib.sha256,
    ).hexdigest()
    supplied = signature.removeprefix("sha256=").strip()
    if not hmac.compare_digest(expected, supplied):
        raise WebhookError("signature is invalid")


def authenticate_event(
    event: dict[str, Any],
    secret: str,
    *,
    now: float | None = None,
) -> bytes:
    raw_body = decode_request_body(event)
    verify_signature(
        raw_body,
        _header(event, "x-ci-timestamp"),
        _header(event, "x-ci-signature"),
        secret,
        now=now,
    )
    return raw_body


@dataclass(frozen=True)
class WebhookHeaders:
    timestamp: str
    signature: str

