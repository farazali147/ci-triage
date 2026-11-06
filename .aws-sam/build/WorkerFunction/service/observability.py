"""Structured, secret-safe application logs and CloudWatch EMF metrics."""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any


_LOGGER = logging.getLogger("ci-triage")
_SENSITIVE_NAMES = {
    "authorization", "cookie", "secret", "token", "password", "credential",
    "raw", "body", "headers",
}


def _safe(value: Any, key: str = "") -> Any:
    if key.lower() in _SENSITIVE_NAMES or any(
        name in key.lower() for name in ("secret", "token", "password", "credential")
    ):
        return "[REDACTED]"
    if isinstance(value, dict):
        return {str(k): _safe(v, str(k)) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def log_event(event: str, **fields: Any) -> None:
    payload = {
        "event": event,
        "timestamp": int(time.time()),
        **{key: _safe(value, key) for key, value in fields.items()},
    }
    _LOGGER.info(json.dumps(payload, separators=(",", ":")))


def emit_metric(
    name: str,
    value: float,
    dimensions: dict[str, str],
    unit: str = "Count",
) -> None:
    payload = {
        "_aws": {
            "Timestamp": int(time.time() * 1000),
            "CloudWatchMetrics": [{
                "Namespace": "CiFailureTriage",
                "Dimensions": [list(dimensions)] if dimensions else [[]],
                "Metrics": [{"Name": name, "Unit": unit}],
            }],
        },
        name: value,
        **dimensions,
    }
    _LOGGER.info(json.dumps(payload, separators=(",", ":")))
