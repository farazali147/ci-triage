"""Validated service contracts and deterministic run identifiers."""

from __future__ import annotations

import hashlib
import re
from typing import Any
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, model_validator


_BUILD_NUMBER_RE = re.compile(r"^[1-9][0-9]{0,8}$")
MAX_EMBEDDED_LOG_CHARS = 60 * 1024


class WebhookPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_url: str = Field(min_length=1, max_length=2048)
    build_number: int | str
    job_name: str = Field(default="jenkins-job", min_length=1, max_length=512)
    build_url: str | None = Field(default=None, max_length=2048)
    result: str = Field(default="FAILURE", min_length=1, max_length=64)
    console_log: str | None = Field(default=None, max_length=MAX_EMBEDDED_LOG_CHARS)

    @model_validator(mode="after")
    def validate_values(self) -> "WebhookPayload":
        parsed = urlparse(self.job_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("job_url must be an absolute HTTP(S) URL")
        if parsed.username is not None or parsed.password is not None:
            raise ValueError("job_url must not contain credentials")
        number = str(self.build_number)
        if not _BUILD_NUMBER_RE.fullmatch(number):
            raise ValueError("build_number must be a positive integer")
        if self.build_url:
            build_parsed = urlparse(self.build_url)
            if build_parsed.scheme not in {"http", "https"} or not build_parsed.netloc:
                raise ValueError("build_url must be an absolute HTTP(S) URL")
            if build_parsed.username is not None or build_parsed.password is not None:
                raise ValueError("build_url must not contain credentials")
        return self

    @property
    def normalized_build_number(self) -> int:
        return int(self.build_number)


class QueueMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(min_length=64, max_length=64)
    job_url: str = Field(min_length=1, max_length=2048)
    job_name: str = Field(min_length=1, max_length=512)
    build_number: int = Field(gt=0)
    build_url: str | None = Field(default=None, max_length=2048)
    result: str = Field(min_length=1, max_length=64)
    enqueued_at_epoch: int = Field(gt=0)
    console_log: str | None = Field(default=None, max_length=MAX_EMBEDDED_LOG_CHARS)


def run_id_for(job_url: str, build_number: int | str) -> str:
    canonical = f"{job_url.rstrip('/')}\n{int(build_number)}".encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def response(status_code: int, body: dict[str, Any]) -> dict[str, Any]:
    import json

    return {
        "statusCode": status_code,
        "headers": {"content-type": "application/json"},
        "body": json.dumps(body, separators=(",", ":")),
    }
