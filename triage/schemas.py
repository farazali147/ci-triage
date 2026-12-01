"""Pydantic v2 data contracts for Phase 1 triage."""

from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class RootCauseCategory(StrEnum):
    compilation = "compilation"
    test_failure = "test_failure"
    dependency = "dependency"
    timeout = "timeout"
    configuration = "configuration"
    infrastructure = "infrastructure"
    unknown = "unknown"


class RunOutcome(StrEnum):
    """Harness outcome. Distinct from RootCauseCategory.unknown."""

    ok = "ok"
    invalid_output = "invalid_output"
    ungrounded = "ungrounded"
    timeout = "timeout"
    tool_limit = "tool_limit"
    llm_error = "llm_error"
    load_error = "load_error"
    skipped_not_failure = "skipped_not_failure"


class EvalBackend(StrEnum):
    mock = "mock"
    live = "live"
    unknown = "unknown"


class SafetyLimits(BaseModel):
    """Bounds for later preprocess and agent stages.

    ``max_regex_timeout_ms`` is a desired limit for a future bounded-regex
    helper. Python's standard ``re`` module does not enforce it.
    """

    model_config = ConfigDict(frozen=True)

    max_log_bytes: int = 5_000_000
    max_line_count: int = 50_000
    max_line_chars: int = 8_000
    max_tool_calls: int = 5
    max_search_hits: int = 50
    max_search_pattern_chars: int = 200
    max_regex_timeout_ms: int = 100
    max_read_span_lines: int = 80
    triage_timeout_s: int = 60
    llm_call_timeout_s: int = 20


SAFETY_LIMITS = SafetyLimits()


class Evidence(BaseModel):
    line_no: int = Field(ge=1)
    quote: str = Field(min_length=1)


class TriageResult(BaseModel):
    category: RootCauseCategory
    root_cause: str = Field(min_length=1)
    evidence: list[Evidence]
    suggested_fix: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    is_flaky: bool

    @model_validator(mode="after")
    def category_evidence_and_confidence(self) -> Self:
        if self.category is RootCauseCategory.unknown:
            if self.confidence > 0.5:
                raise ValueError("unknown category requires confidence <= 0.5")
        elif len(self.evidence) == 0:
            raise ValueError("non-unknown category requires at least one evidence item")
        return self


class GoldLabel(BaseModel):
    log_id: str = Field(min_length=1)
    category: RootCauseCategory
    reference_evidence: list[Evidence]
    expected_root_cause: str = Field(min_length=1)
    is_flaky: bool
    notes: str | None = None

    @model_validator(mode="after")
    def category_evidence_and_notes(self) -> Self:
        if self.category is RootCauseCategory.unknown:
            return self
        if len(self.reference_evidence) == 0:
            raise ValueError("non-unknown gold labels require at least one reference evidence item")
        return self


class BuildMeta(BaseModel):
    job_name: str = Field(min_length=1)
    build_number: int | str
    result: str = Field(min_length=1)
    url: str | None = None
    duration_ms: int | None = Field(default=None, ge=0)
    node: str | None = None


class LogLine(BaseModel):
    line_no: int = Field(ge=1)
    raw: str
    text: str


class ProcessedLog(BaseModel):
    log_id: str = Field(min_length=1)
    meta: BuildMeta
    lines: list[LogLine]
    window: list[LogLine]
    raw_char_count: int = Field(ge=0)
    window_char_count: int = Field(ge=0)


class TriageRun(BaseModel):
    provider: str = "unknown"
    requested_model_id: str | None = None
    returned_model_id: str | None = None
    log_id: str = Field(min_length=1)
    outcome: RunOutcome
    result: TriageResult | None = None
    tool_call_count: int = Field(default=0, ge=0)
    backend: EvalBackend = EvalBackend.mock
    latency_ms: float | None = Field(default=None, ge=0)
    token_usage: dict[str, int] | None = Field(default=None)
    model_id: str | None = Field(default=None)

    @model_validator(mode="after")
    def outcome_matches_result(self) -> Self:
        if self.outcome is RunOutcome.ok:
            if self.result is None:
                raise ValueError("outcome ok requires a non-null TriageResult")
        elif self.result is not None:
            raise ValueError("non-success outcomes must not include a TriageResult")
        return self
