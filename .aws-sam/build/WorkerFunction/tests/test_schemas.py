"""Unit tests for Phase 1 Pydantic schemas."""

import pytest
from pydantic import ValidationError

from triage.schemas import (
    SAFETY_LIMITS,
    BuildMeta,
    Evidence,
    EvalBackend,
    GoldLabel,
    LogLine,
    ProcessedLog,
    RootCauseCategory,
    RunOutcome,
    SafetyLimits,
    TriageResult,
    TriageRun,
)


def _evidence() -> Evidence:
    return Evidence(line_no=12, quote="BUILD FAILED")


def _ok_result(**overrides: object) -> TriageResult:
    payload: dict[str, object] = {
        "category": RootCauseCategory.test_failure,
        "root_cause": "JUnit assertion failed in FooTest",
        "evidence": [_evidence()],
        "suggested_fix": "Fix the failing assertion",
        "confidence": 0.8,
        "is_flaky": False,
    }
    payload.update(overrides)
    return TriageResult.model_validate(payload)


def test_root_cause_categories_are_the_locked_seven() -> None:
    assert [c.value for c in RootCauseCategory] == [
        "compilation",
        "test_failure",
        "dependency",
        "timeout",
        "configuration",
        "infrastructure",
        "unknown",
    ]


def test_invalid_category_is_rejected() -> None:
    with pytest.raises(ValidationError):
        _ok_result(category="flaky")


def test_non_unknown_requires_evidence() -> None:
    with pytest.raises(ValidationError):
        _ok_result(evidence=[])


def test_unknown_allows_empty_evidence_with_low_confidence() -> None:
    result = _ok_result(
        category=RootCauseCategory.unknown,
        evidence=[],
        confidence=0.4,
        root_cause="insufficient evidence",
        suggested_fix="Collect a longer console log",
    )
    assert result.evidence == []


def test_unknown_rejects_confidence_above_half() -> None:
    with pytest.raises(ValidationError):
        _ok_result(
            category=RootCauseCategory.unknown,
            evidence=[],
            confidence=0.51,
            root_cause="insufficient evidence",
            suggested_fix="Investigate further",
        )


def test_confidence_must_be_between_zero_and_one() -> None:
    with pytest.raises(ValidationError):
        _ok_result(confidence=1.01)
    with pytest.raises(ValidationError):
        _ok_result(confidence=-0.01)


def test_evidence_line_no_must_be_at_least_one() -> None:
    with pytest.raises(ValidationError):
        Evidence(line_no=0, quote="error")


def test_gold_label_non_unknown_requires_reference_evidence() -> None:
    with pytest.raises(ValidationError):
        GoldLabel(
            log_id="job-1",
            category=RootCauseCategory.compilation,
            reference_evidence=[],
            expected_root_cause="javac error",
            is_flaky=False,
        )


def test_gold_label_unknown_may_have_empty_reference_evidence() -> None:
    label = GoldLabel(
        log_id="job-1",
        category=RootCauseCategory.unknown,
        reference_evidence=[],
        expected_root_cause="insufficient evidence",
        is_flaky=False,
    )
    assert label.reference_evidence == []


def test_triage_run_ok_requires_result() -> None:
    with pytest.raises(ValidationError):
        TriageRun(log_id="job-1", outcome=RunOutcome.ok, result=None)


def test_triage_run_ok_accepts_result() -> None:
    run = TriageRun(log_id="job-1", outcome=RunOutcome.ok, result=_ok_result())
    assert run.backend is EvalBackend.mock
    assert run.result is not None


@pytest.mark.parametrize(
    "outcome",
    [
        RunOutcome.invalid_output,
        RunOutcome.ungrounded,
        RunOutcome.timeout,
        RunOutcome.tool_limit,
        RunOutcome.llm_error,
        RunOutcome.load_error,
        RunOutcome.skipped_not_failure,
    ],
)
def test_non_success_outcomes_reject_a_result(outcome: RunOutcome) -> None:
    with pytest.raises(ValidationError):
        TriageRun(log_id="job-1", outcome=outcome, result=_ok_result())


@pytest.mark.parametrize(
    "outcome",
    [
        RunOutcome.invalid_output,
        RunOutcome.ungrounded,
        RunOutcome.timeout,
        RunOutcome.tool_limit,
        RunOutcome.llm_error,
        RunOutcome.load_error,
        RunOutcome.skipped_not_failure,
    ],
)
def test_non_success_outcomes_require_null_result(outcome: RunOutcome) -> None:
    run = TriageRun(log_id="job-1", outcome=outcome, result=None)
    assert run.result is None
    assert run.outcome is outcome


def test_safety_limits_are_frozen_with_five_tool_calls() -> None:
    assert SAFETY_LIMITS.max_tool_calls == 5
    with pytest.raises(ValidationError):
        SAFETY_LIMITS.max_tool_calls = 6  # type: ignore[misc]
    assert SafetyLimits().max_regex_timeout_ms == 100


def test_processed_log_and_meta_accept_valid_payloads() -> None:
    meta = BuildMeta(job_name="app", build_number=7, result="FAILURE")
    line = LogLine(line_no=1, raw="ok", text="ok")
    processed = ProcessedLog(
        log_id="app-7",
        meta=meta,
        lines=[line],
        window=[line],
        raw_char_count=2,
        window_char_count=2,
    )
    assert processed.meta.build_number == 7
