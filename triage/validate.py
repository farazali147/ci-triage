
"""Validate LLM triage output and ground evidence in original log lines.

Grounding is performed against ANSI-stripped, redacted source lines while
preserving the original 1-based line numbers.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from pydantic import ValidationError

from triage.preprocess import clean_ansi, redact_secrets
from triage.schemas import Evidence, TriageResult


@dataclass(frozen=True)
class EvidenceCheck:
    """Result of checking one evidence item."""

    line_no: int | None
    grounded: bool
    reason: str


@dataclass(frozen=True)
class ValidationReport:
    """Validation outcome; schema errors and grounding failures stay distinct."""

    status: str  # "ok", "invalid_output", or "ungrounded"
    result: TriageResult | None
    evidence_checks: tuple[EvidenceCheck, ...]
    grounding_score: float | None
    error: str | None = None


def normalize_source_line(text: str) -> str:
    """Apply the same ANSI-cleaning and redaction policy as preprocessing."""
    return redact_secrets(clean_ansi(text))


def _source_line_map(
    original_log: str | Iterable[Any] | Mapping[int, str],
) -> dict[int, str]:
    """Build a map from original 1-based line number to raw source text.

    Accepts:
    - The original log as a string.
    - A mapping of original line numbers to raw strings.
    - An iterable of LogLine-like objects or mappings with line_no and raw.
      If an item has only text, text is used as a fallback.
    """
    if isinstance(original_log, str):
        return {
            line_no: line
            for line_no, line in enumerate(original_log.splitlines(), start=1)
        }

    if isinstance(original_log, Mapping):
        lines: dict[int, str] = {}
        for line_no, text in original_log.items():
            if isinstance(line_no, int) and isinstance(text, str):
                lines[line_no] = text
        return lines

    lines = {}
    for item in original_log:
        if isinstance(item, Mapping):
            line_no = item.get("line_no")
            raw = item.get("raw", item.get("text"))
        else:
            line_no = getattr(item, "line_no", None)
            raw = getattr(item, "raw", getattr(item, "text", None))

        if isinstance(line_no, int) and not isinstance(line_no, bool):
            if isinstance(raw, str):
                lines[line_no] = raw

    return lines


def check_evidence(
    evidence: Evidence | Mapping[str, Any],
    original_log: str | Iterable[Any] | Mapping[int, str],
) -> EvidenceCheck:
    """Check whether an evidence quote is a non-empty substring of its line."""
    try:
        item = (
            evidence
            if isinstance(evidence, Evidence)
            else Evidence.model_validate(evidence)
        )
    except ValidationError as exc:
        return EvidenceCheck(
            line_no=None,
            grounded=False,
            reason=f"malformed_evidence: {exc.errors()[0]['msg']}",
        )

    if not item.quote.strip():
        return EvidenceCheck(
            line_no=item.line_no,
            grounded=False,
            reason="empty_quote",
        )

    lines = _source_line_map(original_log)
    raw_line = lines.get(item.line_no)

    if raw_line is None:
        return EvidenceCheck(
            line_no=item.line_no,
            grounded=False,
            reason="line_not_found",
        )

    normalized_line = normalize_source_line(raw_line)

    # Do not normalize the model quote independently: it must match what the
    # model was shown after preprocessing, including redaction placeholders.
    if item.quote in normalized_line:
        return EvidenceCheck(
            line_no=item.line_no,
            grounded=True,
            reason="exact_substring_match",
        )

    return EvidenceCheck(
        line_no=item.line_no,
        grounded=False,
        reason="quote_not_found_on_cited_line",
    )


def grounding_score(checks: Iterable[EvidenceCheck]) -> float | None:
    """Return grounded evidence items / all checked evidence items.

    Returns None when no evidence items were submitted. This avoids treating
    an empty evidence list (including a valid unknown diagnosis) as 100%.
    """
    items = tuple(checks)
    if not items:
        return None
    return sum(check.grounded for check in items) / len(items)


def _extract_json_payload(raw_output: str) -> Any:
    """Parse JSON, allowing a single optional Markdown JSON code fence."""
    text = raw_output.strip()

    fenced = re.fullmatch(
        r"```(?:json)?\s*(.*?)\s*```",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if fenced:
        text = fenced.group(1).strip()

    return json.loads(text)


def validate_triage_output(
    raw_output: str,
    original_log: str | Iterable[Any] | Mapping[int, str],
) -> ValidationReport:
    """Parse, schema-validate, and ground a model's proposed triage result.

    Status semantics:
    - "invalid_output": JSON parsing or Pydantic validation failed.
    - "ungrounded": schema-valid output contains at least one bad evidence item.
    - "ok": schema-valid output with all submitted evidence grounded.
    """
    try:
        payload = _extract_json_payload(raw_output)
        result = TriageResult.model_validate(payload)
    except (json.JSONDecodeError, ValidationError, TypeError, ValueError) as exc:
        return ValidationReport(
            status="invalid_output",
            result=None,
            evidence_checks=(),
            grounding_score=None,
            error=str(exc),
        )

    checks = tuple(
        check_evidence(item, original_log)
        for item in result.evidence
    )
    score = grounding_score(checks)

    if any(not check.grounded for check in checks):
        return ValidationReport(
            status="ungrounded",
            result=None,
            evidence_checks=checks,
            grounding_score=score,
            error="One or more evidence quotes could not be grounded.",
        )

    return ValidationReport(
        status="ok",
        result=result,
        evidence_checks=checks,
        grounding_score=score,
    )
