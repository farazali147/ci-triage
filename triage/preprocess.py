"""Deterministic Jenkins console-log preprocessing.

Line numbers are assigned once on split and never rewritten. Python's
standard ``re`` module does not enforce ``SafetyLimits.max_regex_timeout_ms``;
regexes here are fixed, simple, and only run after log-size checks. Residual
ReDoS risk remains if an adversarial line is huge but still under those caps.
"""

from __future__ import annotations

import re
import hashlib

from triage.schemas import (
    SAFETY_LIMITS,
    BuildMeta,
    LogLine,
    ProcessedLog,
    SafetyLimits,
)

WINDOW_CONTEXT_RADIUS = 2
WINDOW_TAIL_LINES = 30
WINDOW_MAX_LINES = 400

# Literal-ish alternation only: no nested quantifiers.
_ANSI_RE = re.compile(r"\x1b(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")
_FAILURE_RE = re.compile(
    r"ERROR|FAILED|FAILURE|Exception|Traceback|FATAL|Caused by:|"
    r"npm ERR!|What went wrong|BUILD FAILED",
    re.IGNORECASE,
)
_AWS_ACCESS_KEY_RE = re.compile(r"(?<![A-Z0-9])AKIA[0-9A-Z]{16}(?![A-Z0-9])")
_BEARER_RE = re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._\-+=/]{8,}")
_AUTHORIZATION_RE = re.compile(
    r"(?i)\bauthorization\s*:\s*(?:\S+\s+)?\S+"
)
_URL_PASSWORD_RE = re.compile(r"(://[^/\s:]+:)[^/\s@]+@")
_SECRET_ASSIGNMENT_RE = re.compile(
    r"(?i)\b(password|passwd|pwd|secret|api[_-]?key|access[_-]?token|auth[_-]?token)\s*[=:]\s*\S+"
)
_GITHUB_TOKEN_RE = re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")
_SLACK_WEBHOOK_RE = re.compile(
    r"https://hooks\.slack(?:-gov)?\.com/services/[A-Za-z0-9/_-]+",
)


class LogLimitError(ValueError):
    """Raised when a raw log exceeds configured size or line-count limits."""


def clean_ansi(text: str) -> str:
    """Remove ANSI/CSI sequences without merging or splitting lines."""
    return _ANSI_RE.sub("", text)


def redact_secrets(text: str) -> str:
    """Mask known credential shapes. Not a complete secret detector."""
    redacted = _AWS_ACCESS_KEY_RE.sub("[REDACTED_AWS_KEY]", text)
    redacted = _SLACK_WEBHOOK_RE.sub("[REDACTED_SLACK_WEBHOOK]", redacted)
    redacted = _GITHUB_TOKEN_RE.sub("[REDACTED_TOKEN]", redacted)
    redacted = _BEARER_RE.sub("Bearer [REDACTED_BEARER]", redacted)
    redacted = _AUTHORIZATION_RE.sub("Authorization: [REDACTED_AUTH]", redacted)
    redacted = _URL_PASSWORD_RE.sub(r"\1[REDACTED_URL_PASSWORD]@", redacted)
    redacted = _SECRET_ASSIGNMENT_RE.sub(_redact_assignment, redacted)
    return redacted


def extract_window(
    lines: list[LogLine],
    failure_line_nos: set[int],
    *,
    context_radius: int = WINDOW_CONTEXT_RADIUS,
    tail_lines: int = WINDOW_TAIL_LINES,
    max_lines: int = WINDOW_MAX_LINES,
) -> list[LogLine]:
    """Keep failure lines, nearby context, and the final N lines.

    Result is unique original line numbers in increasing order.
    """
    if not lines:
        return []

    by_no = {line.line_no: line for line in lines}
    ordered_nos = [line.line_no for line in lines]
    last_no = ordered_nos[-1]
    first_no = ordered_nos[0]

    tail_start = max(first_no, last_no - tail_lines + 1)
    selected: set[int] = {n for n in ordered_nos if n >= tail_start}

    failure_ordered = [n for n in ordered_nos if n in failure_line_nos]
    for line_no in failure_ordered:
        lo = max(first_no, line_no - context_radius)
        hi = min(last_no, line_no + context_radius)
        selected.update(n for n in range(lo, hi + 1) if n in by_no)

    if len(selected) > max_lines:
        selected = _shrink_window(
            selected=selected,
            failure_ordered=failure_ordered,
            tail_nos=[n for n in ordered_nos if n >= tail_start],
            max_lines=max_lines,
        )

    return [by_no[n] for n in sorted(selected)]


def preprocess_log(
    raw: str,
    meta: BuildMeta,
    log_id: str,
    *,
    limits: SafetyLimits = SAFETY_LIMITS,
) -> ProcessedLog:
    """Split, bound, redact, and window a console log into ``ProcessedLog``."""
    _reject_if_too_large(raw, limits)

    numbered = list(enumerate(raw.splitlines(), start=1))
    if len(numbered) > limits.max_line_count:
        raise LogLimitError(
            f"log {log_id!r} has {len(numbered)} lines; max is {limits.max_line_count}"
        )

    failure_line_nos = {
        line_no for line_no, original in numbered if _FAILURE_RE.search(original)
    }

    lines: list[LogLine] = []
    for line_no, original in numbered:
        bounded = _bound_line(original, limits.max_line_chars)
        # Redact before later stages. ``raw`` keeps ANSI; ``text`` is normalized.
        redacted_raw = redact_secrets(bounded)
        text = redact_secrets(clean_ansi(bounded))
        lines.append(LogLine(line_no=line_no, raw=redacted_raw, text=text))

    window = extract_window(lines, failure_line_nos)
    return ProcessedLog(
        log_id=log_id,
        meta=meta,
        lines=lines,
        window=window,
        raw_char_count=len(raw),
        window_char_count=sum(len(line.text) for line in window),
    )


def _reject_if_too_large(raw: str, limits: SafetyLimits) -> None:
    raw_bytes = len(raw.encode("utf-8", errors="replace"))
    if raw_bytes > limits.max_log_bytes:
        raise LogLimitError(
            f"log is {raw_bytes} bytes; max is {limits.max_log_bytes}"
        )


def _bound_line(text: str, max_chars: int) -> str:
    """Keep a single contiguous slice so quotes stay exact substrings.

    Failure lines are sliced around the first match (more of the following
    message is kept than the prefix). Other long lines keep the tail.
    No ellipsis is inserted, so truncation never rewrites the kept text.
    """
    if max_chars < 1 or len(text) <= max_chars:
        return text

    match = _FAILURE_RE.search(text)
    if match is None:
        return text[-max_chars:]

    start, end = match.span()
    if end - start >= max_chars:
        return text[start : start + max_chars]

    # Prefer the error token plus the message that usually follows it.
    trailing_budget = max_chars - (end - start)
    after = min(len(text) - end, (trailing_budget * 3) // 4)
    excerpt_end = end + after
    excerpt_start = excerpt_end - max_chars
    if excerpt_start < 0:
        excerpt_start = 0
        excerpt_end = max_chars
    if excerpt_end > len(text):
        excerpt_end = len(text)
        excerpt_start = max(0, excerpt_end - max_chars)
    return text[excerpt_start:excerpt_end]


def _shrink_window(
    *,
    selected: set[int],
    failure_ordered: list[int],
    tail_nos: list[int],
    max_lines: int,
) -> set[int]:
    """Drop context first, then older failure lines. Tail is kept last."""
    required = set(tail_nos)
    # Later failures are more often the actual stop reason.
    failures_newest_first = list(reversed(failure_ordered))
    for line_no in failures_newest_first:
        if len(required) >= max_lines:
            break
        required.add(line_no)
    if len(required) >= max_lines:
        return {n for n in sorted(required)[-max_lines:]}

    remaining = [n for n in sorted(selected) if n not in required]
    budget = max_lines - len(required)
    required.update(remaining[-budget:])
    return required


def _redact_assignment(match: re.Match[str]) -> str:
    name = match.group(1)
    separator = "=" if "=" in match.group(0) else ":"
    return f"{name}{separator}[REDACTED_SECRET]"


# Deliberately conservative normalization patterns. These target common
# build-specific values, not every possible number, hash, or path format.
_HEX_HASH_RE = re.compile(r"\b[0-9a-fA-F]{7,64}\b")
_UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{12}\b"
)
_TIMESTAMP_RE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}"
    r"(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b"
)
_VOLATILE_NUMBER_RE = re.compile(
    r"(?i)\b("
    r"build(?:\s+number)?|run|attempt|retry|job|"
    r"line(?:\s+number)?|pid|process(?:\s+id)?"
    r")\s*[#:=-]?\s*\d+\b"
)
_WINDOWS_PATH_RE = re.compile(
    r"\b[A-Za-z]:\\(?:[^\\\s:]+\\)*[^\\\s:]*"
)
_UNIX_PATH_RE = re.compile(
    r"(?<![\w:])/(?:[\w.@+-]+/)*[\w.@+-]+"
)


def normalize_error_signature(error: str) -> str:
    """Normalize common variable values in an error signature.

    The order matters: UUIDs, timestamps, hashes and paths are normalized
    before clearly contextual volatile numbers. Meaningful status, exit, and
    error codes are intentionally preserved.
    """
    if not isinstance(error, str):
        raise TypeError("error must be a string")

    text = clean_ansi(error)
    text = redact_secrets(text)
    text = _UUID_RE.sub("<UUID>", text)
    text = _TIMESTAMP_RE.sub("<TIMESTAMP>", text)
    text = _WINDOWS_PATH_RE.sub("<PATH>", text)
    text = _UNIX_PATH_RE.sub("<PATH>", text)
    text = _HEX_HASH_RE.sub("<HASH>", text)
    text = _VOLATILE_NUMBER_RE.sub(
        lambda match: f"{match.group(1)} <N>",
        text,
    )
    text = " ".join(text.lower().split())
    return text


def fingerprint(error: str) -> str:
    """Return a stable SHA-256 fingerprint for a normalized error signature."""
    normalized = normalize_error_signature(error)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()
