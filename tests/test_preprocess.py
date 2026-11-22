"""Tests for deterministic log preprocessing."""

import pytest

from triage.preprocess import (
    WINDOW_CONTEXT_RADIUS,
    WINDOW_TAIL_LINES,
    LogLimitError,
    clean_ansi,
    extract_window,
    preprocess_log,
    redact_secrets,
)
from triage.schemas import SAFETY_LIMITS, BuildMeta, LogLine, SafetyLimits

# Synthetic only. Do not use real credentials.
_FAKE_AWS_KEY = "AKIAIOSFODNN7EXAMPLE"
_FAKE_BEARER = "Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9aa"
_FAKE_AUTH_HEADER = "Authorization: Basic dXNlcjpwYXNzWORD"
_FAKE_URL = "https://user:synth_password_value@example.test/clone"
_FAKE_PASSWORD_ASSIGN = "password=synth_super_secret_value"
_FAKE_GITHUB = "ghp_synthetictokenvalue1234567"


def _meta() -> BuildMeta:
    return BuildMeta(job_name="app", build_number=9, result="FAILURE")


def test_clean_ansi_does_not_merge_or_split_lines() -> None:
    colored = "\x1b[31mred\x1b[0m\n\x1b[1;32mgreen\x1b[0m"
    cleaned = "\n".join(clean_ansi(part) for part in colored.splitlines())
    assert cleaned.splitlines() == ["red", "green"]
    assert clean_ansi("plain") == "plain"


def test_redact_secrets_masks_synthetic_credentials() -> None:
    blob = " ".join(
        [
            _FAKE_AWS_KEY,
            _FAKE_BEARER,
            _FAKE_AUTH_HEADER,
            _FAKE_URL,
            _FAKE_PASSWORD_ASSIGN,
            _FAKE_GITHUB,
        ]
    )
    redacted = redact_secrets(blob)
    assert _FAKE_AWS_KEY not in redacted
    assert "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9aa" not in redacted
    assert "dXNlcjpwYXNzWORD" not in redacted
    assert "synth_password_value" not in redacted
    assert "synth_super_secret_value" not in redacted
    assert _FAKE_GITHUB not in redacted
    assert "[REDACTED_AWS_KEY]" in redacted
    assert "[REDACTED_BEARER]" in redacted
    assert "[REDACTED_AUTH]" in redacted
    assert "[REDACTED_URL_PASSWORD]" in redacted
    assert "password=[REDACTED_SECRET]" in redacted
    assert "[REDACTED_TOKEN]" in redacted


def test_line_numbers_assigned_once_and_preserved() -> None:
    raw = "ok\n\x1b[31mERROR boom\x1b[0m\npassword=synth_super_secret_value\nFinished: FAILURE"
    processed = preprocess_log(raw, _meta(), "job-9")
    assert [line.line_no for line in processed.lines] == [1, 2, 3, 4]
    assert [line.line_no for line in processed.window] == sorted(
        line.line_no for line in processed.window
    )
    assert processed.lines[1].line_no == 2
    assert processed.lines[1].text == "ERROR boom"


def test_processed_lines_are_ansi_stripped_and_redacted() -> None:
    raw = f"\x1b[0msecret={_FAKE_AWS_KEY}\x1b[0m"
    processed = preprocess_log(raw, _meta(), "job-9")
    line = processed.lines[0]
    assert _FAKE_AWS_KEY not in line.raw
    assert _FAKE_AWS_KEY not in line.text
    assert "\x1b" not in line.text
    assert "REDACTED" in line.text


def test_error_window_includes_context_and_tail() -> None:
    total = 50
    body = [f"log line {i}" for i in range(1, total + 1)]
    body[4] = "ERROR explode"
    raw = "\n".join(body)
    processed = preprocess_log(raw, _meta(), "job-9")
    window_nos = [line.line_no for line in processed.window]
    error_no = 5
    for offset in range(-WINDOW_CONTEXT_RADIUS, WINDOW_CONTEXT_RADIUS + 1):
        assert error_no + offset in window_nos
    tail_start = total - WINDOW_TAIL_LINES + 1
    for line_no in range(tail_start, total + 1):
        assert line_no in window_nos
    assert 20 not in window_nos
    assert window_nos == sorted(window_nos)


def test_extract_window_is_deterministic_and_unique() -> None:
    lines = [
        LogLine(line_no=i, raw=f"L{i}", text=f"L{i}")
        for i in range(1, 8)
    ]
    lines[2] = LogLine(line_no=3, raw="ERROR", text="ERROR")
    first = extract_window(lines, {3}, context_radius=1, tail_lines=2, max_lines=10)
    second = extract_window(lines, {3}, context_radius=1, tail_lines=2, max_lines=10)
    assert [line.line_no for line in first] == [line.line_no for line in second]
    assert [line.line_no for line in first] == sorted({2, 3, 4, 6, 7})


def test_oversized_byte_count_is_rejected() -> None:
    limits = SafetyLimits(max_log_bytes=8, max_line_count=50)
    with pytest.raises(LogLimitError, match="bytes"):
        preprocess_log("abcdefghij", _meta(), "job-9", limits=limits)


def test_oversized_line_count_is_rejected() -> None:
    limits = SafetyLimits(max_line_count=3, max_log_bytes=10_000)
    with pytest.raises(LogLimitError, match="lines"):
        preprocess_log("a\nb\nc\nd", _meta(), "job-9", limits=limits)


def test_long_error_line_keeps_trailing_message() -> None:
    limits = SafetyLimits(max_line_chars=40, max_log_bytes=10_000, max_line_count=10)
    prefix = "x" * 80
    raw = prefix + "ERROR useful-message-at-the-end"
    processed = preprocess_log(raw, _meta(), "job-9", limits=limits)
    text = processed.lines[0].text
    assert len(text) == 40
    assert "ERROR" in text
    assert "useful-message-at-the-end" in text
    assert text in raw


def test_long_error_line_keeps_leading_message() -> None:
    limits = SafetyLimits(max_line_chars=40, max_log_bytes=10_000, max_line_count=10)
    raw = "ERROR useful-message-at-the-start" + ("y" * 80)
    processed = preprocess_log(raw, _meta(), "job-9", limits=limits)
    text = processed.lines[0].text
    assert "ERROR" in text
    assert "useful-message-at-the-start" in text
    assert text in raw


def test_char_counts_match_input_and_window_text() -> None:
    raw = "hello\nERROR world\n"
    processed = preprocess_log(raw, _meta(), "job-9")
    assert processed.raw_char_count == len(raw)
    assert processed.window_char_count == sum(len(line.text) for line in processed.window)
    assert processed.meta.job_name == "app"


def test_default_limits_match_schema_constants() -> None:
    assert SAFETY_LIMITS.max_tool_calls == 5
    raw = "ok"
    processed = preprocess_log(raw, _meta(), "job-9")
    assert processed.lines[0].line_no == 1


def test_slack_webhook_url_is_redacted() -> None:
    url = "https://hooks.slack.com/services/T000/B000/secret-value"
    redacted = redact_secrets(url)
    assert "secret-value" not in redacted
    assert "[REDACTED_SLACK_WEBHOOK]" in redacted
