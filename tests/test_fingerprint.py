
from triage.preprocess import fingerprint, normalize_error_signature


def test_build_numbers_are_normalized_but_meaningful_values_are_preserved():
    first = "Build 123 failed: expected 4 but got 5"
    second = "Build 987 failed: expected 4 but got 5"

    assert fingerprint(first) == fingerprint(second)


def test_different_exit_codes_do_not_collapse():
    assert fingerprint("process exited with code 1") != fingerprint(
        "process exited with code 2"
    )


def test_different_http_statuses_do_not_collapse():
    assert fingerprint("HTTP status 404") != fingerprint("HTTP status 500")


def test_hex_hashes_are_normalized():
    first = "Dependency checksum abcdef1234567890 is invalid"
    second = "Dependency checksum 1234567890abcdef is invalid"

    assert fingerprint(first) == fingerprint(second)


def test_timestamps_are_normalized():
    first = "2026-10-20T10:15:30Z ERROR: connection refused"
    second = "2026-10-21T11:25:40Z ERROR: connection refused"

    assert fingerprint(first) == fingerprint(second)


def test_windows_paths_are_normalized():
    first = r"C:\agent\workspace\job-a\src\Main.java:42: error"
    second = r"D:\runner\workspace\job-b\src\Main.java:42: error"

    assert fingerprint(first) == fingerprint(second)


def test_unix_paths_are_normalized():
    first = "ERROR: cannot read /home/runner/work/project/output.log"
    second = "ERROR: cannot read /tmp/agent/output.log"

    assert fingerprint(first) == fingerprint(second)


def test_ansi_codes_do_not_change_fingerprint():
    plain = "ERROR: compilation failed"
    colored = "\x1b[31mERROR: compilation failed\x1b[0m"

    assert fingerprint(plain) == fingerprint(colored)


def test_normalization_is_deterministic():
    error = "ERROR: build 123 failed"

    assert fingerprint(error) == fingerprint(error)
    assert len(fingerprint(error)) == 64


def test_normalization_returns_a_string():
    assert isinstance(
        normalize_error_signature("ERROR: build 123 failed"),
        str,
    )


def test_different_error_messages_usually_have_different_fingerprints():
    first = "ERROR: compilation failed"
    second = "ERROR: database connection refused"

    assert fingerprint(first) != fingerprint(second)


def test_non_string_input_is_rejected():
    import pytest

    with pytest.raises(TypeError):
        fingerprint(None)
