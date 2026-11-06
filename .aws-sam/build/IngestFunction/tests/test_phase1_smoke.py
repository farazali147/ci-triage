
import json

from triage.agent import TriageAgent
from triage.llm import LLMResponse, MockLLMClient
from triage.preprocess import clean_ansi, redact_secrets, fingerprint
from triage.schemas import BuildMeta, LogLine, ProcessedLog, RunOutcome


def test_phase1_preprocess_agent_validate_smoke():
    raw_log = (
        "Build started\n"
        "\x1b[31mAssertionError: expected 2 but got 3\x1b[0m\n"
        "Build failed"
    )

    raw_lines = raw_log.splitlines()
    lines = [
        LogLine(
            line_no=i,
            raw=line,
            text=redact_secrets(clean_ansi(line)),
        )
        for i, line in enumerate(raw_lines, start=1)
    ]

    processed = ProcessedLog(
        log_id="synthetic-smoke",
        meta=BuildMeta(
            job_name="synthetic-job",
            build_number=1,
            result="FAILURE",
        ),
        lines=lines,
        window=lines,
        raw_char_count=len(raw_log),
        window_char_count=sum(len(line.text) for line in lines),
    )

    output = {
        "category": "test_failure",
        "root_cause": "A test assertion failed.",
        "evidence": [
            {
                "line_no": 2,
                "quote": "AssertionError: expected 2 but got 3",
            }
        ],
        "suggested_fix": "Inspect the failed test assertion.",
        "confidence": 0.95,
        "is_flaky": False,
    }
    agent = TriageAgent(
        MockLLMClient([LLMResponse(content=json.dumps(output))])
    )

    result = agent.run(processed)

    assert result.outcome == RunOutcome.ok
    assert result.result is not None
    assert result.result.category.value == "test_failure"
    assert fingerprint("Build 1 failed") == fingerprint("Build 2 failed")
