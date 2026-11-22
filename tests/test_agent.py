
import json

from triage.agent import TriageAgent
from triage.llm import LLMResponse, MockLLMClient
from triage.preprocess import clean_ansi, redact_secrets
from triage.schemas import (
    BuildMeta,
    LogLine,
    ProcessedLog,
    RunOutcome,
    SafetyLimits,
)


def sample_log():
    meta = BuildMeta(
        job_name="synthetic-job",
        build_number=12,
        result="FAILURE",
    )
    lines = [
        LogLine(line_no=1, raw="Build started", text="Build started"),
        LogLine(
            line_no=2,
            raw="AssertionError: expected 2",
            text="AssertionError: expected 2",
        ),
    ]
    return ProcessedLog(
        log_id="synthetic-12",
        meta=meta,
        lines=lines,
        window=lines,
        raw_char_count=39,
        window_char_count=39,
    )


def valid_json():
    return json.dumps({
        "category": "test_failure",
        "root_cause": "A test assertion failed.",
        "evidence": [
            {"line_no": 2, "quote": "AssertionError: expected 2"}
        ],
        "suggested_fix": "Inspect the failed assertion.",
        "confidence": 0.9,
        "is_flaky": False,
    })


def test_agent_returns_grounded_triage():
    llm = MockLLMClient([LLMResponse(content=valid_json())])
    run = TriageAgent(llm).run(sample_log())

    assert run.outcome == RunOutcome.ok
    assert run.result is not None
    assert run.result.category == "test_failure"
    assert run.tool_call_count == 0


def test_agent_enforces_tool_call_limit():
    calls = tuple(
        {"name": "get_metadata", "arguments": {}}
        for _ in range(6)
    )
    llm = MockLLMClient([LLMResponse(tool_calls=calls)])
    limits = SafetyLimits(max_tool_calls=5)

    run = TriageAgent(llm, limits).run(sample_log())

    assert run.outcome == RunOutcome.tool_limit
    assert run.result is None
    assert run.tool_call_count == 6


def test_search_tool_uses_case_insensitive_literal_matching():
    processed = sample_log()
    llm = MockLLMClient([
        LLMResponse(tool_calls=(
            {"name": "search_log", "arguments": {"pattern": "AssertionError"}},
        )),
        LLMResponse(content=valid_json()),
    ])

    run = TriageAgent(llm).run(processed)

    assert run.outcome == RunOutcome.ok
    assert llm.calls == 2


def test_agent_distinguishes_ungrounded_output():
    output = json.loads(valid_json())
    output["evidence"][0]["quote"] = "not present in the log"

    llm = MockLLMClient([LLMResponse(content=json.dumps(output))])
    run = TriageAgent(llm).run(sample_log())

    assert run.outcome == RunOutcome.ungrounded
    assert run.result is None


def test_agent_distinguishes_invalid_output():
    llm = MockLLMClient([LLMResponse(content="{not valid json")])
    run = TriageAgent(llm).run(sample_log())

    assert run.outcome == RunOutcome.invalid_output
    assert run.result is None


def test_unknown_and_malformed_tool_calls_are_safe():
    llm = MockLLMClient([
        LLMResponse(tool_calls=(
            {"name": "unknown_tool", "arguments": {"pattern": "anything"}},
        )),
        LLMResponse(content="{not valid json"),
    ])
    run = TriageAgent(llm).run(sample_log())

    assert run.outcome == RunOutcome.invalid_output
    assert run.result is None
    assert llm.calls == 2


def test_malformed_read_lines_arguments_are_reported_not_executed():
    llm = MockLLMClient([
        LLMResponse(tool_calls=(
            {"name": "read_lines", "arguments": {"start_line": "1", "end_line": 2}},
        )),
        LLMResponse(content="{not valid json"),
    ])
    run = TriageAgent(llm).run(sample_log())

    assert run.outcome == RunOutcome.invalid_output


def test_agent_handles_llm_exception():
    class BrokenLLM:
        def complete(self, messages, tools):
            raise RuntimeError("synthetic model error")

    run = TriageAgent(BrokenLLM()).run(sample_log())

    assert run.outcome == RunOutcome.llm_error
    assert run.result is None
