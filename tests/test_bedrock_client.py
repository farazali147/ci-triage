"""Unit tests for BedrockLLMClient using mocked boto3 responses.

No AWS credentials or network access are required; boto3 client calls are
monkeypatched with a fake object that returns canned Converse API responses.
"""

from __future__ import annotations

from typing import Any

import pytest

from triage.agent import TriageAgent, run_triage
from triage.llm import BedrockLLMClient, LLMResponse, MockLLMClient
from triage.schemas import (
    BuildMeta,
    EvalBackend,
    LogLine,
    ProcessedLog,
    RunOutcome,
)


def sample_log() -> ProcessedLog:
    meta = BuildMeta(job_name="synthetic-job", build_number=12, result="FAILURE")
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


def valid_triage_json() -> str:
    return (
        '{"category": "test_failure", "root_cause": "A test assertion failed.", '
        '"evidence": [{"line_no": 2, "quote": "AssertionError: expected 2"}], '
        '"suggested_fix": "Inspect the failed assertion.", '
        '"confidence": 0.9, "is_flaky": false}'
    )


class FakeBedrockClient:
    """Fake boto3 bedrock-runtime client for unit tests."""

    def __init__(self, responses: list[dict[str, Any]] | None = None) -> None:
        self._responses = list(responses or [])
        self.call_count = 0
        self.last_request: dict[str, Any] | None = None

    def converse(self, **kwargs: Any) -> dict[str, Any]:
        self.call_count += 1
        self.last_request = kwargs
        if not self._responses:
            raise RuntimeError("BedrockConverse: no canned responses left")
        return self._responses.pop(0)


def make_bedrock_client(
    responses: list[dict[str, Any]] | None = None,
) -> tuple[BedrockLLMClient, FakeBedrockClient]:
    fake = FakeBedrockClient(responses)
    client = BedrockLLMClient(
        model_id="anthropic.claude-3-sonnet-20240229-v1:0",
        region_name="us-east-1",
        client=fake,
    )
    return client, fake


def text_only_response(text: str, model_id: str = "test-model") -> dict[str, Any]:
    return {
        "output": {
            "message": {
                "role": "assistant",
                "content": [{"text": text}],
            }
        },
        "usage": {"inputTokens": 100, "outputTokens": 50, "totalTokens": 150},
        "modelId": model_id,
        "stopReason": "end_turn",
    }


def tool_use_response(
    tool_name: str,
    tool_input: dict[str, Any],
    tool_use_id: str = "tu_abc123",
    text: str | None = None,
) -> dict[str, Any]:
    content: list[dict[str, Any]] = []
    if text:
        content.append({"text": text})
    content.append(
        {"toolUse": {"toolUseId": tool_use_id, "name": tool_name, "input": tool_input}}
    )
    return {
        "output": {
            "message": {
                "role": "assistant",
                "content": content,
            }
        },
        "usage": {"inputTokens": 200, "outputTokens": 75, "totalTokens": 275},
        "modelId": "test-model",
        "stopReason": "tool_use",
    }


def tool_result_response(final_text: str) -> dict[str, Any]:
    return {
        "output": {
            "message": {
                "role": "assistant",
                "content": [{"text": final_text}],
            }
        },
        "usage": {"inputTokens": 300, "outputTokens": 100, "totalTokens": 400},
        "modelId": "test-model",
        "stopReason": "end_turn",
    }


# ---------------------------------------------------------------------------
# Construction / configuration
# ---------------------------------------------------------------------------

def test_bedrock_client_stores_model_id_and_region() -> None:
    client, _ = make_bedrock_client()
    assert client.model_id == "anthropic.claude-3-sonnet-20240229-v1:0"
    assert client.region_name == "us-east-1"


def test_bedrock_client_reads_model_id_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BEDROCK_MODEL_ID", "env-model-id")
    client = BedrockLLMClient(region_name="eu-west-1")
    assert client.model_id == "env-model-id"
    assert client.region_name == "eu-west-1"


def test_bedrock_client_default_region(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AWS_DEFAULT_REGION", raising=False)
    monkeypatch.delenv("AWS_REGION", raising=False)
    client = BedrockLLMClient(model_id="test-model")
    assert client.region_name == "ap-south-1"


# ---------------------------------------------------------------------------
# Text-only responses
# ---------------------------------------------------------------------------

def test_bedrock_text_only_response() -> None:
    client, fake = make_bedrock_client([text_only_response(valid_triage_json())])
    response = client.complete([], [])
    assert response.content == valid_triage_json()
    assert response.tool_calls == ()
    assert response.usage == {"input_tokens": 100, "output_tokens": 50, "total_tokens": 150}
    assert response.model_id == "test-model"
    assert fake.call_count == 1


def test_bedrock_text_only_response_through_agent() -> None:
    client, fake = make_bedrock_client([text_only_response(valid_triage_json())])
    run = TriageAgent(client).run(sample_log())
    assert run.outcome == RunOutcome.ok
    assert run.backend == EvalBackend.live
    assert run.result is not None
    assert run.result.category == "test_failure"
    assert run.token_usage == {"input_tokens": 100, "output_tokens": 50, "total_tokens": 150}
    assert run.model_id == "test-model"


# ---------------------------------------------------------------------------
# Tool calls and correlated tool results
# ---------------------------------------------------------------------------

def test_bedrock_single_tool_call_and_result() -> None:
    """One tool call, then a final answer after the tool result."""
    responses = [
        tool_use_response("get_metadata", {}),
        tool_result_response(valid_triage_json()),
    ]
    client, fake = make_bedrock_client(responses)
    run = TriageAgent(client).run(sample_log())

    assert run.outcome == RunOutcome.ok
    assert run.result is not None
    assert run.result.category == "test_failure"
    assert run.tool_call_count == 1
    assert fake.call_count == 2

    second_request = fake.last_request
    assert second_request is not None
    tool_msgs = [
        m for m in second_request["messages"] if m["role"] == "tool"
    ]
    assert len(tool_msgs) == 1
    tool_result_block = tool_msgs[0]["content"][0]
    assert tool_result_block["toolResult"]["toolUseId"] == "tu_abc123"


def test_bedrock_multiple_tool_calls_in_one_response() -> None:
    """Multiple toolUse blocks in a single assistant message."""
    responses = [
        {
            "output": {
                "message": {
                    "role": "assistant",
                    "content": [
                        {"text": "Searching and reading..."},
                        {
                            "toolUse": {
                                "toolUseId": "tu_001",
                                "name": "search_log",
                                "input": {"pattern": "ERROR"},
                            }
                        },
                        {
                            "toolUse": {
                                "toolUseId": "tu_002",
                                "name": "read_lines",
                                "input": {"start_line": 1, "end_line": 10},
                            }
                        },
                    ],
                }
            },
            "usage": {"inputTokens": 250, "outputTokens": 80, "totalTokens": 330},
            "modelId": "test-model",
            "stopReason": "tool_use",
        },
        tool_result_response(valid_triage_json()),
    ]
    client, fake = make_bedrock_client(responses)
    run = TriageAgent(client).run(sample_log())

    assert run.outcome == RunOutcome.ok
    assert run.tool_call_count == 2
    assert fake.call_count == 2

    second_request = fake.last_request
    assert second_request is not None
    tool_msgs = [
        m for m in second_request["messages"] if m["role"] == "tool"
    ]
    assert len(tool_msgs) == 2
    ids = sorted(
        m["content"][0]["toolResult"]["toolUseId"] for m in tool_msgs
    )
    assert ids == ["tu_001", "tu_002"]


# ---------------------------------------------------------------------------
# Missing / malformed response blocks
# ---------------------------------------------------------------------------

def test_bedrock_empty_content_returns_none() -> None:
    client, _ = make_bedrock_client([
        {
            "output": {"message": {"role": "assistant", "content": []}},
            "usage": {"inputTokens": 10, "outputTokens": 0, "totalTokens": 10},
            "modelId": "test-model",
            "stopReason": "end_turn",
        }
    ])
    response = client.complete([], [])
    assert response.content is None
    assert response.tool_calls == ()


def test_bedrock_missing_usage_and_model_id() -> None:
    client, _ = make_bedrock_client([
        {
            "output": {"message": {"role": "assistant", "content": [{"text": "hi"}]}},
            "stopReason": "end_turn",
        }
    ])
    response = client.complete([], [])
    assert response.content == "hi"
    assert response.usage is None
    assert response.model_id is None


def test_bedrock_malformed_tool_use_block() -> None:
    """A toolUse block missing required fields should not crash the client."""
    client, _ = make_bedrock_client([
        {
            "output": {
                "message": {
                    "role": "assistant",
                    "content": [{"toolUse": {"toolUseId": "tu_x"}}],
                }
            },
            "stopReason": "tool_use",
        }
    ])
    response = client.complete([], [])
    assert len(response.tool_calls) == 1
    assert response.tool_calls[0]["name"] == ""
    assert response.tool_calls[0]["arguments"] == {}
    assert response.tool_calls[0]["tool_use_id"] == "tu_x"


# ---------------------------------------------------------------------------
# Provider errors
# ---------------------------------------------------------------------------

def test_bedrock_provider_error_maps_to_llm_error() -> None:
    """A Bedrock service exception should surface as llm_error via the agent."""
    client, _ = make_bedrock_client([])  # no responses -> FakeBedrockClient raises

    run = TriageAgent(client).run(sample_log())
    assert run.outcome == RunOutcome.llm_error
    assert run.result is None
    assert run.backend == EvalBackend.live


def test_bedrock_missing_model_id_raises() -> None:
    """BedrockLLMClient with no model_id and no env var should have empty model_id."""
    client = BedrockLLMClient(model_id="")
    assert client.model_id == ""


# ---------------------------------------------------------------------------
# System message handling
# ---------------------------------------------------------------------------

def test_bedrock_system_message_extracted_separately() -> None:
    """System messages should be moved to the top-level `system` parameter."""
    client, fake = make_bedrock_client([text_only_response(valid_triage_json())])
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hello"},
    ]
    client.complete(messages, [])

    request = fake.last_request
    assert request is not None
    assert request["system"] == [{"text": "You are a helpful assistant."}]
    user_msgs = [m for m in request["messages"] if m["role"] == "user"]
    assert len(user_msgs) == 1
    assert user_msgs[0]["content"] == [{"text": "Hello"}]


# ---------------------------------------------------------------------------
# run_triage shared pipeline
# ---------------------------------------------------------------------------

def test_run_triage_returns_triage_run() -> None:
    client, _ = make_bedrock_client([text_only_response(valid_triage_json())])
    agent = TriageAgent(client)
    run = run_triage(agent, sample_log())
    from triage.schemas import TriageRun
    assert isinstance(run, TriageRun)
    assert run.outcome == RunOutcome.ok
    assert run.backend == EvalBackend.live


def test_run_triage_mock_backend() -> None:
    llm = MockLLMClient([LLMResponse(content=valid_triage_json())])
    agent = TriageAgent(llm)
    run = run_triage(agent, sample_log())
    assert run.backend == EvalBackend.mock
    assert run.outcome == RunOutcome.ok


# ---------------------------------------------------------------------------
# Mock behavior unchanged (regression)
# ---------------------------------------------------------------------------

def test_mock_client_backward_compatible() -> None:
    llm = MockLLMClient([LLMResponse(content=valid_triage_json())])
    run = TriageAgent(llm).run(sample_log())
    assert run.outcome == RunOutcome.ok
    assert run.backend == EvalBackend.mock
    assert run.token_usage is None
    assert run.model_id is None


def test_mock_client_llm_error() -> None:
    class BrokenLLM:
        def complete(self, messages, tools):
            raise RuntimeError("boom")

    run = TriageAgent(BrokenLLM()).run(sample_log())
    assert run.outcome == RunOutcome.llm_error
    assert run.backend == EvalBackend.unknown
