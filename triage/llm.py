
"""Provider-independent LLM interface with mock and Bedrock Converse adapters."""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass
from typing import Any, Protocol, Sequence


@dataclass(frozen=True)
class LLMResponse:
    """A model response containing either final JSON or a tool request.

    ``usage`` and ``model_id`` are populated by live backends (e.g. Bedrock)
    and left as ``None`` by the mock backend.  Both fields have defaults so
    existing callers and constructors remain unchanged.
    """

    content: str | None = None
    tool_calls: tuple[dict[str, Any], ...] = ()
    usage: dict[str, int] | None = None
    model_id: str | None = None
    provider_content: Any = None


class LLMClient(Protocol):
    def complete(
        self,
        messages: Sequence[dict[str, str]],
        tools: Sequence[dict[str, Any]],
    ) -> LLMResponse:
        """Return a final response or a request to execute tools."""
        ...


class MockLLMClient:
    backend = "mock"
    provider = "mock"
    """Deterministic scripted model; never makes network requests."""

    def __init__(self, responses: Sequence[LLMResponse]) -> None:
        self._responses = list(responses)
        self.calls = 0

    def complete(
        self,
        messages: Sequence[dict[str, str]],
        tools: Sequence[dict[str, Any]],
    ) -> LLMResponse:
        if not self._responses:
            raise RuntimeError("MockLLMClient has no scripted responses left")

        self.calls += 1
        return self._responses.pop(0)


class BedrockLLMClient:
    backend = "live"
    provider = "bedrock"
    """Amazon Bedrock Converse API adapter implementing the LLMClient interface."""

    def __init__(
        self,
        model_id: str | None = None,
        region_name: str | None = None,
        client: Any = None,
        max_output_tokens: int = 1_000,
    ) -> None:
        self.model_id = model_id or os.environ.get("BEDROCK_MODEL_ID", "")
        self.region_name = region_name or os.environ.get(
            "AWS_DEFAULT_REGION", os.environ.get("AWS_REGION", "ap-south-1")
        )
        self._client = client
        self.max_output_tokens = max(1, min(max_output_tokens, 4_000))
        self._last_usage: dict[str, int] | None = None
        self._last_model_id: str | None = None

    @property
    def client(self) -> Any:
        if self._client is None:
            import boto3
            from botocore.config import Config

            self._client = boto3.client(
                "bedrock-runtime",
                region_name=self.region_name,
                config=Config(
                    connect_timeout=5,
                    read_timeout=20,
                    retries={"mode": "standard", "max_attempts": 2},
                ),
            )
        return self._client

    def _generate_tool_use_id(self) -> str:
        return f"tu_{uuid.uuid4().hex[:12]}"

    def _to_bedrock_messages(
        self, messages: Sequence[dict[str, str]]
    ) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
        bedrock_messages: list[dict[str, Any]] = []
        system_blocks: list[dict[str, str]] = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "system":
                if isinstance(content, str) and content:
                    system_blocks.append({"text": content})
                continue
            if role == "assistant":
                content_blocks: list[dict[str, Any]] = []
                try:
                    parsed = json.loads(content) if isinstance(content, str) else None
                except (json.JSONDecodeError, TypeError):
                    parsed = None
                if isinstance(parsed, dict) and "name" in parsed:
                    content_blocks.append(
                        {
                            "toolUse": {
                                "toolUseId": parsed.get(
                                    "tool_use_id", self._generate_tool_use_id()
                                ),
                                "name": parsed["name"],
                                "input": parsed.get("arguments", {}),
                            }
                        }
                    )
                else:
                    if isinstance(content, str) and content:
                        content_blocks.append({"text": content})
                bedrock_messages.append({"role": "assistant", "content": content_blocks})
            elif role == "tool":
                content_blocks = []
                tool_use_id = msg.get("tool_use_id")
                if tool_use_id:
                    content_blocks.append(
                        {
                            "toolResult": {
                                "toolUseId": tool_use_id,
                                "content": [{"text": content}],
                            }
                        }
                    )
                else:
                    if isinstance(content, str) and content:
                        content_blocks.append({"text": content})
                bedrock_messages.append({"role": "tool", "content": content_blocks})
            else:
                if isinstance(content, str) and content:
                    bedrock_messages.append(
                        {"role": role, "content": [{"text": content}]}
                    )
        return bedrock_messages, system_blocks

    def _to_bedrock_tools(
        self, tools: Sequence[dict[str, Any]]
    ) -> dict[str, Any] | None:
        if not tools:
            return None
        bedrock_tools = []
        for tool in tools:
            name = tool.get("name", "")
            description = tool.get("description", "")
            bedrock_tools.append(
                {
                    "toolSpec": {
                        "name": name,
                        "description": description,
                        "inputSchema": {
                            "json": {
                                "type": "object",
                                "additionalProperties": True,
                            }
                        },
                    }
                }
            )
        return {"tools": bedrock_tools}

    def _from_bedrock_response(
        self, bedrock_response: dict[str, Any]
    ) -> LLMResponse:
        output_message = bedrock_response.get("output", {}).get("message", {})
        content_blocks = output_message.get("content", [])
        text_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        for block in content_blocks:
            if "text" in block:
                text_parts.append(block["text"])
            elif "toolUse" in block:
                tu = block["toolUse"]
                tool_calls.append(
                    {
                        "name": tu.get("name", ""),
                        "arguments": tu.get("input", {}),
                        "tool_use_id": tu.get("toolUseId", ""),
                    }
                )
        content = "".join(text_parts) if text_parts else None
        usage = bedrock_response.get("usage")
        if usage:
            self._last_usage = {
                "input_tokens": usage.get("inputTokens", 0),
                "output_tokens": usage.get("outputTokens", 0),
                "total_tokens": usage.get("totalTokens", 0),
            }
        self._last_model_id = bedrock_response.get("modelId")
        return LLMResponse(
            content=content,
            tool_calls=tuple(tool_calls),
            usage=self._last_usage,
            model_id=self._last_model_id,
        )

    def complete(
        self,
        messages: Sequence[dict[str, str]],
        tools: Sequence[dict[str, Any]],
    ) -> LLMResponse:
        bedrock_messages, system_blocks = self._to_bedrock_messages(messages)
        tool_config = self._to_bedrock_tools(tools)
        request: dict[str, Any] = {
            "modelId": self.model_id,
            "messages": bedrock_messages,
        }
        if system_blocks:
            request["system"] = system_blocks
        if tool_config:
            request["toolConfig"] = tool_config
        request["inferenceConfig"] = {
            "maxTokens": self.max_output_tokens,
            "temperature": 0.1,
        }
        response = self.client.converse(**request)
        return self._from_bedrock_response(response)
