
"""Provider-independent mock LLM used for offline Phase 1 tests."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, Sequence


@dataclass(frozen=True)
class LLMResponse:
    """A model response containing either final JSON or a tool request."""

    content: str | None = None
    tool_calls: tuple[dict[str, Any], ...] = ()


class LLMClient(Protocol):
    def complete(
        self,
        messages: Sequence[dict[str, str]],
        tools: Sequence[dict[str, Any]],
    ) -> LLMResponse:
        """Return a final response or a request to execute tools."""
        ...


class MockLLMClient:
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
