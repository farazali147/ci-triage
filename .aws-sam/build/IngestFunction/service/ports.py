"""Small ports used by Lambda handlers and local fakes."""

from __future__ import annotations

from typing import Any, Protocol

from service.contracts import QueueMessage


class SecretStore(Protocol):
    def get(self, name: str) -> str: ...


class QueuePublisher(Protocol):
    def publish(self, message: QueueMessage) -> None: ...


class RunStore(Protocol):
    def claim(self, run_id: str, item: dict[str, Any]) -> bool: ...
    def claim_processing(self, run_id: str, now: int, lease_seconds: int) -> bool: ...
    def update_owned(
        self, run_id: str, started_at: int, values: dict[str, Any]
    ) -> bool: ...
    def update(self, run_id: str, values: dict[str, Any]) -> None: ...
    def get(self, run_id: str) -> dict[str, Any] | None: ...


class RawLogStore(Protocol):
    def put(self, key: str, content: str) -> None: ...


class JenkinsLogRetriever(Protocol):
    def retrieve(self, message: QueueMessage) -> tuple[str, dict[str, Any]]: ...
