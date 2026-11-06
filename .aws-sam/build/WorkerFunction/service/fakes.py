"""In-memory adapters for deterministic local integration tests."""

from __future__ import annotations

import threading
from typing import Any

from service.contracts import QueueMessage


class FakeSecretStore:
    def __init__(self, values: dict[str, str]) -> None:
        self.values = values

    def get(self, name: str) -> str:
        if name not in self.values:
            raise KeyError(name)
        return self.values[name]


class FakeQueue:
    def __init__(self) -> None:
        self.messages: list[QueueMessage] = []

    def publish(self, message: QueueMessage) -> None:
        self.messages.append(message)


class FakeRunStore:
    def __init__(self) -> None:
        self.items: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()

    def claim(self, run_id: str, item: dict[str, Any]) -> bool:
        with self._lock:
            existing = self.items.get(run_id)
            if existing is None:
                self.items[run_id] = dict(item)
                return True
            now = int(item.get("created_at_epoch", 0))
            if existing.get("status") == "queue_error" or (
                existing.get("status") == "queued"
                and int(existing.get("publish_lease_expires_at_epoch", 0)) <= now
            ):
                existing.update(item)
                return True
            return False

    def claim_processing(self, run_id: str, now: int, lease_seconds: int) -> bool:
        with self._lock:
            item = self.items.get(run_id)
            if item is None or item.get("status") == "completed":
                return False
            lease_expired = int(item.get("lease_expires_at_epoch", 0)) <= now
            if item.get("status") == "processing" and not lease_expired:
                return False
            item.update({
                "status": "processing",
                "attempts": int(item.get("attempts", 0)) + 1,
                "started_at_epoch": now,
                "lease_expires_at_epoch": now + lease_seconds,
            })
            return True

    def update(self, run_id: str, values: dict[str, Any]) -> None:
        if run_id not in self.items:
            raise KeyError(run_id)
        self.items[run_id].update(values)

    def update_owned(
        self, run_id: str, started_at: int, values: dict[str, Any]
    ) -> bool:
        with self._lock:
            item = self.items.get(run_id)
            if not item or item.get("status") != "processing":
                return False
            if item.get("started_at_epoch") != started_at:
                return False
            item.update(values)
            return True

    def get(self, run_id: str) -> dict[str, Any] | None:
        item = self.items.get(run_id)
        return dict(item) if item else None


class FakeRawLogStore:
    def __init__(self) -> None:
        self.objects: dict[str, str] = {}

    def put(self, key: str, content: str) -> None:
        self.objects[key] = content


class FakeJenkins:
    def __init__(self, log: str, metadata: dict[str, Any] | None = None) -> None:
        self.log = log
        self.metadata = metadata or {}

    def retrieve(self, message: QueueMessage) -> tuple[str, dict[str, Any]]:
        return self.log, {
            "job_name": message.job_name,
            "build_number": message.build_number,
            "result": message.result,
            "job_url": message.job_url,
            "build_url": message.build_url,
            **self.metadata,
        }
