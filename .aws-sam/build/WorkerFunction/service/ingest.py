"""API Gateway HTTP API v2 webhook ingestion Lambda."""

from __future__ import annotations

import json
import os
import time
from typing import Any

from pydantic import ValidationError

from service.contracts import QueueMessage, WebhookPayload, response, run_id_for
from service.security import WebhookError, authenticate_event
from service.aws_adapters import SqsPublisher, SsmSecretStore, DynamoRunStore
from service.observability import emit_metric, log_event


_secret_store: Any = None
_run_store: Any = None
_publisher: Any = None


def _dependencies() -> tuple[Any, Any, Any]:
    global _secret_store, _run_store, _publisher
    _secret_store = _secret_store or SsmSecretStore()
    _run_store = _run_store or DynamoRunStore(os.environ["RUN_TABLE_NAME"])
    _publisher = _publisher or SqsPublisher(os.environ["QUEUE_URL"])
    return _secret_store, _run_store, _publisher


def handler(
    event: dict[str, Any],
    context: Any = None,
    *,
    secret_store: Any = None,
    run_store: Any = None,
    publisher: Any = None,
    now: float | None = None,
) -> dict[str, Any]:
    try:
        if secret_store is None or run_store is None or publisher is None:
            default_secret, default_store, default_publisher = _dependencies()
            secret_store = secret_store or default_secret
            run_store = run_store or default_store
            publisher = publisher or default_publisher
        raw = authenticate_event(
            event,
            secret_store.get(os.environ.get(
                "WEBHOOK_SECRET_PARAMETER", "/ci-triage/dev/hmac-secret"
            )),
            now=now,
        )
        payload_data = json.loads(raw.decode("utf-8"))
        payload = WebhookPayload.model_validate(payload_data)
        run_id = run_id_for(payload.job_url, payload.normalized_build_number)
        message = QueueMessage(
            run_id=run_id,
            job_url=payload.job_url.rstrip("/"),
            job_name=payload.job_name,
            build_number=payload.normalized_build_number,
            build_url=payload.build_url,
            result=payload.result,
            console_log=payload.console_log,
            enqueued_at_epoch=int(time.time() if now is None else now),
        )
        claimed = run_store.claim(run_id, {
            "status": "queued",
            "attempts": 0,
            "created_at_epoch": message.enqueued_at_epoch,
            "publish_lease_expires_at_epoch": message.enqueued_at_epoch + 60,
            "ttl": message.enqueued_at_epoch + 14 * 86400,
        })
        if not claimed:
            emit_metric("DuplicateWebhook", 1, {})
            return response(202, {"accepted": True, "duplicate": True, "run_id": run_id})
        try:
            publisher.publish(message)
        except Exception:
            run_store.update(run_id, {
                "status": "queue_error",
                "publish_lease_expires_at_epoch": message.enqueued_at_epoch,
            })
            raise
        log_event("webhook_accepted", run_id=run_id)
        return response(202, {"accepted": True, "duplicate": False, "run_id": run_id})
    except WebhookError as exc:
        return response(400, {"error": str(exc)})
    except ValidationError:
        return response(400, {"error": "invalid request payload"})
    except (json.JSONDecodeError, UnicodeDecodeError):
        return response(400, {"error": "malformed request body"})
    except ValueError:
        return response(400, {"error": "invalid request"})
    except Exception:
        emit_metric("IngestFailure", 1, {})
        return response(500, {"error": "internal ingestion failure"})
