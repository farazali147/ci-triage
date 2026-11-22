"""Boto3 adapters kept separate from the provider-independent triage code."""

from __future__ import annotations

import json
import os
import time
import math
from decimal import Decimal
from typing import Any

import boto3
from botocore.exceptions import ClientError

from service.contracts import QueueMessage


def dynamodb_safe(value: Any) -> Any:
    """Convert floats recursively to DynamoDB-compatible Decimal values."""
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Non-finite float values are not supported by DynamoDB")
        return Decimal(str(value))
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError("Non-finite Decimal values are not supported by DynamoDB")
        return value
    if isinstance(value, dict):
        return {key: dynamodb_safe(nested) for key, nested in value.items()}
    if isinstance(value, list):
        return [dynamodb_safe(nested) for nested in value]
    if isinstance(value, tuple):
        return [dynamodb_safe(nested) for nested in value]
    if isinstance(value, set):
        return {dynamodb_safe(nested) for nested in value}
    if isinstance(value, frozenset):
        return {dynamodb_safe(nested) for nested in value}
    return value


class SsmSecretStore:
    def __init__(self, client: Any = None) -> None:
        self.client = client or boto3.client(
            "ssm", region_name=os.environ.get("AWS_REGION", "ap-south-1")
        )
        self._cache: dict[str, tuple[float, str]] = {}

    def get(self, name: str) -> str:
        cached = self._cache.get(name)
        if cached and cached[0] > time.time():
            return cached[1]
        result = self.client.get_parameter(Name=name, WithDecryption=True)
        value = result["Parameter"]["Value"]
        self._cache[name] = (time.time() + 300, value)
        return value


class SqsPublisher:
    def __init__(self, queue_url: str, client: Any = None) -> None:
        self.queue_url = queue_url
        self.client = client or boto3.client(
            "sqs", region_name=os.environ.get("AWS_REGION", "ap-south-1")
        )

    def publish(self, message: QueueMessage) -> None:
        self.client.send_message(
            QueueUrl=self.queue_url,
            MessageBody=message.model_dump_json(),
        )


class DynamoRunStore:
    def __init__(self, table_name: str, client: Any = None) -> None:
        self.table = (client or boto3.resource(
            "dynamodb", region_name=os.environ.get("AWS_REGION", "ap-south-1")
        )).Table(table_name)

    def claim(self, run_id: str, item: dict[str, Any]) -> bool:
        try:
            self.table.put_item(
                Item=dynamodb_safe({"run_id": run_id, **item}),
                ConditionExpression="attribute_not_exists(run_id)",
            )
            return True
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") == "ConditionalCheckFailedException":
                try:
                    self.table.update_item(
                        Key={"run_id": run_id},
                        UpdateExpression=(
                            "SET #status = :queued, "
                            "#lease = :lease, #attempts = :attempts"
                        ),
                        ExpressionAttributeNames={
                            "#status": "status",
                            "#lease": "publish_lease_expires_at_epoch",
                            "#attempts": "attempts",
                        },
                        ExpressionAttributeValues={
                            ":queued": dynamodb_safe("queued"),
                            ":queue_error": dynamodb_safe("queue_error"),
                            ":lease": dynamodb_safe(item["publish_lease_expires_at_epoch"]),
                            ":attempts": dynamodb_safe(item.get("attempts", 0)),
                            ":now": dynamodb_safe(item["created_at_epoch"]),
                        },
                        ConditionExpression=(
                            "#status = :queue_error OR "
                            "(#status = :queued AND #lease <= :now)"
                        ),
                    )
                    return True
                except ClientError as retry_exc:
                    if retry_exc.response.get("Error", {}).get(
                        "Code"
                    ) == "ConditionalCheckFailedException":
                        return False
                    raise
            raise

    def claim_processing(self, run_id: str, now: int, lease_seconds: int) -> bool:
        try:
            self.table.update_item(
                Key={"run_id": run_id},
                UpdateExpression=(
                    "SET #status = :processing, "
                    "#started = :now, #lease = :lease, "
                    "#attempts = if_not_exists(#attempts, :zero) + :one"
                ),
                ExpressionAttributeNames={
                    "#status": "status",
                    "#started": "started_at_epoch",
                    "#lease": "lease_expires_at_epoch",
                    "#attempts": "attempts",
                },
                ExpressionAttributeValues={
                    ":processing": dynamodb_safe("processing"),
                    ":completed": dynamodb_safe("completed"),
                    ":now": dynamodb_safe(now),
                    ":lease": dynamodb_safe(now + lease_seconds),
                    ":zero": dynamodb_safe(0),
                    ":one": dynamodb_safe(1),
                },
                ConditionExpression=(
                    "attribute_exists(run_id) AND "
                    "(attribute_not_exists(#status) OR #status <> :completed) AND "
                    "(attribute_not_exists(#status) OR #status <> :processing OR "
                    "attribute_not_exists(#lease) OR #lease <= :now)"
                ),
            )
            return True
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") == "ConditionalCheckFailedException":
                return False
            raise

    def update(self, run_id: str, values: dict[str, Any]) -> None:
        values = {key: value for key, value in values.items() if value is not None}
        if not values:
            return
        names = {f"#k{i}": key for i, key in enumerate(values)}
        expression_values = {
            f":v{i}": dynamodb_safe(value)
            for i, value in enumerate(values.values())
        }
        expression = "SET " + ", ".join(
            f"#k{i} = :v{i}" for i in range(len(values))
        )
        self.table.update_item(
            Key={"run_id": run_id},
            UpdateExpression=expression,
            ExpressionAttributeNames=names,
            ExpressionAttributeValues=expression_values,
        )

    def update_owned(
        self, run_id: str, started_at: int, values: dict[str, Any]
    ) -> bool:
        values = {key: value for key, value in values.items() if value is not None}
        if not values:
            return True
        names = {f"#k{i}": key for i, key in enumerate(values)}
        expression_values = {
            f":v{i}": dynamodb_safe(value)
            for i, value in enumerate(values.values())
        }
        names["#status"] = "status"
        names["#started"] = "started_at_epoch"
        expression = "SET " + ", ".join(
            f"#k{i} = :v{i}" for i in range(len(values))
        )
        try:
            self.table.update_item(
                Key={"run_id": run_id},
                UpdateExpression=expression,
                ExpressionAttributeNames=names,
                ExpressionAttributeValues={
                    **expression_values,
                    ":processing": "processing",
                    ":started": started_at,
                },
                ConditionExpression=(
                    "#status = :processing AND #started = :started"
                ),
            )
            return True
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") == "ConditionalCheckFailedException":
                return False
            raise

    def get(self, run_id: str) -> dict[str, Any] | None:
        return self.table.get_item(Key={"run_id": run_id}).get("Item")


class S3RawLogStore:
    def __init__(self, bucket: str, client: Any = None) -> None:
        self.bucket = bucket
        self.client = client or boto3.client(
            "s3", region_name=os.environ.get("AWS_REGION", "ap-south-1")
        )

    def put(self, key: str, content: str) -> None:
        self.client.put_object(
            Bucket=self.bucket,
            Key=key,
            Body=content.encode("utf-8"),
            ContentType="text/plain; charset=utf-8",
            ServerSideEncryption="AES256",
        )
