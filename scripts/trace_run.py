"""Read-only DynamoDB/S3 trace for one CI triage run."""

from __future__ import annotations

import argparse
import json
import subprocess
from decimal import Decimal
from typing import Any


def deserialize_dynamodb_item(item: dict[str, Any]) -> dict[str, Any]:
    def deserialize(value: dict[str, Any]) -> Any:
        if "S" in value:
            return value["S"]
        if "N" in value:
            return Decimal(value["N"])
        if "BOOL" in value:
            return value["BOOL"]
        if "NULL" in value:
            return None
        if "M" in value:
            return {key: deserialize(nested) for key, nested in value["M"].items()}
        if "L" in value:
            return [deserialize(nested) for nested in value["L"]]
        return None
    return {key: deserialize(value) for key, value in item.items()}

def summarize_item(item: dict[str, Any] | None) -> dict[str, Any]:
    if not item:
        return {"found": False}
    result = item.get("result")
    if not isinstance(result, dict):
        result = {}
    evidence = result.get("evidence")
    if not isinstance(evidence, list):
        evidence = []
    return {
        "found": True,
        "run_id": item.get("run_id"),
        "status": item.get("status"),
        "attempts": item.get("attempts"),
        "outcome": item.get("outcome"),
        "backend": item.get("backend"),
        "model_id": item.get("model_id"),
        "category": result.get("category"),
        "confidence": (
            float(result["confidence"])
            if isinstance(result.get("confidence"), (Decimal, float, int))
            else None
        ),
        "evidence_count": len(evidence),
        "job_name": item.get("job_name"),
        "build_number": item.get("build_number"),
        "raw_log_s3_key": item.get("raw_log_s3_key"),
        "slack_notified_at": item.get("slack_notified_at"),
        "error_type": item.get("error_type"),
        "error_message": item.get("error_message"),
    }


def trace_run(
    run_id: str,
    *,
    profile: str = "ci-triage-login",
    stack_name: str = "ci-failure-triage-dev",
    region: str = "ap-south-1",
) -> dict[str, Any]:
    def aws(arguments: list[str]) -> dict[str, Any]:
        process = subprocess.run(
            ["aws", "--profile", profile, "--region", region, *arguments],
            capture_output=True,
            text=True,
        )
        if process.returncode != 0:
            stderr = process.stderr.strip()
            code = ""
            for token in ("AccessDenied", "AccessDeniedException", "ValidationException", "ResourceNotFoundException"):
                if token.lower() in stderr.lower():
                    code = token
                    break
            raise RuntimeError(code or "AWS read-only lookup failed")
        return json.loads(process.stdout or "{}")

    stack = aws([
        "cloudformation", "describe-stacks",
        "--stack-name", stack_name,
        "--output", "json",
    ])["Stacks"][0]
    outputs = {item["OutputKey"]: item["OutputValue"] for item in stack.get("Outputs", [])}
    table_name = outputs.get("TableName")
    bucket_name = outputs.get("RawLogBucketName")
    if not table_name:
        raise RuntimeError("Stack output TableName is unavailable")

    item = aws([
        "dynamodb", "get-item",
        "--table-name", table_name,
        "--key", json.dumps({"run_id": {"S": run_id}}),
        "--output", "json",
    ]).get("Item")
    deserialized = {}
    if item:
        deserialized = deserialize_dynamodb_item(item)

    summary = summarize_item(deserialized)
    key = summary.get("raw_log_s3_key")
    summary["s3_object"] = {"exists": None, "key": key}
    if bucket_name and isinstance(key, str):
        process = subprocess.run(
            [
                "aws", "--profile", profile, "--region", region,
                "s3api", "head-object",
                "--bucket", bucket_name,
                "--key", key,
                "--output", "json",
            ],
            capture_output=True,
            text=True,
        )
        if process.returncode == 0:
            summary["s3_object"]["exists"] = True
        elif "404" in process.stderr or "NoSuchKey" in process.stderr:
            summary["s3_object"]["exists"] = False
        else:
            summary["s3_object"]["error"] = "S3 access or lookup failed"
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("--profile", default="ci-triage-login")
    parser.add_argument("--region", default="ap-south-1")
    parser.add_argument("--stack", default="ci-failure-triage-dev")
    args = parser.parse_args()

    try:
        print(json.dumps(
            trace_run(
                args.run_id,
                profile=args.profile,
                stack_name=args.stack,
                region=args.region,
            ),
            indent=2,
            default=str,
        ))
        return 0
    except (RuntimeError, KeyError, ValueError) as exc:
        print(json.dumps({"error": str(exc)}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
