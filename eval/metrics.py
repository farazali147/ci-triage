
"""Metrics for pass@1 CI triage evaluation."""

from __future__ import annotations

from typing import Any, Iterable


FAILURE_OUTCOMES = {
    "invalid_output",
    "ungrounded",
    "timeout",
    "tool_limit",
    "llm_error",
    "load_error",
}


def _value(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def calculate_metrics(
    rows: Iterable[dict[str, Any]],
) -> dict[str, Any]:
    """Compute metrics from one final prediction per labeled log.

    Required row fields:
      log_id, gold_category, outcome, predicted_category (nullable),
      grounding_score (nullable), latency_ms (nullable), backend

    Accuracy denominator: every row supplied to this function. ``coverage``
    separately reports the share of rows with a successful, valid result.
    Grounding denominator: only rows with a numeric grounding score.
    """
    rows = list(rows)
    total = len(rows)

    correct = sum(
        row.get("predicted_category") == row.get("gold_category")
        and row.get("outcome") == "ok"
        for row in rows
    )
    acceptable_correct = sum(
        (
            row.get("predicted_category") == row.get("gold_category")
            or row.get("predicted_category") in row.get("acceptable_alternatives", [])
        )
        and row.get("outcome") == "ok"
        for row in rows
    )
    valid_rows = [row for row in rows if row.get("outcome") == "ok" and row.get("predicted_category") is not None]
    valid_correct = sum(
        row.get("predicted_category") == row.get("gold_category")
        or row.get("predicted_category") in row.get("acceptable_alternatives", [])
        for row in valid_rows
    )
    unknown_rows = [row for row in rows if row.get("gold_category") == "unknown"]
    unknown_abstentions = sum(row.get("predicted_category") == "unknown" and row.get("outcome") == "ok" for row in unknown_rows)
    known_abstentions = sum(
        row.get("gold_category") != "unknown"
        and row.get("predicted_category") == "unknown"
        and row.get("outcome") == "ok"
        for row in rows
    )

    outcome_counts: dict[str, int] = {}
    for row in rows:
        outcome = str(row.get("outcome", "unknown"))
        outcome_counts[outcome] = outcome_counts.get(outcome, 0) + 1

    grounding_values = [
        float(row["grounding_score"])
        for row in rows
        if isinstance(row.get("grounding_score"), (int, float))
    ]
    latencies = [
        float(row["latency_ms"])
        for row in rows
        if isinstance(row.get("latency_ms"), (int, float))
    ]
    evidence_values = [
        float(row["evidence_relevance_score"])
        for row in rows
        if isinstance(row.get("evidence_relevance_score"), (int, float))
    ]
    evidence_failures = sum(
        len(row.get("evidence_failure_reasons", []))
        for row in rows
    )

    backends = sorted({str(row.get("backend", "unknown")) for row in rows})

    return {
        "eval_kind": (
            "mock_harness"
            if backends == ["mock"]
            else "model_quality" if "live" in backends else "mixed_or_unknown"
        ),
        "backend": backends,
        "pass_at_1": {
            "correct": correct,
            "total": total,
            "accuracy": correct / total if total else None,
        },
        "acceptable_category_accuracy": {
            "correct": acceptable_correct,
            "total": total,
            "accuracy": acceptable_correct / total if total else None,
        },
        "completed_valid_accuracy": {
            "correct": valid_correct,
            "total": len(valid_rows),
            "accuracy": valid_correct / len(valid_rows) if valid_rows else None,
        },
        "unknown_abstain": {
            "correct": unknown_abstentions,
            "total": len(unknown_rows),
            "rate": unknown_abstentions / len(unknown_rows) if unknown_rows else None,
        },
        "known_case_abstentions": {
            "count": known_abstentions,
            "total_known_cases": total - len(unknown_rows),
        },
        "coverage": {
            "successful_runs": sum(row.get("outcome") == "ok" for row in rows),
            "total": total,
            "success_rate": (
                sum(row.get("outcome") == "ok" for row in rows) / total
                if total else None
            ),
        },
        "outcome_counts": outcome_counts,
        "failure_count": sum(
            count for outcome, count in outcome_counts.items()
            if outcome in FAILURE_OUTCOMES
        ),
        "token_usage": {
            "measured_runs": sum(isinstance(row.get("token_usage"), dict) for row in rows),
            "totals": {key: sum((row.get("token_usage") or {}).get(key, 0) for row in rows)
                       for key in ("input_tokens", "output_tokens", "total_tokens")},
        },
        "grounding_not_measurable": [row.get("log_id") for row in rows
                                    if not isinstance(row.get("grounding_score"), (int, float))],
        "evidence_grounding": {
            "fully_grounded_runs": sum(value == 1.0 for value in grounding_values),
            "scored_runs": len(grounding_values),
            "mean_score": (
                sum(grounding_values) / len(grounding_values)
                if grounding_values else None
            ),
        },
        "evidence_relevance": {
            "scored_runs": len(evidence_values),
            "mean_score": (
                sum(evidence_values) / len(evidence_values)
                if evidence_values else None
            ),
            "failure_count": evidence_failures,
            "rule": "Evidence is relevant only when an exact submitted quote is on a labeled evidence line/range.",
        },
        "latency_ms": {
            "measured_runs": len(latencies),
            "mean": sum(latencies) / len(latencies) if latencies else None,
        },
        "cost": None,
        "notes": [
            "One final prediction per labeled log; no cherry-picking.",
            "Missing predictions and non-ok outcomes count as incorrect in all-case accuracy.",
            "Completed-valid accuracy is over outcome=ok rows only.",
            "Unknown/abstain is reported separately and is a separate denominator.",
            "Cost is null because no live usage/pricing data is supplied.",
        ],
    }
