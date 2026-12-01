"""One authored synthetic case through the real bounded agent (not a hello call)."""
import json
import os
from triage.agent import TriageAgent
from triage.gemini import GeminiLLMClient, DEFAULT_MODEL
from triage.preprocess import preprocess_log
from triage.schemas import BuildMeta


def main():
    if not os.environ.get('GEMINI_API_KEY'):
        print('GEMINI_API_KEY unavailable to this process; no request sent')
        return 1
    log = preprocess_log('Build started\nAssertionError: expected 2\n', BuildMeta(job_name='synthetic', build_number=1, result='FAILURE'), 'synthetic')
    # Withhold the window so the actual agent must retrieve evidence via a tool.
    log = log.model_copy(update={'window': [], 'window_char_count': 0})
    client = GeminiLLMClient(lambda: os.environ['GEMINI_API_KEY'], model_id=os.environ.get('GEMINI_MODEL_ID', DEFAULT_MODEL))
    run = TriageAgent(client).run(log)
    grounded = bool(run.result and run.result.evidence and run.outcome.value == 'ok')
    print(json.dumps({ 'provider': run.provider, 'backend': run.backend.value,
        'outcome': run.outcome.value, 'requested_model': run.requested_model_id,
        'returned_model': run.returned_model_id, 'tool_calls': run.tool_call_count,
        'tool_round_trip': client.round_trips > 0, 'grounding': 'passed' if grounded else 'not_measurable_no_evidence' if run.result and not run.result.evidence else 'not_verified',
        'category': run.result.category.value if run.result else None,
        'evidence_count': len(run.result.evidence) if run.result else 0,
        'token_usage': run.token_usage, 'latency_ms': run.latency_ms,
        'finish_reason': client.finish_reason,
        'error_category': client.last_error.category if client.last_error else None,
        'http_status': client.last_error.status if client.last_error else None}, indent=2))
    return 0 if grounded and client.round_trips > 0 else 1

if __name__ == '__main__':
    raise SystemExit(main())
