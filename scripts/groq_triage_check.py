"""Run a single synthetic agent case; tool loops may make multiple API calls."""
import os
from triage.agent import TriageAgent
from triage.groq import GroqLLMClient
from triage.preprocess import preprocess_log
from triage.schemas import BuildMeta


def main() -> int:
    if not os.environ.get('GROQ_API_KEY'):
        print('GROQ_API_KEY is required')
        return 1
    log = preprocess_log('Build started\nERROR: test assertion failed\n', BuildMeta(job_name='synthetic', build_number=1, result='FAILURE'), 'synthetic')
    client = GroqLLMClient(lambda: os.environ['GROQ_API_KEY'], model_id=os.environ.get('GROQ_MODEL_ID', 'openai/gpt-oss-120b'))
    run = TriageAgent(client).run(log)
    if run.outcome.value == 'llm_error' and client.last_error:
        error = client.last_error
        print('diagnostic category=' + error.category, 'exception_type=' + error.cause_type, 'http_status=' + str(error.status), 'provider_code=' + str(error.provider_code))
        safe_messages = {'tool_use_failed': 'Provider could not generate a valid tool call', 'model_permission_blocked_org': 'Model blocked by organization', 'model_permission_blocked_project': 'Model blocked by project', 'model_terms_required': 'Model terms require acceptance', 'rate_limit_exceeded': 'Provider rate limit exceeded'}
        print('provider_message=' + safe_messages.get(error.provider_code, 'unavailable'))
    print('provider=groq backend=' + run.backend.value)
    print('outcome=' + run.outcome.value, 'tool_calls=' + str(run.tool_call_count), 'model=' + str(run.model_id), 'latency_ms=' + str(run.latency_ms), 'usage=' + str(run.token_usage))
    if run.result:
        print('category=' + run.result.category.value, 'evidence_count=' + str(len(run.result.evidence)), 'grounding=' + ('passed' if run.result.evidence else 'not_measured_no_evidence'))
    print('tool_round_trip=' + ('verified' if run.tool_call_count > 0 and run.outcome.value == 'ok' else 'not_verified'))
    return 0 if run.outcome.value == 'ok' and run.tool_call_count > 0 else 1


if __name__ == '__main__':
    raise SystemExit(main())
