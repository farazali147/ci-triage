import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from google.genai import types

from triage.agent import TriageAgent
from triage.gemini import GeminiLLMClient, GeminiError, DEFAULT_MODEL
from triage.preprocess import preprocess_log
from triage.schemas import BuildMeta, SafetyLimits


def log():
    return preprocess_log('Build started\nAssertionError: expected 2\n', BuildMeta(job_name='synthetic', build_number=1, result='FAILURE'), 'synthetic')


def final(quote='AssertionError: expected 2'):
    return json.dumps(dict(category='test_failure', root_cause='Assertion failed',
        evidence=[dict(line_no=2, quote=quote)], suggested_fix='Inspect assertion', confidence=.9, is_flaky=False))


def response(parts):
    return types.GenerateContentResponse(candidates=[types.Candidate(content=types.Content(role='model', parts=parts), finish_reason='STOP')],
        model_version='returned-version', usage_metadata=types.GenerateContentResponseUsageMetadata(prompt_token_count=10, candidates_token_count=5, total_token_count=15))


def client(responses):
    sdk = SimpleNamespace(models=SimpleNamespace(generate_content=Mock(side_effect=responses)))
    return GeminiLLMClient(lambda: 'offline', client=sdk), sdk


def test_parallel_tool_round_trip_preserves_signature_and_identity():
    first = response([types.Part(function_call=types.FunctionCall(name='read_lines', args={'start_line': 1, 'end_line': 2}, id='a'), thought_signature=b'opaque'),
                      types.Part(function_call=types.FunctionCall(name='get_metadata', args={}, id='b'))])
    llm, sdk = client([first, response([types.Part(text=final())])])
    run = TriageAgent(llm).run(log())
    assert run.outcome == 'ok' and run.tool_call_count == 2
    assert run.provider == 'gemini' and run.backend == 'live'
    assert run.requested_model_id == DEFAULT_MODEL and run.returned_model_id == 'returned-version'
    assert run.token_usage['total_tokens'] == 30
    request = sdk.models.generate_content.call_args.kwargs
    assert request['contents'][1] is first.candidates[0].content
    assert request['contents'][1].parts[0].thought_signature == b'opaque'
    results = request['contents'][2].parts
    assert [p.function_response.id for p in results] == ['a', 'b']
    assert results[0].function_response.response['result'][1]['text'] == 'AssertionError: expected 2'
    assert request['config'].automatic_function_calling.disable
    assert 'suggested_fix' in request['config'].system_instruction


@pytest.mark.parametrize('text,outcome', [('not json', 'invalid_output'), ('{}', 'invalid_output'), (final('fabricated'), 'ungrounded')])
def test_validation_not_weakened(text, outcome):
    llm, _ = client([response([types.Part(text=text)])])
    assert TriageAgent(llm).run(log()).outcome == outcome


@pytest.mark.parametrize('bad', [types.GenerateContentResponse(), response([])])
def test_malformed_or_empty_response(bad):
    llm, _ = client([bad])
    assert TriageAgent(llm).run(log()).outcome in {'llm_error', 'invalid_output'}


@pytest.mark.parametrize('error', [TimeoutError('SECRET private log'), RuntimeError('Authorization: SECRET')])
def test_errors_are_safe(error):
    llm, _ = client([error])
    with pytest.raises(GeminiError) as caught:
        llm.complete([{'role': 'user', 'content': 'private'}], [])
    assert 'SECRET' not in str(caught.value)
    assert caught.value.__suppress_context__


def test_tool_limit():
    llm, sdk = client([response([types.Part(function_call=types.FunctionCall(name='get_metadata', args={}))])])
    assert TriageAgent(llm, SafetyLimits(max_tool_calls=0)).run(log()).outcome == 'tool_limit'
    assert sdk.models.generate_content.call_count == 1


def test_worker_and_slack_identity(monkeypatch):
    from service.worker import _llm
    from service.slack_notifier import render_notification
    monkeypatch.setenv('LLM_MODE', 'gemini')
    assert isinstance(_llm(), GeminiLLMClient)
    text = render_notification(dict(provider='gemini', backend='live', outcome='invalid_output', requested_model_id=DEFAULT_MODEL, returned_model_id='actual'))['text']
    assert 'Gemini' in text and 'actual' in text and DEFAULT_MODEL in text
    assert 'Bedrock' not in text and 'mock' not in text


def test_evaluator_selection_and_labels(monkeypatch, tmp_path):
    from eval import run
    monkeypatch.delenv('GEMINI_API_KEY', raising=False)
    monkeypatch.delenv('USE_BEDROCK', raising=False)
    assert run._build_llm_client(None).provider == 'mock'
    with pytest.raises(ValueError, match='GEMINI_API_KEY'):
        run._build_llm_client(None, 'gemini')
    monkeypatch.setenv('GEMINI_API_KEY', 'offline')
    monkeypatch.setattr(run, 'REPORT_PATH', tmp_path / 'report.json')
    seen = []
    def complete(self, messages, tools):
        from triage.llm import LLMResponse
        seen.append(json.loads(messages[1]['content']))
        return LLMResponse(content='{}', model_id='actual')
    monkeypatch.setattr(GeminiLLMClient, 'complete', complete)
    report = run.run_phase4a_evaluation(Path('eval/phase4a_cases/manifest.json'), 'gemini')
    assert len(report['results']) == 13
    assert {r['split'] for r in report['results']} == {'dev', 'test'}
    assert all(r['provider'] == 'gemini' and r['returned_model_id'] == 'actual' for r in report['results'])
    assert all(set(x) == {'log_id', 'metadata', 'window'} for x in seen)


def test_zero_argument_tool_can_omit_args():
    first = response([types.Part(function_call=types.FunctionCall(name='get_metadata', id='zero'), thought_signature=b'signature')])
    llm, sdk = client([first, response([types.Part(text=final())])])
    result = TriageAgent(llm).run(log())
    assert result.outcome == 'ok' and result.tool_call_count == 1
    assert llm.diagnostic()['normalized_noarg_calls'] == 1
    tool_result = sdk.models.generate_content.call_args.kwargs['contents'][-1].parts[0].function_response
    assert tool_result.name == 'get_metadata' and tool_result.id == 'zero'
    assert tool_result.response['result']['job_name'] == 'synthetic'


def test_missing_required_tool_args_still_rejected():
    llm, _ = client([response([types.Part(function_call=types.FunctionCall(name='read_lines'))])])
    assert TriageAgent(llm).run(log()).outcome == 'llm_error'
    diagnostic = llm.diagnostic()
    assert diagnostic['stage'] == 'tool_call_conversion'
    assert diagnostic['exception_type'] == 'ValueError'
    assert diagnostic['response_received'] is True


@pytest.mark.parametrize('status,expected', [(429, 'rate_limit'), (503, 'http_error')])
def test_http_diagnostic_never_includes_provider_text(status, expected):
    error = RuntimeError('API_KEY=SECRET Authorization private prompt')
    error.code = status
    llm, _ = client([error])
    assert TriageAgent(llm).run(log()).outcome == 'llm_error'
    d = llm.diagnostic()
    assert d['http_status'] == status and d['category'] == expected
    assert 'SECRET' not in json.dumps(d) and 'private' not in json.dumps(d)


def test_timeout_diagnostic():
    llm, _ = client([TimeoutError('secret')])
    assert TriageAgent(llm).run(log()).outcome == 'llm_error'
    assert llm.diagnostic()['category'] == 'timeout'
