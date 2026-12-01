import io
import json
from urllib.error import HTTPError, URLError

import pytest

from triage.groq import GroqLLMClient
from triage.agent import TriageAgent
from triage.preprocess import preprocess_log
from triage.schemas import BuildMeta


class Response:
    def __init__(self, data):
        self.data = json.dumps(data).encode()
    def __enter__(self): return self
    def __exit__(self, *args): pass
    def read(self, limit): return self.data


def test_groq_agent_tool_loop_and_grounding():
    calls = []
    result = {'category': 'test_failure', 'root_cause': 'test failed', 'evidence': [{'line_no': 1, 'quote': 'ERROR'}], 'suggested_fix': 'inspect test', 'confidence': 0.7, 'is_flaky': False}
    def opener(request, timeout):
        body = json.loads(request.data)
        calls.append(body)
        if len(calls) == 1:
            message = {'tool_calls': [{'id': 'call-1', 'function': {'name': 'read_lines', 'arguments': '{"start_line":1,"end_line":1}'}}]}
        else:
            message = {'content': json.dumps(result)}
        return Response({'choices': [{'message': message}], 'model': 'test-model'})
    agent = TriageAgent(GroqLLMClient(lambda: 'test-key', opener=opener))
    processed = preprocess_log('ERROR test failed', BuildMeta(job_name='test', build_number=1, result='FAILURE'), 'run')
    run = agent.run(processed)
    assert run.outcome.value == 'ok'
    assert run.backend.value == 'live'
    assert run.tool_call_count == 1
    assert calls[1]['messages'][-1]['tool_call_id'] == 'call-1'


@pytest.mark.parametrize('exception', [TimeoutError('secret'), URLError('secret'), HTTPError('https://example.invalid', 429, 'secret', {}, io.BytesIO())])
def test_groq_errors_do_not_expose_details(exception):
    def opener(*args, **kwargs): raise exception
    with pytest.raises(RuntimeError, match='Groq request or response failed') as exc:
        GroqLLMClient(lambda: 'secret', opener=opener).complete([], [])
    assert 'secret' not in str(exc.value)


def test_groq_malformed_response_is_safe():
    client = GroqLLMClient(lambda: 'test-key', opener=lambda *a, **k: Response({'choices': []}))
    with pytest.raises(RuntimeError, match='Groq request or response failed'):
        client.complete([], [])


def test_sdk_transport_tool_and_error(monkeypatch):
    import groq as sdk
    class FakeCompletion:
        def model_dump(self):
            return {'model': 'test-model', 'choices': [{'message': {'content': None, 'tool_calls': [{'id': 'id1', 'function': {'name': 'get_metadata', 'arguments': '{}'}}]}}]}
    class FakeClient:
        def __init__(self, **kwargs):
            assert kwargs['max_retries'] == 0
            self.chat = self
            self.completions = self
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def create(self, **kwargs): return FakeCompletion()
    monkeypatch.setattr(sdk, 'Groq', FakeClient)
    client = GroqLLMClient(lambda: 'synthetic-key')
    response = client.complete([{'role': 'user', 'content': 'synthetic'}], [{'name': 'get_metadata', 'description': 'metadata'}])
    assert response.tool_calls[0]['tool_use_id'] == 'id1'
    def fail(*args, **kwargs): raise RuntimeError('synthetic-key private')
    monkeypatch.setattr(FakeClient, 'create', fail)
    with pytest.raises(RuntimeError) as exc:
        client.complete([], [])
    assert 'synthetic-key' not in str(exc.value)


def test_agent_preserves_safe_sdk_error_metadata(monkeypatch, capsys):
    import groq as sdk
    from scripts import groq_triage_check
    class BadRequestError(Exception):
        status_code = 400
        body = {'error': {'code': 'tool_use_failed', 'message': 'synthetic-secret private input'}}
    class FakeClient:
        def __init__(self, **kwargs): self.chat = self; self.completions = self
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def create(self, **kwargs): raise BadRequestError('synthetic-secret private input')
    monkeypatch.setattr(sdk, 'Groq', FakeClient)
    monkeypatch.setenv('GROQ_API_KEY', 'synthetic-secret')
    assert groq_triage_check.main() == 1
    output = capsys.readouterr().out
    assert 'outcome=llm_error' in output
    assert 'exception_type=BadRequestError' in output
    assert 'http_status=400' in output and 'provider_code=tool_use_failed' in output
    assert 'synthetic-secret' not in output and 'private input' not in output


def test_smoke_http_diagnostics_are_safe(monkeypatch, capsys):
    from scripts import groq_smoke
    from triage import groq
    from email.message import Message
    headers = Message()
    headers['x-request-id'] = 'req_test_123'
    def fail(*args, **kwargs):
        raise HTTPError('https://example.invalid/private', 429, 'private-value', headers, io.BytesIO(b'private response'))
    monkeypatch.setenv('GROQ_API_KEY', 'private-value')
    monkeypatch.setattr(groq_smoke, 'GroqLLMClient', lambda *a, **kw: GroqLLMClient(*a, **kw, opener=fail))
    assert groq_smoke.main() == 1
    output = capsys.readouterr().out
    assert 'category=http_error' in output
    assert 'http_status=429' in output
    assert 'req_test_123' not in output
    assert 'private' not in output and 'Authorization' not in output


@pytest.mark.parametrize(('code', 'expected'), [
    ('model_permission_blocked_org', 'model_permission_blocked_org'),
    ('model_permission_blocked_project', 'model_permission_blocked_project'),
    ('model_terms_required', 'model_terms_required'),
    ('new_unknown_code', 'new_unknown_code'),
    ('private-value\nAuthorization: private-value', 'unavailable'),
    (['private-value'], 'unavailable'),
    ('x' * 65, 'unavailable'),
    (None, 'unavailable'),
])
def test_smoke_403_allows_only_documented_error_codes(monkeypatch, capsys, code, expected):
    from scripts import groq_smoke
    from triage import groq
    from email.message import Message
    headers = Message()
    headers['x-request-id'] = 'req_safe_123'
    body = json.dumps({'error': {'code': code, 'type': 'permission_error', 'message': 'private-value'}}).encode()
    def fail(*args, **kwargs):
        raise HTTPError('https://example.invalid/private', 403, 'private-value', headers, io.BytesIO(body))
    monkeypatch.setenv('GROQ_API_KEY', 'private-value')
    monkeypatch.setattr(groq_smoke, 'GroqLLMClient', lambda *a, **kw: GroqLLMClient(*a, **kw, opener=fail))
    assert groq_smoke.main() == 1
    output = capsys.readouterr().out
    assert f'provider_error={expected}' in output
    assert 'http_status=403' in output and 'provider_type=permission_error' in output
    assert 'req_safe_123' not in output
    assert 'private-value' not in output and 'Authorization' not in output


def test_oversized_403_body_is_not_parsed(monkeypatch, capsys):
    from scripts import groq_smoke
    from triage import groq
    class BoundedBody(io.BytesIO):
        def read(self, size=-1):
            assert size == 8193
            return super().read(size)
    def fail(*args, **kwargs):
        raise HTTPError('https://example.invalid', 403, 'Forbidden', {}, BoundedBody(b'x' * 10000))
    monkeypatch.setenv('GROQ_API_KEY', 'test-key')
    monkeypatch.setattr(groq_smoke, 'GroqLLMClient', lambda *a, **kw: GroqLLMClient(*a, **kw, opener=fail))
    assert groq_smoke.main() == 1
    assert 'provider_error=unavailable' in capsys.readouterr().out


def test_smoke_rejects_sensitive_or_malformed_error_type(monkeypatch, capsys):
    from scripts import groq_smoke
    from triage import groq
    body = json.dumps({'error': {'code': 'privatekey', 'type': 'Private-key\nsecret', 'message': 'secret'}}).encode()
    def fail(*args, **kwargs):
        raise HTTPError('https://example.invalid', 403, 'Forbidden', {}, io.BytesIO(body))
    monkeypatch.setenv('GROQ_API_KEY', 'privatekey')
    monkeypatch.setattr(groq_smoke, 'GroqLLMClient', lambda *a, **kw: GroqLLMClient(*a, **kw, opener=fail))
    assert groq_smoke.main() == 1
    output = capsys.readouterr().out
    assert 'provider_error=unavailable' in output and 'provider_type=unavailable' in output
    assert 'privatekey' not in output and 'secret' not in output


@pytest.mark.parametrize('calls', [
    [{'id': 'a', 'function': {'name': 'get_metadata', 'arguments': '{}'}}, {'id': 'b', 'function': {'name': 'get_metadata', 'arguments': '{}'}}],
    [{'id': 'a', 'function': {'name': 'read_lines', 'arguments': 'invalid secret'}}],
    [{'function': {'name': 'read_lines', 'arguments': '{}'}}],
])
def test_bad_or_multiple_calls_fail_closed(calls):
    client = GroqLLMClient(lambda: 'secret', opener=lambda *a, **k: Response({'choices': [{'message': {'tool_calls': calls}}]}))
    with pytest.raises(RuntimeError) as exc:
        client.complete([], [])
    assert 'secret' not in str(exc.value)


def test_worker_persists_groq_identity_and_slack_renders_it():
    from service.contracts import QueueMessage
    from service.fakes import FakeRunStore, FakeRawLogStore
    from service.worker import process_message
    from service.slack_notifier import render_notification
    result = {'category': 'unknown', 'root_cause': 'unclear', 'evidence': [], 'suggested_fix': 'review', 'confidence': 0.1, 'is_flaky': False}
    client = GroqLLMClient(lambda: 'key', opener=lambda *a, **k: Response({'choices': [{'message': {'content': json.dumps(result)}}], 'model': 'example-model'}))
    store = FakeRunStore()
    run_id = 'a' * 64
    store.claim(run_id, {'status': 'queued'})
    message = QueueMessage(run_id=run_id, job_url='https://example.invalid/job/a', job_name='a', build_number=1, result='FAILURE', enqueued_at_epoch=1, console_log='ERROR synthetic')
    process_message(message, run_store=store, log_store=FakeRawLogStore(), llm=client, now=100)
    item = store.items[run_id]
    assert (item['backend'], item['provider'], item['model_id']) == ('live', 'groq', 'example-model')
    text = render_notification(item)['text']
    assert 'Groq model example-model' in text
    assert 'Bedrock model' not in text and 'mock (unvalidated)' not in text
