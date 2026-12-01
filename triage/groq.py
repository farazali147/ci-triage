"""Groq Chat Completions adapter for the bounded triage agent."""
from __future__ import annotations

import json
import re
import socket
from typing import Any, Callable, Sequence
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from triage.llm import LLMResponse

_MAX_ERROR_BYTES = 8192


def _provider_error_fields(error: HTTPError, key: str) -> tuple[str, str]:
    try:
        body = error.read(_MAX_ERROR_BYTES + 1)
        if len(body) > _MAX_ERROR_BYTES:
            return 'unavailable', 'unavailable'
        payload = json.loads(body)
        fields = payload.get('error', {})
        def safe(value: object) -> str:
            if isinstance(value, str) and re.fullmatch(r'[a-z0-9_]{1,64}', value) and not (key and key in value):
                return value
            return 'unavailable'
        return safe(fields.get('code')), safe(fields.get('type'))
    except Exception:
        pass
    return 'unavailable', 'unavailable'


class GroqError(RuntimeError):
    """Safe diagnostic metadata; underlying exception is suppressed in tracebacks."""

    def __init__(self, category: str, *, status: int | None = None, request_id: str | None = None, cause_type: str = 'unknown', provider_code: str | None = None, provider_type: str | None = None) -> None:
        super().__init__('Groq request or response failed')
        self.category = category
        self.status = status
        self.request_id = request_id
        self.cause_type = cause_type
        self.provider_code = provider_code
        self.provider_type = provider_type


def _request_id(error: HTTPError) -> str | None:
    headers = error.headers
    if not headers:
        return None
    value = headers.get('x-request-id') or headers.get('x-groq-request-id')
    return value if isinstance(value, str) and re.fullmatch(r'[A-Za-z0-9_-]{1,128}', value) else None


class GroqLLMClient:
    backend = "live"
    provider = "groq"

    def __init__(self, key_loader: Callable[[], str], model_id: str = "openai/gpt-oss-120b", timeout_s: float = 20, opener: Any = None) -> None:
        self.key_loader = key_loader
        self.model_id = model_id
        self.timeout_s = timeout_s
        self.opener = opener
        self.last_error: GroqError | None = None

    def _fail(self, error: GroqError) -> None:
        self.last_error = error
        raise error from None

    def complete(self, messages: Sequence[dict[str, Any]], tools: Sequence[dict[str, Any]]) -> LLMResponse:
        self.last_error = None
        converted = []
        for message in messages:
            role = message['role']
            if role == 'assistant':
                call = json.loads(message['content'])
                converted.append({'role': 'assistant', 'tool_calls': [{'id': call['tool_use_id'], 'type': 'function', 'function': {'name': call['name'], 'arguments': json.dumps(call['arguments'])}}]})
            elif role == 'tool':
                converted.append({'role': 'tool', 'tool_call_id': message['tool_use_id'], 'content': message['content']})
            else:
                converted.append({'role': role, 'content': message['content']})
        schemas = {'search_log': {'pattern': {'type': 'string'}}, 'read_lines': {'start_line': {'type': 'integer'}, 'end_line': {'type': 'integer'}}, 'get_metadata': {}}
        specs = [{'type': 'function', 'function': {'name': t['name'], 'description': t['description'], 'parameters': {'type': 'object', 'properties': schemas[t['name']], 'required': list(schemas[t['name']]), 'additionalProperties': False}}} for t in tools]
        payload = {'model': self.model_id, 'messages': converted, 'tools': specs, 'parallel_tool_calls': False, 'max_completion_tokens': 1000}
        if not specs:
            payload.pop('tools')
            payload.pop('parallel_tool_calls')
        stage = 'credentials'
        try:
            key = self.key_loader()
            if not key:
                raise ValueError('missing key')
            stage = 'request'
            if self.opener is not None:
                request = Request('https://api.groq.com/openai/v1/chat/completions', data=json.dumps(payload).encode(), headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'}, method='POST')
                with self.opener(request, timeout=self.timeout_s) as response:
                    result = json.loads(response.read(1_000_001))
            else:
                from groq import Groq
                with Groq(api_key=key, timeout=self.timeout_s, max_retries=0) as client:
                    result = client.chat.completions.create(**payload).model_dump()
            stage = 'response'
            msg = result['choices'][0]['message']
            calls = []
            if not isinstance(msg, dict) or len(msg.get('tool_calls') or []) > 1:
                raise ValueError('unsupported response')
            for call in msg.get('tool_calls') or []:
                args = json.loads(call['function']['arguments'])
                if not isinstance(args, dict) or not call.get('id') or not call['function'].get('name'):
                    raise ValueError('malformed tool call')
                calls.append({'name': call['function']['name'], 'arguments': args, 'tool_use_id': call['id']})
            if msg.get('content') is not None and not isinstance(msg['content'], str):
                raise ValueError('invalid content')
            usage = result.get('usage') or {}
            return LLMResponse(content=msg.get('content'), tool_calls=tuple(calls), usage={k: int(usage.get(k, 0)) for k in ('input_tokens', 'output_tokens', 'total_tokens')} if 'input_tokens' in usage else {'input_tokens': int(usage.get('prompt_tokens', 0)), 'output_tokens': int(usage.get('completion_tokens', 0)), 'total_tokens': int(usage.get('total_tokens', 0))}, model_id=result.get('model') or self.model_id)
        except HTTPError as exc:
            request_id = _request_id(exc)
            if request_id and key and key in request_id:
                request_id = None
            code, error_type = _provider_error_fields(exc, key) if exc.code == 403 else (None, None)
            self._fail(GroqError('http_error', status=exc.code if isinstance(exc.code, int) else None, request_id=request_id, cause_type='HTTPError', provider_code=code, provider_type=error_type))
        except (TimeoutError, socket.timeout):
            self._fail(GroqError('timeout', cause_type='TimeoutError'))
        except URLError as exc:
            category = 'timeout' if isinstance(exc.reason, (TimeoutError, socket.timeout)) else 'network_error'
            self._fail(GroqError(category, cause_type='URLError'))
        except Exception as exc:
            category = 'credential_error' if stage == 'credentials' else 'malformed_response' if stage == 'response' or isinstance(exc, json.JSONDecodeError) else 'request_error'
            name = type(exc).__name__
            safe_types = {'BadRequestError', 'AuthenticationError', 'PermissionDeniedError', 'NotFoundError', 'UnprocessableEntityError', 'RateLimitError', 'InternalServerError', 'APIConnectionError', 'APITimeoutError', 'ValueError', 'TypeError', 'KeyError', 'IndexError', 'JSONDecodeError'}
            status = getattr(exc, 'status_code', None)
            body = getattr(exc, 'body', None)
            details = body.get('error', body) if isinstance(body, dict) else {}
            code = details.get('code') if isinstance(details, dict) else None
            allowed = {'tool_use_failed', 'model_not_found', 'model_decommissioned', 'model_terms_required', 'model_permission_blocked_org', 'model_permission_blocked_project', 'invalid_api_key', 'rate_limit_exceeded'}
            code = code if isinstance(code, str) and code in allowed else None
            self._fail(GroqError(category, status=status if isinstance(status, int) and 100 <= status <= 599 else None, cause_type=name if name in safe_types else 'other', provider_code=code))
