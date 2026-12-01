"""Gemini GenerateContent adapter; tools remain owned by the bounded agent."""
from __future__ import annotations

import json
from typing import Any, Callable

from triage.llm import LLMResponse
from triage.schemas import TriageResult

DEFAULT_MODEL = 'gemini-3.5-flash-lite'


class GeminiError(RuntimeError):
    def __init__(self, category: str, status: int | None = None, cause_type: str = "other", stage: str = "unknown"):
        super().__init__('Gemini request or response failed')
        self.category = category
        self.status = status
        self.cause_type = cause_type
        self.stage = stage


class GeminiLLMClient:
    provider = 'gemini'
    backend = 'live'

    def __init__(self, key_loader: Callable[[], str], model_id: str = DEFAULT_MODEL,
                 client: Any = None, timeout_s: float = 20):
        self.key_loader = key_loader
        self.model_id = model_id
        self._client = client
        self.timeout_s = timeout_s
        self.last_error = None
        self.finish_reason = None
        self.round_trips = 0
        self.normalized_noarg_calls = 0
        self.response_received = False

    def complete(self, messages, tools):
        self.last_error = None
        self.response_received = False
        self.finish_reason = None
        stage = 'request'
        try:
            from google.genai import types
            if self._client is None:
                stage = 'credentials'
                key = self.key_loader()
                if not key:
                    raise ValueError()
                from google import genai
                self._client = genai.Client(api_key=key, http_options=types.HttpOptions(
                    timeout=int(self.timeout_s * 1000),
                    retry_options=types.HttpRetryOptions(attempts=1)))
            stage = 'request'
            contents = []
            system = []
            pending = []
            for message in messages:
                role = message['role']
                if role == 'system':
                    system.append(message['content'])
                elif role == 'assistant':
                    # Full model Content preserves signatures, call IDs and all parts.
                    if message.get('provider_content') is not None:
                        contents.append(message['provider_content'])
                elif role == 'tool':
                    call = message['tool_name']
                    pending.append(types.Part(function_response=types.FunctionResponse(
                        name=call, id=message.get('tool_use_id'),
                        response={'result': json.loads(message['content'])})))
                    if message.get('tool_batch_end', True):
                        contents.append(types.Content(role='user', parts=pending))
                        pending = []
                else:
                    contents.append(types.Content(role='user', parts=[types.Part(text=message['content'])]))
            properties = {'search_log': {'pattern': {'type': 'string'}},
                          'read_lines': {'start_line': {'type': 'integer'}, 'end_line': {'type': 'integer'}},
                          'get_metadata': {}}
            declarations = [types.FunctionDeclaration(name=t['name'], description=t['description'],
                parameters_json_schema={'type': 'object', 'properties': properties[t['name']],
                                        'required': list(properties[t['name']])}) for t in tools]
            system.append('Return only JSON with this exact schema: ' + json.dumps(TriageResult.model_json_schema()))
            response = self._client.models.generate_content(model=self.model_id, contents=contents,
                config=types.GenerateContentConfig(system_instruction='\n'.join(system),
                    tools=[types.Tool(function_declarations=declarations)] if declarations else None,
                    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
                    max_output_tokens=4096))
            self.response_received = True
            if any(m['role'] == 'tool' for m in messages):
                self.round_trips += 1
            stage = 'malformed_response'
            candidate = response.candidates[0]
            self.finish_reason = str(candidate.finish_reason)
            content = candidate.content
            calls, texts = [], []
            for part in content.parts:
                if part.function_call is not None:
                    call = part.function_call
                    stage = 'tool_call_conversion'
                    arguments = call.args
                    if call.name == 'get_metadata' and arguments is None:
                        arguments = {}
                        self.normalized_noarg_calls += 1
                    if not call.name or not isinstance(arguments, dict):
                        raise ValueError()
                    calls.append({'name': call.name, 'arguments': arguments, 'tool_use_id': call.id})
                elif part.text and not part.thought:
                    texts.append(part.text)
            stage = "response_metadata"
            usage = response.usage_metadata
            return LLMResponse(content=''.join(texts) or None, tool_calls=tuple(calls),
                provider_content=content if calls else None, model_id=response.model_version,
                usage={'input_tokens': usage.prompt_token_count or 0,
                       'output_tokens': (usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0),
                       'total_tokens': usage.total_token_count or 0} if usage else None)
        except Exception as exc:
            status = getattr(exc, 'code', None)
            status = status if type(status) is int and 100 <= status <= 599 else None
            category = 'rate_limit' if status == 429 else 'http_error' if status else 'timeout' if isinstance(exc, TimeoutError) or type(exc).__name__ in {'ReadTimeout', 'ConnectTimeout'} else stage
            allowed_types = {'ClientError', 'ServerError', 'APIError', 'TimeoutError', 'ReadTimeout', 'ConnectTimeout', 'ConnectError', 'RemoteProtocolError', 'ValueError', 'TypeError', 'KeyError', 'IndexError', 'AttributeError', 'ValidationError'}
            cause_type = type(exc).__name__ if type(exc).__name__ in allowed_types else 'other'
            self.last_error = GeminiError(category, status, cause_type, stage)
            raise self.last_error from None

    def diagnostic(self):
        """Only fixed categories, validated status and bounded structural metadata."""
        error = self.last_error
        finish = self.finish_reason
        allowed_finishes = {'STOP', 'MAX_TOKENS', 'SAFETY', 'RECITATION', 'OTHER', 'BLOCKLIST', 'PROHIBITED_CONTENT', 'SPII', 'MALFORMED_FUNCTION_CALL', 'UNEXPECTED_TOOL_CALL', 'FINISH_REASON_UNSPECIFIED'}
        finish = finish.removeprefix('FinishReason.') if isinstance(finish, str) else None
        return {'category': error.category if error else None,
                'stage': error.stage if error else None,
                'exception_type': error.cause_type if error else None,
                'http_status': error.status if error else None,
                'response_received': self.response_received,
                'finish_reason': finish if finish in allowed_finishes else None,
                'normalized_noarg_calls': self.normalized_noarg_calls}
