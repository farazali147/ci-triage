"""One Groq request with a synthetic log; does not execute tool calls."""
import json
import os
import sys

from triage.agent import SYSTEM_PROMPT
from triage.groq import GroqError, GroqLLMClient
from triage.preprocess import preprocess_log
from triage.schemas import BuildMeta
from triage.validate import validate_triage_output


def main() -> int:
    if not os.environ.get('GROQ_API_KEY'):
        print('GROQ_API_KEY is required')
        return 1
    processed = preprocess_log('ERROR: synthetic test failure', BuildMeta(job_name='synthetic', build_number=1, result='FAILURE'), 'synthetic')
    messages = [{'role': 'system', 'content': SYSTEM_PROMPT}, {'role': 'user', 'content': json.dumps({'log_id': processed.log_id, 'metadata': processed.meta.model_dump(mode='json'), 'window': [{'line_no': line.line_no, 'text': line.text} for line in processed.window]})}]
    try:
        response = GroqLLMClient(lambda: os.environ['GROQ_API_KEY'], model_id=os.environ.get('GROQ_MODEL_ID', 'openai/gpt-oss-120b')).complete(messages, [])
        if response.tool_calls or not response.content:
            print('No final output; smoke test inconclusive')
            return 1
        report = validate_triage_output(response.content, processed.lines)
        print(f'provider=groq model={response.model_id} validation={report.status}')
        return 0 if report.status == 'ok' else 1
    except GroqError as exc:
        details = [f'category={exc.category}', f'cause={exc.cause_type}']
        if exc.status is not None:
            details.append(f'http_status={exc.status}')
        if exc.provider_code is not None:
            details.append(f'provider_error={exc.provider_code}')
            details.append(f'provider_type={exc.provider_type}')
        print('Groq smoke request failed: ' + ' '.join(details))
        return 1
    except Exception:
        print('Groq smoke request failed: category=unexpected_error')
        return 1


if __name__ == '__main__':
    sys.exit(main())
