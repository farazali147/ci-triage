"""Single-request Groq network diagnostic; never print the response body."""
import json
import os
import re
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, Request, build_opener

MAX_BODY_BYTES = 8192
PROXY_NAMES = ('HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'NO_PROXY',
               'http_proxy', 'https_proxy', 'all_proxy', 'no_proxy')


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def classify(body: bytes) -> str:
    text = body.decode('utf-8', errors='replace').lower()
    if any(phrase in text for phrase in ('country is not supported', 'country not supported', 'unsupported country', 'not available in your country', 'restricted location', 'country or region is not supported')):
        return 'LOCATION_RESTRICTION'
    if any(phrase in text for phrase in ('proxy access denied', 'proxy blocked', 'proxy is blocked', 'proxy not allowed')):
        return 'PROXY_BLOCK'
    if any(phrase in text for phrase in ('bot detected', 'automated requests', 'security challenge', 'security check', 'blocked by cloudflare', 'attention required! | cloudflare')):
        return 'BOT_OR_SECURITY_BLOCK'
    if any(phrase in text for phrase in ('access denied', 'access has been denied', 'you have been blocked')):
        return 'ACCESS_DENIED'
    return 'UNKNOWN'


def safe_ray(headers, key: str) -> str:
    value = headers.get('cf-ray', '') if headers else ''
    if isinstance(value, str) and re.fullmatch(r'[0-9a-fA-F]{8,32}-[A-Z]{3}', value) and not (key and key in value):
        return value
    return 'unavailable'


def main() -> int:
    for name in PROXY_NAMES:
        print(f'{name}: {"present" if name in os.environ else "absent"}')
    key = os.environ.get('GROQ_API_KEY', '')
    if not key:
        print('classification=UNKNOWN cf_ray=unavailable')
        return 1
    body = json.dumps({'model': 'openai/gpt-oss-120b', 'messages': [{'role': 'user', 'content': 'Hello'}], 'max_completion_tokens': 16}).encode()
    request = Request('https://api.groq.com/openai/v1/chat/completions', data=body, headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'}, method='POST')
    try:
        with build_opener(NoRedirect()).open(request, timeout=20) as response:
            print(f'classification=SUCCESS cf_ray={safe_ray(response.headers, key)}')
            return 0
    except HTTPError as exc:
        try:
            sample = exc.read(MAX_BODY_BYTES)
            classification = classify(sample)
        except Exception:
            classification = 'UNKNOWN'
        print(f'classification={classification} cf_ray={safe_ray(exc.headers, key)}')
        return 1
    except Exception:
        print('classification=UNKNOWN cf_ray=unavailable')
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
