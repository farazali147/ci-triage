import io
from email.message import Message
from urllib.error import HTTPError

import pytest

from scripts import groq_network_diagnostic as diagnostic


@pytest.mark.parametrize(('body', 'expected'), [
    (b'country is not supported', 'LOCATION_RESTRICTION'),
    (b'proxy access denied', 'PROXY_BLOCK'),
    (b'bot detected', 'BOT_OR_SECURITY_BLOCK'),
    (b'access denied', 'ACCESS_DENIED'),
    (b'unrelated text', 'UNKNOWN'),
])
def test_classification(body, expected):
    assert diagnostic.classify(body) == expected


def test_single_request_prints_no_sensitive_data(monkeypatch, capsys):
    calls = []
    headers = Message()
    headers['cf-ray'] = 'a608902c5bc58a2a-BLR'
    class Bounded(io.BytesIO):
        def read(self, size=-1):
            assert size == diagnostic.MAX_BODY_BYTES
            return super().read(size)
    class Opener:
        def open(self, request, timeout):
            calls.append(1)
            raise HTTPError('https://example.invalid/private', 403, 'private', headers, Bounded(b'access denied private-value'))
    monkeypatch.setenv('GROQ_API_KEY', 'private-value')
    monkeypatch.setenv('HTTPS_PROXY', 'private-proxy-value')
    monkeypatch.setattr(diagnostic, 'build_opener', lambda *args: Opener())
    assert diagnostic.main() == 1
    output = capsys.readouterr().out
    assert len(calls) == 1
    assert 'classification=ACCESS_DENIED cf_ray=a608902c5bc58a2a-BLR' in output
    assert 'HTTPS_PROXY: present' in output
    assert 'private' not in output and 'Authorization' not in output


def test_invalid_ray_not_printed():
    assert diagnostic.safe_ray({'cf-ray': 'private-value'}, 'key') == 'unavailable'
