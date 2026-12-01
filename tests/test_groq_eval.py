import json
from pathlib import Path

import pytest

from eval import run
from triage.groq import GroqLLMClient
from triage.llm import LLMResponse, MockLLMClient


def test_mock_selection_needs_no_key(monkeypatch):
    monkeypatch.delenv('GROQ_API_KEY', raising=False)
    monkeypatch.delenv('USE_BEDROCK', raising=False)
    assert isinstance(run._build_llm_client(None), MockLLMClient)


def test_mock_dataset_runs_without_key(monkeypatch, tmp_path):
    monkeypatch.delenv('GROQ_API_KEY', raising=False)
    monkeypatch.delenv('USE_BEDROCK', raising=False)
    monkeypatch.setattr(run, 'REPORT_PATH', tmp_path / 'report.json')
    report = run.run_phase4a_evaluation(Path('eval/phase4a_cases/manifest.json'))
    assert report['provider'] == 'mock'
    assert len(report['results']) == 13
    assert report['model_diagnostic_accuracy'] == 'NOT MEASURED'


def test_explicit_groq_requires_key(monkeypatch):
    monkeypatch.delenv('GROQ_API_KEY', raising=False)
    with pytest.raises(ValueError, match='GROQ_API_KEY'):
        run._build_llm_client(None, 'groq')


def test_groq_eval_reports_identity_splits_and_hides_labels(monkeypatch, tmp_path):
    monkeypatch.setenv('GROQ_API_KEY', 'synthetic-test-key')
    monkeypatch.setattr(run, 'REPORT_PATH', tmp_path / 'report.json')
    observed = []
    def complete(self, messages, tools):
        observed.append(json.loads(messages[1]['content']))
        return LLMResponse(content=json.dumps({'category': 'unknown', 'root_cause': 'unclear', 'evidence': [], 'suggested_fix': 'review', 'confidence': 0.1, 'is_flaky': False}), model_id='fake-model')
    monkeypatch.setattr(GroqLLMClient, 'complete', complete)
    report = run.run_phase4a_evaluation(Path('eval/phase4a_cases/manifest.json'), 'groq')
    assert report['provider'] == 'groq'
    assert len(report['results']) == 13
    assert {row['split'] for row in report['results']} == {'dev', 'test'}
    assert all(row['provider'] == 'groq' and row['model_id'] == 'fake-model' for row in report['results'])
    assert all(set(payload) == {'log_id', 'metadata', 'window'} for payload in observed)
