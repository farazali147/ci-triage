import json
import hashlib
from pathlib import Path

import pytest

from eval import run
from triage.groq import GroqLLMClient
from triage.llm import LLMResponse, MockLLMClient


@pytest.mark.parametrize("line_ending", [b"\n", b"\r\n"])
def test_dataset_hash_is_independent_of_line_endings(tmp_path, line_ending):
    source = Path("eval/phase4a_cases")
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    case = manifest["cases"][0]
    content = (source / case["log"]).read_bytes()
    canonical = content.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    case["content_hash"] = hashlib.sha256(canonical).hexdigest()

    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (dataset / case["log"]).write_bytes(canonical.replace(b"\n", line_ending))
    manifest["cases"] = [case]
    manifest_path = dataset / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    _, cases = run._load_phase4a_dataset(manifest_path)

    assert cases[0]["id"] == case["id"]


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
