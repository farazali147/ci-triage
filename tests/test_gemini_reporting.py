from eval.metrics import calculate_metrics


def test_grounding_denominator_excludes_abstention_and_errors():
    rows = [dict(log_id='grounded', outcome='ok', gold_category='test_failure', predicted_category='test_failure', grounding_score=1.0, token_usage={'total_tokens': 30}, latency_ms=100, backend='live'),
            dict(log_id='abstained', outcome='ok', gold_category='test_failure', predicted_category='unknown', grounding_score=None, token_usage={'total_tokens': 10}, latency_ms=200, backend='live'),
            dict(log_id='error', outcome='llm_error', gold_category='test_failure', predicted_category=None, grounding_score=None, backend='live')]
    report = calculate_metrics(rows)
    assert report['pass_at_1'] == {'correct': 1, 'total': 3, 'accuracy': 1/3}
    assert report['evidence_grounding']['scored_runs'] == 1
    assert report['evidence_grounding']['fully_grounded_runs'] == 1
    assert report['grounding_not_measurable'] == ['abstained', 'error']
    assert report['token_usage']['totals']['total_tokens'] == 40
    assert report['token_usage']['measured_runs'] == 2
    assert report['latency_ms']['mean'] == 150


def test_unknown_without_evidence_is_explicit(monkeypatch, capsys):
    from scripts import gemini_triage_check as check
    from triage.llm import LLMResponse
    from triage.gemini import GeminiLLMClient
    monkeypatch.setenv('GEMINI_API_KEY', 'offline-key')
    monkeypatch.setattr(GeminiLLMClient, 'complete', lambda *args: LLMResponse(content='{"category":"unknown","root_cause":"Insufficient evidence","evidence":[],"suggested_fix":"Inspect logs","confidence":0.1,"is_flaky":false}'))
    assert check.main() == 1
    import json
    result = json.loads(capsys.readouterr().out)
    assert result['category'] == 'unknown'
    assert result['evidence_count'] == 0
    assert result['grounding'] == 'not_measurable_no_evidence'


def test_retry_is_separate_and_preserves_original(monkeypatch, tmp_path):
    import json
    from pathlib import Path
    from eval import run
    from triage.gemini import GeminiLLMClient
    from triage.llm import LLMResponse
    baseline = tmp_path / 'original.json'
    baseline.write_text(json.dumps({'provider':'gemini', 'dataset':'phase4a-authored-v1', 'results':[
        {'log_id':'case-009','outcome':'llm_error'}, {'log_id':'case-001','outcome':'ok'}]}))
    before = baseline.read_bytes()
    monkeypatch.setenv('GEMINI_API_KEY', 'offline')
    monkeypatch.setattr(run, 'REPORT_PATH', tmp_path / 'retry.json')
    seen = []
    def complete(self, messages, tools):
        seen.append(json.loads(messages[1]['content'])['log_id'])
        return LLMResponse(content='{}')
    monkeypatch.setattr(GeminiLLMClient, 'complete', complete)
    report = run.run_phase4a_evaluation(Path('eval/phase4a_cases/manifest.json'), 'gemini', baseline)
    assert baseline.read_bytes() == before
    assert seen == ['case-009']
    assert report['run_kind'] == 'failed_case_retry'
    assert report['retry_of']['combined_with_original'] is False
    assert report['evaluated_rows'] == 1
    assert report['split_counts'] == {'dev':1,'test':0}
    assert 'provider_diagnostic' in report['results'][0]
