
import json

from eval import run as eval_run
from triage.schemas import ProcessedLog


def test_load_log_uses_shared_preprocessing(tmp_path, monkeypatch):
    log_path = tmp_path / "synthetic-build-7.log"
    log_path.write_text(
        "Starting build\nERROR: synthetic compilation failed\n",
        encoding="utf-8",
    )

    meta_path = log_path.with_suffix(".meta.json")
    meta_path.write_text(
        json.dumps({
            "job_name": "synthetic",
            "build_number": 7,
            "result": "FAILURE",
        }),
        encoding="utf-8",
    )

    calls = []
    original_preprocess = eval_run.preprocess_log

    def tracked_preprocess(**kwargs):
        calls.append(kwargs)
        return original_preprocess(**kwargs)

    monkeypatch.setattr(eval_run, "preprocess_log", tracked_preprocess)

    processed, metadata = eval_run._load_log(log_path)

    assert len(calls) == 1
    assert calls[0]["log_id"] == "synthetic-build-7"
    assert isinstance(processed, ProcessedLog)
    assert [line.line_no for line in processed.lines] == [1, 2]
    assert processed.window
    assert metadata["build_number"] == 7
