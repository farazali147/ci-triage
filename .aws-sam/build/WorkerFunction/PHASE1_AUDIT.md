# Phase 1 Audit

## 1. Executive summary

**Status: ready for a constrained AWS Phase 2 start, with the limitations below
accepted and tracked.**

The local Phase 1 harness is offline, bounded, and covered by passing tests.
Evaluation remains a mock-harness check only: there are no gold labels in
`data/gold`, so no real diagnostic accuracy has been measured. The remaining
security and timeout controls are deliberately best-effort and should not be
described as hard isolation or comprehensive secret detection.

## 2. Files changed

- `eval/run.py`: evaluation now calls the shared `preprocess_log` path and
  rejects files over the configured byte limit before reading them.
- `tests/test_eval_preprocessing.py`: regression coverage verifies shared
  preprocessing, preserved one-based line numbers, and metadata loading.
- `triage/preprocess.py`: fingerprint normalization no longer replaces every
  number. It normalizes timestamps, UUIDs, hashes, paths, and numbers in
  clearly volatile contexts such as build, run, retry, line, and process
  identifiers.
- `triage/agent.py`: search uses bounded, case-insensitive literal matching
  instead of model-supplied regular expressions. Tool-call accounting counts
  the attempted call that exceeds the limit.
- `eval/metrics.py`: reports coverage/success rate separately from accuracy and
  keeps mock evaluation cost as `null`.
- `tests/test_agent.py`, `tests/test_fingerprint.py`, and
  `tests/test_collection_eval.py`: regression coverage for literal search,
  attempted tool limits, meaningful status/exit values, and coverage
  denominators.
- `PHASE1_AUDIT.md`: this audit report.

## 3. Findings

| Area | Status | Finding |
|---|---|---|
| Shared evaluation preprocessing | **FIXED** | `eval/run.py` uses `triage.preprocess.preprocess_log`; the pre-read byte check uses `SAFETY_LIMITS.max_log_bytes`. |
| Line-number preservation | **FIXED** | Preprocessing numbers source lines once, preserves original one-based numbers, and validation cites those numbers. |
| Fingerprint over-normalization | **FIXED** | Meaningful exit/status/error values are retained; supported volatile values are normalized by explicit contextual rules. |
| Fingerprint stability | **FIXED** | SHA-256 is deterministic and covered by tests for timestamps, paths, hashes, and differing meaningful values. |
| Search safety | **FIXED** | `search_log` performs case-insensitive literal substring matching and retains pattern and hit limits. |
| Tool-call limit | **FIXED** | The maximum is enforced centrally and the rejected attempted call is included in `tool_call_count`. |
| Read-range and pattern validation | **FIXED** | Invalid ranges, oversized spans, empty patterns, and oversized patterns return tool errors without reading unbounded data. |
| Evidence grounding | **FIXED** | Evidence is checked against the cited original one-based line after the documented ANSI/redaction transformations with exact substring matching. Non-unknown results require evidence through the schema. |
| Prompt/log boundary | **FIXED** | Log and metadata are passed as structured JSON in a separate user message; the system prompt explicitly treats logs as untrusted. Delimiter-like or instruction-like log text is data, not a new message. |
| Secret redaction | **FIXED WITH LIMITATIONS** | ANSI cleanup and the implemented AWS-key, GitHub-token, bearer, authorization, URL-password, and named-assignment patterns run before model input. This is not comprehensive secret detection. |
| Byte/line limits | **FIXED** | Preprocessing enforces UTF-8 byte and line-count limits; Jenkins response reads enforce limits both with and without `Content-Length`. |
| Jenkins cache/path handling | **FIXED WITH LIMITATIONS** | Cache entries are validated against the requested URL and build number, writes are atomic, and generated filenames are sanitized. Cache reuse is intentionally not freshness-aware unless `force_refresh=True`. |
| Evaluation semantics | **FIXED** | Failed outcomes are not correct classifications; accuracy and successful-run coverage have separate denominators; mock-only cost is `null`; no-label evaluation is explicitly blocked. |
| Repository hygiene | **FIXED** | `.gitignore` excludes Python/test caches, `.venv`, environment files except `.env.example`, raw logs, local evaluation output, and editor-local files. |

## 4. Tests run

- `.\.venv\Scripts\python.exe -m pytest -q`: **81 passed**.
- `.\.venv\Scripts\python.exe -m compileall -q triage collect eval`: **passed**.
- `.\.venv\Scripts\python.exe -m eval.run`: **completed with the expected
  blocked status** because no gold labels are present:
  `status=blocked_no_gold_labels`, `labeled_logs=0`, `cost=null`.
- No live Jenkins request or real LLM call was made.

## 5. Security limitations

Redaction covers only the explicit patterns implemented in
`triage/preprocess.py`; arbitrary credentials, proprietary tokens, and novel
formats can remain. Logs are untrusted data and structured serialization
reduces ambiguity, but prompt injection cannot be fully prevented by this local
harness. Tool outputs and evidence must continue to be treated as untrusted.

The local cache contains collected log material when collection is used. It is
excluded from Git, but filesystem permissions and retention are outside this
code's control.

## 6. Timeout guarantees

`TriageAgent` performs deadline checks between synchronous LLM calls and tool
rounds. Python's synchronous `LLMClient.complete` call cannot be forcibly
interrupted by this code, and `max_regex_timeout_ms` is only a documented
future limit because regex search is no longer used by the search tool.
Therefore the timeout guarantee is **best effort**, not hard cancellation.
Jenkins requests use the standard-library URL timeout, but cancellation of a
call already inside the standard library is likewise not claimed.

## 7. Evaluation status

No real labelled dataset exists in the repository: `data/gold` contains no
labels. The supported mock command therefore stops with
`blocked_no_gold_labels`. No real category accuracy has been measured. When
labels are added, the report will distinguish successful coverage from
accuracy and will continue to report `cost: null` for the scripted mock.

## 8. Jenkins collector limitations

The collector is unit-tested only with mocked responses; live Jenkins
collection was not tested and no credentials were read or printed. The local
cache reuses a validated build indefinitely unless `force_refresh=True`.
`force_refresh` performs a Jenkins check for a newer failed build. The
collector is single-job and does not provide historical bulk collection,
concurrency, persistent database caching, or comprehensive URL/credential
policy beyond its current validation.

## 9. Remaining blockers before AWS Phase 2

1. Produce and manually review an approved, non-sensitive labelled sample
   before making any claims about model accuracy.
2. Decide the required production secret-management and log-retention policy;
   the current redaction is not a complete DLP control.
3. Define a production execution boundary if hard LLM-call cancellation or
   stronger prompt-injection resistance is required.
4. Authorize and test one controlled Jenkins integration separately from this
   offline audit.

## 10. Phase 2 recommendation

Begin with **one AWS deployment path** for the existing harness, including
one execution environment, one log/label storage choice, and one controlled
CI integration. Do not implement multiple competing architectures until the
labelled evaluation set, retention policy, and operational timeout
requirements are established.
