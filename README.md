# CI Failure Triage Agent

An event-driven, serverless AWS pipeline that automatically triages failed Jenkins CI builds using an agentic LLM and delivers a grounded, structured root-cause diagnosis to Slack — no manual log reading required.

---

## What It Does

When a Jenkins build fails, a local bridge script fetches the console log, signs the payload with HMAC-SHA256, and ships it to AWS. From there, a chain of serverless functions:
1. Authenticates and deduplicates the webhook.
2. Strips ANSI noise and redacts secrets from the log.
3. Runs a bounded agentic LLM loop (with log-search tools) to classify the failure and identify the root cause.
4. Fact-checks every cited evidence quote against the raw log to prevent hallucinations.
5. Posts a structured diagnosis and suggested fix directly to Slack.

---

## Architecture & Pipeline Flow

```text
┌─────────────────────────────────────────────────────────────────────────┐
│  LOCAL                                                                  │
│                                                                         │
│  Jenkins (Docker)          Bridge Script                                │
│  ┌──────────────┐          ┌────────────────────────────────┐           │
│  │ Jenkinsfile  │  REST    │ collect/jenkins.py             │           │
│  │ runs pipeline│─────────▶│  GET /job/api/json             │           │
│  │ stage fails  │  API     │  GET /consoleText              │           │
│  │              │          │  cache to data/raw/            │           │
│  └──────────────┘          │                                │           │
│                            │ collect/bridge.py              │           │
│                            │  embed log in JSON payload     │           │
│                            │  sign: HMAC-SHA256             │           │
│                            │  (timestamp + secret + body)   │           │
│                            └───────────────┬────────────────┘           │
└───────────────────────────────────────────┼─────────────────────────────┘
                                            │ POST /webhook/jenkins
                                            │ X-CI-Timestamp
                                            │ X-CI-Signature: sha256=...
                                            ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  AWS (ap-south-1)                                                       │
│                                                                         │
│  ┌─────────────────┐                                                    │
│  │   API Gateway   │  rate limit 5 req/s — passes raw HTTP event        │
│  │   HTTP API v2   │                                                    │
│  └────────┬────────┘                                                    │
│           │ AWS_PROXY (full event dict)                                 │
│           ▼                                                             │
│  ┌─────────────────────────────────┐                                    │
│  │      Ingest Lambda              │  256 MB · 10s timeout              │
│  │  service/ingest.py              │                                    │
│  │                                 │                                    │
│  │  1. verify HMAC (SSM secret)    │                                    │
│  │  2. Pydantic validate payload   │                                    │
│  │  3. run_id = sha256(url+build)  │                                    │
│  │  4. DynamoDB PutItem            │◀── idempotency: duplicate          │
│  │     (attribute_not_exists)      │    webhooks dropped here           │
│  │  5. SQS SendMessage             │                                    │
│  │  6. return 202                  │                                    │
│  └─────────────────┬───────────────┘                                    │
│                    │                                                    │
│           ┌────────▼────────┐                                           │
│           │   SQS Queue     │  buffers message · retry 3x · DLQ         │
│           └────────┬────────┘                                           │
│                    │ triggers (BatchSize=1, MaxConcurrency=2)           │
│                    ▼                                                    │
│  ┌─────────────────────────────────┐                                    │
│  │      Worker Lambda              │  1024 MB · 90s timeout             │
│  │  service/worker.py              │                                    │
│  │                                 │                                    │
│  │  1. claim processing lease      │◀── conditional DynamoDB write      │
│  │     (DynamoDB UpdateItem)       │    prevents duplicate processing   │
│  │  2. S3 PutObject (raw log)      │                                    │
│  │  3. preprocess_log()            │  strip ANSI · redact secrets       │
│  │  4. TriageAgent.run()  ─────────┼──▶ (see LLM Triage Flow below)     │
│  │  5. validate output             │  schema + grounding check          │
│  │  6. DynamoDB UpdateItem         │  status=completed + full result    │
│  └─────────────────────────────────┘                                    │
│                    │                                                    │
│           DynamoDB Streams (fires on status=completed)                  │
│                    │                                                    │
│                    ▼                                                    │
│  ┌─────────────────────────────────┐                                    │
│  │   Slack Notifier Lambda         │  256 MB · 15s timeout              │
│  │  service/slack_notifier.py      │                                    │
│  │                                 │                                    │
│  │  1. deserialize stream record   │                                    │
│  │  2. fetch Slack URL from SSM    │                                    │
│  │  3. render Block Kit message    │                                    │
│  │  4. POST to Slack webhook       │                                    │
│  │  5. mark slack_notified_at      │◀── conditional write: never fires  │
│  └─────────────────────────────────┘    twice for the same run          │
└─────────────────────────────────────────────────────────────────────────┘
                    │
                    ▼
         ┌──────────────────┐
         │   Slack Channel  │
         │ CI triage result │
         │ category · cause │
         │ evidence · fix   │'

      └──────────────────┘



```

## LLM Triage Flow

The Worker Lambda runs a bounded agentic loop rather than a single one-shot prompt. The LLM can call tools to search the log or inspect specific line ranges before returning a structured diagnosis. Every evidence quote is verified as an exact substring of the original log before the result is accepted.

```text
processed_log (window: up to 400 lines, secrets redacted)
        │
        ▼
┌───────────────────────────────────────────────────────┐
│  TriageAgent  (triage/agent.py)                       │
│                                                       │
│  System prompt:                                       │
│  "Classify CI failure. Categories: compilation /      │
│   test_failure / dependency / timeout /               │
│   configuration / infrastructure / unknown.           │
│   Evidence must be exact log substrings."             │
│                                                       │
│  User message:                                        │
│  { metadata, windowed log with line numbers }         │
│                                                       │
│  ┌─────────────────────────────────────────────┐      │
│  │  LLM turn (Bedrock / Gemini / Groq / Mock)  │      │
│  └──────────┬──────────────────────────────────┘      │
│             │                                         │
│    tool_calls?  ◀── max 5 calls · 60s timeout         │
│        │                                              │
│    YES │                     NO (final JSON)          │
│        ▼                        │                     │
│  ┌─────────────────┐            │                     │
│  │ execute tool    │            ▼                     │
│  │                 │   ┌─────────────────────────┐    │
│  │ search_log()    │   │   validate_triage_output│    │
│  │  substring      │   │   (triage/validate.py)  │    │
│  │  search across  │   │                         │    │
│  │  all log lines  │   │  1. Pydantic schema     │    │
│  │                 │   │  2. grounding check:    │    │
│  │ read_lines()    │   │     every evidence quote│    │
│  │  fetch N lines  │   │     must be an exact    │    │
│  │  by line number │   │     substring of the    │    │
│  │                 │   │     cited log line      │    │
│  │ get_metadata()  │   └────────────┬────────────┘    │
│  │  job/build info │                │                 │
│  └────────┬────────┘        ok / ungrounded /         │
│           │                 invalid_output            │
│           └──── append result to conversation         │
│                 loop back to LLM ──────────────┘      │
└───────────────────────────────────────────────────────┘
        │
        ▼
  TriageResult {
    category:      "test_failure"
    root_cause:    "UserService returned HTTP 500..."
    evidence:      [{ line_no: 40, quote: "Expected HTTP 200, received HTTP 500" }]
    suggested_fix: "Check UserService endpoint for errors"
    confidence:    0.92
    is_flaky:      false
  }
```

---

## Sample Slack Output

```text
*CI triage: test_failure*
Run `0ea2a82aeb91` | Job CI-CD Demo using jenkins build 3
*Provider:* Bedrock model apac.amazon.nova-lite-v1:0
*Confidence:* 0.92
*Summary:* UserService test asserted HTTP 200 but received HTTP 500, indicating the service under test returned an error response.
*Suggested action:* Check the UserService endpoint implementation for errors causing HTTP 500. Review recent changes to the service handler.
*Evidence:*
- line 40: TestUserService failed: Expected HTTP 200, received HTTP 500
*Build result:* FAILURE
*Fingerprint:* `a3f9...`
