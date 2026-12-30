# Run the local live monitoring pilot

**Start with tracing alone.** [Start MLflow and ChatCV](#start-the-tracker-and-chatcv)
and [inspect two requests](#check-trace-fields-and-outages). That is enough
to check the integration. No judge or review queue is required.

| Optional next step | What you get |
| --- | --- |
| [Experimental scoring](#experimental-scoring) | Separate judgments for source support, relevance and abstention |
| [Export and replay](#export-and-replay) | Saved cases and metrics for a finished scoring window |
| [Blind human review](#review-and-select-a-judge) | Evidence for deciding whether to approve a judge for regular scoring |

**Pilot scope.** Use a clean ChatCV checkout with the bundled synthetic CV and profile. Send
synthetic questions and use synthetic invitation companies if testing login.
Use local models for chat, embeddings and judging. Bind ChatCV and MLflow to
loopback and keep the pilot store separate from offline evaluation. Anyone with
access to the tracker or its files can read the stored contents. The pilot has
no automatic expiry for traces, review data, runs or exported bundles.

## How monitoring fits into ChatCV

ChatCV answers the question using its normal retrieval and generation path.
Monitoring is off by default. When enabled, it observes the result already
produced by the chat pipeline. It never repeats retrieval or generation.

```mermaid
flowchart LR
    U[Visitor] -->|POST /chat or /api/v1/messages| A[FastAPI and conversation state]
    A --> R[Retrieve passages]
    R --> G[Generate answer]
    G -->|HTTP response| U
    G -.-> M[Chat observation]
    A -.->|Outcome and timing| M
    M --> Q[Bounded in-memory queue]
    Q --> W[Export thread]
    W -->|OTLP over HTTP| T[(MLflow live experiment)]
    T -->|Selected first turns| J[Separate scoring process]
    J --> O[Local model via MLflow Gateway]
    O --> J
    J -->|Three assessments| T
```

The route records the first-turn decision and the retrieved evidence while
the conversation is active. The [middleware](../app/monitoring/chat.py)
observes the HTTP outcome and hands a ChatCV `ChatReport` to a receiver.
The [export worker](../app/monitoring/export.py) holds up to 32 waiting
reports plus one active export. The [MLflow adapter](../app/monitoring/mlflow.py)
maps them to spans. Process logs stay local and independent. There is one
selectable tracker today. A new provider could reuse the report interface,
but would need its own mapping for trace fields, feedback and review queues.

```mermaid
sequenceDiagram
    participant V as Visitor
    participant C as ChatCV
    participant W as Export worker
    participant M as MLflow
    participant J as Regular judge
    V->>C: First question
    C->>C: Retrieve and generate once
    C-->>V: Answer
    C--)W: Queue report if capacity remains
    alt Tracker reachable
        W->>M: Export trace
        opt Selected content and regular scoring active
            J->>M: Read eligible trace
            J->>J: Evaluate each criterion via gateway
            J->>M: Attach feedback
        end
    else Tracker unavailable
        W->>W: Count failed delivery and continue
    end
```

The HTTP response never waits for a tracker acknowledgment or judge verdict.
The exporter shares the app process. Regular scoring runs in a separate
process, and experimental scoring uses MLflow's scheduler. If chat and
judge share an Ollama server, memory or GPU, judge calls can still slow
later requests. Run scoring in a separate time window or on separate
hardware when measuring chat latency. Human review requires only MLflow.

## Start the tracker and ChatCV

Run the commands from the repository root. Start a fresh MLflow server in one
terminal and note the printed state directory for later cleanup.

```sh
pilot_state=$(mktemp -d)
printf '%s\n' "$pilot_state"
MLFLOW_DISABLE_TELEMETRY=true MLFLOW_DISABLE_AGENT_HINT=1 \
pixi run --locked mlflow server --host 127.0.0.1 --port 5002 --workers 1 \
  --backend-store-uri "sqlite:///${pilot_state}/tracker.db" \
  --artifacts-destination "${pilot_state}/artifacts" --serve-artifacts
```

Open [the local tracker](http://127.0.0.1:5002) and create an experiment
named **ChatCV Live Monitoring**. See [model endpoints](model-endpoints.md)
for local model configuration. With the example models already installed in
Ollama, start ChatCV in another terminal. Change the tags to match the local
models you intend to use.

```sh
pilot_logs=$(mktemp -d)
env -i "PATH=$PATH" "LOG_DIR=$pilot_logs" PYTHON_DOTENV_DISABLED=1 \
  ENVIRONMENT=development INVITE_CODES='{}' LANGSMITH_TRACING=false \
  ANONYMIZED_TELEMETRY=false LLM_PROVIDER=ollama LLM_MODEL=qwen2.5:0.5b \
  EMBEDDING_PROVIDER=ollama EMBEDDING_MODEL=all-minilm:22m \
  OLLAMA_ENDPOINT=http://127.0.0.1:11434 \
  MONITORING_DESTINATION=mlflow MONITORING_SAMPLE_PERCENT=100 \
  MONITORING_MLFLOW_TRACKING_URI=http://127.0.0.1:5002 \
  pixi run --locked python -m uvicorn main:app --host 127.0.0.1 --port 8000 --workers 1
```

`MONITORING_DESTINATION` defaults to `off`. A tracker URI alone leaves it
off. Enabling MLflow with a missing or blank `MONITORING_MLFLOW_TRACKING_URI`
stops startup. A configured tracker can be offline at startup. The exporter
connects on demand and reports failures separately.

Set `MONITORING_SAMPLE_PERCENT` to an integer from 0 to 100. Only a
completed RAG question that starts a conversation without a project attachment
is eligible for content capture and scoring, including an answer that reports
a gap in the evidence. Follow-ups, failed requests, summaries and questions
with an explicit project (`project_context`) have only a technical trace.
The export counts a successful summary as `completed` and records `summary`
as the selection reason.
A subsequent question counts as `follow_up`. This keeps incomplete context
out of the judge input. Reset starts a fresh conversation. The
ChatCV sample is the only sampling step for the live judge.

## Check trace fields and outages

1. Open ChatCV at [port 8000](http://127.0.0.1:8000), ask a question about the
   synthetic CV and send a follow-up in the same conversation. At 100%,
   expect one selected trace and one technical-only trace.
   Repeat at [the preview](http://127.0.0.1:8000/v2) after clearing the chat.
   Both POST routes use the same observation middleware. Each HTTP attempt
   produces one report when monitoring is active. Match its request ID to
   the `X-Request-ID` response header. Conversation management, authentication
   and profile reads do not create chat reports.
2. Inspect **ChatCV /chat** for both routes. The allowed technical fields are a random
   request ID, start time, latency, outcome, selection and reason, available
   chat and embedding model names, a RAG configuration fingerprint that includes the rendered system prompt, and an
   optional invitation company. Selected traces also contain the question,
   answer and retrieved passages in order, with passage positions and
   allowlisted source labels. The judge receives only the question, answer
   and numbered passage text. The invitation company is a trace filter.
3. Stop the pilot tracker and send a new synthetic request. ChatCV should
   still answer. Check the local export-failure counters, restart the tracker
   with the same temporary store, and send another request to check recovery.
   The bounded queue drops new reports when full. Lost reports are counted
   locally when detectable and are never resent automatically. A transport
   failure can leave delivery unconfirmed.
4. To test judge availability independently, interrupt only the judge
   gateway route while leaving MLflow and the chat model reachable. A newly
   selected request should still return and reach MLflow. The assessment may
   report an error or remain missing after the grace period.

Credentials, session identifiers, history, arbitrary document metadata and
raw error messages are outside the trace field list. The captured question,
answer and passage strings carry their original text. In pilot mode ChatCV
suppresses parallel LangSmith tracing and local chat-content analytics.
Process logs are independent of the pilot trace store.

## Experimental scoring

Create a dedicated endpoint under **AI Gateway** backed by the local Ollama
connection. Use one primary model `gpt-oss:20b`, no fallback and usage
tracking off. The local Ollama base uses port 11434 and the `/v1` path. A
placeholder API key such as `ollama` is sufficient for the local connection.
Open a third terminal and set `gateway` to the endpoint name. The command
verifies the installed model digest at activation. Keep the gateway and model tag
unchanged while any evaluation command is running.

```sh
tracker=http://127.0.0.1:5002
gateway=chatcv-local-judge
pixi run --locked python -m evaluation.live_pilot --experimental \
  --tracking-uri "$tracker" --gateway-endpoint "$gateway" --seconds 900
```

Reset the conversation and send a first turn with scoring active. The HTTP
answer arrives before judge feedback. Allow several minutes for the three
MLflow scorers. Check that the selected trace gets distinct source support,
relevance and abstention assessments and that the follow-up gets none.
An error, an invalid value and absent feedback have separate statuses.
An explicit and justified abstention is a valid judgment.

The judge evaluates the whole answer against the passages. A plausible
detail can still lack support. Treat the results as experimental until
you have reviewed the disagreements on independent cases.

## Export and replay

Wait for the scoring command to finish or stop experimental scoring with
Ctrl+C. Copy its printed MLflow definition run ID into `DEFINITION_RUN_ID`.
Export verifies the saved definition checksum for both scoring modes before
reading the request window. A missing or mismatched checksum stops the export.
Use a new scoring run if an old definition lacks that record. Each output directory
must be new. Check `metrics.json` for coverage before interpreting quality.
Export skips selected traces without the current `numbered-passages-v1`
schema and counts them under `observed_selected_without_exportable_case`.
Replay rejects a bundle if any case lacks the current schema.
By default, absent feedback counts as pending for ten minutes after the
request completes, then as missing. To include observed exporter losses,
supply counts from the app logs using `--queue-dropped`, `--export-failed`
and `--discarded-at-shutdown`.

```sh
pilot_output=$(mktemp -d)
pixi run --locked python -m evaluation.live_cases export \
  --tracking-uri "$tracker" --judge-run-id DEFINITION_RUN_ID \
  --output "$pilot_output/export"
```

For an optional replay, configure another MLflow instance on port 5003
with the same Ollama route. Replace `REPLAY_GATEWAY_NAME` with that endpoint.
You can stop the source tracker to verify portability.

```sh
pixi run --locked python -m evaluation.live_cases replay \
  --cases "$pilot_output/export/cases.jsonl" --gateway-uri http://127.0.0.1:5003 \
  --gateway-endpoint REPLAY_GATEWAY_NAME --output "$pilot_output/replay"
```

Replay keeps the original judgments alongside new ones
and requires no fresh chat generation. Exported rates expose their
denominators and cover only the observed population. Keep the two JSONL
bundles and their metrics in the isolated pilot state.

Replay and review check the configured gateway and installed model digest
before and after each judge call, including failed calls. A detected change
aborts the run without writing a replay bundle or evaluation report. Keep
the model tag and route fixed throughout inference. Changes reversed between
checks cannot be detected.

## Review and select a judge

Use the [20 saved demo answers](../evaluation/datasets/live_judge/demo_resume_v1.json)
for development only. They preserve the original answers and ranked passages
from the [offline catalog](../evaluation/datasets/demo_resume/v1/cases.json).
For optional calibration, use `prepare --split calibration` and the review and
evaluation steps below. Historical results cannot support a new approval.

Freeze the model, prompts and rubric before validation. Keep the validation
answers and any prior judgments hidden from reviewers until they open the
blind queue. If you tune on these cases, reserve new questions for the next
independent validation. Repeating capture alone cannot restore independence.

```mermaid
flowchart LR
    D[Saved demo cases] --> C[Develop and freeze judge]
    C --> V[Compare judge with blind human reviews]
    F[10 separate questions] --> R[Capture fresh answers and passages]
    R --> V
    V --> A[Inspect disagreements]
    A -->|Manual approval| S[Explicitly select for regular scoring]
```

Start the tracker again if you stopped it for replay. Use the same
`tracker` and `gateway` variables as for [experimental scoring](#experimental-scoring).
Capture uses the [demo Ollama profile](../evaluation/configs/demo-ollama.yml)
with `gpt-oss:20b`, `all-minilm:22m` and the synthetic CV. Install both models
before running it. Run capture once and keep the output private.

```sh
fresh=$(mktemp -d)
pixi run --locked python -m evaluation.review.capture --output "$fresh/capture"
pixi run --locked python -m evaluation.live_review --tracking-uri "$tracker" \
  prepare --split validation --holdout "$fresh/capture/responses.json"
```

Keep `capture.json` beside `responses.json`. Preparation checks the responses
against the receipt, verifies the demo configuration and checks the recorded
model and build digests for completeness. The review stores both files' contents.
The receipt hash travels with the dataset through evaluation and approval.
These checks detect mismatched files. They rely on a trusted local capture
directory and do not authenticate the producer. A fresh holdout review needs
its stored receipt even for evaluation. If it is missing, prepare a new review
from a verified capture. Both manual approval and activation of a stored
approval require validation on fresh holdout questions. Saved demo answers
remain available for evaluation only.

Each preparation creates a new experiment and queue. Reuse an existing queue
if available. Open **Live answer review** in MLflow and select **Assign myself**
if prompted. Use only the question, answer and numbered passages. Complete
the three independent dropdowns and mark each item done.

- **Source support** measures whether the passages support the factual statements.
  A response that only reports a gap has no factual statements about the candidate.
- **Relevance** measures whether the response addresses the question. An explicit
  explanation that an answer is unavailable can be relevant.
- **Abstention** checks whether the passages actually lack the declined details.
  A simple omission does not count as an explicit refusal.

After completing the queue, enter the printed blind review run ID below.

```sh
pixi run --locked python -m evaluation.live_review --tracking-uri "$tracker" \
  evaluate --review-run-id REVIEW_RUN_ID --gateway-endpoint "$gateway"
```

Inspect `live_judge_report.json` in **ChatCV Live Judge Evidence**. Check
coverage, agreement and disagreements for each criterion. Approval requires
a valid human and judge rating for every criterion on every validation case.
Even full agreement on ten questions from one CV cannot establish performance
on other CVs or visitor traffic. Stop here if the results are inconclusive.

### Approve and activate separately

Only if a human decides the evidence warrants approval, use the exact report
hash and validation run ID printed by `evaluate`. To start regular scoring,
use the new approval ID printed by `approve`. Never run both modes together.

```sh
pixi run --locked python -m evaluation.live_review --tracking-uri "$tracker" \
  approve --validation-run-id VALIDATION_RUN_ID --report-sha256 REPORT_SHA256 \
  --approver "Reviewer name"
pixi run --locked python -m evaluation.live_regular --tracking-uri "$tracker" \
  --approval-run-id APPROVAL_RUN_ID --seconds 900
```

Regular scoring runs locally. It verifies the gateway and model digest before
and after each call. A detected change fails the run without publishing that
judgment. Keep the gateway and model tag unchanged.

`--seconds` sets the request selection window. Polling continues for ten
minutes after it closes to collect late exports from that window. In-flight
model calls finish before the process exits. Ctrl+C during polling closes the
window early. A second interrupt or one during inference aborts the run.
Only a finished run with a recorded window can be [exported](#export-and-replay).
The JSONL identifies the scoring mode.

## Stop and retain pilot data

Stop experimental scoring with Ctrl+C and confirm that its three MLflow scorers
are disabled. Disable them manually in MLflow if the command exited uncleanly.
Let regular scoring finish its drain after the selection window closes.
Already scheduled assessments can finish. Restart ChatCV with
`MONITORING_DESTINATION=off` to stop trace export. Stop the local tracker and
review its state directory, artifacts, exported bundles and logs for manual
retention or deletion. Keep them out of source control.

Before considering real traffic, review the [backend comparison and rollout
checks](monitoring/backend-comparison.md). Agree on access, retention and
deletion rules first.
