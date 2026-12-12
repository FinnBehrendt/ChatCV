# Run the local live monitoring pilot

Use a clean ChatCV checkout with the bundled synthetic CV and profile. Send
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
    U[Visitor] -->|POST /chat| A[FastAPI and conversation state]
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
off. Set `MONITORING_SAMPLE_PERCENT` to an integer from 0 to 100. Only a
completed first turn is eligible for content capture and scoring, including
an answer that explicitly states an information gap. A follow-up or failed
request has only a technical trace. Reset starts a fresh conversation. The
ChatCV sample is the only sampling step for the live judge.

## Check trace fields and outages

1. Open ChatCV at [port 8000](http://127.0.0.1:8000), ask a question about the
   synthetic CV and send a follow-up in the same conversation. At 100%,
   expect one selected trace and one technical-only trace.
2. Inspect **ChatCV /chat**. The allowed technical fields are a random
   request ID, start time, latency, outcome, selection and reason, available
   chat and embedding model names, a RAG configuration fingerprint, and an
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

## Score and export

Create a dedicated endpoint under **AI Gateway** backed by the local Ollama
connection. Use one primary model `gpt-oss:20b`, no fallback and usage
tracking off. The local Ollama base uses port 11434 and the `/v1` path. A
placeholder API key such as `ollama` is sufficient for the local connection.
Use the endpoint's name below. The operator command verifies the installed
model digest at activation. Keep the dedicated gateway and Ollama model tag
unchanged while any evaluation command is running.

```sh
tracker=http://127.0.0.1:5002
gateway=chatcv-local-judge
pixi run --locked python -m evaluation.live_pilot --experimental \
  --tracking-uri "$tracker" --gateway-endpoint "$gateway" --seconds 900
```

Send a fresh first turn with scoring active. The HTTP answer arrives before
judge feedback. Allow several minutes for MLflow to schedule the three
criteria. Check that the selected trace gets distinct source support,
relevance and abstention assessments and that the follow-up gets none.
An error, an invalid value and absent feedback have separate statuses.
An explicit and justified abstention is a valid judgment.

Use the definition run ID printed by the scorer command. Each output
directory must be new.

```sh
pilot_output=$(mktemp -d)
pixi run --locked python -m evaluation.live_cases export \
  --tracking-uri "$tracker" --judge-run-id DEFINITION_RUN_ID \
  --output "$pilot_output/export"
pixi run --locked python -m evaluation.live_cases replay \
  --cases "$pilot_output/export/cases.jsonl" --gateway-uri http://127.0.0.1:5003 \
  --gateway-endpoint REPLAY_GATEWAY_NAME --output "$pilot_output/replay"
```

A second temporary tracker on port 5003 can host the replay gateway. Configure
the same model route there, then stop the source tracker before replay to
check portability. Replay keeps the original judgments alongside new ones
and requires no fresh chat generation. Exported rates expose their
denominators and cover only the observed population. Keep the two JSONL
bundles and their metrics in the isolated pilot state.

## Review and select a judge

The frozen [demo snapshot](../evaluation/datasets/live_judge/demo_resume_v1.json)
uses all 20 questions from the [demo CV catalog](../evaluation/datasets/demo_resume/v1/cases.json).
It pairs each question with the original Ollama `gpt-oss:20b` benchmark
answer and the four passages retrieved for that request. A shared text
table avoids repeating identical chunks. The ordered keys in each row
restore the exact ranking, including PDF extraction artifacts. Preparation
needs neither the offline tracker nor a running model.

```mermaid
flowchart TD
    B[20 saved demo CV generations] --> F[Question, answer, ranked passages]
    B --> D[Offline evaluation with reference facts]
    F --> C[10 blind calibration cases]
    C --> P[Compare human and judge labels and refine prompts]
    P --> L[Freeze rubric, prompts and model]
    F --> H[10 held-out cases]
    L --> V[Blind validation]
    H --> V
    V --> A[Inspect disagreements and decide on approval]
    A -->|Manual approval and explicit selection| S[Regular scoring]
```

Each split contains six fully answerable, two partially answerable and two
unanswerable questions according to the offline catalog. Related variants
stay together. Both splits share the same CV. The live judge and reviewer
see only question, answer and numbered passages. Reference facts, expected
gaps, offline scores and prior labels stay out of the review traces.
Assess factual support, relevance and explicit abstentions independently.
An answer can be relevant even when it correctly declines to give a detail.

These are unedited model outputs. The earlier hand-built error cases remain
separate regression fixtures. Agreement on ten held-out questions cannot
establish performance on rare failures, other CVs or visitor traffic.
The generator and the example judge also share a model family. Keep the
human comparison independent. Reviews and approvals are bound to the
dataset fingerprint, so the previous fixture's results cannot qualify this one.

```sh
pixi run --locked python -m evaluation.live_review --tracking-uri "$tracker" \
  prepare --split calibration
```

Open the new blind review experiment and queue in MLflow. Select
**Assign myself** if prompted. Review the saved question, answer and
numbered passages against the three dropdown rubrics. Complete every dropdown and mark each item done. Evaluate the calibration
round using its review run ID. Make prompt adjustments using only those
cases. Once the judge is fixed, prepare `--split validation` in a fresh
review experiment and run the same evaluation for that review ID.

```sh
pixi run --locked python -m evaluation.live_review --tracking-uri "$tracker" \
  evaluate --review-run-id REVIEW_RUN_ID --gateway-endpoint "$gateway"
```

Inspect `live_judge_report.json` in **ChatCV Live Judge Evidence**. It records
coverage, agreement and disagreements per criterion. A human must decide
whether full paired validation results warrant approval. If approved, use
the exact report hash and validation run ID printed by the command.

```sh
pixi run --locked python -m evaluation.live_review --tracking-uri "$tracker" \
  approve --validation-run-id VALIDATION_RUN_ID --report-sha256 REPORT_SHA256 \
  --approver "Reviewer name"
pixi run --locked python -m evaluation.live_regular --tracking-uri "$tracker" \
  --approval-run-id APPROVAL_RUN_ID --seconds 900
```

Trace export runs independently of scoring. Regular scoring requires both
approval and explicit selection. Keep the gateway and Ollama model tag
unchanged during a run. Regular scoring owns each model call in the local process and checks the gateway
and digest before and after each call. A detected change fails the run without
publishing that call's judgment. It does not schedule MLflow online jobs.
`--seconds` sets the request selection window; polling continues for ten minutes
past that window to receive delayed trace exports, without admitting newer
requests. In-flight model calls finish before the process exits. Keep the process
running through this drain. Ctrl+C during polling closes the window early and drains it; a
second Ctrl+C or an interrupt during inference aborts the run. A failed/aborted run cannot be used as a finished
regular definition export.

This execution contract requires fresh validation and manual approval; approvals
for the previous native online execution contract cannot activate it. After the
command stops, use its definition run ID with the export command. Both scoring
modes export only their recorded selection windows. Older experimental runs
without a recorded window are rejected; start a fresh run rather than assigning
them an inferred population. The JSONL identifies the scoring mode.

## Stop and retain pilot data

Stop experimental scoring with Ctrl+C and confirm that its three MLflow scorers
are disabled. Let regular scoring finish its drain, or use Ctrl+C to close its
selection window early. Disable them in MLflow if the command exited uncleanly.
Already scheduled assessments can finish. Restart ChatCV with
`MONITORING_DESTINATION=off` to stop trace export. Stop the local tracker and
review its state directory, artifacts, exported bundles and logs for manual
retention or deletion. Keep them out of source control.

Before production, compare MLflow, Langfuse, LangSmith and Weave on the same
synthetic cases. Freeze the case bundle, rubric and sample decisions. Measure
each tool's blind review and adjudication workflow, deployment effort, judge
and storage costs, exports, sampling behavior, access controls and retention
and deletion procedures. Record failed and unavailable features separately.
Production needs the comparison and agreed rules for access, retention and
deletion.

A future judge registry can resolve a chosen alias to explicit versions at
activation. An alias change should take effect on reselection. Check
registry outages before and after activation. Follow-ups remain technical
traces, and additional judges can be compared on the saved cases through
offline replay.
