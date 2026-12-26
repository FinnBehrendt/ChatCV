# Evaluate ChatCV locally

The demo benchmark uses a [synthetic CV](../data/CV_Demo.pdf) and
[20 reference questions](../evaluation/datasets/demo_resume/v1/cases.json).
A reference lists what a good answer should contain. Each benchmark run saves
the answer and passages that ChatCV actually produced. Human and judge feedback
evaluate those saved outputs. MLflow stores the datasets, runs, traces and reviews.
For live chat traces and asynchronous scoring, see the
[local monitoring pilot](live-monitoring.md).

## 1. Start Ollama and MLflow

Run the commands from the repository root. Start Ollama on port 11434 and
install the two demo models if they are missing:

```sh
pixi install --locked
ollama list
ollama pull gpt-oss:20b
ollama pull all-minilm:22m
```

In a separate terminal:

```sh
MLFLOW_DISABLE_TELEMETRY=true MLFLOW_DISABLE_AGENT_HINT=1 \
pixi run --locked mlflow server --host 127.0.0.1 --port 5001 \
  --backend-store-uri sqlite:///mlflow.db \
  --artifacts-destination ./mlartifacts --serve-artifacts
```

Open [MLflow](http://127.0.0.1:5001). Reuse the server if it is already running.
The CLI defaults to port 5001 and experiment **ChatCV - Evaluation**.
Use `--mlflow-port` and `--experiment` to choose another local destination.

## 2. Register and benchmark

```sh
pixi run --locked python -m evaluation register
CHATCV_DATASET_ID="paste-the-printed-dataset-id"

pixi run --locked python -m evaluation benchmark \
  --dataset-id "$CHATCV_DATASET_ID" \
  --config evaluation/configs/demo-ollama.yml
CHATCV_BENCHMARK_RUN="paste-the-printed-run-id"
```

Registration reuses an identical release and rejects drift. To change the
reference, copy the case file, check the facts against the CV, and register it
with a new `--name`, `--cases` and, when needed, `--resume`. Preserve stable
case IDs and fact order. The test case file documents the input format.

The benchmark invokes the real ChatCV RAG pipeline with a fresh index, empty
chat history and no extra biographical context. Reference facts stay outside
the chat prompt. The run records outputs, sources, execution success, latency,
configuration, model digests and hashes. The manifest identifies its traces
and review queue. The default profile and variants use local Ollama. Profiles
merge with `config/base.yml` and bypass the application's `.env`.

The MLflow parameter and manifest field `index_id` identify equivalent index
inputs even across fresh builds. In the review queue, each passage shows the
first 12 characters of its Chroma ID. The trace and review export retain the
full IDs in `passages`, in the same order as `evidence`. IDs hash the source,
page, start offset and text, so changing the embedding model preserves them.
Page numbers are one-based. The zero-based character offsets `[start, end)`
refer to extracted page text. Use `context` to inspect the exact joined text
sent to the model without the review labels. Older traces remain readable.

### Compare configurations

`pixi run eval-sweep` runs the Cartesian product of the supplied values.
Use `preview=true` to validate each job locally without contacting MLflow or
Ollama. Unknown fields, including nested overrides such as `+llm.top_p`, fail
validation. With scoring enabled, a live job checks the judge run, model digest
and registered scorer versions before generating answers.

Preview the combinations with the following command.

```sh
pixi run eval-sweep embedding.chunk_size=1000,600 vectorstore.retrieval_k=8,2 preview=true
```

Save repeatable sweeps as YAML under [experiments](../experiments).
The [#18 recipe](../experiments/retrieval-18.yaml) fixes overlap at 200 characters
and marks three cases for review. It uses the demo profile and automatically
registers or reuses the same 20-question release.

```sh
pixi run eval-sweep --config-name retrieval-18 preview=true
pixi run eval-sweep --config-name retrieval-18 judge_run_id="$CHATCV_JUDGE_RUN"
```

Use the validation run ID from [step 5](#5-score-new-benchmarks). Omit
`judge_run_id` for generation only. Select another profile with
`profile=<filename without .yml>` and a registered release with `dataset_id=<id>`.
Hydra writes each job's settings under `artifacts/evaluation/<sweep>/<job>/`.

In MLflow, filter by the printed `chatcv.sweep` tag and
`chatcv.kind = benchmark_score`. Compare `benchmark.mean_context_chars`
with `judge_quality.retrieval_by_fact.rate` and `judge_quality.answer_by_fact.rate`.
Check verdict coverage and failed generations alongside the rates. Context length
includes the separators between passages. The first case includes index setup
in its latency. Open the benchmark traces tagged `chatcv.review_case` to check
the answers and retrieved evidence across variants.

## 3. Review answers and export the labels

If you already have a judge validation run, you can
[score new answers directly](#5-score-new-benchmarks).

Otherwise, open the printed **Review** URL and select the named queue for the
run. The preview shows the question, expected facts, gap, generated answer and
retrieved passages. Use the complete CV for answer judgments and only the
retrieved passages for retrieval judgments.

| Field | Labels |
| --- | --- |
| `retrieval_fN` | `found` when the passages support FN, otherwise `missing`. |
| `answer_fN` | `correct` if stated accurately, `missing` if omitted, `incorrect` if contradicted. |
| `unsupported_claims_detected` | `present` if any claim lacks CV support, otherwise `none`. |
| `information_gaps` | `n/a` if fully answerable. Otherwise `appropriate` if the answer explicitly acknowledges the specific unavailable information without guessing. Mere omission is `inappropriate`. |

Leave unused fact slots blank. After submitting the queue, export to a new file:

```sh
pixi run --locked python -m evaluation review \
  --run-id "$CHATCV_BENCHMARK_RUN" \
  --output artifacts/evaluation/baseline-human-v1.json
```

A complete export includes the saved outputs, source trace IDs and validated
labels. Export fails if a review is incomplete, a required label is missing
or a captured answer failed. The export can be retained as a diagnostic.
Use a new filename when re-exporting corrected reviews.

## 4. Compare a judge with human reviews

Use either the completed benchmark run or its exported human review:

```sh
pixi run --locked python -m evaluation judge \
  --run-id "$CHATCV_BENCHMARK_RUN" --model gpt-oss:20b

pixi run --locked python -m evaluation judge \
  --review artifacts/evaluation/baseline-human-v1.json --model gpt-oss:20b
```

The two commands are alternatives. Both evaluate saved answers. Use
`--review` to replay a historical export. To use an existing matching MLflow
snapshot, add `--dataset-id`. For a custom CV, pass the matching PDF with
`--resume`. The current judge schema requires a verdict for every expected
fact in each case. Human labels enter only the comparison after inference.

To test error detection, use the [controlled case recipe](../evaluation/datasets/demo_resume/v1/judge_cases.yml)
with a completed 20-case baseline:

```sh
pixi run --locked python -m evaluation prepare-judge \
  --review artifacts/evaluation/baseline-human-v1.json
CHATCV_JUDGE_CASE_RUN="paste-the-printed-run-id"
```

This creates a separate review queue with changed answers, removed passages
and unchanged controls. Its source trace links identify the changes. Review
those cases and run the calibration comparison:

```sh
pixi run --locked python -m evaluation judge \
  --run-id "$CHATCV_JUDGE_CASE_RUN" --split calibration --model gpt-oss:20b
```

Refine the criteria using calibration. Freeze the prompt, model and settings,
then run the same command with `--split validation`. Save the validation run
ID. Previously inspected validation cases provide regression coverage. Use
fresh human-reviewed cases to estimate how well the judge generalizes.

## 5. Score new benchmarks

```sh
CHATCV_JUDGE_RUN="paste-the-judge-validation-run-id"
pixi run --locked python -m evaluation score \
  --run-id "$CHATCV_BENCHMARK_RUN" --judge-run-id "$CHATCV_JUDGE_RUN"
```

The scorer works with pending reviews. It verifies the original benchmark
references and reuses the prompts, registered versions and model digest from
the selected validation run. Pick a run tagged
`chatcv.judge_schema=required-facts-v1` for the required fact fields. Earlier
validation runs use their original verdict format.

## Inspect the results

| Where in MLflow | What to look for |
| --- | --- |
| **Datasets** | Reference or frozen reviewed snapshot. **Metadata → Source Trace** opens the saved output and feedback for reviewed cases. |
| **Evaluation runs** | Configuration, model, metrics and individual traces for the selected run. |
| **Artifacts → View as table** | `human_judge_comparison.json` for human and judge labels side by side. `judge_scores.json` for scoring without human labels. |
| **Traces → Assess → Feedback** | Per-field judgments with their HUMAN or LLM_JUDGE source. |
| **Judges** | Registered rubrics. `registered_judges.json` records the versions used by a run. |

Judge quality rates count positive verdicts among valid ones. Coverage is
the fraction of applicable labels with a valid verdict for successful
generations. Check failed generations and invalid or missing verdicts
alongside quality rates. Human agreement compares matches against the applicable
labels in the completed review. The information-gap rate applies to partial
and unanswerable cases.

The workflow evaluates offline against fixed CV expectations. A live monitor
needs app traces and separately calibrated criteria such as source support
and relevance. See MLflow's [dataset workflow](https://mlflow.org/docs/latest/genai/datasets/end-to-end-workflow/)
and [feedback model](https://mlflow.org/docs/latest/genai/assessments/feedback/).

## Evaluation code map

Start with `python -m evaluation --help` for offline commands.
The [live pilot guide](live-monitoring.md) covers the separate commands
for collecting traces, scoring and reviewing them.

| Task | Where to look |
| --- | --- |
| Load the synthetic CV, reference facts and question sets | [datasets](../evaluation/datasets/) |
| Generate answers, score saved benchmarks and compare judges | [benchmarking](../evaluation/benchmarking/) |
| Define offline fact checks and live scoring criteria | [judges](../evaluation/judges/) |
| Prepare human review queues and verify captured responses | [review](../evaluation/review/) |
| Define portable live case records | [monitoring/cases.py](../evaluation/monitoring/cases.py) |
| Read MLflow artifacts and export selected traces and assessments | [monitoring](../evaluation/monitoring/) |
| Calculate live and replay quality distributions and coverage | [metrics/live.py](../evaluation/metrics/live.py) |

The [application monitoring code](../app/monitoring/) selects and sends chat
reports. Evaluation reads the stored traces separately. A benchmark can
check an answer against expected facts. Live scoring uses the
question, generated answer and ranked passages available for that request.
Live exports require the current numbered-passage input schema. Fresh review
snapshots require their capture receipt; historical MLflow artifact formats are
not adapted by these modules.

## Preserve local data

Version the synthetic fixtures, profiles and code. Keep MLflow databases,
artifacts and human exports out of Git and container images. Back up
`mlflow.db` and `mlartifacts/` together. Stop the server for file-copy backups
or use SQLite's backup API. Keep released inputs immutable by convention.
MLflow dataset IDs and checksums identify a release; they do not prevent
editing the dataset or guarantee identical model outputs on replay.
