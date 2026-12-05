"""One entry point for native datasets, benchmarks, reviews and judge comparisons."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    register = commands.add_parser(
        "register", help="Register a reference release in MLflow"
    )
    register.add_argument("--name", default="ChatCV Demo Resume v1")
    register.add_argument("--cases", type=Path)
    register.add_argument("--resume", type=Path)
    benchmark = commands.add_parser(
        "benchmark", help="Generate fresh answers from a named dataset"
    )
    benchmark.add_argument("--dataset-id", required=True)
    benchmark.add_argument("--config", type=Path)
    review = commands.add_parser(
        "review", help="Export and validate a benchmark's human reviews"
    )
    review.add_argument("--run-id", required=True)
    review.add_argument("--output", type=Path)
    review.add_argument("--split", choices=["calibration", "validation"])
    prepare = commands.add_parser(
        "prepare-judge", help="Prepare controlled cases for human judge calibration"
    )
    prepare.add_argument("--review", type=Path, required=True)
    prepare.add_argument("--cases", type=Path)
    judge = commands.add_parser(
        "judge", help="Compare registered judges with human ratings"
    )
    source = judge.add_mutually_exclusive_group(required=True)
    source.add_argument("--run-id", help="Reviewed benchmark run")
    source.add_argument(
        "--review", type=Path, help="Existing frozen human export; never modified"
    )
    judge.add_argument("--model", action="append", required=True)
    judge.add_argument(
        "--dataset-id", help="Existing reviewed snapshot; verified before use"
    )
    judge.add_argument("--resume", type=Path)
    judge.add_argument("--ollama-port", type=int, default=11434)
    judge.add_argument("--output", type=Path)
    judge.add_argument("--split", choices=["calibration", "validation"])
    score = commands.add_parser(
        "score",
        help="Score saved benchmark outputs using a pinned judge validation run",
    )
    score.add_argument("--run-id", required=True, help="Benchmark run to score")
    score.add_argument("--judge-run-id", required=True, help="Judge validation run")
    score.add_argument("--ollama-port", type=int, default=11434)
    score.add_argument("--output", type=Path)
    for command in [register, benchmark, review, prepare, judge, score]:
        command.add_argument("--mlflow-port", type=int, default=5001)
        command.add_argument("--experiment", default="ChatCV - Evaluation")
    args = parser.parse_args()
    if (
        not 1 <= args.mlflow_port <= 65535
        or not 1 <= getattr(args, "ollama_port", 11434) <= 65535
    ):
        parser.error("Ports must be between 1 and 65535")
    os.environ.update(
        {
            "MLFLOW_DISABLE_TELEMETRY": "true",
            "MLFLOW_DISABLE_AGENT_HINT": "1",
            "LANGSMITH_TRACING": "false",
            "LANGCHAIN_TRACING_V2": "false",
            "PYTHON_DOTENV_DISABLED": "true",
            "ANONYMIZED_TELEMETRY": "false",
            "LITELLM_LOCAL_MODEL_COST_MAP": "True",
            "MLFLOW_MODEL_CATALOG_URI": "",
            "MLFLOW_GENAI_EVAL_MAX_WORKERS": "1",
            "MLFLOW_SCORER_MAX_WORKERS": "1",
            "MLFLOW_GENAI_EVAL_SKIP_TRACE_VALIDATION": "true",
            "NO_PROXY": "127.0.0.1,localhost",
        }
    )
    import mlflow
    from ollama import Client

    from evaluation.benchmark import (
        benchmark_reference,
        export_benchmark_review,
    )
    from evaluation.datasets import CASES, RESUME, register_reference_dataset

    uri = f"http://127.0.0.1:{args.mlflow_port}"
    mlflow.set_tracking_uri(uri)
    experiment = mlflow.set_experiment(args.experiment)
    client = mlflow.MlflowClient()

    def output_path(kind: str) -> Path:
        output = (
            getattr(args, "output", None)
            or Path("artifacts/evaluation") / f"{kind}-{uuid4().hex[:12]}.json"
        )
        if output.exists():
            parser.error("Choose an unused output path")
        output.parent.mkdir(parents=True, exist_ok=True)
        return output

    if args.command == "register":
        from mlflow.genai.datasets import get_dataset

        dataset_id = register_reference_dataset(
            args.name,
            experiment.experiment_id,
            cases_path=args.cases or CASES,
            resume=args.resume or RESUME,
        )
        print(
            f"Dataset: {dataset_id} ({len(get_dataset(dataset_id=dataset_id).to_df())} cases)"
        )
        print(f"{uri}/#/experiments/{experiment.experiment_id}/datasets/{dataset_id}")
        return
    if args.command == "benchmark":
        from evaluation.config import DEFAULT_PROFILE, load_profile

        name, settings = load_profile(args.config or DEFAULT_PROFILE)
        installed = {
            m.model: m.digest
            for m in Client(host=settings.ollama.endpoint, timeout=10, trust_env=False)
            .list()
            .models
            if m.model and m.digest
        }
        names = [settings.llm.model, settings.embedding.model]
        if any(name not in installed for name in names):
            parser.error(
                "Install the profile's chat and embedding models in Ollama first"
            )
        run_id = benchmark_reference(
            args.dataset_id,
            settings,
            experiment.experiment_id,
            name,
            model_digests={n: installed[n] for n in names},
        )
        manifest = json.loads(
            Path(client.download_artifacts(run_id, "benchmark.json")).read_text()
        )
        print(f"Benchmark run: {run_id}")
        print(f"Review queue: {manifest['queue_name']}")
        print(f"{uri}/#/experiments/{experiment.experiment_id}/review-queue")
        return
    if args.command == "prepare-judge":
        from evaluation.datasets import prepare_judge_review

        kwargs = {"scenarios": args.cases} if args.cases else {}
        run_id = prepare_judge_review(args.review, experiment.experiment_id, **kwargs)
        print(f"Judge review run: {run_id}")
        print(f"{uri}/#/experiments/{experiment.experiment_id}/review-queue")
        return
    if args.command == "review":
        destination = output_path("human-review")
        if not export_benchmark_review(args.run_id, destination, split=args.split):
            parser.error(f"Reviews are incomplete or invalid; see {destination}")
        print(f"Validated human export: {destination}")
        return

    installed = {
        m.model: m.digest
        for m in Client(
            host=f"http://127.0.0.1:{args.ollama_port}", timeout=10, trust_env=False
        )
        .list()
        .models
        if m.model and m.digest
    }
    if args.command == "score":
        from evaluation.score_benchmark import score_benchmark

        destination = output_path("benchmark-scores")
        try:
            run_id = score_benchmark(
                args.run_id,
                args.judge_run_id,
                destination,
                experiment_id=experiment.experiment_id,
                installed_models=installed,
                ollama_port=args.ollama_port,
            )
        except ValueError as error:
            parser.error(str(error))
        print(f"Saved scores: {destination}")
        print(f"{uri}/#/experiments/{experiment.experiment_id}/runs/{run_id}/artifacts")
        return

    from evaluation.compare_reference_judges import compare_reference_judges

    if any(name not in installed for name in args.model):
        parser.error("Install each selected judge model in Ollama first")
    destination = output_path("judge-comparison")
    with TemporaryDirectory(prefix="chatcv-reviewed-") as temporary:
        if args.run_id:
            baseline = Path(temporary) / "human.json"
            if not export_benchmark_review(args.run_id, baseline, split=args.split):
                parser.error(
                    "Complete the benchmark's human review before comparing judges"
                )
            corpus = client.list_artifacts(args.run_id, "corpus")
            if not corpus:
                if (
                    client.get_run(args.run_id).data.tags.get("chatcv.kind")
                    == "benchmark"
                ):
                    parser.error(
                        "Benchmark corpus artifact is missing; restore it before judging"
                    )
                resume = args.resume or RESUME
            elif len(corpus) == 1:
                resume = Path(
                    client.download_artifacts(args.run_id, corpus[0].path, temporary)
                )
            else:
                parser.error("Benchmark corpus artifact is ambiguous")
        else:
            baseline = args.review
            resume = args.resume or RESUME
            if args.split:
                exported = json.loads(baseline.read_text())
                if exported.get("split") != args.split:
                    selected = [
                        c for c in exported["cases"] if c.get("split") == args.split
                    ]
                    if not selected:
                        parser.error(
                            "The review export has no declared cases in this split"
                        )
                    exported["cases"] = selected
                    exported["split"] = args.split
                    baseline = Path(temporary) / "selected-review.json"
                    baseline.write_text(
                        json.dumps(exported, indent=2, ensure_ascii=False) + "\n"
                    )
        compare_reference_judges(
            baseline,
            destination,
            models={name: installed[name] for name in args.model},
            experiment_id=experiment.experiment_id,
            ollama_port=args.ollama_port,
            dataset_id=args.dataset_id,
            resume=resume,
        )
    print(f"Saved comparison: {destination}")
    print(f"{uri}/#/experiments/{experiment.experiment_id}/evaluation-runs")


if __name__ == "__main__":
    main()
