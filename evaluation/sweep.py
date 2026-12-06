"""Run one benchmark per Hydra configuration against local Ollama and MLflow."""

from pathlib import Path
from typing import Any, cast
from urllib.parse import urlsplit

import hydra
from hydra.core.config_store import ConfigStore
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from evaluation.runtime import configure_environment, installed_models


@hydra.main(version_base="1.3", config_path="../experiments", config_name="default")
def main(cfg: DictConfig) -> None:
    from evaluation.config import profile_settings

    document = cast(dict[str, Any], OmegaConf.to_container(cfg, resolve=True))
    dataset_id = document.pop("dataset_id")
    judge_id = document.pop("judge_run_id")
    review_cases = tuple(document.pop("review_cases"))
    preview = document.pop("preview")
    name, settings = profile_settings(document)
    output = Path(HydraConfig.get().runtime.output_dir)
    sweep_id = output.parent.name
    run_name = f"{name} {output.name} · {settings.embedding.chunk_size} chars, k={settings.vectorstore.retrieval_k}"
    print(f"{sweep_id} / {run_name}, overlap={settings.embedding.chunk_overlap}")
    if preview:
        return

    import mlflow

    from evaluation.benchmark import benchmark_reference
    from evaluation.datasets import register_reference_dataset
    from evaluation.score_benchmark import score_benchmark

    mlflow.set_tracking_uri("http://127.0.0.1:5001")
    experiment = mlflow.set_experiment("ChatCV - Evaluation")
    endpoint = settings.ollama.endpoint
    models = installed_models(endpoint)
    run_id = benchmark_reference(
        dataset_id
        or register_reference_dataset(
            "ChatCV Demo Resume v1", experiment.experiment_id
        ),
        settings,
        experiment.experiment_id,
        run_name,
        model_digests=models,
        sweep_id=sweep_id,
        review_cases=review_cases,
    )
    print(f"Benchmark run: {run_id}")
    if judge_id:
        score_id = score_benchmark(
            run_id,
            judge_id,
            output / "scores.json",
            experiment_id=experiment.experiment_id,
            installed_models=models,
            ollama_port=urlsplit(endpoint).port or 80,
        )
        print(f"Score run: {score_id}")


if __name__ == "__main__":
    configure_environment()
    for profile in Path(__file__).with_name("configs").glob("*.yml"):
        ConfigStore.instance().store(
            group="profile",
            name=profile.stem,
            package="_global_",
            node=OmegaConf.load(profile),
        )
    main()
