"""Run one benchmark per Hydra configuration against local Ollama and MLflow."""

from pathlib import Path
from urllib.parse import urlsplit

import hydra
from hydra.core.config_store import ConfigStore
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from evaluation.runtime import (
    DEFAULT_DATASET,
    DEFAULT_EXPERIMENT,
    configure_environment,
    installed_models,
    tracking_uri,
)


@hydra.main(version_base="1.3", config_path="../experiments", config_name="default")
def main(cfg: DictConfig) -> None:
    from evaluation.config import SweepConfig, profile_settings

    job = SweepConfig.model_validate(
        OmegaConf.to_container(cfg, resolve=True), extra="forbid"
    )
    name, settings = profile_settings(job.model_dump(exclude_unset=True))
    output = Path(HydraConfig.get().runtime.output_dir)
    sweep_id = output.parent.name
    run_name = f"{name} {output.name} · {settings.embedding.chunk_size} chars, k={settings.vectorstore.retrieval_k}"
    print(f"{sweep_id} / {run_name}, overlap={settings.embedding.chunk_overlap}")
    if job.preview:
        return

    import mlflow

    from evaluation.benchmarking.benchmark import benchmark_reference
    from evaluation.benchmarking.scoring import load_judge, score_with_judge
    from evaluation.datasets import register_reference_dataset

    mlflow.set_tracking_uri(tracking_uri())
    experiment = mlflow.set_experiment(DEFAULT_EXPERIMENT)
    endpoint = settings.ollama.endpoint
    models = installed_models(endpoint)
    judge = None
    if job.judge_run_id:
        judge = load_judge(job.judge_run_id, models, urlsplit(endpoint).port or 80)
    run_id = benchmark_reference(
        job.dataset_id
        or register_reference_dataset(DEFAULT_DATASET, experiment.experiment_id),
        settings,
        experiment.experiment_id,
        run_name,
        model_digests=models,
        sweep_id=sweep_id,
        review_cases=job.review_cases,
    )
    print(f"Benchmark run: {run_id}")
    if judge:
        score_id = score_with_judge(
            run_id,
            judge,
            output / "scores.json",
            experiment_id=experiment.experiment_id,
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
