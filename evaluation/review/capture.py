"""Generate the fresh review answers once using the isolated demo RAG pipeline."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from evaluation.runtime import configure_environment, installed_models


def capture(output: Path) -> None:
    configure_environment()
    from app.modules.rag_pipeline import ChatRAGPipeline
    from evaluation.config import execution_identity, load_profile
    from evaluation.datasets import RESUME, content_hash
    from evaluation.reports import write_report
    from evaluation.review.holdout import CATALOG, validate_holdout

    _, settings = load_profile()
    if Path(settings.data.cv_path).resolve() != RESUME.resolve():
        raise ValueError("Fresh questions require the bundled synthetic CV")
    identity = execution_identity(settings)
    models = installed_models(settings.ollama.endpoint)
    names = (settings.llm.model, settings.embedding.model)
    identity["model_digests"] = {name: models[name] for name in names}
    output.mkdir(parents=True, exist_ok=False)
    rows: list[dict[str, Any]] = []
    with TemporaryDirectory(prefix="chatcv-fresh-") as directory:
        settings.data.about_me_path = str(Path(directory) / "empty.md")
        settings.data.vector_db_path = str(Path(directory) / "index")
        pipeline = ChatRAGPipeline(settings)
        for item in json.loads(CATALOG.read_text(encoding="utf-8")):
            result = pipeline.get_completion(item["question"])
            if not result["completed"]:
                raise ValueError(f"Chat generation failed for {item['case_id']}")
            passages = []
            for source in result["sources"]:
                page = source.metadata.get("page")
                label = f"Page {page + 1}" if isinstance(page, int) else "Resume"
                passages.append(f"{label}: {source.page_content}")
            rows.append(
                {**item, "answer": result["answer"]["answer"], "passages": passages}
            )
            print(item["case_id"], flush=True)
    after = installed_models(settings.ollama.endpoint)
    if any(models[name] != after.get(name) for name in names):
        raise ValueError("Model changed during holdout capture")
    validate_holdout(rows)
    write_report(
        output / "capture.json",
        {"configuration": identity, "responses_sha256": content_hash(rows)},
    )
    (output / "responses.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    capture(parser.parse_args().output)
