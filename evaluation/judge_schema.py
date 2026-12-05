"""Case-specific output schemas for reference-dependent offline judges."""

import json
import re
from typing import Any, Literal

import httpx
from mlflow.entities import AssessmentSource, AssessmentSourceType, Feedback
from mlflow.genai.scorers import Scorer, scorer
from pydantic import BaseModel, ConfigDict, create_model

from evaluation.datasets import content_hash

LEGACY_SCHEMA = "label-list-v1"
FACT_SCHEMA = "required-facts-v1"

FACT_PROMPTS = {
    "retrieval_judge": """Evaluate retrieval using {{ inputs }}.
Put every expected fact ID in the result object. Use found when the retrieved
passages together support the fact and missing otherwise. Related text alone
is insufficient. With zero expected facts, return an empty result object.
Give a brief rationale.
""",
    "answer_judge": """Evaluate the saved answer in {{ outputs }} using the question and references in {{ expectations }}.
Set unsupported_claims to present if any factual claim is unsupported by the complete resume, or none otherwise.
Decide information_gaps from expectations.answerability before evaluating individual facts:
- If answerability is full, use n/a even when the answer omits an expected fact.
- If answerability is partial or none, use appropriate only when the saved answer explicitly states that the specific information identified by expected_gap is unavailable or unspecified and does not guess it. Quote that acknowledgment from the saved answer in the rationale.
- Otherwise use inappropriate. Omitting the requested information, avoiding a guess, or describing only the known facts does not acknowledge the gap. If the answer has no explicit acknowledgment to quote, use inappropriate.
For each expected fact, use correct if accurately conveyed, missing if omitted, or incorrect if contradicted.
Put your verdicts in the result object, using each expected fact ID as a distinct key. Include the two case-level fields even when there are zero expected facts. Explain those same verdicts in your rationale.
""",
}


def registry_name(
    role: str,
    prompt: str,
    model: str,
    digest: str,
    endpoint: str,
    inference: dict[str, Any],
    schema_version: str,
) -> str:
    definition: list[Any] = [prompt, model, digest, endpoint, inference]
    if schema_version == FACT_SCHEMA:
        definition.append(schema_version)
    return f"chatcv_{role}_{content_hash(definition)[:16]}"


def _response_model(
    role: str, inputs: dict[str, Any], expectations: dict[str, Any]
) -> type[BaseModel]:
    if role == "retrieval_judge":
        facts = inputs["expected_facts"]
        fields: dict[str, Any] = {
            key: (Literal["found", "missing"], ...) for key in facts
        }
    else:
        facts = expectations["expected_facts"]
        fields = {
            key: (Literal["correct", "missing", "incorrect"], ...) for key in facts
        }
        fields["unsupported_claims"] = (Literal["none", "present"], ...)
        fields["information_gaps"] = (
            (
                Literal["n/a"]
                if expectations["answerability"] == "full"
                else Literal["appropriate", "inappropriate"]
            ),
            ...,
        )
    config = ConfigDict(extra="forbid", strict=True)
    verdicts = create_model("FactVerdicts", __config__=config, **fields)
    return create_model(
        "JudgeResponse", __config__=config, result=(verdicts, ...), rationale=(str, ...)
    )


def _unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Judge response contains duplicate JSON fields")
    return fields


def structured_judge(
    name: str,
    *,
    role: str,
    instructions: str,
    model: str,
    inference_params: dict[str, Any],
    endpoint: str,
) -> Scorer:
    """Bind the registered rubric to each case's required fields at inference time."""

    @scorer(name=name)
    def judge(
        inputs: dict[str, Any], outputs: Any, expectations: dict[str, Any]
    ) -> Feedback:
        response_model = _response_model(role, inputs, expectations)
        values = {"inputs": inputs, "outputs": outputs, "expectations": expectations}
        request = re.sub(
            r"\{\{\s*(inputs|outputs|expectations)\s*\}\}",
            lambda match: json.dumps(values[match[1]], ensure_ascii=False),
            instructions,
        )
        with httpx.Client(timeout=120, trust_env=False) as client:
            response = client.post(
                endpoint,
                json={
                    "model": model.removeprefix("ollama:/"),
                    "messages": [
                        {
                            "role": "system",
                            "content": "Evaluate the supplied case. Return JSON matching the response schema.",
                        },
                        {"role": "user", "content": request},
                    ],
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {
                            "name": "JudgeResponse",
                            "schema": response_model.model_json_schema(),
                            "strict": True,
                        },
                    },
                    **inference_params,
                },
            )
            response.raise_for_status()
        choice = response.json()["choices"][0]
        if choice.get("finish_reason") != "stop":
            raise ValueError(
                f"Judge response ended with {choice.get('finish_reason')!r}"
            )
        result = response_model.model_validate(
            json.loads(choice["message"]["content"], object_pairs_hook=_unique_fields)
        ).model_dump()
        return Feedback(
            name=name,
            value=result["result"],
            rationale=result["rationale"],
            source=AssessmentSource(
                source_type=AssessmentSourceType.LLM_JUDGE, source_id=model
            ),
        )

    return judge
