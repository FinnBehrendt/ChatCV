# Choosing a tracker for ChatCV

The [local synthetic pilot](../live-monitoring.md) uses MLflow. The other
options below are documentation reviews only. No cross-provider cost,
latency or judge-quality ranking is available.

ChatCV selects eligible first turns once. Use one backend per run and
disable additional sampling during a comparison. Even with OTLP transport,
each adapter must preserve passage order, trace identity, reviewer labels
and judge versions. Process logs stay local.

| Backend | Workflow to check | Operational questions |
| --- | --- | --- |
| MLflow | [Inspect traces](https://mlflow.org/docs/latest/genai/tracing/observe-with-traces/ui/) and [query assessments](https://mlflow.org/docs/latest/genai/tracing/search-traces/). | Budget for storage, backups and local inference. The pilot has no expiry or user isolation. Check [experiment permissions](https://mlflow.org/docs/latest/self-hosting/security/basic-http-auth/) before sharing. |
| Langfuse | Check [annotation queues](https://langfuse.com/docs/evaluation/evaluation-methods/annotation-queues) and [UI exports](https://langfuse.com/docs/api-and-data-platform/features/export-from-ui) for nested evidence. | Compare [usage costs](https://langfuse.com/pricing) with [self-hosting](https://langfuse.com/self-hosting) and check [retention](https://langfuse.com/docs/administration/data-retention). |
| LangSmith | Test [conditional tracing](https://docs.langchain.com/langsmith/conditional-tracing), [annotation queues](https://docs.langchain.com/langsmith/smith-api/annotation-queues/get-annotation-queues) and [bulk exports](https://docs.langchain.com/langsmith/smith-api/bulk-exports). | Check [costs](https://www.langchain.com/pricing), workspace access and how [online evaluation](https://docs.langchain.com/langsmith/online-evaluations-llm-as-judge) affects retention. |
| W&B Weave | Inspect [calls and feedback](https://docs.coreweave.com/products/wandb/weave), check blind assignment and test [exports](https://docs.coreweave.com/products/wandb/weave/guides/tracking/querying-calls). | Measure bytes per chat against [ingestion allowances](https://wandb.ai/site/pricing) and check [project roles](https://docs.coreweave.com/products/wandb/weave/guides/platform) and retention. |

## Checks before rollout

1. Replay the same 20 saved synthetic answers, ranked passages and fixed
   assessments in isolated projects. Compare exported IDs, text, ranks,
   feedback and provenance. Record missing, duplicate and late results.
2. Hold the model version and rubric fixed when evaluating native scoring.
   Verify that reviewers can work independently without seeing previous labels.
3. Exercise disabled monitoring, excluded turns, tracker outage and queue
   saturation under equal load. Compare chat outcomes and p95 latency against
   monitoring off. Verify bounded buffering, visible losses and recovery.
4. Test reviewer access and denial to unauthorized accounts. Check deletion
   through the UI and API. Include backups and exported bundles in the plan.

Agree on latency and spend limits, acceptable judge agreement, access rules,
retention and deletion owners before enabling real traffic. Verify that
switching monitoring off restores normal operation.
