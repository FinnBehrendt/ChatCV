"""HTTP behavior at the shared admission boundary, including streaming."""

from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api import routes
from app.auth import auth
from app.config import RateLimitConfig, config
from app.rate_limit import GenerationLimiter


@pytest.fixture
def site(monkeypatch):
    monkeypatch.setattr(auth, "INVITE_CODES", {})
    monkeypatch.setattr(config, "conversation_db", "")
    monkeypatch.setattr(config, "job_matching_enabled", True)
    monkeypatch.setattr(config.candidate.profile, "actions", ["chat", "summary"])
    monkeypatch.setattr(config, "rate_limit", RateLimitConfig(burst_limit=1))
    monkeypatch.setattr(routes, "advanced_analytics", Mock())
    monkeypatch.setattr(routes, "log_login_event", Mock())
    models = Mock()
    models.summary.return_value = {"summary_md": "Done"}
    models.chat.return_value = {"answer": {"answer": "Done"}, "sources": []}
    models.job.return_value = {"analysis": "Done"}
    monkeypatch.setattr(routes, "get_auto_summary", models.summary)
    monkeypatch.setattr(routes, "get_chat_completion", models.chat)
    monkeypatch.setattr(routes, "analyze_job_match", models.job)
    app = FastAPI()
    app.include_router(routes.router)
    clock = [0]
    app.state.generation_limiter = GenerationLimiter(
        config.rate_limit, clock=lambda: clock[0]
    )
    with TestClient(app, base_url="https://localhost") as client:
        yield client, models, clock
    if hasattr(app.state, "conversations"):
        app.state.conversations.close()


def limited(response):
    assert response.status_code == 429
    assert response.headers["retry-after"] == "3"
    assert "3 seconds" in response.json()["detail"]


def test_all_routes_share_budget_before_inference_and_stream_headers(site):
    client, models, clock = site
    assert client.post("/summary").is_success
    client.cookies.clear()
    client.headers["X-Forwarded-For"] = "192.0.2.7"
    limited(client.post("/chat", json={"query": "Explain CI/CD"}))
    limited(client.post("/job-match", json={"text": "Job responsibilities " * 5}))
    for action in (
        {"action": "question", "text": "Which tools?"},
        {"action": "summary", "style": "bullet"},
    ):
        chat = client.post("/api/v1/conversations").json()["id"]
        for accept in ("application/json", "application/x-ndjson"):
            limited(
                client.post(
                    "/api/v1/messages",
                    headers={"Accept": accept},
                    json={
                        **action,
                        "client_message_id": "same",
                        "conversation_id": chat,
                    },
                )
            )
        assert client.get(f"/api/v1/conversations/{chat}").json()["turns"] == []
    assert len(models.mock_calls) == 1
    clock[0] += 3_000_000_000
    assert client.post("/chat", json={"query": "Discuss experience"}).is_success
    limited(client.post("/summary"))
    models.chat.assert_called_once()


def test_invite_survives_login_rotation_and_is_distinct_from_other_invites(
    site, monkeypatch
):
    client, models, _ = site
    monkeypatch.setattr(
        auth,
        "INVITE_CODES",
        {k: {"active": True, "company": "demo"} for k in ("one", "two")},
    )
    assert client.post("/summary").status_code == 401
    for code, status in [("one", 200), ("one", 429), ("two", 200)]:
        assert client.post("/auth/login", json={"invite_code": code}).is_success
        assert client.post("/summary").status_code == status
    assert models.summary.call_count == 2


def test_disable_limits_explicitly(site):
    client, models, _ = site
    config.rate_limit.enabled = False
    for _ in range(3):
        assert client.post("/summary").is_success
    assert models.summary.call_count == 3


def test_no_provider_work_for_oversized_input_or_disabled_job(site, monkeypatch):
    client, models, _ = site
    assert (
        client.post(
            "/chat", json={"query": "x" * (config.security.max_query_length + 1)}
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/job-match", json={"text": "x" * (config.security.max_job_text_length + 1)}
        ).status_code
        == 400
    )
    monkeypatch.setattr(config, "job_matching_enabled", False)
    assert (
        client.post("/job-match", json={"text": "Job skills " * 10}).status_code == 403
    )
    assert not models.mock_calls
    assert client.post("/summary").is_success


def test_http_load_is_bounded_even_across_concurrent_requests(site):
    client, models, clock = site
    with ThreadPoolExecutor(max_workers=12) as pool:
        for _ in range(3):
            results = list(
                pool.map(lambda _: client.post("/summary").status_code, range(60))
            )
            assert results.count(200) == 1
            assert results.count(429) == 59
            clock[0] += 3_000_000_000
    assert models.summary.call_count == 3


def test_separate_anonymous_peers_do_not_share_a_bucket(site):
    client, models, _ = site
    assert client.post("/summary").is_success
    with TestClient(client.app, client=("192.0.2.1", 5555)) as other:
        assert other.post("/summary").is_success
        limited(other.post("/summary"))
    limited(client.post("/summary"))
    assert models.summary.call_count == 2


@pytest.mark.parametrize("accept", ["application/json", "application/x-ndjson"])
def test_summary_spends_one_token_and_rejected_chat_can_retry(
    site, accept, monkeypatch
):
    client, models, clock = site
    monkeypatch.setattr(
        routes.QueryValidator, "validate_response_output", lambda self, text: text
    )
    chat = client.post("/api/v1/conversations").json()["id"]
    body = {
        "conversation_id": chat,
        "client_message_id": "first",
        "action": "summary",
        "style": "bullet",
    }
    response = client.post("/api/v1/messages", json=body, headers={"Accept": accept})
    assert response.status_code == 200
    assert len(client.get(f"/api/v1/conversations/{chat}").json()["turns"]) == 1
    limited(client.post("/summary"))
    body["client_message_id"] = "next"
    limited(client.post("/api/v1/messages", json=body))
    clock[0] += 3_000_000_000
    assert client.post("/api/v1/messages", json=body).is_success
    assert models.summary.call_count == 2


def test_job_matching_spends_the_same_budget(site):
    client, models, _ = site
    assert client.post(
        "/job-match", json={"text": "Job responsibilities " * 5}
    ).is_success
    limited(client.post("/summary"))
    models.job.assert_called_once()
    models.summary.assert_not_called()


def test_job_switch_hides_form_and_denies_direct_access(site, monkeypatch):
    import main

    client, models, _ = site
    client.app.add_api_route("/", main.index)
    monkeypatch.setattr(config, "job_matching_enabled", False)
    assert 'id="job-matching-form"' not in client.get("/").text
    assert (
        client.post("/job-match", json={"text": "Job skills " * 10}).status_code == 403
    )
    assert not models.mock_calls


def test_concurrent_first_job_requests_share_one_analyzer(site, monkeypatch):
    from threading import Barrier, BrokenBarrierError

    from app.modules import job_matching as jobs

    client, _, _ = site
    client.app.state.generation_limiter = GenerationLimiter(
        RateLimitConfig(burst_limit=2)
    )
    monkeypatch.setattr(routes, "analyze_job_match", jobs.analyze_job_match)
    monkeypatch.setattr(jobs, "_analyzer", None)
    start = Barrier(2)
    competing = Barrier(2)

    def provider(*args):
        # Hold construction open for a competing initializer, if any.
        try:
            competing.wait(timeout=1)
        except BrokenBarrierError:
            pass
        return Mock()

    factory = Mock(side_effect=provider)
    monkeypatch.setattr(jobs, "ModelProvider", factory)
    monkeypatch.setattr(jobs, "InputValidator", Mock())
    store = Mock()
    store.as_retriever.return_value.invoke.return_value = []
    manager = Mock()
    manager.return_value.get_vectorstore.return_value = store
    monkeypatch.setattr(jobs, "VectorStoreManager", manager)
    chain = Mock()
    chain.return_value.invoke.return_value = "Matched"
    monkeypatch.setattr(jobs, "create_stuff_documents_chain", chain)

    def submit(_):
        start.wait(timeout=5)
        return client.post("/job-match", json={"text": "Job responsibilities " * 5})

    with ThreadPoolExecutor(max_workers=2) as pool:
        responses = list(pool.map(submit, range(2)))
    assert [r.json()["analysis"] for r in responses] == ["Matched", "Matched"]
    factory.assert_called_once()
    chain.assert_called_once()


def test_quota_contract_includes_json_detail_and_retry_header(site):
    client, _, _ = site
    schema = client.get("/openapi.json").json()
    for path in ("/chat", "/summary", "/job-match", "/api/v1/messages"):
        response = schema["paths"][path]["post"]["responses"]["429"]
        assert response["headers"]["Retry-After"]["schema"]["minimum"] == 1
        body = response["content"]["application/json"]["schema"]
        model = schema["components"]["schemas"][body["$ref"].split("/")[-1]]
        assert "detail" in model["required"]
        assert model["properties"]["detail"]["type"] == "string"
