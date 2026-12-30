import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langsmith import Client, tracing_context
from sqlalchemy import URL

from jobpilot.database import Base, configured_engine
from jobpilot.main import app
from jobpilot import preparations


def test_unconsumed_preparation_stream_does_not_lock():
    async def verify():
        locks = {}
        request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(preparation_locks=locks)))
        response = await preparations.stream_preparation("preparation", "user", request, {}, "start", False)
        await response.body_iterator.aclose()
        assert not locks["preparation"].locked()

    asyncio.run(verify())


def test_interrupted_preparation_stream_releases_lock(monkeypatch):
    @asynccontextmanager
    async def fake_checkpoint():
        yield None

    class Graph:
        async def aget_state(self, config):
            return SimpleNamespace(values={}, tasks=[])

    async def verify():
        locks = {}
        database = SimpleNamespace(scalar=lambda query: "preparation")
        class SessionContext:
            def __enter__(self):
                return database

            def __exit__(self, *args):
                return False

        state = SimpleNamespace(
            preparation_locks=locks, session_factory=SessionContext, model_factory=lambda request: None,
        )
        request = SimpleNamespace(app=SimpleNamespace(state=state))
        monkeypatch.setattr(preparations, "checkpoint", fake_checkpoint)
        monkeypatch.setattr(preparations, "build_preparation_graph", lambda *args: Graph())
        response = await preparations.stream_preparation("preparation", "user", request, {}, "start", False)
        assert "event: progress" in await anext(response.body_iterator)
        with pytest.raises(HTTPException) as error:
            await preparations.stream_preparation("preparation", "user", request, {}, "start", False)
        assert error.value.status_code == 409
        await response.body_iterator.aclose()
        assert not locks["preparation"].locked()

    asyncio.run(verify())


def test_langsmith_summary_contains_only_allowlisted_inputs():
    client = Client(api_url="http://127.0.0.1:19876", api_key="test-key", auto_batch_tracing=False)
    with patch.object(Client, "create_run") as create, patch.object(Client, "update_run"):
        with tracing_context(enabled=True, client=client, parent=False, inherit_parent_tags_and_metadata=False):
            preparations.record_preparation_event("start", "awaiting_review", 1.0)
    assert create.call_args.kwargs["inputs"] == {
        "action": "start", "outcome": "awaiting_review", "duration_seconds": 1.0,
    }


def test_langsmith_summary_never_sends_unexpected_workflow_state(monkeypatch):
    @asynccontextmanager
    async def fake_checkpoint():
        yield None

    class Graph:
        def __init__(self):
            self.calls = 0

        async def aget_state(self, config):
            self.calls += 1
            return SimpleNamespace(values={} if self.calls == 1 else {"outcome": "private text"}, tasks=[])

        async def astream(self, *args, **kwargs):
            yield {"type": "updates", "data": {}}

    async def verify():
        class SessionContext:
            def __enter__(self):
                return SimpleNamespace(scalar=lambda query: "preparation")

            def __exit__(self, *args):
                return False

        recorded = []
        monkeypatch.setenv("JOBPILOT_LANGSMITH_METADATA", "true")
        monkeypatch.setenv("LANGSMITH_API_KEY", "synthetic-key")
        monkeypatch.setattr(preparations, "record_preparation_event", lambda *args: recorded.append(args))
        monkeypatch.setattr(preparations, "checkpoint", fake_checkpoint)
        monkeypatch.setattr(preparations, "build_preparation_graph", lambda *args: Graph())
        state = SimpleNamespace(
            preparation_locks={}, session_factory=SessionContext, model_factory=lambda request: None,
        )
        request = SimpleNamespace(app=SimpleNamespace(state=state))
        response = await preparations.stream_preparation("preparation", "user", request, {}, "start", True)
        async for _ in response.body_iterator:
            pass
        assert recorded[0][1] == "unexpected"

    asyncio.run(verify())


def register(client: TestClient, username: str) -> dict[str, str]:
    credentials = {"username": username, "password": "test-password-123"}
    assert client.post("/api/auth/register", json=credentials).status_code == 201
    token = client.post("/api/auth/login", json=credentials).json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def test_preparation_stream_pauses_and_resumes_after_restart(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", str(URL.create("sqlite", database=str(tmp_path / "workflow.db"))))
    monkeypatch.setenv("JOBPILOT_JWT_SECRET", "test-secret-with-at-least-thirty-two-characters")
    monkeypatch.delenv("JOBPILOT_LANGSMITH_METADATA", raising=False)
    recorded = []
    monkeypatch.setattr(preparations, "record_preparation_event", lambda *args: recorded.append(args))
    engine = configured_engine()
    assert engine is not None
    Base.metadata.create_all(engine)
    engine.dispose()
    credentials = {"username": "alice", "password": "test-password-123"}
    with TestClient(app) as client:
        app.state.model_factory = lambda request: model
        model = FakeListChatModel(responses=["Needs Python", "Evidence: Python", "Draft: Python developer", "VERDICT: PASS"])
        headers = register(client, "alice")
        bob = register(client, "bob")
        uploaded = client.post("/api/resume", headers=headers, files={
            "file": ("resume.txt", b"Python developer", "text/plain"),
        })
        assert uploaded.status_code == 200
        application = client.post("/api/applications", headers=headers, json={
            "provider": "lever", "company": "example", "external_id": "job-1",
            "title": "Engineer", "application_url": "https://example.com/apply",
        }).json()
        payload = {
            "application_id": application["id"], "job_description": "Python role",
            "consent_to_groq": True, "resume_hash": uploaded.json()["content_hash"],
        }
        assert client.post("/api/preparations", headers=headers, json={**payload, "consent_to_groq": False}).status_code == 400
        assert client.post("/api/preparations", headers=headers, json={**payload, "resume_hash": "0" * 64}).status_code == 409
        client.post("/api/resume", headers=headers, files={"file": ("resume.txt", b"Changed", "text/plain")})
        assert client.post("/api/preparations", headers=headers, json=payload).status_code == 409
        client.post("/api/resume", headers=headers, files={"file": ("resume.txt", b"Python developer", "text/plain")})
        assert client.post("/api/preparations", headers=headers, json={**payload, "trace_metadata": True}).status_code == 503
        preparation = client.post("/api/preparations", headers=headers, json=payload).json()
        preparation_id = preparation["id"]
        assert client.get(f"/api/preparations/{preparation_id}", headers=bob).status_code == 404
        response = client.post(f"/api/preparations/{preparation_id}/start", headers=headers)
        assert response.status_code == 200
        assert '"status": "awaiting_review"' in response.text
        assert "Draft: Python developer" in response.text
        assert '"review_verdict": "pass"' in response.text
        assert '"agent": "review_agent"' in response.text
        assert client.post(f"/api/preparations/{preparation_id}/decision", headers=bob, json={
            "approved": True, "draft": "Reviewed", "acknowledge_mock": True,
        }).status_code == 404
        assert recorded == []
        monkeypatch.setenv("JOBPILOT_LANGSMITH_METADATA", "true")
        monkeypatch.setenv("LANGSMITH_API_KEY", "test-key-not-sent")
        observed = client.post("/api/preparations", headers=headers, json={**payload, "trace_metadata": True}).json()
        observed_id = observed["id"]
        response = client.post(f"/api/preparations/{observed_id}/start", headers=headers)
        assert '"status": "awaiting_review"' in response.text
        assert len(recorded) == 1
        assert recorded[0][0:2] == ("start", "awaiting_review")
        assert isinstance(recorded[0][2], float)
        assert client.delete(f"/api/preparations/{observed_id}", headers=headers).status_code == 204
    with TestClient(app) as client:
        app.state.model_factory = lambda request: model
        token = client.post("/api/auth/login", json=credentials).json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}
        response = client.get(f"/api/preparations/{preparation_id}", headers=headers)
        assert response.json()["status"] == "awaiting_review"
        assert client.post(f"/api/preparations/{preparation_id}/decision", headers=headers, json={
            "approved": True, "draft": "Reviewed", "acknowledge_mock": False,
        }).status_code == 422
        response = client.post(f"/api/preparations/{preparation_id}/decision", headers=headers, json={
            "approved": True, "draft": "Reviewed", "acknowledge_mock": True,
        })
        assert '"status": "mock_submitted"' in response.text
        state = client.get(f"/api/preparations/{preparation_id}", headers=headers).json()
        assert state["draft"] == "Reviewed"
        assert state["status"] == "mock_submitted"
        repeated = client.post(f"/api/preparations/{preparation_id}/decision", headers=headers, json={
            "approved": True, "draft": "Different draft", "acknowledge_mock": True,
        })
        assert "This preparation is not awaiting review" in repeated.text
        assert client.get(f"/api/preparations/{preparation_id}", headers=headers).json()["draft"] == "Reviewed"
        assert client.get("/api/applications", headers=headers).json()[0]["status"] == "interested"
        assert client.delete("/api/resume", headers=headers).status_code == 409
        assert client.delete(f"/api/preparations/{preparation_id}", headers=headers).status_code == 204
        assert client.get(f"/api/preparations/{preparation_id}", headers=headers).status_code == 404
        assert client.delete("/api/resume", headers=headers).status_code == 204


def test_rejection_does_not_submit_or_change_tracked_status(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", str(URL.create("sqlite", database=str(tmp_path / "rejection.db"))))
    monkeypatch.setenv("JOBPILOT_JWT_SECRET", "test-secret-with-at-least-thirty-two-characters")
    engine = configured_engine()
    assert engine is not None
    Base.metadata.create_all(engine)
    engine.dispose()
    with TestClient(app) as client:
        app.state.model_factory = lambda request: FakeListChatModel(responses=["Requirements", "Analysis", "Draft", "VERDICT: PASS"])
        headers = register(client, "alice")
        resume = client.post("/api/resume", headers=headers, files={
            "file": ("resume.txt", b"Python developer", "text/plain"),
        }).json()
        application = client.post("/api/applications", headers=headers, json={
            "provider": "lever", "company": "example", "external_id": "job-1",
            "title": "Engineer", "application_url": "https://example.com/apply",
        }).json()
        preparation = client.post("/api/preparations", headers=headers, json={
            "application_id": application["id"], "job_description": "Python role",
            "consent_to_groq": True, "resume_hash": resume["content_hash"],
        }).json()
        url = f"/api/preparations/{preparation['id']}"
        assert '"status": "awaiting_review"' in client.post(f"{url}/start", headers=headers).text
        result = client.post(f"{url}/decision", headers=headers, json={"approved": False})
        assert '"status": "rejected"' in result.text
        assert client.get(url, headers=headers).json()["status"] == "rejected"
        assert client.get("/api/applications", headers=headers).json()[0]["status"] == "interested"
        repeated = client.post(f"{url}/decision", headers=headers, json={
            "approved": True, "draft": "Reviewed", "acknowledge_mock": True,
        })
        assert "This preparation is not awaiting review" in repeated.text
