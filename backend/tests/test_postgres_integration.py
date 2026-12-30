import asyncio
import os
from contextlib import asynccontextmanager
from uuid import uuid4

import psycopg
import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg import sql
from psycopg.rows import dict_row
from sqlalchemy.engine import make_url

from jobpilot.database import Base, configured_engine
from jobpilot.main import app
from test_preparations import register


@pytest.mark.skipif(not os.environ.get("JOBPILOT_TEST_POSTGRES_URL"), reason="No dedicated PostgreSQL test database")
def test_postgres_chat_and_checkpoint_survive_restart(monkeypatch):
    database_url = os.environ["JOBPILOT_TEST_POSTGRES_URL"]
    if os.environ.get("JOBPILOT_TEST_PGLITE") == "true":
        @asynccontextmanager
        async def unprepared_connection(dsn):
            async with await psycopg.AsyncConnection.connect(
                dsn, autocommit=True, prepare_threshold=None, row_factory=dict_row,
            ) as connection:
                yield AsyncPostgresSaver(connection)

        monkeypatch.setattr(AsyncPostgresSaver, "from_conn_string", unprepared_connection)
    schema = f"jobpilot_test_{uuid4().hex}"
    with psycopg.connect(database_url, autocommit=True) as connection:
        connection.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
    try:
        url = make_url(database_url)
        url = url.set(query={**url.query, "options": f"-csearch_path={schema}"})
        monkeypatch.setenv("DATABASE_URL", url.render_as_string(hide_password=False))
        monkeypatch.setenv("JOBPILOT_JWT_SECRET", "test-secret-with-at-least-thirty-two-characters")
        engine = configured_engine()
        assert engine is not None
        Base.metadata.create_all(engine)
        engine.dispose()
        model = FakeListChatModel(responses=["Match", "Draft", "Chat answer"])
        with TestClient(app, backend_options={"loop_factory": asyncio.SelectorEventLoop}) as client:
            app.state.model_factory = lambda request: model
            headers = register(client, "alice")
            resume = client.post("/api/resume", headers=headers, files={
                "file": ("resume.txt", b"Python", "text/plain"),
            }).json()
            application = client.post("/api/applications", headers=headers, json={
                "provider": "lever", "company": "example", "external_id": "job-1",
                "title": "Engineer", "application_url": "https://example.com/apply",
            }).json()
            preparation = client.post("/api/preparations", headers=headers, json={
                "application_id": application["id"], "job_description": "Python",
                "consent_to_groq": True, "resume_hash": resume["content_hash"],
            }).json()
            preparation_id = preparation["id"]
            response = client.post(f"/api/preparations/{preparation_id}/start", headers=headers)
            assert '"status": "awaiting_review"' in response.text
            thread_id = client.post("/api/chats", headers=headers).json()["id"]
            chat_url = f"/api/chats/{thread_id}/messages"
            response = client.post(chat_url, headers=headers, json={"content": "Advice?", "consent_to_groq": True})
            assert "event: complete" in response.text
        with TestClient(app, backend_options={"loop_factory": asyncio.SelectorEventLoop}) as client:
            token = client.post("/api/auth/login", json={
                "username": "alice", "password": "test-password-123",
            }).json()["access_token"]
            headers = {"Authorization": f"Bearer {token}"}
            assert client.get(f"/api/preparations/{preparation_id}", headers=headers).json()["status"] == "awaiting_review"
            response = client.post(f"/api/preparations/{preparation_id}/decision", headers=headers, json={
                "approved": True, "draft": "Reviewed", "acknowledge_mock": True,
            })
            assert '"status": "mock_submitted"' in response.text
            assert len(client.get(f"/api/chats/{thread_id}/messages", headers=headers).json()) == 2
    finally:
        with psycopg.connect(database_url, autocommit=True) as connection:
            connection.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))
