from fastapi.testclient import TestClient
from langchain_core.messages import AIMessageChunk
from langsmith import get_tracing_context
from sqlalchemy import URL

from jobpilot.database import Base, configured_engine
from jobpilot.main import app
from jobpilot import chat
from test_preparations import register


class ChatModel:
    def __init__(self):
        self.calls = []
        self.fail = False
        self.tracing_enabled = []

    async def astream(self, messages):
        self.calls.append(messages)
        self.tracing_enabled.append(get_tracing_context()["enabled"])
        if self.fail:
            raise ValueError("Synthetic failure")
        yield AIMessageChunk(content="Helpful ")
        yield AIMessageChunk(content="answer")


def test_unconsumed_chat_stream_does_not_lock(monkeypatch):
    async def verify():
        locks = {}
        request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(chat_locks=locks)))
        session = Mock()
        monkeypatch.setattr(chat, "owned_thread", lambda *args: None)
        response = await chat.send_message(
            "thread", chat.SendMessage(content="Hello", consent_to_groq=True),
            request, SimpleNamespace(id="user"), session,
        )
        await response.body_iterator.aclose()
        assert not locks["thread"].locked()

    asyncio.run(verify())


def test_interrupted_chat_unlocks_without_saving_a_partial_turn(monkeypatch):
    async def verify():
        locks = {}
        database = Mock()
        database.scalars.return_value = []
        context = MagicMock()
        context.__enter__.return_value = database
        context.__exit__.return_value = False
        model = ChatModel()
        state = SimpleNamespace(chat_locks=locks, session_factory=lambda: context, model_factory=lambda request: model)
        request = SimpleNamespace(app=SimpleNamespace(state=state))
        monkeypatch.setattr(chat, "owned_thread", lambda *args: None)
        body = chat.SendMessage(content="Hello", consent_to_groq=True)
        user = SimpleNamespace(id="user")
        response = await chat.send_message("thread", body, request, user, Mock())
        assert "event: token" in await anext(response.body_iterator)
        with pytest.raises(HTTPException) as error:
            await chat.send_message("thread", body, request, user, Mock())
        assert error.value.status_code == 409
        await response.body_iterator.aclose()
        assert not locks["thread"].locked()
        database.add_all.assert_not_called()

    asyncio.run(verify())


def test_chat_is_owned_persistent_and_requires_consent(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", str(URL.create("sqlite", database=str(tmp_path / "chat.db"))))
    monkeypatch.setenv("JOBPILOT_JWT_SECRET", "test-secret-with-at-least-thirty-two-characters")
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    engine = configured_engine()
    assert engine is not None
    Base.metadata.create_all(engine)
    engine.dispose()
    model = ChatModel()
    with TestClient(app) as client:
        app.state.model_factory = lambda request: model
        alice = register(client, "alice")
        bob = register(client, "bob")
        thread = client.post("/api/chats", headers=alice).json()
        thread_id = thread["id"]
        url = f"/api/chats/{thread_id}/messages"
        assert client.get(url, headers=bob).status_code == 404
        assert client.delete(f"/api/chats/{thread_id}", headers=bob).status_code == 404
        assert client.post(url, headers=alice, json={"content": "Hello", "consent_to_groq": False}).status_code == 400
        assert client.post(url, headers=alice, json={
            "content": "Hello", "consent_to_groq": True, "include_resume": True,
        }).status_code == 400
        response = client.post(url, headers=alice, json={"content": "Hello", "consent_to_groq": True})
        assert 'event: token' in response.text
        assert 'event: complete' in response.text
        assert model.tracing_enabled == [False]
        messages = client.get(url, headers=alice).json()
        assert [(item["role"], item["content"]) for item in messages] == [
            ("user", "Hello"), ("assistant", "Helpful answer"),
        ]
        model.fail = True
        response = client.post(url, headers=alice, json={"content": "Retry later", "consent_to_groq": True})
        assert "event: error" in response.text
        assert len(client.get(url, headers=alice).json()) == 2
        model.fail = False
        response = client.post(url, headers=alice, json={"content": "Follow up", "consent_to_groq": True})
        assert "event: complete" in response.text
        assert [message.content for message in model.calls[-1][1:]] == [
            "Hello", "Helpful answer", "Follow up",
        ]
        uploaded = client.post("/api/resume", headers=alice, files={
            "file": ("resume.txt", b"Python experience", "text/plain"),
        })
        assert uploaded.status_code == 200
        response = client.post(url, headers=alice, json={"content": "No resume", "consent_to_groq": True})
        assert "event: complete" in response.text
        assert all("Python experience" not in message.content for message in model.calls[-1])
        bob_thread = client.post("/api/chats", headers=bob).json()["id"]
        assert client.post(f"/api/chats/{bob_thread}/messages", headers=bob, json={
            "content": "Hello", "consent_to_groq": True, "include_resume": True,
        }).status_code == 400
        assert client.post(url, headers=alice, json={
            "content": "Use my resume", "consent_to_groq": True, "include_resume": True,
        }).status_code == 400
        assert client.post(url, headers=alice, json={
            "content": "Use my resume", "consent_to_groq": True, "include_resume": True,
            "resume_hash": "0" * 64,
        }).status_code == 409
        response = client.post(url, headers=alice, json={
            "content": "Use my resume", "consent_to_groq": True, "include_resume": True,
            "resume_hash": uploaded.json()["content_hash"],
        })
        assert "event: complete" in response.text
        assert "Python experience" in model.calls[-1][1].content
    with TestClient(app) as client:
        token = client.post("/api/auth/login", json={"username": "alice", "password": "test-password-123"}).json()["access_token"]
        alice = {"Authorization": f"Bearer {token}"}
        assert len(client.get(f"/api/chats/{thread_id}/messages", headers=alice).json()) == 8
        assert client.delete(f"/api/chats/{thread_id}", headers=alice).status_code == 204
        assert client.get(f"/api/chats/{thread_id}/messages", headers=alice).status_code == 404

class ToolModel:
    """Asks for a lookup on every call while `lookups` remain, then answers."""

    def __init__(self, lookups: int):
        self.lookups = lookups
        self.calls = []
        self.bound = []

    def bind_tools(self, tools):
        self.bound.append([tool["function"]["name"] for tool in tools])
        return self

    async def astream(self, messages):
        self.calls.append(list(messages))
        if self.lookups:
            self.lookups -= 1
            yield AIMessageChunk(content="", tool_call_chunks=[
                {"name": "list_tracked_jobs", "args": "{}", "id": f"call-{len(self.calls)}", "index": 0},
            ])
        else:
            yield AIMessageChunk(content="You track one job.")


def test_chat_lookups_are_opt_in_and_limited_to_the_users_own_jobs(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", str(URL.create("sqlite", database=str(tmp_path / "tools.db"))))
    monkeypatch.setenv("JOBPILOT_JWT_SECRET", "test-secret-with-at-least-thirty-two-characters")
    monkeypatch.delenv("ADZUNA_APP_ID", raising=False)
    engine = configured_engine()
    Base.metadata.create_all(engine)
    engine.dispose()
    with TestClient(app) as client:
        alice = register(client, "alice")
        bob = register(client, "bob")
        for headers, title in ((alice, "Alice Backend Role"), (bob, "Bob Secret Role")):
            assert client.post("/api/applications", headers=headers, json={
                "provider": "lever", "company": "example", "external_id": title, "title": title,
                "application_url": "https://example.com/apply",
            }).status_code == 201
        url = f"/api/chats/{client.post('/api/chats', headers=alice).json()['id']}/messages"

        model = ToolModel(lookups=1)
        app.state.model_factory = lambda request: model
        response = client.post(url, headers=alice, json={"content": "No lookups", "consent_to_groq": True})
        assert "event: error" in response.text  # the model wanted a tool, but none was offered or run
        assert model.bound == []

        model = ToolModel(lookups=1)
        response = client.post(url, headers=alice, json={
            "content": "What am I tracking?", "consent_to_groq": True, "allow_lookups": True,
        })
        assert "Looking up your tracked jobs." in response.text and "event: complete" in response.text
        assert model.bound[0] == ["list_tracked_jobs", "list_preparations"]
        tool_result = model.calls[1][-1].content
        assert "Alice Backend Role" in tool_result and "Bob Secret Role" not in tool_result
        assert client.get(url, headers=alice).json()[-1]["content"] == "You track one job."

        model = ToolModel(lookups=100)
        response = client.post(url, headers=alice, json={
            "content": "Loop forever", "consent_to_groq": True, "allow_lookups": True,
        })
        assert "event: error" in response.text
        assert len(model.calls) == chat.MAX_TOOL_ROUNDS + 1
import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
from fastapi import HTTPException
