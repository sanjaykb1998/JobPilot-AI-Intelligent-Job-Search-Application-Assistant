import pytest
from datetime import datetime, timedelta, timezone
from docx import Document
from fastapi.testclient import TestClient
from io import BytesIO
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from unittest.mock import patch

from jobpilot.database import Base, get_session
from jobpilot.main import app


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("JOBPILOT_JWT_SECRET", "test-secret-with-at-least-thirty-two-characters")
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(engine)

    def test_session():
        with factory() as session:
            yield session

    app.dependency_overrides[get_session] = test_session
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()
    engine.dispose()


def register_and_login(client: TestClient, username: str) -> str:
    credentials = {"username": username, "password": "test-password-123"}
    assert client.post("/api/auth/register", json=credentials).status_code == 201
    response = client.post("/api/auth/login", json=credentials)
    assert response.status_code == 200
    return response.json()["access_token"]


def test_registration_login_and_me(client):
    token = register_and_login(client, "Alice")
    result = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert result.status_code == 200
    assert result.json()["username"] == "alice"


def test_rejects_bad_credentials_and_missing_token(client):
    register_and_login(client, "alice")
    assert client.post("/api/auth/login", json={
        "username": "alice", "password": "incorrect",
    }).status_code == 401
    assert client.get("/api/boards").status_code == 401


def test_logout_revokes_all_user_tokens_but_not_other_users(client):
    with patch("jobpilot.security.datetime") as clock:
        clock.now.return_value = datetime.now(timezone.utc) - timedelta(seconds=5)
        alice = register_and_login(client, "alice")
    bob = register_and_login(client, "bob")
    second = client.post("/api/auth/login", json={
        "username": "alice", "password": "test-password-123",
    }).json()["access_token"]
    alice_header = {"Authorization": f"Bearer {alice}"}
    assert alice != second
    assert client.get("/api/auth/me", headers=alice_header).status_code == 200
    assert client.get("/api/auth/me", headers={"Authorization": f"Bearer {second}"}).status_code == 200
    assert client.post("/api/auth/logout", headers=alice_header).status_code == 204
    assert client.get("/api/auth/me", headers=alice_header).status_code == 401
    assert client.get("/api/auth/me", headers={"Authorization": f"Bearer {second}"}).status_code == 401
    assert client.get("/api/auth/me", headers={"Authorization": f"Bearer {bob}"}).status_code == 200
    new_token = client.post("/api/auth/login", json={
        "username": "alice", "password": "test-password-123",
    }).json()["access_token"]
    assert client.get("/api/auth/me", headers={"Authorization": f"Bearer {new_token}"}).status_code == 200


def test_boards_are_owned_and_cannot_be_deleted_by_other_users(client):
    alice = register_and_login(client, "alice")
    bob = register_and_login(client, "bob")
    alice_header = {"Authorization": f"Bearer {alice}"}
    bob_header = {"Authorization": f"Bearer {bob}"}
    created = client.post("/api/boards", headers=alice_header, json={
        "provider": "greenhouse", "company": "Example",
    })
    assert created.status_code == 201
    board_id = created.json()["id"]
    assert client.get("/api/boards", headers=bob_header).json() == []
    assert client.delete(f"/api/boards/{board_id}", headers=bob_header).status_code == 404
    assert len(client.get("/api/boards", headers=alice_header).json()) == 1
    assert client.delete(f"/api/boards/{board_id}", headers=alice_header).status_code == 204


def test_duplicate_boards_and_users_are_rejected(client):
    token = register_and_login(client, "alice")
    assert client.post("/api/auth/register", json={
        "username": "ALICE", "password": "test-password-123",
    }).status_code == 409
    headers = {"Authorization": f"Bearer {token}"}
    board = {"provider": "lever", "company": "Example"}
    assert client.post("/api/boards", headers=headers, json=board).status_code == 201
    assert client.post("/api/boards", headers=headers, json=board).status_code == 409


def test_application_tracking_requires_confirmation_and_is_user_scoped(client):
    alice = register_and_login(client, "alice")
    bob = register_and_login(client, "bob")
    alice_header = {"Authorization": f"Bearer {alice}"}
    bob_header = {"Authorization": f"Bearer {bob}"}
    job = {
        "provider": "lever", "company": "example", "external_id": "job-1",
        "title": "Engineer", "application_url": "https://example.com/apply",
    }
    response = client.post("/api/applications", headers=alice_header, json=job)
    assert response.status_code == 201
    application_id = response.json()["id"]
    assert response.json()["status"] == "interested"
    assert client.post("/api/applications", headers=alice_header, json=job).status_code == 409
    assert client.get("/api/applications", headers=bob_header).json() == []
    assert client.put(f"/api/applications/{application_id}", headers=bob_header, json={
        "status": "preparing",
    }).status_code == 404
    assert client.put(f"/api/applications/{application_id}", headers=alice_header, json={
        "status": "applied",
    }).status_code == 400
    response = client.put(f"/api/applications/{application_id}", headers=alice_header, json={
        "status": "applied", "confirm_applied": True,
    })
    assert response.status_code == 200
    assert response.json()["status"] == "applied"


def test_resume_upload_replacement_and_isolation(client):
    alice = register_and_login(client, "alice")
    bob = register_and_login(client, "bob")
    alice_header = {"Authorization": f"Bearer {alice}"}
    bob_header = {"Authorization": f"Bearer {bob}"}
    uploaded = client.post("/api/resume", headers=alice_header, files={
        "file": ("resume.txt", b"Python and C# experience", "text/plain"),
    })
    assert uploaded.status_code == 200
    assert uploaded.json()["text"] == "Python and C# experience"
    assert client.get("/api/resume", headers=bob_header).status_code == 404
    assert client.delete("/api/resume", headers=bob_header).status_code == 404
    replaced = client.post("/api/resume", headers=alice_header, files={
        "file": ("new.txt", b"Updated profile", "text/plain"),
    })
    assert replaced.json()["text"] == "Updated profile"
    assert client.delete("/api/resume", headers=alice_header).status_code == 204
    assert client.get("/api/resume", headers=alice_header).status_code == 404


def test_resume_rejects_unsupported_and_empty_files(client):
    token = register_and_login(client, "alice")
    headers = {"Authorization": f"Bearer {token}"}
    assert client.post("/api/resume", headers=headers, files={
        "file": ("resume.exe", b"content", "application/octet-stream"),
    }).status_code == 400
    assert client.post("/api/resume", headers=headers, files={
        "file": ("resume.txt", b"  ", "text/plain"),
    }).status_code == 400


def test_docx_resume_extracts_text(client):
    token = register_and_login(client, "alice")
    document = Document()
    document.add_paragraph("Python developer")
    stream = BytesIO()
    document.save(stream)
    response = client.post("/api/resume", headers={"Authorization": f"Bearer {token}"}, files={
        "file": ("resume.docx", stream.getvalue(), "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
    })
    assert response.status_code == 200
    assert response.json()["text"] == "Python developer"


def test_registration_can_be_locked_behind_an_invite_code(client, monkeypatch):
    monkeypatch.setenv("JOBPILOT_REGISTRATION_CODE", "let-me-in")
    credentials = {"username": "alice", "password": "test-password-123"}
    assert client.post("/api/auth/register", json=credentials).status_code == 403
    assert client.post("/api/auth/register", json={**credentials, "invite_code": "wrong"}).status_code == 403
    assert client.post("/api/auth/register", json={**credentials, "invite_code": "let-me-in"}).status_code == 201
    assert client.post("/api/auth/login", json=credentials).status_code == 200
