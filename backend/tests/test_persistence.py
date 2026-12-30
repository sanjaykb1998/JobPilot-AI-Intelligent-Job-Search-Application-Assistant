from fastapi.testclient import TestClient
from sqlalchemy import URL

from jobpilot.database import Base, configured_engine
from jobpilot.main import app


def test_saved_boards_survive_application_restart(tmp_path, monkeypatch):
    database_url = URL.create("sqlite", database=str(tmp_path / "test.db"))
    monkeypatch.setenv("DATABASE_URL", str(database_url))
    monkeypatch.setenv("JOBPILOT_JWT_SECRET", "test-secret-with-at-least-thirty-two-characters")
    engine = configured_engine()
    assert engine is not None
    Base.metadata.create_all(engine)
    engine.dispose()
    credentials = {"username": "alice", "password": "test-password-123"}
    with TestClient(app) as client:
        assert client.post("/api/auth/register", json=credentials).status_code == 201
        token = client.post("/api/auth/login", json=credentials).json()["access_token"]
        response = client.post("/api/boards", headers={"Authorization": f"Bearer {token}"}, json={
            "provider": "greenhouse", "company": "example",
        })
        assert response.status_code == 201
    with TestClient(app) as client:
        token = client.post("/api/auth/login", json=credentials).json()["access_token"]
        boards = client.get("/api/boards", headers={"Authorization": f"Bearer {token}"})
        assert [board["company"] for board in boards.json()] == ["example"]
