import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2 import ONNXMiniLM_L6_V2
from sqlalchemy import URL

from jobpilot import main, semantic
from jobpilot.database import Base, configured_engine
from jobpilot.jobs import Job
from jobpilot.semantic import rank_jobs
from test_preparations import register


def job(external_id: str, title: str, description: str) -> Job:
    return Job(provider="lever", company="example", external_id=external_id, title=title, location="Remote",
               description=description, job_url=f"https://example.com/{external_id}",
               application_url=f"https://example.com/{external_id}")


@pytest.fixture
def embedded(tmp_path, monkeypatch):
    """Fake embedding model and a private index folder; returns every text that was embedded."""
    texts: list[str] = []

    def embeddings(self, input):
        texts.extend(input)
        return [
            np.array([1.0, 0.0], dtype=np.float32) if "python" in text.lower()
            else np.array([0.0, 1.0], dtype=np.float32)
            for text in input
        ]

    monkeypatch.setattr(ONNXMiniLM_L6_V2, "__call__", embeddings)
    monkeypatch.setenv("JOBPILOT_CHROMA_PATH", str(tmp_path / "chroma"))
    return texts


def test_chroma_ranks_jobs_using_resume_embeddings(embedded):
    jobs = [job("1", "Designer", "Illustration"), job("2", "Developer", "Python")]
    assert [item.external_id for item in rank_jobs(jobs, "Python developer")] == ["2", "1"]


def test_saved_index_embeds_only_new_or_changed_jobs_and_never_stores_resume(embedded):
    jobs = [job("1", "Designer", "Illustration"), job("2", "Developer", "Python")]
    rank_jobs(jobs, "Python developer")
    semantic._client.cache_clear()  # simulate a backend restart: reopen the index from disk
    embedded.clear()
    changed = [jobs[0], job("2", "Developer", "Python and SQL"), job("3", "Tester", "Manual testing")]
    assert [item.external_id for item in rank_jobs(changed, "Python developer")][0] == "2"
    assert sorted(embedded) == ["Developer\nPython and SQL", "Python developer", "Tester\nManual testing"]
    assert semantic.indexed_job_count() == 3
    saved = semantic._collection().get(include=["documents"])
    assert "Python developer" not in saved["documents"]


def test_jobs_that_left_the_board_are_removed_from_saved_index(embedded):
    jobs = [job("1", "Designer", "Illustration"), job("2", "Developer", "Python")]
    rank_jobs(jobs, "Python developer", {"lever:example:1", "lever:example:2"})
    # A keyword filter may rank only job 2 while job 1 is still on the board: it must be kept.
    rank_jobs(jobs[1:], "Python developer", {"lever:example:1", "lever:example:2"})
    assert semantic.indexed_job_count() == 2
    rank_jobs(jobs[1:], "Python developer", {"lever:example:2"})
    assert semantic._collection().get(include=[])["ids"] == ["lever:example:2"]

def test_semantic_search_requires_own_current_resume_and_explicit_consent(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", str(URL.create("sqlite", database=str(tmp_path / "semantic.db"))))
    monkeypatch.setenv("JOBPILOT_JWT_SECRET", "test-secret-with-at-least-thirty-two-characters")
    monkeypatch.setenv("JOBPILOT_SEMANTIC_MATCHING", "true")
    monkeypatch.delenv("REDIS_URL", raising=False)
    engine = configured_engine()
    assert engine is not None
    Base.metadata.create_all(engine)
    engine.dispose()
    observed = []
    monkeypatch.setattr(main, "rank_jobs", lambda jobs, resume, keys: observed.append((resume, keys)) or jobs[::-1])

    def handle(request):
        return httpx.Response(200, json={"jobs": [
            {"id": 1, "title": "Engineer", "location": {"name": "Remote"},
             "content": "Python", "absolute_url": "https://example.com/1"},
            {"id": 2, "title": "Developer", "location": {"name": "Remote"},
             "content": "Java", "absolute_url": "https://example.com/2"},
        ]})

    with TestClient(main.app) as client:
        old_client = main.app.state.http_client
        main.app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
        try:
            alice = register(client, "alice")
            bob = register(client, "bob")
            uploaded = client.post("/api/resume", headers=alice, files={
                "file": ("resume.txt", b"Python developer", "text/plain"),
            }).json()
            payload = {
                "provider": "greenhouse", "company": "example",
                "resume_hash": uploaded["content_hash"], "consent_to_local_matching": True,
            }
            url = "/api/jobs/semantic-search"
            assert client.post(url, json=payload).status_code == 401
            assert client.post(url, headers=bob, json=payload).status_code == 400
            assert client.post(url, headers=alice, json={**payload, "consent_to_local_matching": False}).status_code == 400
            assert client.post(url, headers=alice, json={**payload, "resume_hash": "0" * 64}).status_code == 409
            assert observed == []
            response = client.post(url, headers=alice, json=payload)
            assert response.status_code == 200
            assert [job["external_id"] for job in response.json()] == ["2", "1"]
            assert observed == [("Python developer", {"greenhouse:example:1", "greenhouse:example:2"})]
            monkeypatch.setenv("JOBPILOT_SEMANTIC_MATCHING", "false")
            assert client.post(url, headers=alice, json=payload).status_code == 503
        finally:
            client.portal.call(main.app.state.http_client.aclose)
            main.app.state.http_client = old_client


def test_semantic_search_rejects_too_many_candidates(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", str(URL.create("sqlite", database=str(tmp_path / "limit.db"))))
    monkeypatch.setenv("JOBPILOT_JWT_SECRET", "test-secret-with-at-least-thirty-two-characters")
    monkeypatch.setenv("JOBPILOT_SEMANTIC_MATCHING", "true")
    monkeypatch.delenv("REDIS_URL", raising=False)
    engine = configured_engine()
    assert engine is not None
    Base.metadata.create_all(engine)
    engine.dispose()

    def handle(request):
        return httpx.Response(200, json={"jobs": [
            {"id": i, "title": "Engineer", "location": {"name": "Remote"},
             "content": "Python", "absolute_url": "https://example.com/job"}
            for i in range(main.MAX_SEMANTIC_JOBS + 1)
        ]})

    with TestClient(main.app) as client:
        old_client = main.app.state.http_client
        main.app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
        try:
            headers = register(client, "alice")
            resume = client.post("/api/resume", headers=headers, files={
                "file": ("resume.txt", b"Python", "text/plain"),
            }).json()
            response = client.post("/api/jobs/semantic-search", headers=headers, json={
                "provider": "greenhouse", "company": "example", "resume_hash": resume["content_hash"],
                "consent_to_local_matching": True,
            })
            assert response.status_code == 400
            assert "Too many jobs" in response.json()["detail"]
        finally:
            client.portal.call(main.app.state.http_client.aclose)
            main.app.state.http_client = old_client
