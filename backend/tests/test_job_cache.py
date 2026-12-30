import asyncio
from unittest.mock import AsyncMock

import httpx
from fastapi.testclient import TestClient
from redis.exceptions import ConnectionError

from jobpilot.job_cache import CACHE_SECONDS, JobCache
from jobpilot.jobs import JobSearch
from jobpilot.main import app


def test_cache_shares_public_board_without_storing_search_terms(monkeypatch):
    monkeypatch.delenv("REDIS_URL", raising=False)
    entries = {}
    redis = AsyncMock()
    redis.get.side_effect = lambda key: entries.get(key)
    redis.set.side_effect = lambda key, value, ex: entries.update({key: value})
    calls = []

    def handle(request):
        calls.append(request)
        return httpx.Response(200, json={"jobs": [
            {"id": 1, "title": "Python Engineer", "location": {"name": "Remote"},
             "content": "Python", "absolute_url": "https://example.com/1"},
            {"id": 2, "title": "Designer", "location": {"name": "London"},
             "content": "Design", "absolute_url": "https://example.com/2"},
        ]})

    with TestClient(app) as client:
        old_client = app.state.http_client
        app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
        app.state.job_cache = JobCache(redis)
        try:
            first = client.post("/api/jobs/search", json={
                "provider": "greenhouse", "company": "example", "query": "python",
            })
            second = client.post("/api/jobs/search", json={
                "provider": "greenhouse", "company": "example", "query": "design",
            })
        finally:
            client.portal.call(app.state.http_client.aclose)
            app.state.http_client = old_client
    assert first.json()[0]["title"] == "Python Engineer"
    assert second.json()[0]["title"] == "Designer"
    assert len(calls) == 1
    assert list(entries) == ["jobpilot:public-jobs:v1:greenhouse:example"]
    assert redis.set.call_args.kwargs["ex"] == CACHE_SECONDS


def test_cache_failure_and_invalid_entry_are_treated_as_misses(caplog):
    async def verify():
        redis = AsyncMock()
        search = JobSearch(provider="lever", company="example")
        cache = JobCache(redis)
        redis.get.side_effect = ConnectionError("private connection detail")
        assert await cache.get(search) is None
        redis.get.side_effect = None
        redis.get.return_value = b"invalid"
        assert await cache.get(search) is None
        redis.set.side_effect = ConnectionError("private connection detail")
        await cache.put(search, [])

    asyncio.run(verify())
    assert "private connection detail" not in caplog.text


def test_unreachable_redis_is_skipped_until_the_pause_ends(monkeypatch):
    from jobpilot import job_cache

    async def verify():
        redis = AsyncMock()
        redis.get.side_effect = ConnectionError("unreachable")
        search = JobSearch(provider="lever", company="example")
        cache = JobCache(redis)
        assert await cache.get(search) is None
        assert await cache.get(search) is None
        await cache.put(search, [])
        assert redis.get.await_count == 1 and redis.set.await_count == 0
        monkeypatch.setattr(job_cache.time, "monotonic", lambda: cache.paused_until + 1)
        redis.get.side_effect = None
        redis.get.return_value = b"[]"
        assert await cache.get(search) == []

    asyncio.run(verify())
