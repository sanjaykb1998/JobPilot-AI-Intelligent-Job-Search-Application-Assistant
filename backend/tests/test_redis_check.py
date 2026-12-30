import pytest

from jobpilot import redis_check


def test_redis_check_verifies_round_trip_without_logging_url(monkeypatch, capsys):
    class Client:
        def __init__(self):
            self.deleted = None
            self.closed = False

        async def ping(self):
            return True

        async def set(self, key, value, ex):
            assert value == "ok"
            assert ex == 10

        async def get(self, key):
            return b"ok"

        async def delete(self, key):
            self.deleted = key

        async def aclose(self):
            self.closed = True

    client = Client()
    monkeypatch.setattr(redis_check, "load_local_env", lambda: None)
    monkeypatch.setenv("REDIS_URL", "redis://private-host:6379/0")
    monkeypatch.setattr(
        redis_check.Redis, "from_url",
        lambda url, **kwargs: client,
    )
    import asyncio
    asyncio.run(redis_check.check())
    output = capsys.readouterr().out
    assert "verified" in output
    assert "private-host" not in output
    assert client.closed is True
    assert client.deleted is not None


def test_redis_check_requires_configuration(monkeypatch):
    monkeypatch.setattr(redis_check, "load_local_env", lambda: None)
    monkeypatch.delenv("REDIS_URL", raising=False)
    with pytest.raises(SystemExit, match="Set REDIS_URL"):
        import asyncio
        asyncio.run(redis_check.check())
