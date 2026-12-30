import os
import sqlite3

from sqlalchemy import URL

from jobpilot import init_db
from jobpilot.config import load_local_env


def test_local_env_loads_missing_values_without_overriding_environment(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("JOBPILOT_TEST_EXISTING=file-value\nJOBPILOT_TEST_NEW=file-value\n", encoding="utf-8")
    monkeypatch.setenv("JOBPILOT_TEST_EXISTING", "environment-value")
    monkeypatch.delenv("JOBPILOT_TEST_NEW", raising=False)
    try:
        load_local_env(env_file)
        assert os.environ["JOBPILOT_TEST_EXISTING"] == "environment-value"
        assert os.environ["JOBPILOT_TEST_NEW"] == "file-value"
    finally:
        os.environ.pop("JOBPILOT_TEST_NEW", None)


def test_init_db_reads_local_env_before_selecting_database(tmp_path, monkeypatch):
    database = tmp_path / "test.db"
    env_file = tmp_path / ".env"
    env_file.write_text(
        f"DATABASE_URL={URL.create('sqlite', database=str(database))}\n", encoding="utf-8",
    )
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setattr(init_db, "load_local_env", lambda: load_local_env(env_file))
    try:
        init_db.main()
    finally:
        os.environ.pop("DATABASE_URL", None)
    with sqlite3.connect(database) as connection:
        assert connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='users'",
        ).fetchone() is not None


def test_redis_url_prefers_full_url_and_otherwise_builds_from_endpoint(monkeypatch):
    from jobpilot.config import redis_url
    for name in ("REDIS_URL", "REDIS_ENDPOINT", "REDIS_USER", "REDIS_PASSWORD", "REDIS_TLS"):
        monkeypatch.delenv(name, raising=False)
    assert redis_url() is None
    monkeypatch.setenv("REDIS_ENDPOINT", "cache.example.com:16953")
    monkeypatch.setenv("REDIS_PASSWORD", "p@ss/word")
    assert redis_url() == "redis://default:p%40ss%2Fword@cache.example.com:16953/0"
    monkeypatch.setenv("REDIS_USER", "app")
    monkeypatch.setenv("REDIS_TLS", "true")
    assert redis_url() == "rediss://app:p%40ss%2Fword@cache.example.com:16953/0"
    monkeypatch.setenv("REDIS_URL", "redis://127.0.0.1:6379/0")
    assert redis_url() == "redis://127.0.0.1:6379/0"
