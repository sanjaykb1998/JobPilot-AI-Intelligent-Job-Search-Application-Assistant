import os
from pathlib import Path
from urllib.parse import quote

from dotenv import load_dotenv

LOCAL_ENV_PATH = Path(__file__).with_name(".env")


def load_local_env(path: Path = LOCAL_ENV_PATH) -> None:
    load_dotenv(dotenv_path=path, override=False)


def redis_url() -> str | None:
    """REDIS_URL if set; otherwise built from REDIS_ENDPOINT (host:port), REDIS_USER and REDIS_PASSWORD."""
    url = os.environ.get("REDIS_URL", "").strip()
    if url:
        return url
    endpoint = os.environ.get("REDIS_ENDPOINT", "").strip()
    if not endpoint:
        return None
    user = quote(os.environ.get("REDIS_USER", "").strip() or "default", safe="")
    password = quote(os.environ.get("REDIS_PASSWORD", "").strip(), safe="")
    scheme = "rediss" if os.environ.get("REDIS_TLS", "").strip().lower() == "true" else "redis"
    return f"{scheme}://{user}:{password}@{endpoint}/0"
