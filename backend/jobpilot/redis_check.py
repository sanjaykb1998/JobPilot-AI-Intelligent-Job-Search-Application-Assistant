import asyncio
from uuid import uuid4

from redis.asyncio import Redis

from jobpilot.config import load_local_env, redis_url


async def check() -> None:
    load_local_env()
    url = redis_url()
    if not url:
        raise SystemExit("Set REDIS_URL, or REDIS_ENDPOINT with REDIS_PASSWORD, before checking Redis.")
    client = Redis.from_url(url, socket_connect_timeout=3, socket_timeout=3)
    key = f"jobpilot:health:{uuid4().hex}"
    try:
        pong = await client.ping()
        if not pong:
            raise RuntimeError("Redis did not acknowledge PING")
        await client.set(key, "ok", ex=10)
        if await client.get(key) != b"ok":
            raise RuntimeError("Redis could not round-trip a health value")
        print("Redis connection and short-lived write verified.")
    finally:
        await client.delete(key)
        await client.aclose()


def main() -> None:
    asyncio.run(check())


if __name__ == "__main__":
    main()
