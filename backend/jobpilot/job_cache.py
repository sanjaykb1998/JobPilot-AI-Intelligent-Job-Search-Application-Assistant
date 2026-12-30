import logging
import time

from pydantic import TypeAdapter, ValidationError
from redis.asyncio import Redis
from redis.exceptions import RedisError

from jobpilot.jobs import Job, JobSearch

logger = logging.getLogger(__name__)
job_list = TypeAdapter(list[Job])
CACHE_SECONDS = 120
MAX_CACHE_BYTES = 2_000_000
RETRY_AFTER_FAILURE_SECONDS = 60


class JobCache:
    def __init__(self, client: Redis):
        self.client = client
        self.paused_until = 0.0

    def _paused(self) -> bool:
        return time.monotonic() < self.paused_until

    def _pause(self) -> None:
        # An unreachable server costs a timeout per call; skip the cache for a while instead.
        self.paused_until = time.monotonic() + RETRY_AFTER_FAILURE_SECONDS

    @staticmethod
    def key(search: JobSearch) -> str:
        return f"jobpilot:public-jobs:v1:{search.provider}:{search.company}"

    async def get(self, search: JobSearch) -> list[Job] | None:
        if self._paused():
            return None
        try:
            data = await self.client.get(self.key(search))
            if data is None:
                return None
            if len(data) > MAX_CACHE_BYTES:
                raise ValueError("Cache entry exceeds size limit")
            jobs = job_list.validate_json(data)
            if any(job.provider != search.provider or job.company != search.company for job in jobs):
                raise ValueError("Cache entry does not match the requested board")
            return jobs
        except (RedisError, ValidationError, ValueError) as exc:
            logger.warning("Job cache read failed: %s", type(exc).__name__)
            if isinstance(exc, RedisError):
                self._pause()
            return None

    async def put(self, search: JobSearch, jobs: list[Job]) -> None:
        data = job_list.dump_json(jobs)
        if len(data) > MAX_CACHE_BYTES or self._paused():
            return
        try:
            await self.client.set(self.key(search), data, ex=CACHE_SECONDS)
        except RedisError as exc:
            logger.warning("Job cache write failed: %s", type(exc).__name__)
            self._pause()
