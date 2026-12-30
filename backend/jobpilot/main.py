import logging
import os
import ssl
from contextlib import asynccontextmanager
from collections.abc import AsyncIterator

import chromadb.errors
import httpx
import truststore
from fastapi import Depends, FastAPI, HTTPException, Path, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from redis.asyncio import Redis
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from jobpilot.accounts import router as accounts_router
from jobpilot.adzuna import configured as adzuna_configured, search_adzuna
from jobpilot.applications import router as applications_router
from jobpilot.chat import router as chat_router
from jobpilot.config import redis_url
from jobpilot.database import configured_engine, get_session
from jobpilot.job_cache import JobCache
from jobpilot.jobs import Job, JobSearch, QuestionPreview, fetch_jobs, filter_jobs, greenhouse_application_questions
from jobpilot.models import Resume, User
from jobpilot.preparations import create_model, router as preparations_router
from jobpilot.resumes import resume_digest, router as resumes_router
from jobpilot.security import current_user
from jobpilot.semantic import MAX_SEMANTIC_JOBS, indexed_job_count, job_key, rank_jobs

logger = logging.getLogger(__name__)


class SemanticJobSearch(JobSearch):
    resume_hash: str = Field(min_length=64, max_length=64, pattern=r"^[a-f0-9]{64}$")
    consent_to_local_matching: bool


class AdzunaSearch(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    query: str = Field(default="", max_length=200)
    location: str = Field(default="", max_length=200)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    tls_context = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    engine = configured_engine()
    app.state.session_factory = sessionmaker(engine) if engine else None
    app.state.preparation_locks = {}
    app.state.chat_locks = {}
    app.state.model_factory = create_model
    url = redis_url()
    redis_client = Redis.from_url(url, socket_connect_timeout=1, socket_timeout=1) if url else None
    app.state.job_cache = JobCache(redis_client) if redis_client else None
    try:
        async with httpx.AsyncClient(timeout=20.0, verify=tls_context) as client:
            app.state.http_client = client
            yield
    finally:
        if redis_client is not None:
            await redis_client.aclose()
        if engine is not None:
            engine.dispose()


app = FastAPI(title="JobPilot API", lifespan=lifespan)
app.include_router(accounts_router)
app.include_router(applications_router)
app.include_router(resumes_router)
app.include_router(preparations_router)
app.include_router(chat_router)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


async def board_jobs(search: JobSearch, request: Request) -> list[Job]:
    """Every job on the board, from the cache when possible, before keyword filtering."""
    try:
        cache = request.app.state.job_cache
        jobs = await cache.get(search) if cache else None
        if jobs is None:
            jobs = await fetch_jobs(request.app.state.http_client, search)
            if cache:
                await cache.put(search, jobs)
        return jobs
    except httpx.TimeoutException as exc:
        logger.warning("Job provider timed out: %s", search.provider)
        raise HTTPException(status_code=504, detail="Job provider timed out") from exc
    except httpx.HTTPStatusError as exc:
        logger.warning("Job provider returned HTTP %s", exc.response.status_code)
        if exc.response.status_code == 404:
            raise HTTPException(status_code=404, detail="Company board not found") from exc
        raise HTTPException(status_code=502, detail="Job provider request failed") from exc
    except httpx.RequestError as exc:
        logger.warning("Job provider connection failed: %s", search.provider)
        raise HTTPException(status_code=502, detail="Could not reach job provider") from exc
    except (ValueError, KeyError, TypeError, ValidationError) as exc:
        logger.warning("Job provider returned invalid or incomplete data: %s", search.provider)
        raise HTTPException(status_code=502, detail="Invalid or incomplete data from job provider") from exc


@app.post("/api/jobs/search", response_model=list[Job])
async def find_jobs(search: JobSearch, request: Request) -> list[Job]:
    return filter_jobs(await board_jobs(search, request), search)


@app.get("/api/jobs/sources")
def job_sources() -> dict[str, bool]:
    return {"adzuna": adzuna_configured()}


@app.post("/api/jobs/adzuna-search", response_model=list[Job])
async def adzuna_search(search: AdzunaSearch, request: Request, user: User = Depends(current_user)) -> list[Job]:
    if not adzuna_configured():
        raise HTTPException(status_code=503, detail="Adzuna is not configured; set ADZUNA_APP_ID and ADZUNA_APP_KEY")
    if not search.query and not search.location:
        raise HTTPException(status_code=400, detail="Enter a keyword or a location")
    try:
        return await search_adzuna(request.app.state.http_client, search.query, search.location)
    except httpx.TimeoutException as exc:
        raise HTTPException(status_code=504, detail="Adzuna timed out") from exc
    except httpx.HTTPStatusError as exc:
        logger.warning("Adzuna returned HTTP %s", exc.response.status_code)
        if exc.response.status_code in {401, 403}:
            raise HTTPException(status_code=502, detail="Adzuna rejected the API id or key") from exc
        if exc.response.status_code == 429:
            raise HTTPException(status_code=502, detail="Adzuna rate limit reached; try again later") from exc
        raise HTTPException(status_code=502, detail="Adzuna request failed") from exc
    except httpx.RequestError as exc:
        raise HTTPException(status_code=502, detail="Could not reach Adzuna") from exc
    except (ValueError, KeyError, TypeError, ValidationError) as exc:
        logger.warning("Adzuna returned invalid data: %s", type(exc).__name__)
        raise HTTPException(status_code=502, detail="Invalid data from Adzuna") from exc


def semantic_enabled() -> bool:
    return os.environ.get("JOBPILOT_SEMANTIC_MATCHING", "").lower() == "true"


@app.get("/api/jobs/semantic-index")
def semantic_index() -> dict[str, bool | int]:
    if not semantic_enabled():
        return {"enabled": False, "indexed_jobs": 0}
    try:
        return {"enabled": True, "indexed_jobs": indexed_job_count()}
    except (chromadb.errors.ChromaError, OSError, RuntimeError, ValueError) as exc:
        logger.warning("Semantic index is unavailable: %s", type(exc).__name__)
        raise HTTPException(status_code=503, detail="Semantic index is unavailable") from exc


@app.post("/api/jobs/semantic-search", response_model=list[Job])
async def semantic_search(
    search: SemanticJobSearch, request: Request, user: User = Depends(current_user),
    session: Session = Depends(get_session),
) -> list[Job]:
    if not semantic_enabled():
        raise HTTPException(status_code=503, detail="Local semantic matching is not enabled")
    if not search.consent_to_local_matching:
        raise HTTPException(status_code=400, detail="Consent to local resume matching is required")
    resume = session.scalar(select(Resume).where(Resume.user_id == user.id))
    if resume is None:
        raise HTTPException(status_code=400, detail="Upload a resume first")
    if resume_digest(resume.text) != search.resume_hash:
        raise HTTPException(status_code=409, detail="Resume changed; refresh it and give consent again")
    resume_text = resume.text
    session.close()
    everything = await board_jobs(search, request)
    jobs = filter_jobs(everything, search)
    if len(jobs) > MAX_SEMANTIC_JOBS:
        raise HTTPException(status_code=400, detail="Too many jobs to rank; narrow your keyword or location")
    try:
        return await run_in_threadpool(rank_jobs, jobs, resume_text, {job_key(job) for job in everything})
    except (httpx.HTTPError, chromadb.errors.ChromaError, OSError, RuntimeError, ValueError) as exc:
        logger.warning("Semantic matching failed: %s", type(exc).__name__)
        raise HTTPException(status_code=503, detail="Local semantic matching failed; check model setup") from exc


@app.get("/api/jobs/greenhouse/{company}/{job_id}/questions", response_model=QuestionPreview)
async def application_questions(
    request: Request,
    company: str = Path(min_length=1, max_length=100, pattern=r"^[A-Za-z0-9_-]+$"),
    job_id: str = Path(min_length=1, max_length=20, pattern=r"^[0-9]+$"),
) -> QuestionPreview:
    try:
        return await greenhouse_application_questions(request.app.state.http_client, company, job_id)
    except httpx.TimeoutException as exc:
        logger.warning("Greenhouse questions request timed out")
        raise HTTPException(status_code=504, detail="Job provider timed out") from exc
    except httpx.HTTPStatusError as exc:
        logger.warning("Greenhouse questions returned HTTP %s", exc.response.status_code)
        if exc.response.status_code == 404:
            raise HTTPException(status_code=404, detail="Job not found") from exc
        raise HTTPException(status_code=502, detail="Job provider request failed") from exc
    except httpx.RequestError as exc:
        logger.warning("Greenhouse questions connection failed")
        raise HTTPException(status_code=502, detail="Could not reach job provider") from exc
    except (ValueError, KeyError, TypeError, ValidationError) as exc:
        logger.warning("Greenhouse questions response was invalid")
        raise HTTPException(status_code=502, detail="Invalid job questions from provider") from exc
