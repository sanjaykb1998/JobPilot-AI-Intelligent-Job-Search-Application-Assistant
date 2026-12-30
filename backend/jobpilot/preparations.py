import asyncio
import json
import logging
import os
import sqlite3
import sys
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Annotated

import httpx
import psycopg
from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from fastapi.responses import StreamingResponse
from groq import APIError, RateLimitError
from langchain_groq import ChatGroq
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command
from langsmith import traceable, tracing_context
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy import select
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

from jobpilot.database import get_session
from jobpilot.models import Application, Preparation, Resume, User
from jobpilot.resumes import resume_digest
from jobpilot.security import current_user
from jobpilot.workflow import AGENTS, build_preparation_graph

router = APIRouter(prefix="/api/preparations", tags=["preparations"])
logger = logging.getLogger(__name__)
DbSession = Annotated[Session, Depends(get_session)]
AuthenticatedUser = Annotated[User, Depends(current_user)]


class PreparationCreate(BaseModel):
    application_id: str = Field(min_length=1, max_length=36)
    job_description: str = Field(min_length=1, max_length=30_000)
    consent_to_groq: bool
    trace_metadata: bool = False
    resume_hash: str = Field(min_length=64, max_length=64, pattern=r"^[a-f0-9]{64}$")


class PreparationResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    application_id: str
    created_at: datetime


class Decision(BaseModel):
    approved: bool
    draft: str = Field(default="", max_length=100_000)
    acknowledge_mock: bool = False

    @model_validator(mode="after")
    def validate_approval(self):
        if self.approved and (not self.draft.strip() or not self.acknowledge_mock):
            raise ValueError("Approval requires a draft and acknowledgement of the mock submission")
        return self


@asynccontextmanager
async def checkpoint():
    database_url = os.environ.get("DATABASE_URL")
    if not database_url:
        raise HTTPException(status_code=503, detail="Database is not configured")
    url = make_url(database_url)
    if url.drivername.startswith("sqlite"):
        if not url.database or url.database == ":memory:":
            raise HTTPException(status_code=503, detail="A persistent checkpoint database is required")
        context = AsyncSqliteSaver.from_conn_string(url.database)
    elif url.drivername in {"postgres", "postgresql", "postgresql+psycopg"}:
        if sys.platform == "win32" and isinstance(asyncio.get_running_loop(), asyncio.ProactorEventLoop):
            raise HTTPException(status_code=503, detail="PostgreSQL requires a selector event loop; start with python -m jobpilot")
        dsn = url.set(drivername="postgresql").render_as_string(hide_password=False)
        context = AsyncPostgresSaver.from_conn_string(dsn)
    else:
        raise HTTPException(status_code=503, detail="Unsupported checkpoint database")
    async with context as saver:
        await saver.setup()
        yield saver


def create_model(request: Request):
    if not os.environ.get("GROQ_API_KEY"):
        raise HTTPException(status_code=503, detail="Groq is not configured")
    return ChatGroq(
        model=os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b"),
        temperature=0.2,
        max_tokens=1200,
        timeout=45,
        max_retries=1,
        http_async_client=request.app.state.http_client,
    )


def owned_preparation(preparation_id: str, user: User, session: Session) -> Preparation:
    preparation = session.scalar(select(Preparation).where(
        Preparation.id == preparation_id, Preparation.user_id == user.id,
    ))
    if preparation is None:
        raise HTTPException(status_code=404, detail="Preparation not found")
    return preparation


def event(name: str, data: dict) -> str:
    return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@traceable(name="jobpilot_preparation_summary", run_type="chain")
def record_preparation_event(action: str, outcome: str, duration_seconds: float) -> None:
    return None


def state_response(snapshot) -> dict:
    values = snapshot.values
    paused = any(task.interrupts for task in snapshot.tasks)
    if paused:
        state = "awaiting_review"
    elif values.get("outcome"):
        state = values["outcome"]
    elif values:
        state = "interrupted"
    else:
        state = "not_started"
    return {
        "status": state,
        "job_title": values.get("job_title", ""),
        "application_url": values.get("application_url", ""),
        "requirements": values.get("job_requirements", ""),
        "analysis": values.get("match_analysis", ""),
        "draft": values.get("draft", ""),
        "review": values.get("review", ""),
        "review_verdict": values.get("review_verdict", ""),
        "revisions": max(values.get("draft_count", 0) - 1, 0),
    }


@router.post("", response_model=PreparationResponse, status_code=status.HTTP_201_CREATED)
def create_preparation(body: PreparationCreate, user: AuthenticatedUser, session: DbSession) -> Preparation:
    if not body.consent_to_groq:
        raise HTTPException(status_code=400, detail="Consent to send resume and job data to Groq is required")
    if body.trace_metadata and (
        os.environ.get("JOBPILOT_LANGSMITH_METADATA", "").lower() != "true"
        or not os.environ.get("LANGSMITH_API_KEY")
    ):
        raise HTTPException(status_code=503, detail="LangSmith metadata tracing is not configured")
    application = session.scalar(select(Application).where(
        Application.id == body.application_id, Application.user_id == user.id,
    ))
    resume = session.scalar(select(Resume).where(Resume.user_id == user.id))
    if application is None:
        raise HTTPException(status_code=404, detail="Application not found")
    if resume is None:
        raise HTTPException(status_code=400, detail="Upload a resume first")
    if resume_digest(resume.text) != body.resume_hash:
        raise HTTPException(status_code=409, detail="Resume changed; refresh it and give consent again")
    if not body.job_description.strip():
        raise HTTPException(status_code=400, detail="Job description is required")
    preparation = Preparation(
        user_id=user.id,
        application_id=application.id,
        job_description=body.job_description.strip(),
        resume_hash=body.resume_hash,
        trace_metadata=body.trace_metadata,
    )
    session.add(preparation)
    session.commit()
    session.refresh(preparation)
    return preparation


@router.get("", response_model=list[PreparationResponse])
def list_preparations(user: AuthenticatedUser, session: DbSession) -> list[Preparation]:
    return list(session.scalars(select(Preparation).where(
        Preparation.user_id == user.id,
    ).order_by(Preparation.created_at.desc())))


@router.get("/{preparation_id}")
async def get_preparation(preparation_id: str, request: Request, user: AuthenticatedUser, session: DbSession) -> dict:
    owned_preparation(preparation_id, user, session)
    session.close()
    with tracing_context(enabled=False):
        async with checkpoint() as saver:
            graph = build_preparation_graph(lambda: create_model(request), saver)
            snapshot = await graph.aget_state({"configurable": {"thread_id": preparation_id}})
            return state_response(snapshot)


async def stream_preparation(
    preparation_id: str, user_id: str, request: Request, initial: dict | Command, action: str, trace_metadata: bool,
) -> StreamingResponse:
    lock: asyncio.Lock = request.app.state.preparation_locks.setdefault(preparation_id, asyncio.Lock())
    if lock.locked():
        raise HTTPException(status_code=409, detail="This preparation is already running")

    async def generate() -> AsyncIterator[str]:
        if lock.locked():
            yield event("error", {"message": "This preparation is already running."})
            return
        await lock.acquire()
        started = time.monotonic()
        outcome = "interrupted"
        try:
            with request.app.state.session_factory() as session:
                exists = session.scalar(select(Preparation.id).where(
                    Preparation.id == preparation_id, Preparation.user_id == user_id,
                ))
            if exists is None:
                outcome = "error"
                yield event("error", {"message": "Preparation no longer exists."})
                return
            async with checkpoint() as saver:
                factory = request.app.state.model_factory
                graph = build_preparation_graph(lambda: factory(request), saver)
                config = {"configurable": {"thread_id": preparation_id}}
                with tracing_context(enabled=False):
                    snapshot = await graph.aget_state(config)
                paused = any(task.interrupts for task in snapshot.tasks)
                if action == "start" and paused:
                    yield event("error", {"message": "This preparation is awaiting review."})
                    return
                if action == "start" and snapshot.values.get("outcome"):
                    yield event("error", {"message": "This preparation has already completed."})
                    return
                if action == "decision" and not paused:
                    yield event("error", {"message": "This preparation is not awaiting review."})
                    return
                graph_input = None if action == "start" and snapshot.values else initial
                yield event("progress", {"message": "Processing preparation."})
                with tracing_context(enabled=False):
                    async for part in graph.astream(graph_input, config, stream_mode=["messages", "updates"], version="v2"):
                        if part["type"] == "messages":
                            message, metadata = part["data"]
                            if metadata.get("langgraph_node") in AGENTS and isinstance(message.content, str):
                                yield event("token", {"agent": metadata["langgraph_node"], "text": message.content})
                        elif part["type"] == "updates":
                            for node in part["data"]:
                                if node in AGENTS:
                                    yield event("progress", {"message": f"{node} finished."})
                with tracing_context(enabled=False):
                    snapshot = await graph.aget_state(config)
                state = state_response(snapshot)
                outcome = state["status"] if state["status"] in {
                    "awaiting_review", "mock_submitted", "rejected", "interrupted", "not_started",
                } else "unexpected"
                yield event("state", state)
        except (APIError, httpx.HTTPError, psycopg.Error, sqlite3.Error, ValueError, HTTPException) as exc:
            logger.warning("Preparation failed: %s", type(exc).__name__)
            outcome = "error"
            if isinstance(exc, RateLimitError):
                yield event("error", {"message": (
                    "The AI service's rate limit was reached. Wait a minute, then press Start or resume; "
                    "the steps already finished are kept."
                )})
            else:
                yield event("error", {"message": "Preparation failed. Check service configuration and try again."})
        finally:
            lock.release()
            if (trace_metadata and os.environ.get("JOBPILOT_LANGSMITH_METADATA", "").lower() == "true"
                    and os.environ.get("LANGSMITH_API_KEY")):
                with tracing_context(enabled=True, parent=False, inherit_parent_tags_and_metadata=False):
                    record_preparation_event(action, outcome, round(time.monotonic() - started, 3))

    return StreamingResponse(generate(), media_type="text/event-stream", headers={"Cache-Control": "no-store"})


@router.post("/{preparation_id}/start")
async def start_preparation(
    preparation_id: str, request: Request, user: AuthenticatedUser, session: DbSession,
) -> StreamingResponse:
    preparation = owned_preparation(preparation_id, user, session)
    application = session.scalar(select(Application).where(
        Application.id == preparation.application_id, Application.user_id == user.id,
    ))
    resume = session.scalar(select(Resume).where(Resume.user_id == user.id))
    if application is None or resume is None:
        raise HTTPException(status_code=400, detail="Application or resume no longer exists")
    if resume_digest(resume.text) != preparation.resume_hash:
        raise HTTPException(status_code=409, detail="Resume changed; create a new preparation and give consent")
    initial = {
        "resume_text": resume.text,
        "job_description": preparation.job_description,
        "job_title": application.title,
        "application_url": application.application_url,
    }
    trace_metadata = preparation.trace_metadata
    user_id = user.id
    session.close()
    return await stream_preparation(preparation_id, user_id, request, initial, "start", trace_metadata)


@router.post("/{preparation_id}/decision")
async def decide_preparation(
    preparation_id: str, body: Decision, request: Request, user: AuthenticatedUser, session: DbSession,
) -> StreamingResponse:
    preparation = owned_preparation(preparation_id, user, session)
    trace_metadata = preparation.trace_metadata
    user_id = user.id
    session.close()
    return await stream_preparation(
        preparation_id, user_id, request, Command(resume={"approved": body.approved, "draft": body.draft}),
        "decision", trace_metadata,
    )


@router.delete("/{preparation_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_preparation(
    preparation_id: str, request: Request, user: AuthenticatedUser, session: DbSession,
) -> Response:
    preparation = owned_preparation(preparation_id, user, session)
    lock: asyncio.Lock = request.app.state.preparation_locks.setdefault(preparation_id, asyncio.Lock())
    if lock.locked():
        raise HTTPException(status_code=409, detail="This preparation is running")
    async with lock:
        async with checkpoint() as saver:
            await saver.adelete_thread(preparation_id)
        session.delete(preparation)
        session.commit()
    request.app.state.preparation_locks.pop(preparation_id, None)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
