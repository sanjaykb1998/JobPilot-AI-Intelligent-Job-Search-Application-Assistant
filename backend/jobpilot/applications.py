from datetime import datetime
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Response, status
from pydantic import BaseModel, ConfigDict, Field, HttpUrl
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from jobpilot.database import get_session
from jobpilot.models import Application, Preparation, User
from jobpilot.security import current_user

router = APIRouter(prefix="/api/applications", tags=["applications"])
DbSession = Annotated[Session, Depends(get_session)]
AuthenticatedUser = Annotated[User, Depends(current_user)]
ApplicationStatus = Literal["interested", "preparing", "applied", "interview", "offer", "rejected", "withdrawn"]


class ApplicationCreate(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    provider: Literal["greenhouse", "lever", "adzuna"]
    company: str = Field(min_length=1, max_length=100, pattern=r"^[A-Za-z0-9_-]+$")
    external_id: str = Field(min_length=1, max_length=200)
    title: str = Field(min_length=1, max_length=300)
    application_url: HttpUrl


class ApplicationUpdate(BaseModel):
    status: ApplicationStatus
    notes: str = Field(default="", max_length=5000)
    confirm_applied: bool = False


class ApplicationResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    provider: str
    company: str
    external_id: str
    title: str
    application_url: str
    status: ApplicationStatus
    notes: str
    created_at: datetime
    updated_at: datetime


@router.get("", response_model=list[ApplicationResponse])
def list_applications(user: AuthenticatedUser, session: DbSession) -> list[Application]:
    return list(session.scalars(select(Application).where(
        Application.user_id == user.id,
    ).order_by(Application.created_at.desc())))


@router.post("", response_model=ApplicationResponse, status_code=status.HTTP_201_CREATED)
def create_application(body: ApplicationCreate, user: AuthenticatedUser, session: DbSession) -> Application:
    application = Application(
        user_id=user.id,
        provider=body.provider,
        company=body.company.lower(),
        external_id=body.external_id,
        title=body.title,
        application_url=str(body.application_url),
    )
    session.add(application)
    try:
        session.commit()
    except IntegrityError as exc:
        session.rollback()
        raise HTTPException(status_code=409, detail="Job is already tracked") from exc
    session.refresh(application)
    return application


@router.put("/{application_id}", response_model=ApplicationResponse)
def update_application(
    application_id: str, body: ApplicationUpdate, user: AuthenticatedUser, session: DbSession,
) -> Application:
    application = session.scalar(select(Application).where(
        Application.id == application_id, Application.user_id == user.id,
    ))
    if application is None:
        raise HTTPException(status_code=404, detail="Application not found")
    if body.status == "applied" and application.status != "applied" and not body.confirm_applied:
        raise HTTPException(status_code=400, detail="Confirm that the application was submitted")
    application.status = body.status
    application.notes = body.notes
    session.commit()
    session.refresh(application)
    return application


@router.delete("/{application_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_application(application_id: str, user: AuthenticatedUser, session: DbSession) -> Response:
    application = session.scalar(select(Application).where(
        Application.id == application_id, Application.user_id == user.id,
    ))
    if application is None:
        raise HTTPException(status_code=404, detail="Application not found")
    if session.scalar(select(Preparation.id).where(Preparation.application_id == application.id).limit(1)):
        raise HTTPException(status_code=409, detail="Delete this application's preparations first")
    session.delete(application)
    session.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
