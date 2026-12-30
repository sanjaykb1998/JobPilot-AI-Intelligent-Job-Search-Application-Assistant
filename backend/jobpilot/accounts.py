import hmac
import os
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Response, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from jobpilot.database import get_session
from jobpilot.models import CompanyBoard, User
from jobpilot.security import create_token, current_user, hash_password, verify_password

router = APIRouter(prefix="/api", tags=["accounts"])
DbSession = Annotated[Session, Depends(get_session)]
AuthenticatedUser = Annotated[User, Depends(current_user)]


class Credentials(BaseModel):
    username: str = Field(min_length=3, max_length=100, pattern=r"^[A-Za-z0-9_.-]+$")
    password: str = Field(min_length=12, max_length=256)
    invite_code: str = Field(default="", max_length=200)


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=100)
    password: str = Field(min_length=1, max_length=256)


class UserResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    username: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"


class BoardRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    provider: Literal["greenhouse", "lever"]
    company: str = Field(min_length=1, max_length=100, pattern=r"^[A-Za-z0-9_-]+$")


class BoardResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    provider: str
    company: str


@router.post("/auth/register", response_model=UserResponse, status_code=status.HTTP_201_CREATED)
def register(body: Credentials, session: DbSession) -> User:
    # A public deployment sets JOBPILOT_REGISTRATION_CODE so strangers cannot create accounts.
    required = os.environ.get("JOBPILOT_REGISTRATION_CODE", "").strip()
    if required and not hmac.compare_digest(body.invite_code.strip().encode(), required.encode()):
        raise HTTPException(status_code=403, detail="A valid invite code is required to create an account")
    user = User(username=body.username.lower(), password_hash=hash_password(body.password))
    session.add(user)
    try:
        session.commit()
    except IntegrityError as exc:
        session.rollback()
        raise HTTPException(status_code=409, detail="Username already exists") from exc
    session.refresh(user)
    return user


@router.post("/auth/login", response_model=TokenResponse)
def login(body: LoginRequest, session: DbSession) -> TokenResponse:
    user = session.scalar(select(User).where(User.username == body.username.lower()))
    if user is None or not verify_password(body.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid credentials")
    return TokenResponse(access_token=create_token(user))


@router.get("/auth/me", response_model=UserResponse)
def me(user: AuthenticatedUser) -> User:
    return user


@router.post("/auth/logout", status_code=status.HTTP_204_NO_CONTENT)
def logout(user: AuthenticatedUser, session: DbSession) -> Response:
    session.execute(update(User).where(User.id == user.id).values(token_version=User.token_version + 1))
    session.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/boards", response_model=list[BoardResponse])
def list_boards(user: AuthenticatedUser, session: DbSession) -> list[CompanyBoard]:
    return list(session.scalars(
        select(CompanyBoard).where(CompanyBoard.user_id == user.id).order_by(CompanyBoard.created_at)
    ))


@router.post("/boards", response_model=BoardResponse, status_code=status.HTTP_201_CREATED)
def add_board(body: BoardRequest, user: AuthenticatedUser, session: DbSession) -> CompanyBoard:
    board = CompanyBoard(user_id=user.id, provider=body.provider, company=body.company.lower())
    session.add(board)
    try:
        session.commit()
    except IntegrityError as exc:
        session.rollback()
        raise HTTPException(status_code=409, detail="Company board already added") from exc
    session.refresh(board)
    return board


@router.delete("/boards/{board_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_board(board_id: str, user: AuthenticatedUser, session: DbSession) -> Response:
    board = session.scalar(select(CompanyBoard).where(
        CompanyBoard.id == board_id, CompanyBoard.user_id == user.id,
    ))
    if board is None:
        raise HTTPException(status_code=404, detail="Company board not found")
    session.delete(board)
    session.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
