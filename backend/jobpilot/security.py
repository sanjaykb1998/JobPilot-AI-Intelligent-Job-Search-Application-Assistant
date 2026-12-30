import os
from datetime import datetime, timedelta, timezone
from typing import Annotated

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerifyMismatchError, VerificationError
from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.orm import Session

from jobpilot.database import get_session
from jobpilot.models import User

bearer = HTTPBearer(auto_error=False)
password_hasher = PasswordHasher()


def signing_key() -> str:
    key = os.environ.get("JOBPILOT_JWT_SECRET", "")
    if len(key) < 32:
        raise HTTPException(status_code=503, detail="Authentication is not configured")
    return key


def hash_password(password: str) -> str:
    return password_hasher.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return password_hasher.verify(password_hash, password)
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        return False


def create_token(user: User) -> str:
    now = datetime.now(timezone.utc)
    return jwt.encode(
        {"sub": user.id, "ver": user.token_version, "iat": now, "exp": now + timedelta(hours=1),
         "iss": "jobpilot", "aud": "jobpilot-api"},
        signing_key(),
        algorithm="HS256",
    )


def current_user(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
    session: Annotated[Session, Depends(get_session)],
) -> User:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(status_code=401, detail="Authentication required")
    try:
        payload = jwt.decode(
            credentials.credentials, signing_key(), algorithms=["HS256"],
            issuer="jobpilot", audience="jobpilot-api", options={"require": ["sub", "ver", "exp", "iat"]},
        )
    except jwt.InvalidTokenError as exc:
        raise HTTPException(status_code=401, detail="Invalid or expired token") from exc
    user = session.scalar(select(User).where(User.id == payload["sub"]))
    if user is None or type(payload["ver"]) is not int or payload["ver"] != user.token_version:
        raise HTTPException(status_code=401, detail="Invalid or expired token")
    return user
