import hashlib
import logging
from io import BytesIO
from pathlib import PurePath
from typing import Annotated
from zipfile import BadZipFile, ZipFile

import httpx
from docx import Document
from docx.opc.exceptions import PackageNotFoundError
from fastapi import APIRouter, Depends, File, Form, HTTPException, Response, UploadFile, status
from pydantic import BaseModel, ConfigDict, computed_field
from pypdf import PdfReader
from pypdf.errors import PdfReadError
from sqlalchemy import select
from sqlalchemy.orm import Session

from jobpilot import document_intelligence
from jobpilot.database import get_session
from jobpilot.models import Preparation, Resume, User
from jobpilot.security import current_user

router = APIRouter(prefix="/api/resume", tags=["resume"])
logger = logging.getLogger(__name__)
DbSession = Annotated[Session, Depends(get_session)]
AuthenticatedUser = Annotated[User, Depends(current_user)]
MAX_BYTES = 5 * 1024 * 1024
MAX_ARCHIVE_BYTES = 20 * 1024 * 1024
MAX_TEXT_CHARS = 100_000


def resume_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class ResumeResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    filename: str
    text: str
    extraction: str | None = None

    @computed_field
    @property
    def content_hash(self) -> str:
        return resume_digest(self.text)


def extract_resume(filename: str, data: bytes) -> str:
    suffix = PurePath(filename).suffix.lower()
    if suffix == ".txt":
        return data.decode("utf-8-sig")
    if suffix == ".pdf":
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted:
            raise ValueError("Encrypted PDFs are not supported")
        return "\n".join(page.extract_text() for page in reader.pages)
    if suffix == ".docx":
        with ZipFile(BytesIO(data)) as archive:
            entries = archive.infolist()
            if len(entries) > 1000 or sum(entry.file_size for entry in entries) > MAX_ARCHIVE_BYTES:
                raise ValueError("Document is too large to extract")
        document = Document(BytesIO(data))
        return "\n".join(paragraph.text for paragraph in document.paragraphs)
    raise ValueError("Use a PDF, DOCX or TXT resume")


def extract_pdf_with_azure(data: bytes) -> str | None:
    """Return Azure's text, or None when the local reader should be used instead."""
    try:
        text, pages_read = document_intelligence.read_pdf(data)
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        logger.warning("Azure resume extraction failed: %s", type(exc).__name__)
        return None
    try:
        reader = PdfReader(BytesIO(data))
        local_text = "\n".join(page.extract_text() for page in reader.pages).strip()
        truncated = pages_read < len(reader.pages)
    except (PdfReadError, ValueError, KeyError):
        return text
    # The free tier reads only the first pages; prefer complete local text when it exists.
    return None if truncated and local_text else text


@router.post("", response_model=ResumeResponse)
def upload_resume(
    user: AuthenticatedUser, session: DbSession, file: UploadFile = File(...),
    consent_to_azure: bool = Form(False),
) -> Resume:
    filename = PurePath((file.filename or "").replace("\\", "/")).name
    if not filename or len(filename) > 255:
        raise HTTPException(status_code=400, detail="Invalid resume filename")
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="Resume exceeds the 5 MB limit")
    text = None
    if consent_to_azure and filename.lower().endswith(".pdf") and document_intelligence.configured():
        text = extract_pdf_with_azure(data)
    extraction = "azure" if text is not None else "local"
    try:
        if text is None:
            text = extract_resume(filename, data)
        text = text.strip()
    except (ValueError, UnicodeDecodeError, BadZipFile, PdfReadError, PackageNotFoundError, KeyError) as exc:
        raise HTTPException(status_code=400, detail="Could not read the resume; use a valid PDF, DOCX or TXT file") from exc
    if not text:
        raise HTTPException(status_code=400, detail="No text was found in the resume")
    if len(text) > MAX_TEXT_CHARS:
        raise HTTPException(status_code=413, detail="Extracted resume text is too large")
    resume = session.scalar(select(Resume).where(Resume.user_id == user.id))
    if resume is None:
        resume = Resume(user_id=user.id, filename=filename, text=text)
        session.add(resume)
    else:
        resume.filename = filename
        resume.text = text
    session.commit()
    session.refresh(resume)
    resume.extraction = extraction
    return resume


@router.get("/extraction")
def extraction_options() -> dict[str, bool]:
    return {"azure_document_intelligence": document_intelligence.configured()}


@router.get("", response_model=ResumeResponse)
def get_resume(user: AuthenticatedUser, session: DbSession) -> Resume:
    resume = session.scalar(select(Resume).where(Resume.user_id == user.id))
    if resume is None:
        raise HTTPException(status_code=404, detail="Resume not found")
    return resume


@router.delete("", status_code=status.HTTP_204_NO_CONTENT)
def delete_resume(user: AuthenticatedUser, session: DbSession) -> Response:
    resume = session.scalar(select(Resume).where(Resume.user_id == user.id))
    if resume is None:
        raise HTTPException(status_code=404, detail="Resume not found")
    if session.scalar(select(Preparation.id).where(Preparation.user_id == user.id).limit(1)):
        raise HTTPException(status_code=409, detail="Delete all preparations before deleting the resume")
    session.delete(resume)
    session.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
