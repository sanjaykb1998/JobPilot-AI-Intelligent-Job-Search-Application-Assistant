import hashlib
import logging
import os
import threading
from collections.abc import Collection
from functools import lru_cache
from pathlib import Path

import chromadb
from chromadb.config import Settings

from jobpilot.jobs import Job

logger = logging.getLogger(__name__)
MAX_SEMANTIC_JOBS = 100
RESUME_CHUNK_CHARS = 1000
MAX_RESUME_CHUNKS = 10
COLLECTION = "jobpilot-jobs"
DEFAULT_INDEX_PATH = Path(__file__).resolve().parent.parent / ".chroma"
_lock = threading.Lock()


def index_path() -> str:
    return os.environ.get("JOBPILOT_CHROMA_PATH") or str(DEFAULT_INDEX_PATH)


@lru_cache(maxsize=4)
def _client(path: str):
    return chromadb.PersistentClient(path=path, settings=Settings(anonymized_telemetry=False))


def _collection():
    return _client(index_path()).get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})


def board_key(job: Job) -> str:
    return f"{job.provider}:{job.company}"


def job_key(job: Job) -> str:
    return f"{board_key(job)}:{job.external_id}"


def _document(job: Job) -> str:
    return f"{job.title}\n{job.description[:1200]}"


def indexed_job_count() -> int:
    with _lock:
        return _collection().count()


def rank_jobs(jobs: list[Job], resume_text: str, board_job_keys: Collection[str] | None = None) -> list[Job]:
    """Order jobs by similarity to the resume, using a saved index of public job embeddings.

    Only jobs that are new or whose text changed are embedded again. When
    ``board_job_keys`` lists every job currently on the board, saved entries
    for jobs that have left the board are removed. The resume is never stored.
    """
    if not jobs:
        return []
    chunks = [
        resume_text[offset:offset + RESUME_CHUNK_CHARS]
        for offset in range(0, min(len(resume_text), RESUME_CHUNK_CHARS * MAX_RESUME_CHUNKS), RESUME_CHUNK_CHARS)
    ]
    documents = {job_key(job): _document(job) for job in jobs}
    hashes = {key: hashlib.sha256(text.encode("utf-8")).hexdigest() for key, text in documents.items()}
    boards = {job_key(job): board_key(job) for job in jobs}
    keys = list(documents)
    with _lock:
        collection = _collection()
        saved = collection.get(ids=keys, include=["metadatas"])
        saved_hashes = {
            key: (metadata or {}).get("hash") for key, metadata in zip(saved["ids"], saved["metadatas"] or [], strict=True)
        }
        stale = [key for key in keys if saved_hashes.get(key) != hashes[key]]
        if stale:
            collection.upsert(
                ids=stale,
                documents=[documents[key] for key in stale],
                metadatas=[{"board": boards[key], "hash": hashes[key]} for key in stale],
            )
        removed: list[str] = []
        if board_job_keys is not None:
            for board in set(boards.values()):
                on_disk = collection.get(where={"board": board}, include=[])["ids"]
                removed.extend(key for key in on_disk if key not in board_job_keys)
            if removed:
                collection.delete(ids=removed)
        logger.info("Semantic index: %d embedded, %d reused, %d removed", len(stale), len(keys) - len(stale), len(removed))
        result = collection.query(query_texts=chunks, n_results=len(keys), ids=keys, include=["distances"])
    distances = result["distances"]
    if distances is None:
        raise ValueError("Semantic ranking returned no distances")
    best: dict[str, float] = {}
    for ids, scores in zip(result["ids"], distances, strict=True):
        for key, score in zip(ids, scores, strict=True):
            best[key] = min(best.get(key, float("inf")), score)
    if len(best) != len(keys):
        raise ValueError("Semantic ranking returned incomplete results")
    return sorted(jobs, key=lambda job: best[job_key(job)])
