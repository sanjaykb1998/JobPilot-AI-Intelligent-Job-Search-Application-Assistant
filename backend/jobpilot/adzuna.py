import os
import re

import httpx

from jobpilot.jobs import Job, _plain_text, _terms

RESULTS_PER_PAGE = 50


def _settings() -> tuple[str, str] | None:
    app_id = os.environ.get("ADZUNA_APP_ID", "").strip()
    app_key = os.environ.get("ADZUNA_APP_KEY", "").strip()
    return (app_id, app_key) if app_id and app_key else None


def configured() -> bool:
    return _settings() is not None


def country() -> str:
    value = os.environ.get("ADZUNA_COUNTRY", "in").strip().lower()
    return value if re.fullmatch(r"[a-z]{2}", value) else "in"


def _slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", name).strip("-").lower()[:100] or "unknown"


async def search_adzuna(client: httpx.AsyncClient, query: str, location: str) -> list[Job]:
    """Search Adzuna across employers. Commas in the query mean 'any of these'."""
    settings = _settings()
    if settings is None:
        raise ValueError("Adzuna is not configured")
    params = {
        "app_id": settings[0], "app_key": settings[1],
        "results_per_page": RESULTS_PER_PAGE, "content-type": "application/json",
    }
    terms = _terms(query)
    if len(terms) > 1:
        params["what_or"] = " ".join(word for words in terms for word in words)
    elif terms:
        params["what"] = " ".join(terms[0])
    if location.strip():
        params["where"] = location.strip()
    response = await client.get(f"https://api.adzuna.com/v1/api/jobs/{country()}/search/1", params=params)
    response.raise_for_status()
    results = response.json()["results"]
    if not isinstance(results, list):
        raise ValueError("Adzuna results must be a list")
    jobs = []
    for item in results:
        employer = (item.get("company") or {}).get("display_name") or ""
        jobs.append(Job(
            provider="adzuna",
            company=_slug(employer),
            employer=employer,
            external_id=str(item["id"]),
            title=_plain_text(item["title"]),
            location=(item.get("location") or {}).get("display_name") or "",
            description=_plain_text(item.get("description") or ""),
            job_url=item["redirect_url"],
            application_url=item["redirect_url"],
        ))
    return jobs
