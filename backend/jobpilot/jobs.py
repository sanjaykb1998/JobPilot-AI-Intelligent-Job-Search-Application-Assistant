import html
import re
from html.parser import HTMLParser
from typing import Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

Provider = Literal["greenhouse", "lever"]
PAGE_SIZE = 100
MAX_LEVER_PAGES = 20


class JobSearch(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    provider: Provider
    company: str = Field(min_length=1, max_length=100, pattern=r"^[A-Za-z0-9_-]+$")
    query: str = Field(default="", max_length=200)
    location: str = Field(default="", max_length=200)


class Job(BaseModel):
    provider: Literal["greenhouse", "lever", "adzuna"]
    company: str
    employer: str = ""
    external_id: str
    title: str
    location: str
    description: str
    job_url: str
    application_url: str


class QuestionOption(BaseModel):
    label: str


class QuestionField(BaseModel):
    name: str
    type: str
    values: list[QuestionOption] | None = None


class ApplicationQuestion(BaseModel):
    label: str
    description: str | None = None
    required: bool | None = None
    fields: list[QuestionField]


class DemographicOption(BaseModel):
    label: str
    free_form: bool | None = None


class DemographicQuestion(BaseModel):
    label: str
    required: bool | None = None
    answer_options: list[DemographicOption]


class DemographicQuestions(BaseModel):
    header: str | None = None
    description: str | None = None
    questions: list[DemographicQuestion]


class QuestionPreview(BaseModel):
    questions: list[ApplicationQuestion]
    location_questions: list[ApplicationQuestion]
    demographic_questions: DemographicQuestions | None = None
    has_data_compliance: bool
    has_other_compliance: bool


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.ignored_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style"}:
            self.ignored_depth += 1
        elif tag in {"p", "div", "br", "li", "h1", "h2", "h3"}:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style"} and self.ignored_depth:
            self.ignored_depth -= 1
        elif tag in {"p", "div", "li", "h1", "h2", "h3"}:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self.ignored_depth:
            self.parts.append(data)


def _plain_text(value: str) -> str:
    parser = _TextExtractor()
    parser.feed(html.unescape(value))
    return "\n".join(line.strip() for line in "".join(parser.parts).splitlines() if line.strip())


async def greenhouse_application_questions(
    client: httpx.AsyncClient, company: str, job_id: str,
) -> QuestionPreview:
    response = await client.get(
        f"https://boards-api.greenhouse.io/v1/boards/{company}/jobs/{job_id}",
        params={"questions": "true"},
    )
    response.raise_for_status()
    data = response.json()
    adapter = TypeAdapter(list[ApplicationQuestion])
    questions = adapter.validate_python(data["questions"])
    location_questions = adapter.validate_python(data.get("location_questions") or [])
    for question in [*questions, *location_questions]:
        question.label = _plain_text(question.label)
        if question.description:
            question.description = _plain_text(question.description)
        for field in question.fields:
            for option in field.values or []:
                option.label = _plain_text(option.label)
    demographics = None
    if data.get("demographic_questions"):
        demographics = DemographicQuestions.model_validate(data["demographic_questions"])
        if demographics.header:
            demographics.header = _plain_text(demographics.header)
        if demographics.description:
            demographics.description = _plain_text(demographics.description)
        for question in demographics.questions:
            question.label = _plain_text(question.label)
            for option in question.answer_options:
                option.label = _plain_text(option.label)
    return QuestionPreview(
        questions=questions,
        location_questions=location_questions,
        demographic_questions=demographics,
        has_data_compliance=bool(data.get("data_compliance")),
        has_other_compliance=bool(data.get("compliance")),
    )


async def fetch_jobs(client: httpx.AsyncClient, search: JobSearch) -> list[Job]:
    if search.provider == "greenhouse":
        return await _greenhouse_jobs(client, search.company)
    return await _lever_jobs(client, search.company)


LOCATION_ALIASES = [
    {"bangalore", "bengaluru"}, {"gurgaon", "gurugram"}, {"mumbai", "bombay"},
    {"chennai", "madras"}, {"kolkata", "calcutta"},
]


def _terms(value: str) -> list[list[str]]:
    """Split 'python sql, c#' into alternatives, each a list of words: [[python, sql], [c#]]."""
    return [words for part in value.casefold().split(",") if (words := part.split())]


def _has_word(word: str, text: str) -> bool:
    # Whole-word match, so "ai" is not found inside "email"; symbols as in ".net" or "c#" need no boundary.
    before = r"(?<![a-z0-9])" if word[0].isalnum() else ""
    after = r"(?![a-z0-9])" if word[-1].isalnum() else ""
    return re.search(f"{before}{re.escape(word)}{after}", text) is not None


def keyword_score(job: Job, query: str) -> int:
    """How many comma-separated alternatives the job mentions, as whole words in title or description."""
    text = f"{job.title}\n{job.description}".casefold()
    return sum(all(_has_word(word, text) for word in words) for words in _terms(query))


def location_matches(job: Job, location: str) -> bool:
    text = job.location.casefold()
    for words in _terms(location):
        phrase = " ".join(words)
        names = next((group for group in LOCATION_ALIASES if phrase in group), {phrase})
        if any(name in text for name in names):
            return True
    return False


def filter_jobs(jobs: list[Job], search: JobSearch) -> list[Job]:
    """Keep jobs matching any comma-separated keyword and any comma-separated location.

    Words inside one keyword must all appear ('python sql' needs both); jobs
    matching more keywords come first.
    """
    has_query = bool(_terms(search.query))
    has_location = bool(_terms(search.location))
    scored = [
        (keyword_score(job, search.query) if has_query else 0, job) for job in jobs
        if not has_location or location_matches(job, search.location)
    ]
    if not has_query:
        return [job for _, job in scored]
    return [job for score, job in sorted(scored, key=lambda item: -item[0]) if score]


async def search_jobs(client: httpx.AsyncClient, search: JobSearch) -> list[Job]:
    return filter_jobs(await fetch_jobs(client, search), search)


async def _greenhouse_jobs(client: httpx.AsyncClient, company: str) -> list[Job]:
    response = await client.get(
        f"https://boards-api.greenhouse.io/v1/boards/{company}/jobs",
        params={"content": "true"},
    )
    response.raise_for_status()
    data = response.json()
    jobs = data["jobs"]
    if not isinstance(jobs, list):
        raise ValueError("Greenhouse jobs must be a list")
    return [
        Job(
            provider="greenhouse",
            company=company,
            external_id=str(item["id"]),
            title=item["title"],
            location=(item.get("location") or {}).get("name") or "",
            description=_plain_text(item.get("content") or ""),
            job_url=item["absolute_url"],
            application_url=item["absolute_url"],
        )
        for item in jobs
    ]


async def _lever_jobs(client: httpx.AsyncClient, company: str) -> list[Job]:
    jobs: list[Job] = []
    for page in range(MAX_LEVER_PAGES):
        response = await client.get(
            f"https://api.lever.co/v0/postings/{company}",
            params={"mode": "json", "skip": page * PAGE_SIZE, "limit": PAGE_SIZE},
        )
        response.raise_for_status()
        items = response.json()
        if not isinstance(items, list):
            raise ValueError("Lever jobs must be a list")
        for item in items:
            lists = item.get("lists") or []
            description = "\n".join(
                [
                    item.get("descriptionPlain") or _plain_text(item.get("description") or ""),
                    *(
                        f'{entry.get("text", "")}\n{_plain_text(entry.get("content") or "")}'
                        for entry in lists
                    ),
                    item.get("additionalPlain") or _plain_text(item.get("additional") or ""),
                ]
            ).strip()
            jobs.append(
                Job(
                    provider="lever",
                    company=company,
                    external_id=str(item["id"]),
                    title=item["text"],
                    location=(item.get("categories") or {}).get("location") or "",
                    description=description,
                    job_url=item["hostedUrl"],
                    application_url=item["applyUrl"],
                )
            )
        if len(items) < PAGE_SIZE:
            return jobs
    raise ValueError("Lever returned too many pages; search results would be incomplete")
