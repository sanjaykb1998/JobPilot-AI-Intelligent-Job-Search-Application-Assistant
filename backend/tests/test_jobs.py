import httpx
from fastapi.testclient import TestClient

from jobpilot.main import app


def test_greenhouse_search_filters_and_extracts_description():
    def handle(request: httpx.Request) -> httpx.Response:
        assert request.url.params["content"] == "true"
        return httpx.Response(200, json={"jobs": [
            {"id": 1, "title": "Backend Engineer", "location": {"name": "Bengaluru"},
             "content": "&lt;p&gt;Python &amp;amp; APIs&lt;/p&gt;",
             "absolute_url": "https://example.com/jobs/1"},
            {"id": 2, "title": "Designer", "location": {"name": "London"},
             "content": "Design", "absolute_url": "https://example.com/jobs/2"},
        ]})

    with TestClient(app) as client:
        old_client = app.state.http_client
        app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
        try:
            result = client.post("/api/jobs/search", json={
                "provider": "greenhouse", "company": "example", "query": "python",
                "location": "bengaluru",
            })
        finally:
            client.portal.call(app.state.http_client.aclose)
            app.state.http_client = old_client

    assert result.status_code == 200
    jobs = result.json()
    assert len(jobs) == 1
    assert jobs[0]["description"] == "Python & APIs"
    assert jobs[0]["external_id"] == "1"


def test_lever_paginates_and_maps_application_url():
    def handle(request: httpx.Request) -> httpx.Response:
        skip = int(request.url.params["skip"])
        items = [
            {"id": str(i), "text": "Engineer", "categories": {"location": "Remote"},
             "descriptionPlain": "Build APIs", "hostedUrl": "https://example.com/job",
             "applyUrl": "https://example.com/apply"}
            for i in range(skip, min(skip + 100, 101))
        ]
        return httpx.Response(200, json=items)

    with TestClient(app) as client:
        old_client = app.state.http_client
        app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
        try:
            result = client.post("/api/jobs/search", json={"provider": "lever", "company": "example"})
        finally:
            client.portal.call(app.state.http_client.aclose)
            app.state.http_client = old_client

    assert result.status_code == 200
    assert len(result.json()) == 101
    assert result.json()[0]["application_url"] == "https://example.com/apply"


def test_invalid_company_and_provider_fail_validation():
    with TestClient(app) as client:
        assert client.post("/api/jobs/search", json={
            "provider": "lever", "company": "../other",
        }).status_code == 422
        assert client.post("/api/jobs/search", json={
            "provider": "other", "company": "example",
        }).status_code == 422


def test_provider_failure_is_reported():
    def handle(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404)

    with TestClient(app) as client:
        old_client = app.state.http_client
        app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
        try:
            result = client.post("/api/jobs/search", json={"provider": "lever", "company": "missing"})
        finally:
            client.portal.call(app.state.http_client.aclose)
            app.state.http_client = old_client

    assert result.status_code == 404
    assert result.json()["detail"] == "Company board not found"


def test_greenhouse_application_question_preview_and_invalid_responses():
    def handle(request: httpx.Request) -> httpx.Response:
        assert request.url.params["questions"] == "true"
        if request.url.path.endswith("/2"):
            return httpx.Response(200, json={})
        if request.url.path.endswith("/3"):
            return httpx.Response(404)
        return httpx.Response(200, json={"questions": [
            {"label": "<b>Preferred language</b>", "required": True, "fields": [{
                "name": "question_1", "type": "multi_value_single_select",
                "values": [{"label": "<em>Python</em>", "value": 1}],
            }]},
            {"label": "Portfolio", "fields": [{"name": "question_2", "type": "input_text"}]},
        ], "location_questions": [
            {"label": "<b>Location</b>", "required": True, "fields": [{"name": "location", "type": "input_text"}]},
        ], "demographic_questions": {
            "header": "<b>Demographics</b>", "description": "Optional",
            "questions": [{"label": "Question", "required": False, "answer_options": [{"label": "Prefer not to say"}]}],
        }, "data_compliance": [{"type": "gdpr"}]})

    with TestClient(app) as client:
        old_client = app.state.http_client
        app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
        try:
            result = client.get("/api/jobs/greenhouse/example/1/questions")
            invalid = client.get("/api/jobs/greenhouse/example/2/questions")
            missing = client.get("/api/jobs/greenhouse/example/3/questions")
            bad_id = client.get("/api/jobs/greenhouse/example/not-a-number/questions")
        finally:
            client.portal.call(app.state.http_client.aclose)
            app.state.http_client = old_client

    assert result.status_code == 200
    preview = result.json()
    assert preview["questions"][0]["label"] == "Preferred language"
    assert preview["questions"][0]["fields"][0]["values"][0]["label"] == "Python"
    assert preview["questions"][1]["required"] is None
    assert preview["location_questions"][0]["label"] == "Location"
    assert preview["demographic_questions"]["header"] == "Demographics"
    assert preview["has_data_compliance"] is True
    assert invalid.status_code == 502
    assert missing.status_code == 404
    assert bad_id.status_code == 422

def _job(external_id: str, title: str, description: str, location: str = "Remote"):
    from jobpilot.jobs import Job
    return Job(provider="lever", company="example", external_id=external_id, title=title, location=location,
               description=description, job_url="https://example.com/job", application_url="https://example.com/job")


def _search(query: str = "", location: str = "") -> list[str]:
    from jobpilot.jobs import JobSearch, filter_jobs
    jobs = [
        _job("1", "Backend Engineer", "Python and SQL on AWS", "Bengaluru, India"),
        _job("2", "Web Developer", "Java, ASP.NET and C# services. Email us.", "Pune"),
        _job("3", "Designer", "Illustration and available tooling", "Remote - US"),
    ]
    search = JobSearch(provider="lever", company="example", query=query, location=location)
    return [job.external_id for job in filter_jobs(jobs, search)]


def test_comma_separated_keywords_match_any_and_rank_by_matches():
    assert _search("java, python, sql") == ["1", "2"]
    assert _search("Python,SQL,AWS") == ["1"]
    assert _search("kotlin, rust") == []
    assert _search(" , ") == ["1", "2", "3"]


def test_words_in_one_keyword_must_all_appear_as_whole_words():
    assert _search("python aws") == ["1"]
    assert _search("python java") == []
    assert _search("ai") == []
    assert _search(".NET, C#") == ["2"]


def test_location_alternatives_and_city_aliases():
    assert _search(location="Bangalore") == ["1"]
    assert _search(location="pune, remote") == ["2", "3"]
    assert _search("python, java", "Pune") == ["2"]
