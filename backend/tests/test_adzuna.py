import httpx

from jobpilot import main
from test_accounts import client, register_and_login  # noqa: F401

ADVERT = {
    "id": 4521, "title": "Senior <strong>Python</strong> Developer",
    "description": "Build APIs with <strong>Python</strong> and FastAPI...",
    "company": {"display_name": "Tata Consultancy Services (TCS)"},
    "location": {"display_name": "Bengaluru, Karnataka"},
    "redirect_url": "https://www.adzuna.in/land/ad/4521",
}


def use_adzuna(monkeypatch, handler) -> None:
    monkeypatch.setenv("ADZUNA_APP_ID", "synthetic-id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "synthetic-key")
    monkeypatch.setattr(main.app.state, "http_client", httpx.AsyncClient(transport=httpx.MockTransport(handler)))


def test_adzuna_search_maps_adverts_and_they_can_be_tracked(client, monkeypatch):  # noqa: F811
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"results": [ADVERT, {**ADVERT, "id": 9, "company": {}}]})

    use_adzuna(monkeypatch, handler)
    headers = {"Authorization": f"Bearer {register_and_login(client, 'alice')}"}
    body = {"query": "python, java developer", "location": "Bengaluru"}
    assert client.post("/api/jobs/adzuna-search", json=body).status_code == 401
    response = client.post("/api/jobs/adzuna-search", headers=headers, json=body)
    assert response.status_code == 200
    first, unnamed = response.json()
    assert first == {
        "provider": "adzuna", "company": "tata-consultancy-services-tcs",
        "employer": "Tata Consultancy Services (TCS)", "external_id": "4521",
        "title": "Senior Python Developer", "location": "Bengaluru, Karnataka",
        "description": "Build APIs with Python and FastAPI...",
        "job_url": ADVERT["redirect_url"], "application_url": ADVERT["redirect_url"],
    }
    assert unnamed["company"] == "unknown"
    sent = requests[0].url
    assert sent.path == "/v1/api/jobs/in/search/1"
    assert sent.params["what_or"] == "python java developer" and "what" not in sent.params
    assert sent.params["where"] == "Bengaluru" and sent.params["app_key"] == "synthetic-key"
    tracked = client.post("/api/applications", headers=headers, json={
        key: first[key] for key in ("provider", "company", "external_id", "title", "application_url")
    })
    assert tracked.status_code == 201

    client.post("/api/jobs/adzuna-search", headers=headers, json={"query": "machine learning"})
    assert requests[-1].url.params["what"] == "machine learning" and "what_or" not in requests[-1].url.params
    assert client.post("/api/jobs/adzuna-search", headers=headers, json={"query": " "}).status_code == 400


def test_adzuna_reports_missing_setup_and_rejected_key(client, monkeypatch):  # noqa: F811
    monkeypatch.delenv("ADZUNA_APP_ID", raising=False)
    monkeypatch.delenv("ADZUNA_APP_KEY", raising=False)
    headers = {"Authorization": f"Bearer {register_and_login(client, 'alice')}"}
    assert client.get("/api/jobs/sources").json() == {"adzuna": False}
    assert client.post("/api/jobs/adzuna-search", headers=headers, json={"query": "python"}).status_code == 503

    use_adzuna(monkeypatch, lambda request: httpx.Response(401, json={"exception": "AUTH_FAIL"}))
    assert client.get("/api/jobs/sources").json() == {"adzuna": True}
    rejected = client.post("/api/jobs/adzuna-search", headers=headers, json={"query": "python"})
    assert rejected.status_code == 502
    assert "rejected the API id or key" in rejected.json()["detail"]
    assert "synthetic-key" not in rejected.text
