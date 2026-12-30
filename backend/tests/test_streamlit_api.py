import httpx
import pytest

from streamlit_ui.api import ApiClient, ApiError


def client() -> ApiClient:
    return ApiClient("https://jobpilot.test", "token")


def test_api_client_sends_bearer_token_and_parses_json(monkeypatch):
    def handle(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer token"
        return httpx.Response(200, json={"status": "ok"})

    original = httpx.Client
    monkeypatch.setattr(
        httpx, "Client",
        lambda **kwargs: original(transport=httpx.MockTransport(handle), **kwargs),
    )
    assert client().request(
        "GET", "/api/auth/me", authenticated=True,
    ) == {"status": "ok"}


def test_api_client_reports_connection_and_backend_errors(monkeypatch):
    original = httpx.Client
    monkeypatch.setattr(
        httpx, "Client",
        lambda **kwargs: original(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(409, json={"detail": "Conflict"}),
            ),
            **kwargs,
        ),
    )
    with pytest.raises(ApiError, match="Conflict") as error:
        ApiClient("https://jobpilot.test").request("POST", "/api/jobs/search")
    assert error.value.status_code == 409

    monkeypatch.setattr(
        httpx, "Client",
        lambda **kwargs: original(
            transport=httpx.MockTransport(
                lambda request: (_ for _ in ()).throw(httpx.ConnectError("offline", request=request)),
            ),
            **kwargs,
        ),
    )
    with pytest.raises(ApiError, match="could not be reached"):
        ApiClient("https://jobpilot.test").request("GET", "/health")


def test_api_client_parses_sse_events_and_rejects_invalid_data(monkeypatch):
    original = httpx.Client
    payload = 'event: token\ndata: {"text": "answer"}\n\n' \
              'event: complete\ndata: {}\n\n'
    monkeypatch.setattr(
        httpx, "Client",
        lambda **kwargs: original(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(200, content=payload.encode(), headers={
                    "content-type": "text/event-stream",
                }),
            ),
            **kwargs,
        ),
    )
    events = list(ApiClient("https://jobpilot.test", "token").stream("/api/chats/thread/messages"))
    assert events == [
        {"event": "token", "data": {"text": "answer"}},
        {"event": "complete", "data": {}},
    ]

    monkeypatch.setattr(
        httpx, "Client",
        lambda **kwargs: original(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(
                    200, content=b"event: token\ndata: not-json\n\n",
                ),
            ),
            **kwargs,
        ),
    )
    with pytest.raises(ApiError, match="invalid stream"):
        list(ApiClient("https://jobpilot.test", "token").stream("/api/chats/thread/messages"))

def test_stream_reports_backend_refusal_instead_of_crashing(monkeypatch):
    original = httpx.Client
    monkeypatch.setattr(
        httpx, "Client",
        lambda **kwargs: original(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(
                    409, stream=httpx.ByteStream(b'{"detail": "Resume changed"}'),
                    headers={"content-type": "application/json"},
                ),
            ),
            **kwargs,
        ),
    )
    with pytest.raises(ApiError, match="Resume changed") as error:
        list(ApiClient("https://jobpilot.test", "token").stream("/api/preparations/1/start"))
    assert error.value.status_code == 409
