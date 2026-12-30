import httpx
import pytest

from jobpilot import document_intelligence
from test_accounts import client, register_and_login  # noqa: F401

ENDPOINT = "https://example.cognitiveservices.azure.com"


def make_pdf(pages: list[str]) -> bytes:
    kids = " ".join(f"{3 + 2 * index} 0 R" for index in range(len(pages)))
    font = 3 + 2 * len(pages)
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>",
               f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode()]
    for index, text in enumerate(pages):
        content = f"BT /F1 14 Tf 72 720 Td ({text}) Tj ET"
        objects.append((
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {4 + 2 * index} 0 R "
            f"/Resources << /Font << /F1 {font} 0 R >> >> >>"
        ).encode())
        objects.append(f"<< /Length {len(content)} >>\nstream\n{content}\nendstream".encode())
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    output = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(len(output))
        output += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(output)
    output += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    output += b"".join(f"{offset:010d} 00000 n \n".encode() for offset in offsets)
    output += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(output)


@pytest.fixture
def azure(monkeypatch):
    """Fake Azure service; set `pages`, `location` or `fail` to shape its reply."""
    state = {"pages": 1, "content": "Azure text", "location": f"{ENDPOINT}/operations/1", "fail": False, "calls": []}

    def handler(request: httpx.Request) -> httpx.Response:
        state["calls"].append(request)
        if state["fail"]:
            return httpx.Response(500)
        if request.method == "POST":
            return httpx.Response(202, headers={"Operation-Location": state["location"]})
        return httpx.Response(200, json={"status": "succeeded", "analyzeResult": {
            "content": state["content"], "pages": [{}] * state["pages"],
        }})

    monkeypatch.setenv("DOCUMENT_INTELLIGENCE_ENDPOINT", ENDPOINT)
    monkeypatch.setenv("DOCUMENT_INTELLIGENCE_API_KEY", "synthetic-key")
    monkeypatch.setattr(document_intelligence, "POLL_SECONDS", 0)
    monkeypatch.setattr(document_intelligence, "_client", lambda: httpx.Client(transport=httpx.MockTransport(handler)))
    return state


def upload(client, pdf: bytes, consent: bool) -> dict:  # noqa: F811
    token = register_and_login(client, "alice")
    headers = {"Authorization": f"Bearer {token}"}
    response = client.post(
        "/api/resume", headers=headers, files={"file": ("resume.pdf", pdf, "application/pdf")},
        data={"consent_to_azure": "true" if consent else "false"},
    )
    assert response.status_code == 200
    assert client.get("/api/resume", headers=headers).json()["text"] == response.json()["text"]
    return response.json()


def test_pdf_is_sent_to_azure_only_with_consent(client, azure):  # noqa: F811
    saved = upload(client, make_pdf(["Local text"]), consent=False)
    assert saved["text"] == "Local text"
    assert saved["extraction"] == "local"
    assert azure["calls"] == []


def test_consented_pdf_uses_azure_text(client, azure):  # noqa: F811
    saved = upload(client, make_pdf(["Local text"]), consent=True)
    assert saved["text"] == "Azure text"
    assert saved["extraction"] == "azure"
    assert azure["calls"][0].headers["Ocp-Apim-Subscription-Key"] == "synthetic-key"


def test_local_text_is_kept_when_azure_reads_fewer_pages(client, azure):  # noqa: F811
    saved = upload(client, make_pdf(["Page one", "Page two", "Page three"]), consent=True)
    assert "Page three" in saved["text"]
    assert saved["extraction"] == "local"


def test_azure_failure_falls_back_to_local_reader(client, azure):  # noqa: F811
    azure["fail"] = True
    saved = upload(client, make_pdf(["Local text"]), consent=True)
    assert saved["text"] == "Local text"
    assert saved["extraction"] == "local"


def test_key_is_not_sent_to_a_different_host(azure):
    azure["location"] = "https://attacker.example/operations/1"
    with pytest.raises(ValueError):
        document_intelligence.read_pdf(b"%PDF")
    assert [request.method for request in azure["calls"]] == ["POST"]
