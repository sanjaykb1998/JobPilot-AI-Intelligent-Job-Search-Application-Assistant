import os
import ssl
import time

import httpx
import truststore

API_VERSION = "2024-11-30"
POLL_SECONDS = 1.0
MAX_POLLS = 30


def _settings() -> tuple[str, str] | None:
    endpoint = os.environ.get("DOCUMENT_INTELLIGENCE_ENDPOINT", "").strip().rstrip("/")
    key = os.environ.get("DOCUMENT_INTELLIGENCE_API_KEY", "").strip()
    if not endpoint.startswith("https://") or not key:
        return None
    return endpoint, key


def configured() -> bool:
    return _settings() is not None


def _client() -> httpx.Client:
    return httpx.Client(verify=truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT), timeout=30.0)


def read_pdf(data: bytes) -> tuple[str, int]:
    """Return the text Azure read and the number of pages it covered."""
    settings = _settings()
    if settings is None:
        raise ValueError("Azure AI Document Intelligence is not configured")
    endpoint, key = settings
    headers = {"Ocp-Apim-Subscription-Key": key}
    with _client() as client:
        response = client.post(
            f"{endpoint}/documentintelligence/documentModels/prebuilt-read:analyze",
            params={"api-version": API_VERSION},
            headers={**headers, "Content-Type": "application/pdf"},
            content=data,
        )
        response.raise_for_status()
        operation = httpx.URL(response.headers["Operation-Location"])
        if operation.scheme != "https" or operation.host != httpx.URL(endpoint).host:
            raise ValueError("Azure returned an unexpected operation location")
        for _ in range(MAX_POLLS):
            time.sleep(POLL_SECONDS)
            result = client.get(operation, headers=headers)
            result.raise_for_status()
            body = result.json()
            if body["status"] == "succeeded":
                analysis = body["analyzeResult"]
                return analysis["content"], len(analysis["pages"])
            if body["status"] == "failed":
                raise ValueError("Azure could not analyze the document")
    raise ValueError("Azure analysis timed out")
