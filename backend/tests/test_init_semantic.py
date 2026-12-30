import hashlib
from types import SimpleNamespace

import httpx
import pytest

from jobpilot import init_semantic


def test_model_setup_downloads_verified_archive_and_reuses_it(tmp_path, monkeypatch):
    data = b"synthetic model archive"
    model = SimpleNamespace(
        DOWNLOAD_PATH=str(tmp_path), ARCHIVE_FILENAME="model.tar.gz",
        MODEL_DOWNLOAD_URL="https://example.com/model",
        _MODEL_SHA256=hashlib.sha256(data).hexdigest(),
    )
    monkeypatch.setattr(init_semantic, "ONNXMiniLM_L6_V2", model)
    http_client = httpx.Client
    requests = []

    def handle(request):
        requests.append(request)
        return httpx.Response(200, content=data)

    monkeypatch.setattr(init_semantic.httpx, "Client", lambda **kwargs: http_client(
        transport=httpx.MockTransport(handle),
    ))
    init_semantic.main()
    init_semantic.main()
    assert (tmp_path / "model.tar.gz").read_bytes() == data
    assert len(requests) == 1
    assert sorted(path.name for path in tmp_path.iterdir()) == ["model.tar.gz"]


def test_model_setup_rejects_bad_checksum_without_leaving_archive(tmp_path, monkeypatch):
    model = SimpleNamespace(
        DOWNLOAD_PATH=str(tmp_path), ARCHIVE_FILENAME="model.tar.gz",
        MODEL_DOWNLOAD_URL="https://example.com/model", _MODEL_SHA256="0" * 64,
    )
    monkeypatch.setattr(init_semantic, "ONNXMiniLM_L6_V2", model)
    http_client = httpx.Client
    monkeypatch.setattr(init_semantic.httpx, "Client", lambda **kwargs: http_client(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, content=b"bad")),
    ))
    with pytest.raises(ValueError, match="integrity verification"):
        init_semantic.main()
    assert list(tmp_path.iterdir()) == []
