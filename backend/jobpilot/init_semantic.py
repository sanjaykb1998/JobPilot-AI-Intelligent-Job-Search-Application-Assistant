import hashlib
import os
import ssl
import tempfile
from pathlib import Path

import httpx
import truststore
from chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2 import ONNXMiniLM_L6_V2

MAX_MODEL_BYTES = 250_000_000


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    model = ONNXMiniLM_L6_V2
    directory = Path(model.DOWNLOAD_PATH)
    archive = directory / model.ARCHIVE_FILENAME
    directory.mkdir(parents=True, exist_ok=True)
    if archive.exists():
        if file_digest(archive) != model._MODEL_SHA256:
            raise SystemExit("Existing Chroma model archive failed integrity verification; inspect the cache before retrying.")
        print("Chroma model archive is already available.")
        return
    context = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=directory, prefix="jobpilot-model-", suffix=".tmp", delete=False) as target:
            temporary_path = Path(target.name)
            digest = hashlib.sha256()
            size = 0
            with httpx.Client(verify=context, timeout=60, follow_redirects=True) as client:
                with client.stream("GET", model.MODEL_DOWNLOAD_URL) as response:
                    response.raise_for_status()
                    for chunk in response.iter_bytes():
                        size += len(chunk)
                        if size > MAX_MODEL_BYTES:
                            raise ValueError("Chroma model archive exceeds the download limit")
                        digest.update(chunk)
                        target.write(chunk)
        if digest.hexdigest() != model._MODEL_SHA256:
            raise ValueError("Chroma model archive failed integrity verification")
        try:
            os.link(temporary_path, archive)
        except FileExistsError:
            if file_digest(archive) != model._MODEL_SHA256:
                raise ValueError("Concurrent Chroma model archive failed integrity verification")
        print("Chroma model archive downloaded and verified.")
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
