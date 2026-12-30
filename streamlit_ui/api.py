import json
from collections.abc import Iterator
from typing import Any

import httpx

DEFAULT_TIMEOUT = 30.0


class ApiError(Exception):
    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


class ApiClient:
    def __init__(self, base_url: str, token: str | None = None):
        self.base_url = base_url.rstrip("/")
        self.token = token

    def _headers(self, authenticated: bool) -> dict[str, str]:
        if authenticated and not self.token:
            raise ApiError(401, "Sign in to continue.")
        return {"Authorization": f"Bearer {self.token}"} if authenticated else {}

    def request(
        self,
        method: str,
        path: str,
        *,
        authenticated: bool = False,
        expected: int | tuple[int, ...] = (200, 201, 204),
        **kwargs: Any,
    ) -> Any:
        headers = {**self._headers(authenticated), **kwargs.pop("headers", {})}
        try:
            with httpx.Client(base_url=self.base_url, timeout=DEFAULT_TIMEOUT, verify=True) as client:
                response = client.request(method, path, headers=headers, **kwargs)
        except httpx.RequestError as exc:
            raise ApiError(503, "The JobPilot backend could not be reached.") from exc
        allowed = (expected,) if isinstance(expected, int) else expected
        if response.status_code not in allowed:
            try:
                detail = response.json().get("detail", "The request failed.")
            except (json.JSONDecodeError, AttributeError):
                detail = "The request failed."
            if isinstance(detail, list):
                detail = "; ".join(str(item.get("msg", item)) for item in detail)
            raise ApiError(response.status_code, str(detail))
        if response.status_code == 204 or not response.content:
            return None
        return response.json()

    def stream(
        self,
        path: str,
        *,
        authenticated: bool = True,
        **kwargs: Any,
    ) -> Iterator[dict[str, Any]]:
        headers = self._headers(authenticated)
        try:
            with httpx.Client(base_url=self.base_url, timeout=None, verify=True) as client:
                with client.stream("POST", path, headers=headers, **kwargs) as response:
                    if response.status_code != 200:
                        response.read()
                        try:
                            detail = response.json().get("detail", "The stream could not be opened.")
                        except (json.JSONDecodeError, AttributeError):
                            detail = "The stream could not be opened."
                        raise ApiError(response.status_code, str(detail))
                    event = ""
                    for line in response.iter_lines():
                        if not line:
                            event = ""
                            continue
                        if line.startswith("event:"):
                            event = line[6:].strip()
                        elif line.startswith("data:"):
                            data = line[5:].strip()
                            try:
                                payload = json.loads(data)
                            except json.JSONDecodeError as exc:
                                raise ApiError(502, "The backend returned an invalid stream event.") from exc
                            yield {"event": event, "data": payload}
        except httpx.RequestError as exc:
            raise ApiError(503, "The JobPilot stream disconnected.") from exc
