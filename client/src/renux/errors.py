from __future__ import annotations

import httpx


class ApiError(RuntimeError):
    """The server answered with an error, or could not be reached."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def request(http: httpx.Client, method: str, path: str, **kwargs) -> dict:
    try:
        response = http.request(method, path, **kwargs)
    except httpx.HTTPError as exc:
        raise ApiError(f"could not reach {http.base_url}{path.lstrip('/')}: {exc}") from exc
    if response.status_code >= 400:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        raise ApiError(f"{response.status_code}: {detail}", response.status_code)
    return response.json()
