"""Async HTTP layer for AI providers, built on ``httpx.AsyncClient``.

Adapters depend only on the tiny ``AsyncHttp`` interface (one ``request`` coroutine), so tests can
inject a fake. Security notes:
* redirects are never followed (credentials are never forwarded to another host);
* response bodies are only returned as JSON, plus a short text snippet for error responses;
* request headers (which hold API keys) are never logged or included in exceptions.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Protocol


class HttpError(Exception):
    """Network-level failure (DNS, connection, TLS, reset...). Message never contains headers."""


class HttpTimeout(HttpError):
    """The request timed out."""


@dataclass
class HttpResult:
    status: int
    headers: Dict[str, str] = field(default_factory=dict)  # lower-cased names
    data: Any = None                                       # parsed JSON, or None
    text: str = ""                                         # short snippet, only for non-2xx


class AsyncHttp(Protocol):
    """The only HTTP interface adapters use (implemented by ``HttpxClient`` and by test fakes)."""

    async def request(
        self,
        method: str,
        url: str,
        *,
        headers: Optional[Dict[str, str]] = None,
        json: Any = None,
        timeout: float = 30.0,
    ) -> HttpResult: ...


class HttpxClient:
    """Shared ``httpx.AsyncClient`` used for every provider call. Create it inside the running loop."""

    is_real = True  # only this transport talks to real providers; test fakes do not set it

    def __init__(self, *, max_connections: int = 20, httpx_module: Any = None):
        httpx = httpx_module
        if httpx is None:
            try:
                import httpx  # type: ignore[no-redef]
            except ImportError as exc:  # pragma: no cover - depends on the environment
                raise RuntimeError("The 'httpx' package is required. Add it to requirements.txt.") from exc
        self._httpx = httpx
        self._client = httpx.AsyncClient(
            follow_redirects=False,
            limits=httpx.Limits(max_connections=max_connections, max_keepalive_connections=max_connections),
        )

    async def request(
        self,
        method: str,
        url: str,
        *,
        headers: Optional[Dict[str, str]] = None,
        json: Any = None,
        timeout: float = 30.0,
    ) -> HttpResult:
        httpx = self._httpx
        try:
            response = await self._client.request(
                method, url, headers=headers, json=json, timeout=httpx.Timeout(timeout)
            )
        except httpx.TimeoutException as exc:
            raise HttpTimeout("timeout") from exc
        except httpx.HTTPError as exc:
            raise HttpError(type(exc).__name__) from exc
        try:
            data = response.json()
        except ValueError:
            data = None
        ok = 200 <= response.status_code < 300
        text = "" if ok else response.text[:300]
        return HttpResult(
            status=response.status_code,
            headers={k.lower(): v for k, v in response.headers.items()},
            data=data,
            text=text,
        )

    async def aclose(self) -> None:
        await self._client.aclose()
