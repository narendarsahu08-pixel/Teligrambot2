"""Database access layer.

* ``TursoBackend``  - talks to Turso Cloud over its HTTP API ("Hrana over HTTP") using httpx.
* ``SqliteBackend`` - local SQLite file; used as a fallback when Turso is not configured and in tests.
* ``Database``      - wraps a backend with timeouts, retries with exponential backoff, a circuit
                      breaker (fail fast while the database is down) and health tracking.

Only parameterised SQL is ever sent; values are never interpolated into SQL strings.
"""
from __future__ import annotations

import asyncio
import base64
import logging
import random
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

from novamind.config import Config, normalize_turso_url
from novamind.logging_setup import redact

logger = logging.getLogger(__name__)

Statement = Tuple[str, Sequence[Any]]


# --------------------------------------------------------------------------- errors
class DatabaseError(Exception):
    """Any database failure that is not worth retrying (bad SQL, bad data, ...)."""


class TransientDatabaseError(DatabaseError):
    """Temporary failure (timeout, network, 5xx, locked). Safe to retry."""


class DatabaseAuthError(DatabaseError):
    """The database rejected our credentials."""


class DatabaseUnavailable(DatabaseError):
    """The circuit breaker is open: the database is failing, so calls fail fast."""


# --------------------------------------------------------------------------- result type
@dataclass
class Result:
    rows: List[Dict[str, Any]] = field(default_factory=list)
    rows_affected: int = 0
    last_insert_rowid: Optional[int] = None


# --------------------------------------------------------------------------- SQLite backend
class SqliteBackend:
    """Local SQLite database. NOT persistent on Render's free plan (ephemeral disk)."""

    name = "sqlite"
    remote = False

    def __init__(self, path: str = ":memory:"):
        self.path = path
        self._lock = threading.Lock()
        # isolation_level=None -> autocommit; transactions are managed explicitly in batch().
        self._conn: Optional[sqlite3.Connection] = sqlite3.connect(
            path, check_same_thread=False, isolation_level=None
        )
        if path != ":memory:":
            try:
                self._conn.execute("PRAGMA journal_mode=WAL")
            except sqlite3.Error:
                pass

    def _run_one(self, sql: str, params: Sequence[Any]) -> Result:
        assert self._conn is not None
        cur = self._conn.execute(sql, tuple(params))
        try:
            rows: List[Dict[str, Any]] = []
            if cur.description:
                cols = [d[0] for d in cur.description]
                rows = [dict(zip(cols, r)) for r in cur.fetchall()]
            affected = cur.rowcount if cur.rowcount and cur.rowcount > 0 else 0
            last = cur.lastrowid if cur.lastrowid else None
            return Result(rows, affected, last)
        finally:
            cur.close()

    def _execute_sync(self, sql: str, params: Sequence[Any]) -> Result:
        with self._lock:
            return self._run_one(sql, params)

    def _batch_sync(self, statements: List[Statement]) -> List[Result]:
        with self._lock:
            assert self._conn is not None
            self._conn.execute("BEGIN")
            try:
                results = [self._run_one(sql, params) for sql, params in statements]
                self._conn.execute("COMMIT")
                return results
            except BaseException:
                try:
                    self._conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise

    async def _call(self, fn, *args):
        if self._conn is None:
            raise DatabaseError("Database is closed")
        try:
            return await asyncio.to_thread(fn, *args)
        except sqlite3.OperationalError as exc:
            message = str(exc).lower()
            if "locked" in message or "busy" in message:
                raise TransientDatabaseError(f"SQLite busy: {exc}") from exc
            raise DatabaseError(f"SQLite error: {exc}") from exc
        except sqlite3.Error as exc:
            raise DatabaseError(f"SQLite error: {exc}") from exc

    async def execute(self, sql: str, params: Sequence[Any] = ()) -> Result:
        return await self._call(self._execute_sync, sql, params)

    async def batch(self, statements: Sequence[Statement]) -> List[Result]:
        statements = list(statements)
        if not statements:
            return []
        return await self._call(self._batch_sync, statements)

    async def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None


# --------------------------------------------------------------------------- HTTP transport
class TransportError(Exception):
    """Network-level failure (connection refused, DNS, reset, ...)."""


class TransportTimeout(TransportError):
    """The request timed out."""


class HttpxTransport:
    """Thin async JSON-over-HTTP client built on httpx (installed with python-telegram-bot)."""

    def __init__(self, base_url: str, token: str, timeout: float = 15.0):
        try:
            import httpx
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise DatabaseError(
                "The 'httpx' package is required to use Turso. Add it to requirements.txt."
            ) from exc
        self._httpx = httpx
        self._client = httpx.AsyncClient(
            base_url=base_url,
            headers={"Authorization": f"Bearer {token}"},
            timeout=httpx.Timeout(timeout),
        )

    async def post_json(self, path: str, payload: Any) -> Tuple[int, Any, str]:
        httpx = self._httpx
        try:
            response = await self._client.post(path, json=payload)
        except httpx.TimeoutException as exc:
            raise TransportTimeout("timeout") from exc
        except httpx.HTTPError as exc:
            # Only the exception class name: never include request details in messages.
            raise TransportError(type(exc).__name__) from exc
        try:
            data = response.json()
        except ValueError:
            data = None
        text = response.text[:300] if response.status_code != 200 else ""
        return response.status_code, data, text

    async def aclose(self) -> None:
        await self._client.aclose()


# --------------------------------------------------------------------------- Turso backend
def encode_value(value: Any) -> Dict[str, Any]:
    """Python value -> Hrana typed value."""
    if value is None:
        return {"type": "null"}
    if isinstance(value, bool):
        return {"type": "integer", "value": str(int(value))}
    if isinstance(value, int):
        return {"type": "integer", "value": str(value)}
    if isinstance(value, float):
        return {"type": "float", "value": value}
    if isinstance(value, str):
        return {"type": "text", "value": value}
    if isinstance(value, (bytes, bytearray)):
        return {"type": "blob", "base64": base64.b64encode(bytes(value)).decode("ascii")}
    raise DatabaseError(f"Unsupported SQL parameter type: {type(value).__name__}")


def decode_value(value: Dict[str, Any]) -> Any:
    """Hrana typed value -> Python value."""
    kind = value.get("type")
    if kind == "null":
        return None
    if kind == "integer":
        return int(value["value"])
    if kind == "float":
        return float(value["value"])
    if kind == "text":
        return value["value"]
    if kind == "blob":
        raw = value.get("base64", "")
        return base64.b64decode(raw + "=" * (-len(raw) % 4))
    raise DatabaseError(f"Unknown value type from Turso: {kind}")


def _statement(sql: str, params: Sequence[Any]) -> Dict[str, Any]:
    return {"sql": sql, "args": [encode_value(p) for p in params]}


def _parse_result(result: Dict[str, Any]) -> Result:
    try:
        cols = [c.get("name") for c in result.get("cols", [])]
        rows = [
            dict(zip(cols, [decode_value(v) for v in row])) for row in result.get("rows", [])
        ]
        last = result.get("last_insert_rowid")
        return Result(
            rows=rows,
            rows_affected=int(result.get("affected_row_count") or 0),
            last_insert_rowid=int(last) if last not in (None, "") else None,
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise DatabaseError("Unexpected result format from Turso") from exc


def _classify_error(err: Any) -> DatabaseError:
    message, code = "Turso error", ""
    if isinstance(err, dict):
        message = str(err.get("message") or message)
        code = str(err.get("code") or "")
    low = f"{message} {code}".lower()
    text = f"{code}: {message}" if code else message
    if "busy" in low or "locked" in low or "stream expired" in low:
        return TransientDatabaseError(text)
    return DatabaseError(text)


class TursoBackend:
    """Turso Cloud over HTTP (https://<db>.turso.io/v2/pipeline)."""

    name = "turso"
    remote = True

    def __init__(self, url: str, token: str, *, transport: Any = None, timeout: float = 15.0):
        self.base_url = normalize_turso_url(url)
        self._transport = transport or HttpxTransport(self.base_url, token, timeout)

    async def _pipeline(self, requests: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        body = {"requests": list(requests) + [{"type": "close"}]}
        try:
            status, data, text = await self._transport.post_json("/v2/pipeline", body)
        except TransportTimeout as exc:
            raise TransientDatabaseError("Turso request timed out") from exc
        except TransportError as exc:
            raise TransientDatabaseError(f"Turso connection problem ({exc})") from exc

        if status in (401, 403):
            raise DatabaseAuthError(f"Turso rejected the credentials (HTTP {status})")
        if status == 429 or status >= 500:
            raise TransientDatabaseError(f"Turso HTTP {status}")
        if status != 200:
            raise DatabaseError(f"Turso HTTP {status}: {text}")
        if not isinstance(data, dict) or not isinstance(data.get("results"), list):
            raise TransientDatabaseError("Turso returned an unexpected response")
        results = data["results"]
        if len(results) < len(requests):
            raise TransientDatabaseError("Turso returned an incomplete response")
        return results

    @staticmethod
    def _raise_if_error(entry: Dict[str, Any]) -> None:
        if entry.get("type") == "error":
            raise _classify_error(entry.get("error"))

    async def execute(self, sql: str, params: Sequence[Any] = ()) -> Result:
        results = await self._pipeline([{"type": "execute", "stmt": _statement(sql, params)}])
        entry = results[0]
        self._raise_if_error(entry)
        try:
            payload = entry["response"]["result"]
        except (KeyError, TypeError) as exc:
            raise DatabaseError("Unexpected response from Turso") from exc
        return _parse_result(payload)

    async def batch(self, statements: Sequence[Statement]) -> List[Result]:
        """Run statements in ONE transaction: all succeed, or none are applied."""
        statements = list(statements)
        if not statements:
            return []
        n = len(statements)
        steps: List[Dict[str, Any]] = [{"stmt": {"sql": "BEGIN"}}]
        for i, (sql, params) in enumerate(statements):
            steps.append({"stmt": _statement(sql, params), "condition": {"type": "ok", "step": i}})
        steps.append({"stmt": {"sql": "COMMIT"}, "condition": {"type": "ok", "step": n}})
        steps.append(
            {
                "stmt": {"sql": "ROLLBACK"},
                "condition": {"type": "not", "cond": {"type": "ok", "step": n + 1}},
            }
        )
        results = await self._pipeline([{"type": "batch", "batch": {"steps": steps}}])
        entry = results[0]
        self._raise_if_error(entry)
        try:
            payload = entry["response"]["result"]
            step_results = payload["step_results"]
            step_errors = payload["step_errors"]
        except (KeyError, TypeError) as exc:
            raise DatabaseError("Unexpected batch response from Turso") from exc

        for err in step_errors:
            if err:
                raise _classify_error(err)
        out: List[Result] = []
        for idx in range(1, n + 1):
            if idx >= len(step_results) or step_results[idx] is None:
                raise DatabaseError("Transaction was not completed by Turso")
            out.append(_parse_result(step_results[idx]))
        return out

    async def close(self) -> None:
        closer = getattr(self._transport, "aclose", None)
        if closer is not None:
            await closer()


# --------------------------------------------------------------------------- health + Database
@dataclass
class HealthStatus:
    backend: str
    ok: bool
    consecutive_failures: int
    last_error: Optional[str]
    last_ok_at: Optional[float]
    breaker_open: bool


class Database:
    """Backend + timeouts/retries (exponential backoff) + circuit breaker + health info."""

    def __init__(
        self,
        backend: Any,
        *,
        attempts: int = 3,
        base_delay: float = 0.5,
        max_delay: float = 5.0,
        jitter: float = 0.2,
        breaker_threshold: int = 3,
        breaker_cooldown: float = 30.0,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._backend = backend
        self._attempts = max(1, attempts)
        self._base_delay = base_delay
        self._max_delay = max_delay
        self._jitter = jitter
        self._threshold = max(1, breaker_threshold)
        self._cooldown = breaker_cooldown
        self._sleep = sleep
        self._clock = clock
        self._failures = 0
        self._open_until = 0.0
        self._last_error: Optional[str] = None
        self._last_ok_at: Optional[float] = None

    # ------------------------------------------------------------------ info
    @property
    def backend_name(self) -> str:
        return self._backend.name

    @property
    def is_persistent(self) -> bool:
        """True when data survives Render restarts (a remote database)."""
        return bool(getattr(self._backend, "remote", False))

    def health(self) -> HealthStatus:
        return HealthStatus(
            backend=self._backend.name,
            ok=self._failures == 0,
            consecutive_failures=self._failures,
            last_error=self._last_error,
            last_ok_at=self._last_ok_at,
            breaker_open=self._open_until > self._clock(),
        )

    # ------------------------------------------------------------------ internals
    def _delay(self, attempt: int) -> float:
        delay = min(self._max_delay, self._base_delay * (2 ** attempt))
        if self._jitter > 0:
            delay += random.uniform(0, delay * self._jitter)
        return delay

    def _record_failure(self, exc: Exception) -> None:
        self._failures += 1
        self._last_error = f"{type(exc).__name__}: {redact(str(exc))[:200]}"
        if self._failures >= self._threshold:
            self._open_until = self._clock() + self._cooldown
            logger.error(
                "Database failing (%d in a row); pausing calls for %.0fs. Last error: %s",
                self._failures,
                self._cooldown,
                self._last_error,
            )

    def _record_success(self) -> None:
        if self._failures:
            logger.info("Database recovered after %d failed operation(s).", self._failures)
        self._failures = 0
        self._open_until = 0.0
        self._last_error = None
        self._last_ok_at = time.time()

    async def _run(self, operation: Callable[[], Awaitable[Any]]) -> Any:
        if self._open_until > self._clock():
            raise DatabaseUnavailable("Database temporarily unavailable; try again shortly.")
        for attempt in range(self._attempts):
            try:
                result = await operation()
            except TransientDatabaseError as exc:
                if attempt < self._attempts - 1:
                    delay = self._delay(attempt)
                    logger.warning(
                        "Database call failed (%s); retry %d/%d in %.1fs",
                        redact(str(exc))[:120],
                        attempt + 1,
                        self._attempts - 1,
                        delay,
                    )
                    await self._sleep(delay)
                    continue
                self._record_failure(exc)
                raise
            except DatabaseAuthError as exc:
                self._record_failure(exc)
                raise
            else:
                self._record_success()
                return result
        raise DatabaseError("unreachable")  # pragma: no cover

    # ------------------------------------------------------------------ public API
    async def execute(self, sql: str, params: Sequence[Any] = ()) -> Result:
        return await self._run(lambda: self._backend.execute(sql, tuple(params)))

    async def fetchall(self, sql: str, params: Sequence[Any] = ()) -> List[Dict[str, Any]]:
        return (await self.execute(sql, params)).rows

    async def fetchone(self, sql: str, params: Sequence[Any] = ()) -> Optional[Dict[str, Any]]:
        rows = await self.fetchall(sql, params)
        return rows[0] if rows else None

    async def batch(self, statements: Sequence[Statement]) -> List[Result]:
        statements = [(sql, tuple(params)) for sql, params in statements]
        return await self._run(lambda: self._backend.batch(statements))

    async def ping(self) -> bool:
        """Live check. Never raises."""
        try:
            await self.fetchone("SELECT 1 AS ok")
            return True
        except DatabaseError:
            return False

    async def close(self) -> None:
        try:
            await self._backend.close()
        except Exception as exc:  # closing must never crash shutdown
            logger.warning("Error while closing database: %s", redact(str(exc)))


def create_database(config: Config) -> Database:
    """Turso when configured, otherwise a local SQLite file (with a loud warning)."""
    if config.uses_turso:
        backend: Any = TursoBackend(config.turso_url, config.turso_token)  # type: ignore[arg-type]
        logger.info("Using Turso database at %s", urlparse(backend.base_url).hostname)
    else:
        backend = SqliteBackend(config.sqlite_path)
        logger.warning(
            "Using LOCAL SQLite file '%s'. On Render's free plan this is wiped on every "
            "restart. Configure TURSO_DATABASE_URL and TURSO_AUTH_TOKEN for persistent storage.",
            config.sqlite_path,
        )
    return Database(backend)
