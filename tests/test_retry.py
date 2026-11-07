"""Retries, backoff, circuit breaker and the Turso HTTP protocol (with a fake transport)."""
import base64
import unittest

from novamind.db.client import (
    Database,
    DatabaseAuthError,
    DatabaseError,
    DatabaseUnavailable,
    TransientDatabaseError,
    TransportError,
    TransportTimeout,
    TursoBackend,
    decode_value,
    encode_value,
)
from tests.helpers import FakeClock, FlakyBackend


def make(backend, sleeps=None, clock=None, **kwargs):
    async def sleep(delay):
        if sleeps is not None:
            sleeps.append(delay)

    kwargs.setdefault("jitter", 0.0)
    kwargs.setdefault("base_delay", 0.5)
    return Database(backend, sleep=sleep, clock=clock or FakeClock(), **kwargs)


class RetryTests(unittest.IsolatedAsyncioTestCase):
    async def test_retries_with_exponential_backoff_then_succeeds(self):
        sleeps = []
        backend = FlakyBackend([TransientDatabaseError("x"), TransientDatabaseError("y")])
        db = make(backend, sleeps, attempts=3)
        result = await db.fetchone("SELECT 1 AS ok")
        self.assertEqual(result, {"ok": 1})
        self.assertEqual(sleeps, [0.5, 1.0])
        self.assertEqual(backend.calls, 3)
        self.assertTrue(db.health().ok)

    async def test_gives_up_after_all_attempts(self):
        backend = FlakyBackend([TransientDatabaseError("down")] * 5)
        db = make(backend, attempts=3)
        with self.assertRaises(TransientDatabaseError):
            await db.fetchone("SELECT 1")
        self.assertEqual(backend.calls, 3)
        health = db.health()
        self.assertFalse(health.ok)
        self.assertEqual(health.consecutive_failures, 1)
        self.assertIn("TransientDatabaseError", health.last_error)

    async def test_backoff_is_capped(self):
        sleeps = []
        backend = FlakyBackend([TransientDatabaseError("x")] * 5)
        db = make(backend, sleeps, attempts=5, base_delay=1.0, max_delay=3.0)
        with self.assertRaises(TransientDatabaseError):
            await db.fetchone("SELECT 1")
        self.assertEqual(sleeps, [1.0, 2.0, 3.0, 3.0])

    async def test_permanent_errors_are_not_retried(self):
        sleeps = []
        backend = FlakyBackend([DatabaseError("syntax error")])
        db = make(backend, sleeps, attempts=3)
        with self.assertRaises(DatabaseError):
            await db.fetchone("SELECT 1")
        self.assertEqual(backend.calls, 1)
        self.assertEqual(sleeps, [])
        self.assertTrue(db.health().ok)  # a bad query is not an outage

    async def test_auth_errors_are_not_retried_but_counted(self):
        backend = FlakyBackend([DatabaseAuthError("401")])
        db = make(backend, attempts=3)
        with self.assertRaises(DatabaseAuthError):
            await db.fetchone("SELECT 1")
        self.assertEqual(backend.calls, 1)
        self.assertEqual(db.health().consecutive_failures, 1)

    async def test_circuit_breaker_fails_fast_then_recovers(self):
        clock = FakeClock()
        backend = FlakyBackend([TransientDatabaseError("x")] * 2)
        db = make(backend, clock=clock, attempts=1, breaker_threshold=2, breaker_cooldown=30)
        for _ in range(2):
            with self.assertRaises(TransientDatabaseError):
                await db.fetchone("SELECT 1")
        self.assertTrue(db.health().breaker_open)
        calls = backend.calls
        with self.assertRaises(DatabaseUnavailable):
            await db.fetchone("SELECT 1")
        self.assertEqual(backend.calls, calls)  # did not touch the backend
        clock.advance(31)
        self.assertEqual(await db.fetchone("SELECT 1 AS ok"), {"ok": 1})
        self.assertTrue(db.health().ok)
        self.assertFalse(db.health().breaker_open)

    async def test_ping_never_raises(self):
        db = make(FlakyBackend([DatabaseError("nope")]), attempts=1)
        self.assertFalse(await db.ping())
        self.assertTrue(await db.ping())

    async def test_last_error_is_redacted(self):
        secret = "123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi"
        db = make(FlakyBackend([TransientDatabaseError(f"bad {secret}")]), attempts=1)
        with self.assertRaises(TransientDatabaseError):
            await db.fetchone("SELECT 1")
        self.assertNotIn(secret, db.health().last_error)


# --------------------------------------------------------------------------- Turso protocol
class FakeTransport:
    """Records requests and returns scripted (status, json, text) responses."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []
        self.closed = False

    async def post_json(self, path, payload):
        self.requests.append((path, payload))
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    async def aclose(self):
        self.closed = True


def ok_execute(cols, rows, affected=0, last=None):
    return (
        200,
        {
            "results": [
                {
                    "type": "ok",
                    "response": {
                        "type": "execute",
                        "result": {
                            "cols": [{"name": c} for c in cols],
                            "rows": rows,
                            "affected_row_count": affected,
                            "last_insert_rowid": last,
                        },
                    },
                },
                {"type": "ok", "response": {"type": "close"}},
            ]
        },
        "",
    )


def turso(responses):
    transport = FakeTransport(responses)
    return TursoBackend("libsql://demo-db.turso.io", "token", transport=transport), transport


class TursoProtocolTests(unittest.IsolatedAsyncioTestCase):
    async def test_execute_encodes_params_and_decodes_rows(self):
        backend, transport = turso(
            [ok_execute(["id", "name", "score", "blob", "n"],
                        [[{"type": "integer", "value": "9007199254740993"},
                          {"type": "text", "value": "héllo"},
                          {"type": "float", "value": 1.5},
                          {"type": "blob", "base64": base64.b64encode(b"hi").decode()},
                          {"type": "null"}]], affected=1, last="7")]
        )
        result = await backend.execute("SELECT ?, ?, ?, ?, ?", (5, "a", 2.5, b"x", None))
        path, payload = transport.requests[0]
        self.assertEqual(path, "/v2/pipeline")
        stmt = payload["requests"][0]["stmt"]
        self.assertEqual(
            stmt["args"],
            [
                {"type": "integer", "value": "5"},
                {"type": "text", "value": "a"},
                {"type": "float", "value": 2.5},
                {"type": "blob", "base64": base64.b64encode(b"x").decode()},
                {"type": "null"},
            ],
        )
        self.assertEqual(payload["requests"][-1], {"type": "close"})
        self.assertEqual(
            result.rows,
            [{"id": 9007199254740993, "name": "héllo", "score": 1.5, "blob": b"hi", "n": None}],
        )
        self.assertEqual((result.rows_affected, result.last_insert_rowid), (1, 7))

    async def test_base_url_is_converted_to_https(self):
        backend, _ = turso([])
        self.assertEqual(backend.base_url, "https://demo-db.turso.io")

    async def test_batch_builds_a_conditional_transaction(self):
        step_results = [{"cols": [], "rows": []}] * 4 + [None]
        response = (
            200,
            {"results": [
                {"type": "ok", "response": {"type": "batch", "result": {
                    "step_results": step_results, "step_errors": [None] * 5}}},
                {"type": "ok", "response": {"type": "close"}},
            ]},
            "",
        )
        backend, transport = turso([response])
        out = await backend.batch([("INSERT INTO t VALUES(?)", (1,)), ("DELETE FROM u", ())])
        self.assertEqual(len(out), 2)
        steps = transport.requests[0][1]["requests"][0]["batch"]["steps"]
        self.assertEqual(len(steps), 5)  # BEGIN, 2 statements, COMMIT, ROLLBACK
        self.assertEqual(steps[0]["stmt"]["sql"], "BEGIN")
        self.assertEqual(steps[1]["condition"], {"type": "ok", "step": 0})
        self.assertEqual(steps[2]["condition"], {"type": "ok", "step": 1})
        self.assertEqual(steps[3], {"stmt": {"sql": "COMMIT"}, "condition": {"type": "ok", "step": 2}})
        self.assertEqual(steps[4]["stmt"]["sql"], "ROLLBACK")
        self.assertEqual(steps[4]["condition"], {"type": "not", "cond": {"type": "ok", "step": 3}})

    async def test_batch_step_error_raises_and_is_not_retriable(self):
        response = (
            200,
            {"results": [
                {"type": "ok", "response": {"type": "batch", "result": {
                    "step_results": [{"cols": [], "rows": []}, None, None, None],
                    "step_errors": [None, {"message": "UNIQUE constraint failed", "code": "SQLITE_CONSTRAINT"}, None, None]}}},
                {"type": "ok", "response": {"type": "close"}},
            ]},
            "",
        )
        backend, _ = turso([response])
        with self.assertRaises(DatabaseError) as ctx:
            await backend.batch([("INSERT INTO t VALUES(1)", ())])
        self.assertNotIsInstance(ctx.exception, TransientDatabaseError)
        self.assertIn("UNIQUE", str(ctx.exception))

    async def test_sql_error_in_execute(self):
        backend, _ = turso([(200, {"results": [{"type": "error", "error": {"message": "no such table: x", "code": "SQLITE_ERROR"}}, {"type": "ok", "response": {"type": "close"}}]}, "")])
        with self.assertRaises(DatabaseError):
            await backend.execute("SELECT * FROM x")

    async def test_busy_error_is_transient(self):
        backend, _ = turso([(200, {"results": [{"type": "error", "error": {"message": "database is locked"}}, {"type": "ok"}]}, "")])
        with self.assertRaises(TransientDatabaseError):
            await backend.execute("SELECT 1")

    async def test_http_status_mapping(self):
        cases = [
            ((401, None, ""), DatabaseAuthError),
            ((403, None, ""), DatabaseAuthError),
            ((429, None, ""), TransientDatabaseError),
            ((503, None, ""), TransientDatabaseError),
            ((200, None, ""), TransientDatabaseError),  # body was not JSON
            ((400, None, "bad request"), DatabaseError),
        ]
        for response, expected in cases:
            backend, _ = turso([response])
            with self.assertRaises(expected, msg=str(response)):
                await backend.execute("SELECT 1")

    async def test_network_failures_are_transient(self):
        for error in (TransportTimeout("t"), TransportError("ConnectError")):
            backend, _ = turso([error])
            with self.assertRaises(TransientDatabaseError):
                await backend.execute("SELECT 1")

    async def test_database_retries_turso_server_errors(self):
        backend, transport = turso([(503, None, ""), (503, None, ""), ok_execute(["ok"], [[{"type": "integer", "value": "1"}]])])
        db = make(backend, attempts=3)
        self.assertEqual(await db.fetchone("SELECT 1 AS ok"), {"ok": 1})
        self.assertEqual(len(transport.requests), 3)

    async def test_close_closes_transport(self):
        backend, transport = turso([])
        await backend.close()
        self.assertTrue(transport.closed)

    def test_value_roundtrip(self):
        for value in (None, 0, -5, 2**62, 3.25, "text ünïcode 😀", b"\x00\x01binary"):
            self.assertEqual(decode_value(encode_value(value)), value)
        self.assertEqual(encode_value(True), {"type": "integer", "value": "1"})
        with self.assertRaises(DatabaseError):
            encode_value(object())


if __name__ == "__main__":
    unittest.main()
