"""Shared test helpers."""
from __future__ import annotations

from typing import Any, List, Optional, Sequence

from novamind.db.client import Database, DatabaseError, SqliteBackend
from novamind.db.repo import Repository


class FakeClock:
    def __init__(self, start: float = 1000.0):
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class FlakyBackend:
    """Delegates to an in-memory SQLite backend but raises scripted errors first."""

    name = "flaky"
    remote = True

    def __init__(self, errors: Optional[List[Exception]] = None):
        self.errors = list(errors or [])
        self.calls = 0
        self.inner = SqliteBackend(":memory:")

    def _maybe_fail(self) -> None:
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)

    async def execute(self, sql: str, params: Sequence[Any] = ()):
        self._maybe_fail()
        return await self.inner.execute(sql, params)

    async def batch(self, statements):
        self._maybe_fail()
        return await self.inner.batch(statements)

    async def close(self) -> None:
        await self.inner.close()


class CountingBackend(SqliteBackend):
    def __init__(self):
        super().__init__(":memory:")
        self.calls = 0

    async def execute(self, sql, params=()):
        self.calls += 1
        return await super().execute(sql, params)

    async def batch(self, statements):
        self.calls += 1
        return await super().batch(statements)


def make_db(backend=None, **kwargs) -> Database:
    kwargs.setdefault("jitter", 0.0)

    async def no_sleep(_delay: float) -> None:
        return None

    kwargs.setdefault("sleep", no_sleep)
    return Database(backend or SqliteBackend(":memory:"), **kwargs)


def make_repo(db: Optional[Database] = None, **kwargs) -> Repository:
    return Repository(db or make_db(), **kwargs)
