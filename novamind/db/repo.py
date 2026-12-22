"""User/chat-scoped data access with RAM caching.

Isolation: every query is keyed by ``chat_id`` (a private chat's id equals the user's id) or
``user_id`` and uses bound parameters. Handlers never write SQL; they only call this class.

Caching: recent history and model choices are kept in small LRU caches so normal chatting does
not need a database round trip. The database is the source of truth after a restart.
"""
from __future__ import annotations

import asyncio
import dataclasses
import logging
import time
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Sequence

from novamind.db.client import Database, DatabaseError
from novamind.db.migrations import migrate
from novamind.providers.types import UserPref

logger = logging.getLogger(__name__)

COUNTER_NAMES = ("messages", "images", "errors", "searches")

_UPSERT_USER = (
    "INSERT INTO users(user_id, first_seen, last_seen, message_count) VALUES(?, ?, ?, ?) "
    "ON CONFLICT(user_id) DO UPDATE SET last_seen = excluded.last_seen, "
    "message_count = users.message_count + excluded.message_count"
)
_INSERT_MESSAGE = (
    "INSERT INTO messages(chat_id, role, content, created_at) VALUES(?, ?, ?, ?)"
)
# Keep only the newest N messages of a chat.
_PRUNE = (
    "DELETE FROM messages WHERE chat_id = ? AND id <= "
    "(SELECT id FROM messages WHERE chat_id = ? ORDER BY id DESC LIMIT 1 OFFSET ?)"
)
_INCR_COUNTER = (
    "INSERT INTO counters(name, value) VALUES(?, ?) "
    "ON CONFLICT(name) DO UPDATE SET value = counters.value + excluded.value"
)
_SET_MODEL = (
    "INSERT INTO chat_settings(chat_id, model, updated_at) VALUES(?, ?, ?) "
    "ON CONFLICT(chat_id) DO UPDATE SET model = excluded.model, updated_at = excluded.updated_at"
)
_SET_META = (
    "INSERT INTO meta(key, value) VALUES(?, ?) "
    "ON CONFLICT(key) DO UPDATE SET value = excluded.value"
)
_INCR_META_INT = (
    "INSERT INTO meta(key, value) VALUES(?, ?) "
    "ON CONFLICT(key) DO UPDATE SET "
    "value = CAST(CAST(meta.value AS INTEGER) + CAST(excluded.value AS INTEGER) AS TEXT)"
)
_SET_PREF = (
    "INSERT INTO user_ai_prefs(user_id, mode, provider, model_key, fallback, updated_at) VALUES(?, ?, ?, ?, ?, ?) "
    "ON CONFLICT(user_id) DO UPDATE SET mode = excluded.mode, provider = excluded.provider, "
    "model_key = excluded.model_key, fallback = excluded.fallback, updated_at = excluded.updated_at"
)
_USAGE_UPSERT = (
    "INSERT INTO provider_usage(provider, model, period_kind, period_key, requests, successes, failures, "
    "rate_limited, fallbacks, input_tokens, output_tokens, est_neurons) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
    "ON CONFLICT(provider, model, period_kind, period_key) DO UPDATE SET "
    "requests = provider_usage.requests + excluded.requests, successes = provider_usage.successes + excluded.successes, "
    "failures = provider_usage.failures + excluded.failures, rate_limited = provider_usage.rate_limited + excluded.rate_limited, "
    "fallbacks = provider_usage.fallbacks + excluded.fallbacks, input_tokens = provider_usage.input_tokens + excluded.input_tokens, "
    "output_tokens = provider_usage.output_tokens + excluded.output_tokens, est_neurons = provider_usage.est_neurons + excluded.est_neurons"
)
_STATE_UPSERT = (
    "INSERT INTO provider_state(provider, model, blocked_until, reason, last_error, last_ok_at, updated_at) VALUES(?, ?, ?, ?, ?, ?, ?) "
    "ON CONFLICT(provider, model) DO UPDATE SET blocked_until = excluded.blocked_until, reason = excluded.reason, "
    "last_error = excluded.last_error, last_ok_at = COALESCE(excluded.last_ok_at, provider_state.last_ok_at), updated_at = excluded.updated_at"
)
_TABLE_COUNTS = (
    "SELECT 'users' AS name, COUNT(*) AS n FROM users "
    "UNION ALL SELECT 'chat_settings', COUNT(*) FROM chat_settings "
    "UNION ALL SELECT 'messages', COUNT(*) FROM messages "
    "UNION ALL SELECT 'counters', COUNT(*) FROM counters"
)


class _LRU:
    def __init__(self, maxsize: int):
        self._data: "OrderedDict[Any, Any]" = OrderedDict()
        self._max = max(1, maxsize)

    def get(self, key: Any, default: Any = None) -> Any:
        if key in self._data:
            self._data.move_to_end(key)
            return self._data[key]
        return default

    def __contains__(self, key: Any) -> bool:
        return key in self._data

    def set(self, key: Any, value: Any) -> None:
        self._data[key] = value
        self._data.move_to_end(key)
        while len(self._data) > self._max:
            self._data.popitem(last=False)

    def clear(self) -> None:
        self._data.clear()

    def __len__(self) -> int:
        return len(self._data)


class Repository:
    def __init__(
        self,
        db: Database,
        *,
        history_limit: int = 12,
        max_cached_chats: int = 500,
        clock=time.time,
    ):
        self._db = db
        self._limit = max(2, history_limit)
        self._clock = clock
        self._history = _LRU(max_cached_chats)
        self._models = _LRU(max_cached_chats)
        self._prefs = _LRU(max_cached_chats * 4)
        self._ready = False
        self._ready_lock = asyncio.Lock()

    # ------------------------------------------------------------------ lifecycle
    async def ensure_ready(self) -> None:
        """Run migrations once. Retried automatically on the next call if it failed."""
        if self._ready:
            return
        async with self._ready_lock:
            if self._ready:
                return
            await migrate(self._db)
            self._ready = True

    @property
    def cached_chats(self) -> int:
        return len(self._history)

    def clear_caches(self) -> None:
        self._history.clear()
        self._models.clear()
        self._prefs.clear()

    # ------------------------------------------------------------------ users
    async def touch_user(self, user_id: int) -> None:
        await self.ensure_ready()
        now = int(self._clock())
        await self._db.execute(_UPSERT_USER, (user_id, now, now, 0))

    async def count_users(self) -> int:
        await self.ensure_ready()
        row = await self._db.fetchone("SELECT COUNT(*) AS n FROM users")
        return int(row["n"]) if row else 0

    # ------------------------------------------------------------------ history
    async def get_history(self, chat_id: int) -> List[Dict[str, str]]:
        cached = self._history.get(chat_id)
        if cached is not None:
            return [dict(m) for m in cached]
        await self.ensure_ready()
        rows = await self._db.fetchall(
            "SELECT role, content FROM messages WHERE chat_id = ? ORDER BY id DESC LIMIT ?",
            (chat_id, self._limit),
        )
        history = [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]
        existing = self._history.get(chat_id)
        if existing is not None:  # filled meanwhile by another coroutine
            return [dict(m) for m in existing]
        self._history.set(chat_id, history)
        return [dict(m) for m in history]

    def remember_exchange(self, chat_id: int, user_text: str, reply: str) -> None:
        """Update the RAM cache immediately (no I/O)."""
        history = self._history.get(chat_id)
        if history is None:
            history = []
        history.append({"role": "user", "content": user_text})
        history.append({"role": "assistant", "content": reply})
        del history[: -self._limit]
        self._history.set(chat_id, history)

    async def persist_exchange(
        self, chat_id: int, user_id: int, user_text: str, reply: str
    ) -> None:
        """Save one question/answer pair, prune old rows and bump counters in ONE transaction."""
        await self.ensure_ready()
        now = int(self._clock())
        await self._db.batch(
            [
                (_UPSERT_USER, (user_id, now, now, 1)),
                (_INSERT_MESSAGE, (chat_id, "user", user_text, now)),
                (_INSERT_MESSAGE, (chat_id, "assistant", reply, now)),
                (_PRUNE, (chat_id, chat_id, self._limit)),
                (_INCR_COUNTER, ("messages", 1)),
            ]
        )

    async def clear_history(self, chat_id: int) -> None:
        """Forget a chat. The cache is cleared even if the database delete fails (then raises)."""
        self._history.set(chat_id, [])
        await self.ensure_ready()
        await self._db.execute("DELETE FROM messages WHERE chat_id = ?", (chat_id,))

    # ------------------------------------------------------------------ settings
    async def get_model(self, chat_id: int) -> Optional[str]:
        if chat_id in self._models:
            return self._models.get(chat_id)
        await self.ensure_ready()
        row = await self._db.fetchone(
            "SELECT model FROM chat_settings WHERE chat_id = ?", (chat_id,)
        )
        model = row["model"] if row else None
        self._models.set(chat_id, model)
        return model

    async def set_model(self, chat_id: int, model: str) -> None:
        self._models.set(chat_id, model)
        await self.ensure_ready()
        await self._db.execute(_SET_MODEL, (chat_id, model, int(self._clock())))

    # ------------------------------------------------------------------ per-user AI preferences
    async def get_user_pref(self, user_id: int) -> Optional[UserPref]:
        """The user's own model preference (keyed by Telegram USER id, never by chat)."""
        if user_id in self._prefs:
            cached = self._prefs.get(user_id)
            return dataclasses.replace(cached) if cached is not None else None
        await self.ensure_ready()
        row = await self._db.fetchone(
            "SELECT mode, provider, model_key, fallback FROM user_ai_prefs WHERE user_id = ?", (user_id,)
        )
        pref = (
            UserPref(mode=row["mode"], provider=row["provider"], model_key=row["model_key"], fallback=bool(row["fallback"]))
            if row
            else None
        )
        self._prefs.set(user_id, pref)
        return dataclasses.replace(pref) if pref is not None else None

    async def set_user_pref(self, user_id: int, pref: UserPref) -> None:
        self._prefs.set(user_id, dataclasses.replace(pref))
        await self.ensure_ready()
        await self._db.execute(
            _SET_PREF,
            (user_id, pref.mode, pref.provider, pref.model_key, 1 if pref.fallback else 0, int(self._clock())),
        )

    # ------------------------------------------------------------------ provider usage / state
    async def record_provider_call(
        self,
        provider: str,
        model: str,
        *,
        day_key: str,
        month_key: str,
        success: bool,
        rate_limited: bool,
        fallback: bool,
        input_tokens: int = 0,
        output_tokens: int = 0,
        est_neurons: int = 0,
    ) -> None:
        """Add one call to the day and month counters of the provider and of the model (one transaction)."""
        await self.ensure_ready()
        values = (
            1,
            1 if success else 0,
            0 if success or rate_limited else 1,
            1 if rate_limited else 0,
            1 if fallback else 0,
            input_tokens,
            output_tokens,
            est_neurons,
        )
        statements = []
        for who in ("*", model):
            for kind, key in (("day", day_key), ("month", month_key)):
                statements.append((_USAGE_UPSERT, (provider, who, kind, key) + values))
        await self._db.batch(statements)

    async def save_provider_state(
        self,
        provider: str,
        model: str,
        *,
        blocked_until: int,
        reason: Optional[str],
        last_error: Optional[str],
        last_ok_at: Optional[int] = None,
    ) -> None:
        await self.ensure_ready()
        await self._db.execute(
            _STATE_UPSERT, (provider, model, blocked_until, reason, last_error, last_ok_at, int(self._clock()))
        )

    async def load_provider_state(self) -> List[Dict[str, Any]]:
        await self.ensure_ready()
        return await self._db.fetchall(
            "SELECT provider, model, blocked_until, reason, last_error, last_ok_at FROM provider_state"
        )

    async def load_provider_usage(self, day_keys: Sequence[str], month_key: str) -> List[Dict[str, Any]]:
        await self.ensure_ready()
        keys = list(dict.fromkeys(day_keys))
        marks = ", ".join("?" for _ in keys) or "''"
        return await self._db.fetchall(
            "SELECT provider, model, period_kind, period_key, requests, successes, failures, rate_limited, fallbacks, "
            "input_tokens, output_tokens, est_neurons FROM provider_usage "
            f"WHERE (period_kind = 'day' AND period_key IN ({marks})) OR (period_kind = 'month' AND period_key = ?)",
            tuple(keys) + (month_key,),
        )

    async def cleanup_provider_usage(self, keep_days: int = 90) -> int:
        """Drop old usage rows (day rows older than ``keep_days``, month rows older than ~13 months)."""
        await self.ensure_ready()
        now = self._clock()
        day_cutoff = time.strftime("%Y-%m-%d", time.gmtime(now - keep_days * 86400))
        month_cutoff = time.strftime("%Y-%m", time.gmtime(now - 400 * 86400))
        removed = 0
        for sql, cutoff in (
            ("DELETE FROM provider_usage WHERE period_kind = 'day' AND period_key < ?", day_cutoff),
            ("DELETE FROM provider_usage WHERE period_kind = 'month' AND period_key < ?", month_cutoff),
        ):
            removed += (await self._db.execute(sql, (cutoff,))).rows_affected
        return removed

    # ------------------------------------------------------------------ counters / meta
    async def incr_counter(self, name: str, amount: int = 1) -> None:
        if name not in COUNTER_NAMES:
            raise ValueError(f"Unknown counter: {name}")
        await self.ensure_ready()
        await self._db.execute(_INCR_COUNTER, (name, amount))

    async def get_counters(self) -> Dict[str, int]:
        await self.ensure_ready()
        rows = await self._db.fetchall("SELECT name, value FROM counters")
        counters = {name: 0 for name in COUNTER_NAMES}
        for row in rows:
            counters[row["name"]] = int(row["value"])
        return counters

    async def get_meta(self, key: str) -> Optional[str]:
        await self.ensure_ready()
        row = await self._db.fetchone("SELECT value FROM meta WHERE key = ?", (key,))
        return row["value"] if row else None

    async def set_meta(self, key: str, value: str) -> None:
        await self.ensure_ready()
        await self._db.execute(_SET_META, (key, value))

    async def get_meta_int(self, key: str) -> int:
        value = await self.get_meta(key)
        try:
            return int(value) if value is not None else 0
        except ValueError:
            return 0

    async def record_search(self, budget_key: str, credits: int = 1) -> None:
        """Count one live web search (total counter + monthly budget) in ONE transaction."""
        await self.ensure_ready()
        await self._db.batch(
            [
                (_INCR_COUNTER, ("searches", 1)),
                (_INCR_META_INT, (budget_key, str(credits))),
            ]
        )

    # ------------------------------------------------------------------ maintenance
    async def cleanup_old_messages(self, retention_days: int) -> int:
        """Delete messages older than the retention period. 0 days disables cleanup."""
        if retention_days <= 0:
            return 0
        await self.ensure_ready()
        cutoff = int(self._clock()) - retention_days * 86400
        result = await self._db.execute("DELETE FROM messages WHERE created_at < ?", (cutoff,))
        if result.rows_affected:
            self._history.clear()  # cached copies may include deleted rows
        return result.rows_affected

    async def table_counts(self) -> Dict[str, int]:
        await self.ensure_ready()
        rows = await self._db.fetchall(_TABLE_COUNTS)
        return {r["name"]: int(r["n"]) for r in rows}


async def cleanup_loop(
    repo: Repository, retention_days: int, interval_seconds: float = 6 * 3600
) -> None:
    """Background task: periodically remove expired conversation data."""
    if retention_days <= 0:
        logger.info("Message retention cleanup is disabled (RETENTION_DAYS=0).")
        return
    while True:
        try:
            removed = await repo.cleanup_old_messages(retention_days)
            if removed:
                logger.info("Cleanup removed %d expired message(s).", removed)
        except asyncio.CancelledError:
            raise
        except DatabaseError as exc:
            logger.warning("Cleanup skipped: %s", type(exc).__name__)
        await asyncio.sleep(interval_seconds)
