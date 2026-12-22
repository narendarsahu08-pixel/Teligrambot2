"""Telegram handlers and the shared application context."""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Coroutine, Dict, Optional, Set

from novamind.config import Config
from novamind.logging_setup import redact

logger = logging.getLogger(__name__)


class AppContext:
    """Everything handlers share. Stored in ``application.bot_data['ctx']``."""

    def __init__(self, config: Config):
        self.config = config
        self.db: Any = None
        self.repo: Any = None
        self.search: Any = None  # SearchService, or None when web search is off
        self.ai: Any = None      # AIRouter (multi-provider, free-only)
        self.http: Any = None    # shared httpx.AsyncClient wrapper used by the AI providers
        self.started = time.time()
        self.last_used: Dict[Any, float] = {}
        self.tasks: Set["asyncio.Task[Any]"] = set()
        self.background: list = []
        self.pending_restores: Dict[str, Dict[str, Any]] = {}
        self.restore_lock: Optional[asyncio.Lock] = None

    def spawn(self, coro: Coroutine[Any, Any, Any], name: str = "task") -> "asyncio.Task[Any]":
        """Run a coroutine in the background (never blocks the reply). Failures are logged."""
        task = asyncio.get_running_loop().create_task(coro, name=name)
        self.tasks.add(task)
        task.add_done_callback(self._task_done)
        return task

    def _task_done(self, task: "asyncio.Task[Any]") -> None:
        self.tasks.discard(task)
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            logger.warning("Background task '%s' failed: %s: %s", task.get_name(), type(exc).__name__, redact(str(exc)))

    def too_fast(self, user_id: int, key: str, seconds: float) -> bool:
        """Per-user cooldown. Returns True when the user must wait."""
        now = time.monotonic()
        if len(self.last_used) > 5000:
            self.last_used.clear()
        slot = (user_id, key)
        last = self.last_used.get(slot)
        # "Never used before" must be explicit: defaulting to 0 would wrongly block a first
        # message whenever the monotonic clock reads less than the cooldown (fresh container).
        if last is not None and now - last < seconds:
            return True
        self.last_used[slot] = now
        return False


def get_ctx(context: Any) -> AppContext:
    return context.application.bot_data["ctx"]
