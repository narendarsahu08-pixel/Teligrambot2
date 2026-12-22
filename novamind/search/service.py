"""Live web search orchestration.

Pipeline for a chat message:
  1. decide  - does it need live information? (LLM router + keyword safety net)
  2. search  - Tavily (cached, budget- and rate-limited)
  3. answer  - Groq, grounded ONLY in the real results; links are built by code, not by the model
  4. failure - if anything fails, say so clearly. Never answer a live question from memory.

``handle`` never raises: it returns a ``SearchOutcome``.
"""
from __future__ import annotations

import asyncio
import logging
import time
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from novamind.config import Config
from novamind.db.client import DatabaseError
from novamind.logging_setup import redact
from novamind.providers.types import UserPref
from novamind.search import router
from novamind.search.answer import build_answer_messages, build_sources, finalize_answer
from novamind.search.router import Decision
from novamind.search.tavily import SearchError, SearchResult, search as tavily_search

logger = logging.getLogger(__name__)

NONE = "none"        # not a search question: continue with normal chat
ANSWER = "answer"    # answered from live search results
FAILED = "failed"    # needed a search but could not complete it (text explains why)

REUSE_TTL_SECONDS = 900   # previous results may answer a follow-up for 15 minutes
CACHE_TTL_SECONDS = 600   # identical queries within 10 minutes reuse the same results
MAX_ENTRIES = 200

MSG_NO_RESULTS = (
    "I searched the web for \"{query}\" but found nothing relevant, so I can't answer that reliably."
)
MSG_BUDGET = (
    "Live web search is paused because this month's free search quota is used up. "
    "I can't verify current information right now."
)
MSG_USER_LIMIT = (
    "You've reached today's limit of live web searches ({limit}). Please try again tomorrow."
)
MSG_FAIL_SUFFIX = " I won't guess current information, so please try again in a few minutes."
MSG_UNEXPECTED = (
    "Something went wrong while searching the web, so I can't give you verified current "
    "information right now. Please try again."
)


@dataclass
class SearchOutcome:
    kind: str
    text: str = ""
    sources_html: str = ""
    sources_plain: str = ""
    query: Optional[str] = None
    searched: bool = False  # True when a live Tavily call was made for this message
    notice: str = ""        # shown when another model than the user's choice wrote the answer


@dataclass
class _LastSearch:
    query: str
    results: List[SearchResult]
    at: float


def _failed(text: str) -> SearchOutcome:
    return SearchOutcome(FAILED, text=text)


class SearchService:
    def __init__(
        self,
        config: Config,
        repo: Any,
        *,
        ai: Any,
        search: Callable[..., List[SearchResult]] = tavily_search,
        clock: Callable[[], float] = time.time,
    ):
        self._config = config
        self._repo = repo
        self._ai = ai  # AIRouter: async complete(messages, user_id=..., pref=..., purpose=...)
        self._search = search
        self._clock = clock
        self._last: "OrderedDict[int, _LastSearch]" = OrderedDict()
        self._cache: "OrderedDict[Tuple[str, str, Optional[str]], Tuple[float, List[SearchResult]]]" = OrderedDict()
        self._user_counts: Dict[Tuple[int, str], int] = {}
        self._ram_month = ""
        self._ram_used = 0
        self._tasks: Set["asyncio.Task[Any]"] = set()
        self.last_error: Optional[str] = None
        self.last_ok_at: Optional[float] = None

    # ------------------------------------------------------------------ status
    @property
    def enabled(self) -> bool:
        return self._config.search_active

    def _now(self) -> datetime:
        return datetime.fromtimestamp(self._clock(), tz=timezone.utc)

    def _month_key(self) -> str:
        return f"search_credits:{self._now():%Y-%m}"

    async def credits_used(self) -> int:
        """Credits used this month (from the database; RAM estimate if it is unreachable)."""
        month = f"{self._now():%Y-%m}"
        ram = self._ram_used if self._ram_month == month else 0
        try:
            return max(await self._repo.get_meta_int(self._month_key()), 0) or ram
        except DatabaseError:
            return ram

    async def drain(self) -> None:
        """Wait for background bookkeeping (used by tests and shutdown)."""
        if self._tasks:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)

    # ------------------------------------------------------------------ public entry point
    async def handle(
        self,
        text: str,
        history: Sequence[Dict[str, str]],
        *,
        user_id: int,
        chat_id: int,
        pref: Optional[UserPref] = None,
        force: bool = False,
    ) -> SearchOutcome:
        try:
            return await self._handle(text, list(history), user_id, chat_id, pref or UserPref(), force)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # the chat must never crash because of search
            logger.error("Search pipeline error: %s: %s", type(exc).__name__, redact(str(exc)))
            self.last_error = f"{type(exc).__name__}"
            return _failed(MSG_UNEXPECTED)

    # ------------------------------------------------------------------ pipeline
    async def _handle(
        self, text: str, history: List[Dict[str, str]], user_id: int, chat_id: int, pref: UserPref, force: bool
    ) -> SearchOutcome:
        if not force and (router.is_trivial(text) or len(text) > router.MAX_ROUTED_CHARS):
            return SearchOutcome(NONE)

        decision = await self._decide(text, history, chat_id, user_id, force)
        if decision.action == "none":
            return SearchOutcome(NONE)

        last = self._last_search(chat_id)
        reused = decision.action == "reuse" and last is not None
        if reused:
            results, query, searched_at = last.results, last.query, last.at
        else:
            query = decision.query or text[:200]
            results_or_failure = await self._run_search(query, decision, user_id)
            if isinstance(results_or_failure, SearchOutcome):
                return results_or_failure
            results = results_or_failure
            searched_at = self._clock()
            self._remember(chat_id, query, results, searched_at)

        searched_dt = datetime.fromtimestamp(searched_at, tz=timezone.utc)
        messages = build_answer_messages(text, history, results, self._now(), searched_dt)
        result = await self._ai.complete(messages, user_id=user_id, pref=pref, purpose="search_answer")
        reply, error = result.text, result.error

        if error or not reply:
            logger.warning("Could not compose the search answer (model call failed)")
            html_src, plain_src = build_sources(results, [], searched_dt, reused=reused)
            return SearchOutcome(
                FAILED,
                text=(
                    "I found web sources for that, but I couldn't write the answer right now. "
                    "The most relevant ones are listed below."
                ),
                sources_html=html_src,
                sources_plain=plain_src,
                query=query,
                searched=not reused,
            )

        final_text, cited = finalize_answer(reply, results)
        if not final_text:
            return _failed("I couldn't turn the search results into a reliable answer." + MSG_FAIL_SUFFIX)
        html_src, plain_src = build_sources(results, cited, searched_dt, reused=reused)
        return SearchOutcome(
            ANSWER,
            text=final_text,
            sources_html=html_src,
            sources_plain=plain_src,
            query=query,
            searched=not reused,
            notice=result.notice or "",
        )

    # ------------------------------------------------------------------ step 1: decide
    async def _decide(self, text: str, history: List[Dict[str, str]], chat_id: int, user_id: int, force: bool) -> Decision:
        guess = router.fallback_decision(text)
        if force:
            return Decision("search", guess.query, guess.topic, guess.time_range, "force")

        messages = router.build_router_messages(text, history, self._last_info(chat_id), self._now())
        try:
            result = await self._ai.complete(
                messages, user_id=user_id, pref=UserPref(), purpose="router", max_tokens=200, timeout=20.0
            )
            raw, error = result.text, result.error
        except Exception as exc:
            logger.warning("Search router call crashed (%s)", type(exc).__name__)
            raw, error = None, "crash"

        decision = None if error else router.parse_router_output(raw, text)
        if decision is None:
            logger.info("Search router unavailable or unusable; using keyword heuristics")
            return guess if router.looks_live(text) else Decision("none", source="heuristic")
        if decision.action == "none" and router.strong_live(text):
            return Decision("search", guess.query, guess.topic, guess.time_range, "override")
        return decision

    # ------------------------------------------------------------------ step 2: search
    async def _run_search(self, query: str, decision: Decision, user_id: int):
        """Return a list of results, or a FAILED SearchOutcome."""
        key = (query.lower(), decision.topic, decision.time_range)
        cached = self._cache_get(key)
        if cached is not None:
            return cached

        limit = self._config.search_user_daily_limit
        day = f"{self._now():%Y%m%d}"
        if limit > 0 and self._user_counts.get((user_id, day), 0) >= limit:
            return _failed(MSG_USER_LIMIT.format(limit=limit))
        budget = self._config.search_monthly_budget
        if budget > 0 and await self.credits_used() >= budget:
            self.last_error = "monthly budget reached"
            return _failed(MSG_BUDGET)

        try:
            results = await asyncio.to_thread(
                self._search,
                self._config.tavily_api_key,
                query,
                topic=decision.topic,
                time_range=decision.time_range,
                max_results=self._config.search_max_results,
            )
        except SearchError as exc:
            self.last_error = f"{exc.kind}"
            logger.warning("Web search failed (%s)", exc.kind)
            return _failed(f"I couldn't search the web: {exc.user_message}" + MSG_FAIL_SUFFIX)

        self.last_error = None
        self.last_ok_at = self._clock()
        self._count_use(user_id, day)
        if not results:
            return _failed(MSG_NO_RESULTS.format(query=query[:120]))
        self._cache_put(key, results)
        return results

    # ------------------------------------------------------------------ bookkeeping
    def _count_use(self, user_id: int, day: str) -> None:
        if len(self._user_counts) > 5000:
            self._user_counts.clear()
        self._user_counts[(user_id, day)] = self._user_counts.get((user_id, day), 0) + 1
        month = f"{self._now():%Y-%m}"
        if self._ram_month != month:
            self._ram_month, self._ram_used = month, 0
        self._ram_used += 1
        task = asyncio.get_running_loop().create_task(self._record(self._month_key()))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _record(self, key: str) -> None:
        try:
            await self._repo.record_search(key)
        except DatabaseError as exc:
            logger.warning("Could not record search usage (%s)", type(exc).__name__)

    def _cache_get(self, key) -> Optional[List[SearchResult]]:
        entry = self._cache.get(key)
        if entry is None:
            return None
        stamp, results = entry
        if self._clock() - stamp > CACHE_TTL_SECONDS:
            self._cache.pop(key, None)
            return None
        self._cache.move_to_end(key)
        return results

    def _cache_put(self, key, results: List[SearchResult]) -> None:
        self._cache[key] = (self._clock(), results)
        self._cache.move_to_end(key)
        while len(self._cache) > MAX_ENTRIES:
            self._cache.popitem(last=False)

    def _remember(self, chat_id: int, query: str, results: List[SearchResult], at: float) -> None:
        self._last[chat_id] = _LastSearch(query, results, at)
        self._last.move_to_end(chat_id)
        while len(self._last) > MAX_ENTRIES:
            self._last.popitem(last=False)

    def _last_search(self, chat_id: int) -> Optional[_LastSearch]:
        last = self._last.get(chat_id)
        if last is None or self._clock() - last.at > REUSE_TTL_SECONDS:
            return None
        return last

    def _last_info(self, chat_id: int) -> Optional[Dict[str, Any]]:
        last = self._last_search(chat_id)
        if last is None:
            return None
        return {
            "query": last.query,
            "titles": [r.title for r in last.results],
            "age_minutes": int((self._clock() - last.at) // 60),
        }
