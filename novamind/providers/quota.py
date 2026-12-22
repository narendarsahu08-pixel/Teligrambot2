"""Persistent usage, quota and availability tracking for every provider and model.

What it tracks
* requests, successes, failures, rate-limit hits, fallback answers, tokens and (Cloudflare) estimated
  Neurons, per provider and per model, in SEPARATE daily and monthly windows;
* temporary blocks (rate limits, exhausted quotas, dead models, rejected credentials, outages),
  persisted so a Render restart does not forget them;
* quota the provider REPORTED in response headers. Remaining quota is never invented: if a provider
  does not expose it, the display says "unknown" and only OUR local counts are shown, labelled as such.

Reset windows (provider-specific, shown in docs/PROVIDERS.md):
* ``utc_daily``     - 00:00 UTC (Groq, OpenRouter, Cloudflare, SambaNova*, Mistral*, Z.ai*, NVIDIA*)
* ``pacific_daily`` - 00:00 America/Los_Angeles (Gemini)
* ``utc_monthly``   - 1st of the month 00:00 UTC (Cohere*)
  (* = reset time assumed; the provider does not document it)
"""
from __future__ import annotations

import asyncio
import logging
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Deque, Dict, List, Optional, Set, Tuple

from novamind.db.client import DatabaseError
from novamind.logging_setup import redact
from novamind.providers.adapters import RateInfo
from novamind.providers.catalog import PROVIDERS
from novamind.providers.types import (
    AuthFailed,
    ModelSpec,
    ModelNotAvailable,
    ProviderDown,
    ProviderError,
    ProviderInfo,
    ProviderLimits,
    RateLimited,
)

logger = logging.getLogger(__name__)

try:  # needs tzdata on the host; falls back to a fixed offset (documented)
    from zoneinfo import ZoneInfo

    _PACIFIC = ZoneInfo("America/Los_Angeles")
except Exception:  # pragma: no cover - depends on the host
    _PACIFIC = timezone(timedelta(hours=-8))

ALL = "*"  # provider-level row


# --------------------------------------------------------------------------- time windows
def _tz(info: ProviderInfo):
    return _PACIFIC if info.reset == "pacific_daily" else timezone.utc


def day_key(info: ProviderInfo, now: float) -> str:
    return datetime.fromtimestamp(now, tz=_tz(info)).strftime("%Y-%m-%d")


def month_key(now: float) -> str:
    return datetime.fromtimestamp(now, tz=timezone.utc).strftime("%Y-%m")


def next_daily_reset(info: ProviderInfo, now: float) -> float:
    local = datetime.fromtimestamp(now, tz=_tz(info))
    nxt = (local + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return nxt.timestamp()


def next_monthly_reset(now: float) -> float:
    current = datetime.fromtimestamp(now, tz=timezone.utc)
    year, month = (current.year + 1, 1) if current.month == 12 else (current.year, current.month + 1)
    return datetime(year, month, 1, tzinfo=timezone.utc).timestamp()


def next_reset(info: ProviderInfo, scope: str, now: float) -> float:
    """When a quota of the given scope ("daily" | "monthly" | other) next resets."""
    if scope == "monthly" or (scope == "daily" and info.reset == "utc_monthly"):
        return next_monthly_reset(now)
    return next_daily_reset(info, now)


# --------------------------------------------------------------------------- counters
@dataclass
class Counts:
    requests: int = 0
    successes: int = 0
    failures: int = 0
    rate_limited: int = 0
    fallbacks: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    est_neurons: int = 0

    @property
    def consumed(self) -> int:
        """Requests that actually used quota (provider-rejected 429s do not)."""
        return max(0, self.requests - self.rate_limited)

    @property
    def tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass
class Block:
    until: float
    reason: str
    kind: str  # quota | rate | unavailable | auth | down


@dataclass
class Status:
    ok: bool
    reason: str = ""
    until: float = 0.0


def apply_overrides(limits: Dict[str, ProviderLimits], overrides: Dict[str, Dict[str, int]]) -> Dict[str, ProviderLimits]:
    """Apply AI_LIMIT_<PROVIDER>_<RPM|RPD|RPMONTH|TPD|NEURONS> overrides."""
    import dataclasses

    result = dict(limits)
    names = {"rpm": "rpm", "rpd": "rpd", "rpmonth": "rpmonth", "tpm": "tpm", "tpd": "tpd", "neurons": "neurons_per_day"}
    for provider, values in overrides.items():
        if provider not in result:
            continue
        changes = {names[k]: v for k, v in values.items() if k in names}
        result[provider] = dataclasses.replace(result[provider], **changes)
    return result


class QuotaTracker:
    MODEL_UNAVAILABLE_SECONDS = 24 * 3600
    AUTH_SECONDS = 30 * 60
    DOWN_MODEL_SECONDS = 30
    DOWN_PROVIDER_SECONDS = 120
    DEFAULT_RATE_SECONDS = 60
    ESCALATED_RATE_SECONDS = 600
    ESCALATE_AFTER = 3
    MAX_BLOCK_SECONDS = 31 * 86400
    OK_SAVE_INTERVAL = 1800

    def __init__(
        self,
        repo: Any = None,
        *,
        limits: Optional[Dict[str, ProviderLimits]] = None,
        clock=time.time,
    ):
        self._repo = repo
        self._clock = clock
        self._limits: Dict[str, ProviderLimits] = limits or {n: p.limits for n, p in PROVIDERS.items()}
        self._counts: Dict[Tuple[str, str, str, str], Counts] = defaultdict(Counts)
        self._minute: Dict[Tuple[str, str], Deque[float]] = defaultdict(deque)
        self._blocks: Dict[Tuple[str, str], Block] = {}
        self._reported: Dict[Tuple[str, str], Tuple[float, RateInfo]] = {}
        self._rl_streak: Dict[Tuple[str, str], Tuple[int, float]] = {}
        self._down_streak: Dict[str, int] = defaultdict(int)
        self.last_error: Dict[str, str] = {}
        self.last_ok: Dict[str, float] = {}
        self._ok_saved: Dict[str, float] = {}
        self._tasks: Set["asyncio.Task[Any]"] = set()

    # ------------------------------------------------------------------ persistence
    def _spawn(self, coro) -> None:
        task = asyncio.get_running_loop().create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def drain(self) -> None:
        if self._tasks:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)

    async def _safe(self, coro, what: str) -> None:
        try:
            await coro
        except DatabaseError as exc:
            logger.warning("Could not save %s (%s)", what, type(exc).__name__)

    async def load(self) -> None:
        """Hydrate blocks and current-period usage from the database. Never raises."""
        if self._repo is None:
            return
        now = self._clock()
        try:
            states = await self._repo.load_provider_state()
            day_keys = {day_key(info, now) for info in PROVIDERS.values()}
            usage = await self._repo.load_provider_usage(sorted(day_keys), month_key(now))
        except DatabaseError as exc:
            logger.warning("Quota history unavailable at startup (%s); starting empty.", type(exc).__name__)
            return
        for row in states:
            provider, model = row["provider"], row["model"]
            if row.get("last_error"):
                self.last_error[provider] = row["last_error"]
            if row.get("last_ok_at"):
                self.last_ok[provider] = max(self.last_ok.get(provider, 0), float(row["last_ok_at"]))
            if float(row["blocked_until"] or 0) > now:
                self._blocks[(provider, model)] = Block(float(row["blocked_until"]), row.get("reason") or "blocked", "restored")
        for row in usage:
            counts = self._counts[(row["provider"], row["model"], row["period_kind"], row["period_key"])]
            for field_name in ("requests", "successes", "failures", "rate_limited", "fallbacks", "input_tokens", "output_tokens", "est_neurons"):
                setattr(counts, field_name, int(row[field_name] or 0))

    # ------------------------------------------------------------------ blocks
    def _active_block(self, provider: str, model: str, now: float) -> Optional[Block]:
        block = self._blocks.get((provider, model))
        if block is None:
            return None
        if block.until <= now:
            self._blocks.pop((provider, model), None)
            return None
        return block

    def block(self, provider: str, model: str, seconds: float, reason: str, kind: str) -> None:
        now = self._clock()
        seconds = max(1.0, min(float(seconds), self.MAX_BLOCK_SECONDS))
        until = now + seconds
        existing = self._blocks.get((provider, model))
        if existing and existing.until > until:  # never shorten an active block
            return
        self._blocks[(provider, model)] = Block(until, reason, kind)
        if self._repo is not None:
            self._spawn(self._safe(
                self._repo.save_provider_state(provider, model, blocked_until=int(until), reason=reason, last_error=self.last_error.get(provider)),
                "provider state",
            ))

    def clear_block(self, provider: str, model: str = ALL) -> None:
        if self._blocks.pop((provider, model), None) is not None and self._repo is not None:
            self._spawn(self._safe(
                self._repo.save_provider_state(provider, model, blocked_until=0, reason=None, last_error=self.last_error.get(provider)),
                "provider state",
            ))

    # ------------------------------------------------------------------ availability
    def _get(self, provider: str, model: str, kind: str, key: str) -> Counts:
        return self._counts[(provider, model, kind, key)]

    def limits_for(self, provider: str) -> ProviderLimits:
        return self._limits[provider]

    def check(self, spec: ModelSpec, now: Optional[float] = None) -> Optional[Tuple[str, float]]:
        """None when the model can be called now; otherwise (reason, retry_at_epoch)."""
        now = self._clock() if now is None else now
        provider, info = spec.provider, PROVIDERS[spec.provider]
        for who in (ALL, spec.model_id):
            block = self._active_block(provider, who, now)
            if block:
                return block.reason, block.until

        lim = self._limits[provider]
        scope = ALL if lim.scope == "provider" else spec.model_id
        dk, mk = day_key(info, now), month_key(now)
        day = self._get(provider, scope, "day", dk)
        if lim.rpd and day.consumed >= lim.rpd:
            return f"daily request limit reached ({day.consumed}/{lim.rpd}, local count)", next_daily_reset(info, now)
        if lim.tpd and day.tokens >= lim.tpd:
            return f"daily token limit reached ({day.tokens}/{lim.tpd}, local count)", next_daily_reset(info, now)
        if lim.neurons_per_day:
            used = self._get(provider, ALL, "day", dk).est_neurons
            if used >= lim.neurons_per_day:
                return f"daily Neuron allocation reached (~{used}/{lim.neurons_per_day}, local estimate)", next_daily_reset(info, now)
        if lim.rpmonth:
            month = self._get(provider, ALL, "month", mk)
            if month.consumed >= lim.rpmonth:
                return f"monthly request limit reached ({month.consumed}/{lim.rpmonth}, local count)", next_monthly_reset(now)
        if lim.rpm:
            window = self._minute[(provider, scope)]
            while window and window[0] <= now - 60:
                window.popleft()
            if len(window) >= lim.rpm:
                return f"per-minute limit reached ({len(window)}/{lim.rpm}, local count)", window[0] + 60
        return None

    def block_kind(self, spec: ModelSpec, now: Optional[float] = None) -> Optional[str]:
        """Kind of the active block on this model/provider (quota | rate | unavailable | auth | down | restored)."""
        now = self._clock() if now is None else now
        for who in (ALL, spec.model_id):
            block = self._active_block(spec.provider, who, now)
            if block:
                return block.kind
        return None

    def status(self, spec: ModelSpec, now: Optional[float] = None) -> Status:
        blocked = self.check(spec, now)
        return Status(True) if blocked is None else Status(False, blocked[0], blocked[1])

    def provider_status(self, provider: str, now: Optional[float] = None) -> Status:
        now = self._clock() if now is None else now
        block = self._active_block(provider, ALL, now)
        return Status(False, block.reason, block.until) if block else Status(True)

    def headroom(self, spec: ModelSpec, now: Optional[float] = None) -> float:
        """0..1 share of known daily/monthly quota left (0.5 when nothing is known)."""
        now = self._clock() if now is None else now
        provider, info = spec.provider, PROVIDERS[spec.provider]
        lim = self._limits[provider]
        scope = ALL if lim.scope == "provider" else spec.model_id
        dk, mk = day_key(info, now), month_key(now)
        fractions: List[float] = []
        if lim.rpd:
            fractions.append(1 - self._get(provider, scope, "day", dk).consumed / lim.rpd)
        if lim.tpd:
            fractions.append(1 - self._get(provider, scope, "day", dk).tokens / lim.tpd)
        if lim.neurons_per_day:
            fractions.append(1 - self._get(provider, ALL, "day", dk).est_neurons / lim.neurons_per_day)
        if lim.rpmonth:
            fractions.append(1 - self._get(provider, ALL, "month", mk).consumed / lim.rpmonth)
        reported = self._reported.get((provider, spec.model_id))
        if reported and now - reported[0] < 3600:
            rate = reported[1]
            if rate.requests_remaining is not None and rate.requests_limit:
                fractions.append(rate.requests_remaining / rate.requests_limit)
        if not fractions:
            return 0.5
        return max(0.0, min(1.0, min(fractions)))

    # ------------------------------------------------------------------ recording
    def _bump(self, spec: ModelSpec, now: float, *, success: bool, rate_limited: bool, fallback: bool,
              input_tokens: int, output_tokens: int, est_neurons: int) -> Tuple[str, str]:
        info = PROVIDERS[spec.provider]
        dk, mk = day_key(info, now), month_key(now)
        for who in (ALL, spec.model_id):
            for kind, key in (("day", dk), ("month", mk)):
                c = self._get(spec.provider, who, kind, key)
                c.requests += 1
                c.successes += 1 if success else 0
                c.failures += 0 if success or rate_limited else 1
                c.rate_limited += 1 if rate_limited else 0
                c.fallbacks += 1 if fallback else 0
                c.input_tokens += input_tokens
                c.output_tokens += output_tokens
                c.est_neurons += est_neurons
        if not rate_limited:
            lim = self._limits[spec.provider]
            self._minute[(spec.provider, ALL if lim.scope == "provider" else spec.model_id)].append(now)
        if len(self._counts) > 2000:  # drop old periods
            keep = {(p, m, k, key) for (p, m, k, key) in self._counts if key in (dk, mk)}
            for old in set(self._counts) - keep:
                self._counts.pop(old, None)
        return dk, mk

    def _persist_call(self, spec: ModelSpec, dk: str, mk: str, **fields: Any) -> None:
        if self._repo is None:
            return
        self._spawn(self._safe(
            self._repo.record_provider_call(spec.provider, spec.model_id, day_key=dk, month_key=mk, **fields), "provider usage"
        ))

    def record_success(
        self,
        spec: ModelSpec,
        *,
        input_tokens: Optional[int] = None,
        output_tokens: Optional[int] = None,
        est_neurons: Optional[int] = None,
        rate: Optional[RateInfo] = None,
        fallback: bool = False,
    ) -> None:
        now = self._clock()
        tin, tout, neurons = input_tokens or 0, output_tokens or 0, est_neurons or 0
        dk, mk = self._bump(spec, now, success=True, rate_limited=False, fallback=fallback,
                            input_tokens=tin, output_tokens=tout, est_neurons=neurons)
        self._persist_call(spec, dk, mk, success=True, rate_limited=False, fallback=fallback,
                           input_tokens=tin, output_tokens=tout, est_neurons=neurons)
        if rate is not None:
            self._reported[(spec.provider, spec.model_id)] = (now, rate)
        self._down_streak[spec.provider] = 0
        self._rl_streak.pop((spec.provider, spec.model_id), None)
        self.last_ok[spec.provider] = now
        self.last_error.pop(spec.provider, None)
        if self._repo is not None and now - self._ok_saved.get(spec.provider, 0) > self.OK_SAVE_INTERVAL:
            self._ok_saved[spec.provider] = now
            self._spawn(self._safe(
                self._repo.save_provider_state(spec.provider, ALL, blocked_until=0, reason=None, last_error=None, last_ok_at=int(now)),
                "provider state",
            ))

    def record_failure(self, spec: ModelSpec, error: ProviderError, *, fallback: bool = False) -> None:
        """Count a failed attempt and apply the right kind of block."""
        now = self._clock()
        provider, info, lim = spec.provider, PROVIDERS[spec.provider], self._limits[spec.provider]
        rate_limited = isinstance(error, RateLimited)
        dk, mk = self._bump(spec, now, success=False, rate_limited=rate_limited, fallback=fallback,
                            input_tokens=0, output_tokens=0, est_neurons=0)
        self._persist_call(spec, dk, mk, success=False, rate_limited=rate_limited, fallback=fallback)
        self.last_error[provider] = f"{type(error).__name__}: {redact(error.message)[:160]}"

        if isinstance(error, RateLimited):
            target = ALL if (lim.scope == "provider" or error.scope == "monthly") else spec.model_id
            if error.scope in ("daily", "monthly"):
                until = next_reset(info, error.scope, now)
                seconds = max(error.retry_after or 0.0, until - now)
                self.block(provider, target, seconds, f"{error.scope} quota used up", "quota")
            else:
                streak, last = self._rl_streak.get((provider, target), (0, 0.0))
                streak = streak + 1 if now - last < 600 else 1
                self._rl_streak[(provider, target)] = (streak, now)
                base = error.retry_after if error.retry_after else self.DEFAULT_RATE_SECONDS
                seconds = max(base, self.ESCALATED_RATE_SECONDS) if streak >= self.ESCALATE_AFTER else base
                self.block(provider, target, seconds, "rate limited", "rate")
        elif isinstance(error, ModelNotAvailable):
            self.block(provider, spec.model_id, self.MODEL_UNAVAILABLE_SECONDS, "model unavailable for this account", "unavailable")
        elif isinstance(error, AuthFailed):
            self.block(provider, ALL, self.AUTH_SECONDS, "credentials rejected", "auth")
        elif isinstance(error, ProviderDown):
            if getattr(error, "per_model", False):
                self.block(provider, spec.model_id, self.DOWN_MODEL_SECONDS, "temporary model error", "down")
            else:
                self._down_streak[provider] += 1
                if self._down_streak[provider] >= 3:
                    self.block(provider, ALL, self.DOWN_PROVIDER_SECONDS, "provider unreachable", "down")
                else:
                    self.block(provider, spec.model_id, self.DOWN_MODEL_SECONDS, "temporary error", "down")
        # BadRequest / ContentBlocked are about this request, not the model: no block.

    # ------------------------------------------------------------------ reporting
    def usage(self, provider: str, kind: str, now: Optional[float] = None) -> Counts:
        now = self._clock() if now is None else now
        key = day_key(PROVIDERS[provider], now) if kind == "day" else month_key(now)
        return self._get(provider, ALL, kind, key)

    def reported(self, provider: str) -> Optional[Tuple[float, RateInfo]]:
        latest: Optional[Tuple[float, RateInfo]] = None
        for (p, _model), value in self._reported.items():
            if p == provider and (latest is None or value[0] > latest[0]):
                latest = value
        return latest

    def active_blocks(self, provider: str, now: Optional[float] = None) -> List[Tuple[str, Block]]:
        now = self._clock() if now is None else now
        return [(m, b) for (p, m), b in sorted(self._blocks.items()) if p == provider and b.until > now]
