"""The multi-provider AI router.

Guarantees
* Only models that pass ``FreePolicy.check`` are ever called, and the check runs immediately before
  EVERY request, including fallbacks. A paid or unverified model is never a fallback.
* One request is sent to ONE model at a time. Fallback is sequential (never "ask everyone at once").
* Providers/models that are rate-limited, out of quota, dead or down are skipped until their
  persisted reset time; the user is told when the bot is out of options.
* The user is always told when a model other than their choice answered (no silent switching).
"""
from __future__ import annotations

import asyncio
import logging
import math
import time
from collections import OrderedDict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple

from novamind.logging_setup import redact
from novamind.providers import discovery
from novamind.providers.adapters import Adapter, FreeModelAdapter, OpenRouterAdapter
from novamind.providers.catalog import FALLBACK_PRIORITY, PROVIDERS
from novamind.providers.classify import classify, estimate_tokens
from novamind.providers.policy import FreePolicy
from novamind.providers.quota import QuotaTracker
from novamind.providers.types import (
    AIResult,
    Attempt,
    AuthFailed,
    BadRequest,
    ContentBlocked,
    ModelNotAvailable,
    ModelSpec,
    PaidModelRefused,
    ProviderDown,
    ProviderError,
    RateLimited,
    UserPref,
)

logger = logging.getLogger(__name__)

MSG_NO_PROVIDER = (
    "No free AI provider is available right now. The bot owner needs to configure at least one provider."
)
MSG_TOO_LONG = "Your message is too long for the free AI models available right now. Please shorten it."
MSG_DOWN = "The AI services are temporarily unavailable. Please try again in a minute."

# Failures that must NOT trigger a fallback: they are about the credentials or the request itself, so
# trying another provider would hide a configuration problem or repeat a request that cannot succeed.
NO_FALLBACK = (AuthFailed, BadRequest, ContentBlocked)

LEGACY_FAST_KEY = "groq:openai/gpt-oss-20b"  # what `/model fast` has always selected


def fmt_wait(seconds: float, now: float) -> str:
    """Human wording for how long until a quota resets."""
    if seconds <= 90:
        return "in about a minute"
    if seconds < 3600:
        return f"in about {int(math.ceil(seconds / 60))} minutes"
    when = datetime.fromtimestamp(now + seconds, tz=timezone.utc).strftime("%H:%M UTC")
    return f"after {when}"


class AIRouter:
    def __init__(
        self,
        config: Any,
        policy: FreePolicy,
        adapters: Dict[str, Adapter],
        tracker: QuotaTracker,
        *,
        clock=time.time,
    ):
        self.config = config
        self.policy = policy
        self.adapters = adapters
        self.tracker = tracker
        self._clock = clock
        self._listed: Dict[str, Optional[Set[str]]] = {}
        self._last_used: "OrderedDict[int, Tuple[str, float]]" = OrderedDict()
        self._last_attempts: "OrderedDict[int, List[Attempt]]" = OrderedDict()
        self.advisories: List[str] = []
        self.openrouter_rejected: Dict[str, str] = {}
        self.freemodel_rejected: Dict[str, str] = {}
        self.extra_rejected: List[Tuple[str, str]] = []
        self._openrouter_ok = False
        self._freemodel_ok = False

    # ------------------------------------------------------------------ startup / maintenance
    async def start(self) -> None:
        """Load persisted quota state, discover OpenRouter free models, validate model lists. Never raises."""
        try:
            await self.tracker.load()
        except Exception as exc:  # pragma: no cover - tracker.load already guards
            logger.warning("Quota history not loaded (%s)", type(exc).__name__)
        await self.refresh_models()
        await self._billing_advisories()

    async def refresh_models(self) -> None:
        or_adapter = self.adapters.get("openrouter")
        if isinstance(or_adapter, OpenRouterAdapter):
            await self._discover_openrouter(or_adapter)
        fm_adapter = self.adapters.get("freemodel")
        if isinstance(fm_adapter, FreeModelAdapter):
            await self._discover_freemodel(fm_adapter)
        for name, adapter in self.adapters.items():
            if name in ("openrouter", "freemodel") or not PROVIDERS[name].list_models_url:
                continue
            try:
                ids = await adapter.list_model_ids()
            except Exception as exc:
                logger.warning("Model list check for %s failed (%s)", name, type(exc).__name__)
                self._listed[name] = None
                continue
            self._listed[name] = ids
            if ids is None:
                logger.info("%s: model list unavailable; models will be validated on first use.", name)
                continue
            missing = sorted(m.model_id for m in self.policy.all_models() if m.provider == name and m.model_id not in ids)
            if missing:
                logger.warning("%s does not list these catalog models (they will be de-prioritised): %s", name, ", ".join(missing))

    async def _discover_openrouter(self, adapter: OpenRouterAdapter) -> None:
        payload = await adapter.fetch_models_payload()
        if payload is None:
            logger.warning("OpenRouter model discovery failed; OpenRouter stays disabled until it succeeds.")
            self._openrouter_ok = False
            return
        today = datetime.fromtimestamp(self._clock(), tz=timezone.utc).strftime("%Y-%m-%d")
        defaults, verified, rejected = discovery.parse_models(payload, today)
        accepted, bad = self.policy.resolve_extra(list(getattr(self.config, "ai_extra_models", []) or []), verified)
        extras = [verified[k] for k in accepted if k not in {d.key for d in defaults}]
        count = self.policy.register_dynamic(list(defaults) + extras, provider="openrouter")
        self.openrouter_rejected = rejected
        self.extra_rejected = bad
        self._openrouter_ok = count > 0
        for entry, reason in bad:
            logger.warning("AI_EXTRA_MODELS entry rejected (%s): %s", entry, reason)
        logger.info("OpenRouter: %d live-verified free models available.", count)

    async def _discover_freemodel(self, adapter: FreeModelAdapter) -> None:
        payload = await adapter.fetch_models_payload()
        if payload is None:
            logger.warning("FreeModel.in model discovery failed; FreeModel.in stays disabled until it succeeds.")
            self._freemodel_ok = False
            return
        today = datetime.fromtimestamp(self._clock(), tz=timezone.utc).strftime("%Y-%m-%d")
        specs, _verified, rejected = discovery.parse_freemodel_models(payload, today)
        count = self.policy.register_dynamic(specs, provider="freemodel")
        self.freemodel_rejected = rejected
        self._freemodel_ok = count > 0
        logger.info("FreeModel.in: %d live-verified free models available.", count)

    async def _billing_advisories(self) -> None:
        adapter = self.adapters.get("openrouter")
        if isinstance(adapter, OpenRouterAdapter):
            info = await adapter.key_info()
            if info and (info.get("is_free_tier") is False or float(info.get("usage") or 0) > 0):
                msg = ("OpenRouter key belongs to an account with purchased credits/usage. This bot only calls ':free' models, "
                       "but set a $0 credit limit on this key so nothing else can spend credits.")
                self.advisories.append(msg)
                logger.warning(msg)
        if self.config.ai_allow_nonproduction:
            self.advisories.append("AI_ALLOW_NONPRODUCTION=true: Cohere/NVIDIA are used ONLY for the admin's own private testing.")

    def discovery_pending(self) -> bool:
        """True while a live-discovered provider is configured but its free-model discovery has not succeeded yet."""
        return ("openrouter" in self.adapters and not self._openrouter_ok) or (
            "freemodel" in self.adapters and not self._freemodel_ok
        )

    # ------------------------------------------------------------------ pool / views
    def provider_names(self) -> List[str]:
        return sorted(self.adapters)

    def _pool(self, user_id: Optional[int]) -> List[ModelSpec]:
        pool = []
        for spec in self.policy.all_models():
            if spec.provider not in self.adapters:
                continue
            if self.policy.provider_block_reason(spec.provider, user_id):
                continue
            pool.append(spec)
        return pool

    def listed(self, spec: ModelSpec) -> bool:
        ids = self._listed.get(spec.provider)
        return True if ids is None else spec.model_id in ids

    def numbered_models(self, user_id: Optional[int]) -> List[ModelSpec]:
        return sorted(self._pool(user_id), key=lambda s: (s.provider, -s.quality, s.model_id))

    def last_used(self, user_id: int) -> Optional[str]:
        entry = self._last_used.get(user_id)
        return entry[0] if entry else None

    def last_attempts(self, user_id: int) -> List[Attempt]:
        """Provider/model attempts of this user's most recent chat request (safe outcome categories only)."""
        return list(self._last_attempts.get(user_id, []))

    def _store_attempts(self, user_id: int, attempts: List[Attempt]) -> None:
        self._last_attempts[user_id] = list(attempts)
        self._last_attempts.move_to_end(user_id)
        while len(self._last_attempts) > 2000:
            self._last_attempts.popitem(last=False)

    def fallback_chain(self, user_id: Optional[int]) -> List[Tuple[str, bool]]:
        """Providers in fallback priority order that this user can be served by: (provider, available_now)."""
        usable = {s.provider for s in self._pool(user_id)}
        order = [p for p in FALLBACK_PRIORITY if p in usable] + sorted(usable - set(FALLBACK_PRIORITY))
        return [(p, self.tracker.provider_status(p).ok) for p in order]

    def _remember(self, user_id: int, spec: ModelSpec) -> None:
        self._last_used[user_id] = (spec.key, self._clock())
        self._last_used.move_to_end(user_id)
        while len(self._last_used) > 2000:
            self._last_used.popitem(last=False)

    # ------------------------------------------------------------------ choice parsing (/model)
    def resolve_choice(self, arg: str, user_id: int) -> Tuple[Optional[UserPref], str]:
        """Translate a /model argument into a preference. Returns (pref, text) or (None, error)."""
        raw = (arg or "").strip()
        low = raw.lower()
        pool = self._pool(user_id)
        if not pool:
            return None, MSG_NO_PROVIDER
        if low in ("smart", "auto", "automatic"):
            return UserPref(mode="auto"), (
                "Automatic selection is ON: I pick the best available free model for each question and switch "
                "providers when one is limited. (Before v2.3, 'smart' meant a fixed Groq model; use "
                "/model groq:openai/gpt-oss-120b for that.)"
            )
        if low in ("default", "reset"):
            return UserPref(mode="default"), f"Back to the default model ({self._default_label()}), with automatic fallback."
        if low == "fast":
            spec = self.policy.find(LEGACY_FAST_KEY)
            if spec is None or spec not in pool:
                return None, "/model fast selects Groq's gpt-oss-20b, but Groq isn't available here. Send /models to see what is."
            return UserPref(mode="model", provider=spec.provider, model_key=spec.key), f"Model set to {spec.label} ({spec.key}) - same as before."
        if raw.isdigit():
            ordered = self.numbered_models(user_id)
            index = int(raw)
            if not 1 <= index <= len(ordered):
                return None, f"There is no model number {index}. Send /models for the list."
            spec = ordered[index - 1]
            return UserPref(mode="model", provider=spec.provider, model_key=spec.key), f"Model set to {spec.label} ({spec.key})."
        if low in {s.provider for s in pool}:
            return UserPref(mode="provider", provider=low), f"Provider set to {PROVIDERS[low].label}: I use its best model for each question."
        exact = [s for s in pool if s.key.lower() == low]
        has_provider_prefix = ":" in low and low.split(":", 1)[0] in PROVIDERS
        if not exact and not has_provider_prefix:
            exact = [s for s in pool if s.model_id.lower() == low]
        if len(exact) == 1:
            spec = exact[0]
            return UserPref(mode="model", provider=spec.provider, model_key=spec.key), f"Model set to {spec.label} ({spec.key})."
        if len(exact) > 1:
            return None, "That model ID exists on several providers. Use provider:model, for example " + exact[0].key
        return None, "I don't know that model. Send /models to see the current list, or use smart, fast, a provider name, a number or provider:model."

    def _default_label(self) -> str:
        spec = self._default_spec(None)
        return spec.key if spec else "automatic selection"

    def _default_spec(self, user_id: Optional[int]) -> Optional[ModelSpec]:
        wanted = f"groq:{self.config.groq_model}"
        spec = self.policy.find(wanted)
        if spec is not None and spec in self._pool(user_id):
            return spec
        return None

    def _resolve_router_model(self, user_id: Optional[int]) -> Optional[ModelSpec]:
        value = (getattr(self.config, "search_router_model", "") or "").strip()
        if not value:
            return None
        key = value if ":" in value and value.split(":", 1)[0] in PROVIDERS else f"groq:{value}"
        spec = self.policy.find(key)
        return spec if spec is not None and spec in self._pool(user_id) else None

    # ------------------------------------------------------------------ ranking
    def _score(self, spec: ModelSpec, category: str, purpose: str, now: float) -> float:
        q, sp = spec.quality, spec.speed
        if category == "quick":
            score = 0.3 * q + 1.2 * sp
        elif category == "code":
            score = 1.1 * q + (3 if "code" in spec.strengths else 0) + 0.2 * sp
        elif category == "reasoning":
            score = 1.2 * q + (3 if "reasoning" in spec.strengths else 0) - 0.1 * sp
        elif category == "long":
            score = 1.0 * q + min(4.0, 2.0 * math.log2(max(spec.context, 8000) / 8000))
        else:
            score = 1.0 * q + 0.4 * sp
        if purpose == "router":
            score += 1.5 * sp - 0.5 * q
            if spec.min_max_tokens:
                score -= 4.0
        score += 2.0 * (self.tracker.headroom(spec, now) - 0.5)
        if spec.status == "preview":
            score -= 1.5
        if not self.listed(spec):
            score -= 3.0
        return score

    def _ranked(self, specs: List[ModelSpec], category: str, purpose: str) -> List[ModelSpec]:
        now = self._clock()
        return sorted(specs, key=lambda s: (-self._score(s, category, purpose, now), s.provider, s.model_id))

    @staticmethod
    def _effective_max(spec: ModelSpec, max_tokens: int, purpose: str) -> int:
        """Reasoning models get a larger output budget (never for the tiny internal routing call)."""
        if purpose == "router" or not spec.min_max_tokens:
            return max_tokens
        return max(max_tokens, spec.min_max_tokens)

    def _priority_order(self, specs: List[ModelSpec], category: str, purpose: str) -> List[ModelSpec]:
        """Fallback order: the best model of each provider in FALLBACK_PRIORITY order, then each provider's next best.

        Inside a provider the models are ranked for this question, so the router still chooses the model.
        """
        by_provider: Dict[str, List[ModelSpec]] = {}
        for spec in self._ranked(specs, category, purpose):
            by_provider.setdefault(spec.provider, []).append(spec)
        names = [p for p in FALLBACK_PRIORITY if p in by_provider] + sorted(set(by_provider) - set(FALLBACK_PRIORITY))
        order: List[ModelSpec] = []
        depth = 0
        while any(len(by_provider[n]) > depth for n in names):
            order.extend(by_provider[n][depth] for n in names if len(by_provider[n]) > depth)
            depth += 1
        return order

    def _fallback_candidates(self, rest: List[ModelSpec], anchor: Optional[str], category: str, purpose: str) -> List[ModelSpec]:
        """Other providers first (in FALLBACK_PRIORITY order), then the remaining models of the anchor provider.

        The anchor is the provider that was just tried first: switching provider is the point of a fallback,
        while its sibling models are only a last resort.
        """
        others = [s for s in rest if s.provider != anchor]
        same = [s for s in rest if s.provider == anchor]
        return self._priority_order(others, category, purpose) + self._priority_order(same, category, purpose)

    def _infeasible(self, spec: ModelSpec, est_in: int, max_tokens: int, now: float, purpose: str = "chat") -> Optional[Tuple[str, float]]:
        max_tokens = self._effective_max(spec, max_tokens, purpose)
        blocked = self.tracker.check(spec, now)
        if blocked:
            return blocked
        if spec.req_token_cap is not None and est_in + max_tokens > spec.req_token_cap:
            return ("request too large for this model's per-minute token limit", 0.0)
        if est_in + max_tokens > spec.context:
            return ("request too large for this model's context window", 0.0)
        return None

    # ------------------------------------------------------------------ main entry point
    async def complete(
        self,
        messages: List[Dict[str, str]],
        *,
        user_id: int,
        pref: Optional[UserPref] = None,
        purpose: str = "chat",
        max_tokens: Optional[int] = None,
        timeout: Optional[float] = None,
    ) -> AIResult:
        pref = pref or UserPref()
        now = self._clock()
        pool = self._pool(user_id)
        if not pool:
            return AIResult(error=MSG_NO_PROVIDER)

        question = next((m["content"] for m in reversed(messages) if m.get("role") == "user"), "")
        est_in = estimate_tokens(messages)
        category = "quick" if purpose == "router" else classify(question, est_in)
        max_tokens = max_tokens or (200 if purpose == "router" else self.config.ai_default_max_tokens)
        per_attempt = timeout or self.config.ai_request_timeout
        deadline = now + (timeout * 2 if timeout else self.config.ai_overall_timeout)

        attempts: List[Attempt] = []
        group, strict, intended_label = self._intended(pool, pref, purpose, category, user_id)
        # "primary" is the single model the user (or the router setting) asked for; answers from any
        # other model count as fallbacks. Provider mode and auto mode have no single primary model.
        primary = group[0] if group and (pref.mode in ("default", "model") or purpose == "router") else None

        ordered: List[ModelSpec] = []
        # Fallback candidates that are skipped while PLANNING (cooling down, too large, ...) are kept apart from the
        # attempts shown to the user: they matter only for the "all providers are at their limits" message.
        plan_skips: List[Attempt] = []
        for spec in group:
            if purpose != "router" and pref.mode in ("default", "model", "provider") and self.tracker.block_kind(spec, now) == "auth":
                # The provider the user chose rejected its credentials: report it instead of silently switching.
                attempts.append(Attempt(spec.provider, spec.model_id, "auth", "credentials rejected"))
                self._store_attempts(user_id, attempts)
                logger.info("AI request refused: %s has rejected credentials (no fallback)", spec.provider)
                return AIResult(error=self._fatal_message(AuthFailed(""), spec), category=category, attempts=attempts)
            problem = self._infeasible(spec, est_in, max_tokens, now, purpose)
            if problem:
                attempts.append(Attempt(spec.provider, spec.model_id, "skipped", problem[0], problem[1]))
            else:
                ordered.append(spec)
        if not group and pref.mode in ("model",) and purpose != "router":
            attempts.append(Attempt("", pref.model_key or "", "skipped", "the selected model is not available", 0.0))
        if not strict:
            seen = {s.key for s in group}
            rest = [s for s in pool if s.key not in seen]
            if group:
                candidates = self._fallback_candidates(rest, group[0].provider, category, purpose)
            else:
                # Automatic mode: the best model for THIS question first, then the preferred provider order.
                ranked = self._ranked(rest, category, purpose)
                first = ranked[:1]
                anchor = first[0].provider if first else None
                candidates = first + self._fallback_candidates(ranked[1:], anchor, category, purpose)
            for spec in candidates:
                problem = self._infeasible(spec, est_in, max_tokens, now, purpose)
                if problem is None:
                    ordered.append(spec)
                else:
                    plan_skips.append(Attempt(spec.provider, spec.model_id, "skipped", problem[0], problem[1]))

        failed_providers: Set[str] = set()
        real_attempts = 0
        for spec in ordered:
            if real_attempts >= self.config.ai_max_attempts:
                break
            if spec.provider in failed_providers:
                continue  # the provider already failed in this request: not an attempt, so it is not listed
            remaining = deadline - self._clock()
            if remaining < 3:
                break
            try:
                self.policy.check(spec, user_id)  # free-only gate, immediately before the call
            except PaidModelRefused as exc:
                logger.error("Free-only policy refused %s: %s", spec.key, exc)
                attempts.append(Attempt(spec.provider, spec.model_id, "skipped", "refused by the free-only policy"))
                continue
            problem = self.tracker.check(spec)
            if problem:
                attempts.append(Attempt(spec.provider, spec.model_id, "skipped", problem[0], problem[1]))
                continue

            is_fallback = (primary is not None and spec != primary) or (primary is None and real_attempts > 0)
            real_attempts += 1
            try:
                out = await self.adapters[spec.provider].chat(
                    spec, messages, max_tokens=self._effective_max(spec, max_tokens, purpose), timeout=min(per_attempt, remaining)
                )
            except ProviderError as exc:
                self.tracker.record_failure(spec, exc, fallback=is_fallback)
                attempts.append(Attempt(spec.provider, spec.model_id, self._outcome(exc), self._short(exc),
                                        self._retry_at(spec)))
                logger.info("AI attempt failed: %s (%s)", spec.key, self._outcome(exc))
                if isinstance(exc, NO_FALLBACK):
                    # Bad credentials or a request the provider cannot accept: do not try other providers.
                    if purpose != "router":
                        self._store_attempts(user_id, attempts)
                    self._log_chain(attempts, None)
                    return AIResult(error=self._fatal_message(exc, spec), category=category, attempts=attempts)
                if self._provider_level(spec, exc):
                    failed_providers.add(spec.provider)
                continue
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # a bug in an adapter must not break the chat
                logger.error("Unexpected AI adapter error for %s: %s", spec.key, type(exc).__name__)
                self.tracker.record_failure(spec, ProviderDown(type(exc).__name__), fallback=is_fallback)
                attempts.append(Attempt(spec.provider, spec.model_id, "down", "unexpected error"))
                continue

            self.tracker.record_success(spec, input_tokens=out.input_tokens, output_tokens=out.output_tokens,
                                        est_neurons=out.est_neurons, rate=out.rate, fallback=is_fallback)
            attempts.append(Attempt(spec.provider, spec.model_id, "ok"))
            self._remember(user_id, spec)
            if purpose != "router":
                self._store_attempts(user_id, attempts)
            self._log_chain(attempts, spec)
            notice = self._notice(spec, group, attempts, pref, purpose, intended_label)
            return AIResult(text=out.text, provider=spec.provider, model=spec.model_id, category=category,
                            fallback_used=is_fallback, notice=notice, attempts=attempts)

        if purpose != "router":
            self._store_attempts(user_id, attempts)
        self._log_chain(attempts, None)
        return AIResult(error=self._failure_message(attempts + plan_skips, ordered, strict, intended_label, pref, now), category=category, attempts=attempts)

    @staticmethod
    def _log_chain(attempts: List[Attempt], winner: Optional[ModelSpec]) -> None:
        """One safe summary line: provider:model and outcome category only. No keys, headers or user text."""
        chain = " -> ".join(f"{a.provider}:{a.model}={a.outcome}" for a in attempts if a.provider)
        logger.info("AI request %s | chain: %s", f"answered by {winner.key}" if winner else "FAILED", chain or "(no model available)")

    def _fatal_message(self, exc: ProviderError, spec: ModelSpec) -> str:
        label = PROVIDERS[spec.provider].label if spec.provider in PROVIDERS else spec.provider
        if isinstance(exc, AuthFailed):
            return (f"{label} rejected its API credentials. That is a configuration problem, so I did not switch to another "
                    "provider. The bot owner should check the key (see /providers and the logs).")
        if isinstance(exc, ContentBlocked):
            return "The AI provider's safety filter blocked this request, so I did not retry it elsewhere. Please rephrase it."
        return ("The AI provider could not process this request (it may be too long or in an unsupported format), "
                "so I did not retry it elsewhere. Try rephrasing or shortening your message.")

    # ------------------------------------------------------------------ helpers
    def _intended(self, pool, pref: UserPref, purpose: str, category: str, user_id: int) -> Tuple[List[ModelSpec], bool, str]:
        """(preferred models in order, strict(no fallback), label of what the user asked for)."""
        if purpose == "router":
            spec = self._resolve_router_model(user_id)
            return ([spec] if spec else []), False, "the router model"
        fallback_ok = pref.fallback
        if pref.mode == "auto":
            return [], False, "automatic selection"
        if pref.mode == "provider" and pref.provider:
            group = self._ranked([s for s in pool if s.provider == pref.provider], category, purpose)
            return group, not fallback_ok, PROVIDERS[pref.provider].label if pref.provider in PROVIDERS else str(pref.provider)
        if pref.mode == "model" and pref.model_key:
            spec = self.policy.find(pref.model_key)
            group = [spec] if spec is not None and spec in pool else []
            return group, not fallback_ok, pref.model_key
        spec = self._default_spec(user_id)  # default mode
        return ([spec] if spec else []), (False if spec is None else not fallback_ok), (spec.key if spec else "automatic selection")

    @staticmethod
    def _outcome(exc: ProviderError) -> str:
        if isinstance(exc, RateLimited):
            return "rate_limited"
        if isinstance(exc, ModelNotAvailable):
            return "unavailable"
        if isinstance(exc, AuthFailed):
            return "auth"
        if isinstance(exc, ProviderDown):
            return "down"
        if isinstance(exc, ContentBlocked):
            return "blocked"
        return "bad_request"

    @staticmethod
    def _short(exc: ProviderError) -> str:
        if isinstance(exc, RateLimited):
            return {"daily": "daily quota used up", "monthly": "monthly quota used up"}.get(exc.scope, "rate limited")
        return {
            ModelNotAvailable: "model unavailable", AuthFailed: "credentials rejected", ProviderDown: "temporarily unavailable",
            ContentBlocked: "blocked by the provider's safety filter", BadRequest: "request rejected",
        }.get(type(exc), "error")

    def _retry_at(self, spec: ModelSpec) -> float:
        blocked = self.tracker.check(spec)
        return blocked[1] if blocked else 0.0

    def _provider_level(self, spec: ModelSpec, exc: ProviderError) -> bool:
        if isinstance(exc, AuthFailed):
            return True
        if isinstance(exc, ProviderDown):
            return not getattr(exc, "per_model", False)
        if isinstance(exc, RateLimited):
            return self.tracker.limits_for(spec.provider).scope == "provider" or exc.scope == "monthly"
        return False

    def _notice(self, spec: ModelSpec, group: List[ModelSpec], attempts: List[Attempt], pref: UserPref, purpose: str, label: str) -> Optional[str]:
        if purpose == "router" or pref.mode == "auto":
            return None
        if group and group[0] == spec and pref.mode in ("default", "model"):
            return None
        if pref.mode == "provider" and group and spec.provider == group[0].provider and spec in group:
            return None
        if pref.mode == "default" and not group:
            return None  # no default model is configured: plain automatic selection
        reasons = [a for a in attempts if a.outcome != "ok"]
        why = reasons[0].detail if reasons else "unavailable"
        return f"Note: answered by {spec.label} ({spec.key}) because {label} was unavailable ({why})."

    def _failure_message(self, attempts: List[Attempt], ordered: List[ModelSpec], strict: bool, label: str, pref: UserPref, now: float) -> str:
        if not ordered and all("too large" in a.detail for a in attempts if a.outcome == "skipped") and attempts:
            return MSG_TOO_LONG
        waits = [a.retry_at - now for a in attempts if a.retry_at > now and a.outcome in ("skipped", "rate_limited")]
        limited = bool(waits) or any(a.outcome == "rate_limited" for a in attempts)
        if strict:
            reason = next((a.detail for a in attempts if a.detail), "unavailable")
            return (f"Your selected model ({label}) is unavailable right now ({reason}). "
                    "Send /model smart for automatic selection, or /model fallback on to allow other free models.")
        if limited and waits:
            return f"All free AI providers are at their limits right now. Please try again {fmt_wait(min(waits), now)}."
        if limited:
            return "All free AI providers are rate-limited right now. Please try again in a few minutes."
        return MSG_DOWN
