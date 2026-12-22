#!/usr/bin/env python3
"""REAL API check: sends ONE tiny request to each configured provider (free-tier usage only).

This is the only part of the project that talks to the real providers. It is NOT run by the unit
tests (those use mocked responses). Run it yourself, for example in Termux:

    export GROQ_API_KEY=...        # and any other provider keys you configured
    python tools/live_check.py             # test every configured provider
    python tools/live_check.py --provider groq --provider gemini
    python tools/live_check.py --provider groq --model openai/gpt-oss-120b   # one specific model
    python tools/live_check.py --model gemini:gemini-2.5-pro                  # provider:model form
    python tools/live_check.py --dry-run   # show what would be tested, send nothing

Without --model, each provider's FASTEST verified free model is tested (for Groq that is
openai/gpt-oss-20b). With --model, exactly the models you name are tested, each only if it is in
the verified free catalog; paid, denied or unverified models are refused and never called.

Every request goes through the same free-only policy as the bot (verified catalog only, no paid
models, no fallback to other providers). Each provider gets one request of at most 20 output
tokens, which counts toward its free quota (for example SambaNova allows 20 requests/day).
Keys are never printed. Missing credentials are reported by environment-variable NAME only.

Result categories for failures (printed, and returned in ``categories``):
  auth_error         the provider rejected the key: a configuration problem, NOT an outage
  temporary          rate limit, timeout, server error or empty reply: try again later
  model_unavailable  the model was removed or is not available for this account
  request_rejected   the provider could not accept the (tiny) test request
  blocked            the provider's safety filter blocked the reply
  missing_credentials a requested provider has no key in the environment

Exit codes: 0 = everything requested succeeded, 1 = at least one failed or was refused,
2 = a requested provider has no credentials (nothing was sent for it).

Nothing here is a mocked result: the CLI always uses the real httpx transport. If run() is ever given a
different transport (as the unit tests do), every line is labelled [SIMULATED TRANSPORT].
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time
from typing import Callable, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from novamind.config import Config, load_config  # noqa: E402
from novamind.logging_setup import redact, register_secrets  # noqa: E402
from novamind.providers.adapters import build_adapters  # noqa: E402
from novamind.providers.catalog import PROVIDERS, denied_reason  # noqa: E402
from novamind.providers.policy import FreePolicy  # noqa: E402
from novamind.providers.quota import QuotaTracker, apply_overrides  # noqa: E402
from novamind.providers.router import AIRouter  # noqa: E402
from novamind.providers.types import ModelSpec, UserPref  # noqa: E402

PROMPT = [
    {"role": "system", "content": "You are a connectivity test. Answer with one word."},
    {"role": "user", "content": "Reply with the single word: pong"},
]


_CATEGORY_TEXT = {
    "auth_error": "AUTHENTICATION ERROR - the provider rejected the key (a configuration problem, not an outage)",
    "temporary": "TEMPORARILY UNAVAILABLE - rate limit, timeout, server error or empty reply; try again later",
    "model_unavailable": "MODEL UNAVAILABLE - removed or not available for this account",
    "request_rejected": "REQUEST REJECTED - the provider could not accept the test request",
    "blocked": "BLOCKED - the provider's safety filter blocked the reply",
    "unknown": "FAILED",
}
_OUTCOME_CATEGORY = {
    "auth": "auth_error",
    "rate_limited": "temporary",
    "down": "temporary",
    "unavailable": "model_unavailable",
    "bad_request": "request_rejected",
    "blocked": "blocked",
}


def categorize(attempts) -> str:
    """Failure category from the attempt that actually failed (the last real attempt)."""
    for attempt in reversed(attempts):
        if attempt.outcome in _OUTCOME_CATEGORY:
            return _OUTCOME_CATEGORY[attempt.outcome]
    return "unknown"


def pick_model(router: AIRouter, provider: str, user_id: Optional[int]):
    """The fastest model of the provider (cheapest check)."""
    specs = [s for s in router.numbered_models(user_id) if s.provider == provider]
    return max(specs, key=lambda s: (s.speed, -s.quality), default=None)


def resolve_models(
    router: AIRouter,
    selectors: List[str],
    providers: Optional[List[str]],
    user_id: Optional[int],
) -> Tuple[List[ModelSpec], List[Tuple[str, str]]]:
    """Map --model selectors to verified free models. Returns (specs, [(selector, why_refused)]).

    A selector is ``provider:model-id`` or a bare model ID. Only models in the bot's verified free
    pool for this user can be selected, so the free-only policy cannot be bypassed from the CLI.
    """
    pool = router.numbered_models(user_id)
    wanted_providers = {p.lower() for p in providers} if providers else None
    specs: List[ModelSpec] = []
    refused: List[Tuple[str, str]] = []
    for selector in selectors:
        raw = selector.strip()
        hint, model_id = None, raw
        if ":" in raw and raw.split(":", 1)[0].lower() in PROVIDERS:
            hint, model_id = raw.split(":", 1)[0].lower(), raw.split(":", 1)[1]
        matches = [s for s in pool if s.model_id.lower() == model_id.lower() and (hint is None or s.provider == hint)]
        if matches and wanted_providers is not None:
            filtered = [s for s in matches if s.provider in wanted_providers]
            if not filtered:
                refused.append((selector, f"belongs to {matches[0].provider}, which is not in --provider"))
                continue
            matches = filtered
        if len(matches) == 1:
            if matches[0] not in specs:
                specs.append(matches[0])
        elif len(matches) > 1:
            refused.append((selector, "ambiguous: use provider:model (" + ", ".join(m.key for m in matches) + ")"))
        else:
            refused.append((selector, _why_not_testable(router, hint, model_id, user_id)))
    return specs, refused


def _why_not_testable(router: AIRouter, hint: Optional[str], model_id: str, user_id: Optional[int]) -> str:
    """Honest reason a selected model cannot be tested (it is never called)."""
    providers = [hint] if hint else list(PROVIDERS)
    for provider in providers:
        reason = denied_reason(provider, model_id)
        if reason:
            return f"denied by the free-only policy: {reason}"
    for spec in router.policy.all_models():
        if spec.model_id.lower() == model_id.lower() and (hint is None or spec.provider == hint):
            if spec.provider not in router.adapters:
                return f"provider {spec.provider} is not configured (needs {', '.join(PROVIDERS[spec.provider].env_keys)})"
            blocked = router.policy.provider_block_reason(spec.provider, user_id)
            return f"refused ({blocked})" if blocked else "not available"
    return "not in the verified free catalog, so it is not tested (see PROVIDERS.md)"


async def run(
    config: Config,
    http,
    providers: Optional[List[str]] = None,
    dry_run: bool = False,
    out: Callable[[str], None] = print,
    models: Optional[List[str]] = None,
    categories: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """Return {provider: status} (default) or {provider:model: status} (with ``models``).

    ``categories`` (optional dict) is filled with a category per failed/skipped key (see the module docstring).
    status is "ok" only when the provider returned a real answer; otherwise "failed", "skipped"
    (nothing was sent) or "refused" (an explicitly requested model is not a verified free model).
    """
    register_secrets(config.secrets())
    adapters = build_adapters(config.provider_credentials, http)
    policy = FreePolicy(
        allow_nonproduction=config.ai_allow_nonproduction,
        admin_id=config.admin_id,
        disabled=config.ai_disabled_providers,
    )
    limits = apply_overrides({n: p.limits for n, p in PROVIDERS.items()}, config.ai_limit_overrides)
    router = AIRouter(config, policy, adapters, QuotaTracker(None, limits=limits))
    # Non-production providers are only testable as the admin (private testing), never otherwise.
    user_id = config.admin_id
    if not dry_run:
        await router.refresh_models()  # OpenRouter free-model discovery + provider model lists

    results: Dict[str, str] = {}
    cats: Dict[str, str] = categories if categories is not None else {}
    real = bool(getattr(http, "is_real", False))
    tag = "" if (real or dry_run) else "[SIMULATED TRANSPORT] "
    if tag:
        out(tag + "this run does NOT contact a real provider; results below are not real provider responses.")

    async def test_spec(spec: ModelSpec, key: str) -> None:
        info = PROVIDERS[spec.provider]
        if dry_run:
            out(f"?  {info.label}: would test {spec.key}")
            results[key] = "skipped"
            return
        started = time.monotonic()
        pref = UserPref(mode="model", provider=spec.provider, model_key=spec.key, fallback=False)
        result = await router.complete(PROMPT, user_id=user_id or 0, pref=pref, max_tokens=20, timeout=30)
        took = time.monotonic() - started
        if result.text:
            snippet = result.text.strip().replace("\n", " ")[:40]
            out(f"{tag}ok {info.label}: {spec.key} answered in {took:.1f}s -> {snippet!r}")
            reported = router.tracker.reported(spec.provider)
            if reported is not None:
                rate = reported[1]
                out(f"     provider-reported quota: requests {rate.requests_remaining}/{rate.requests_limit} ({rate.requests_scope or 'window unknown'})")
            results[key] = "ok"
        else:
            category = categorize(result.attempts)
            cats[key] = category
            out(f"{tag}x  {info.label}: {spec.key} FAILED after {took:.1f}s -> {_CATEGORY_TEXT[category]}")
            out(f"     detail: {redact(result.error or 'unknown error')}")
            for attempt in result.attempts:
                out(f"     {attempt.outcome}: {redact(attempt.detail)}")
            results[key] = "failed"

    if models:
        specs, refused = resolve_models(router, models, providers, user_id)
        for selector, why in refused:
            out(f"-  {selector}: REFUSED, not tested ({why})")
            results[selector] = "refused"
            if "is not configured" in why:
                cats[selector] = "missing_credentials"
        for spec in specs:
            await test_spec(spec, spec.key)
        return results

    wanted = [p.lower() for p in providers] if providers else list(PROVIDERS)
    for name in wanted:
        info = PROVIDERS.get(name)
        if info is None:
            out(f"?  {name}: unknown provider")
            results[name] = "skipped"
            continue
        if name not in adapters:
            out(f"-  {info.label}: not configured (needs {', '.join(info.env_keys)})")
            results[name] = "skipped"
            if providers:  # explicitly requested but no credentials: reported by variable NAME only
                cats[name] = "missing_credentials"
            continue
        blocked = policy.provider_block_reason(name, user_id)
        if blocked:
            out(f"-  {info.label}: skipped ({blocked})")
            results[name] = "skipped"
            continue
        spec = pick_model(router, name, user_id)
        if spec is None:
            if dry_run and name in ("openrouter", "freemodel"):
                out(f"?  {info.label}: would discover live free models and test one")
                results[name] = "skipped"
                continue
            out(f"x  {info.label}: no verified free model available ({info.label} discovery may have failed)")
            results[name] = "failed"
            continue
        await test_spec(spec, name)
    return results


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Send one tiny real request to each configured free AI provider.")
    parser.add_argument("--provider", action="append", help="only test this provider (repeatable)")
    parser.add_argument("--model", action="append", help="test this specific verified free model (provider:model or bare ID, repeatable)")
    parser.add_argument("--dry-run", action="store_true", help="show what would be tested without sending anything")
    args = parser.parse_args(argv)

    config = load_config()
    if not config.provider_credentials:
        needed = [k for name in (args.provider or ["groq"]) if name in PROVIDERS for k in PROVIDERS[name].env_keys]
        print("No provider API keys found in the environment. Set " + ", ".join(needed or ["GROQ_API_KEY"]) + " first (names only; values are never printed).")
        return 2
    print("REAL API CHECK: this sends real requests to the providers' FREE tiers (one tiny request each).")
    if config.ai_allow_nonproduction:
        print("AI_ALLOW_NONPRODUCTION is on: Cohere/NVIDIA are tested as the ADMIN for private testing only.")

    categories: Dict[str, str] = {}

    async def go():
        http = None
        if not args.dry_run:
            from novamind.providers.http import HttpxClient

            http = HttpxClient()
        try:
            return await run(config, http, args.provider, args.dry_run, models=args.model, categories=categories)
        finally:
            if http is not None:
                await http.aclose()

    results = asyncio.run(go())
    failed = [p for p, r in results.items() if r in ("failed", "refused")]
    print(f"\nSummary: {sum(r == 'ok' for r in results.values())} ok, "
          f"{sum(r == 'failed' for r in results.values())} failed, "
          f"{sum(r == 'refused' for r in results.values())} refused, "
          f"{sum(r == 'skipped' for r in results.values())} skipped.")
    if categories:
        counts: Dict[str, int] = {}
        for category in categories.values():
            counts[category] = counts.get(category, 0) + 1
        print("Categories: " + ", ".join(f"{name} {count}" for name, count in sorted(counts.items())))
    if "missing_credentials" in categories.values():
        return 2
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
