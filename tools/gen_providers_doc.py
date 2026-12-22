#!/usr/bin/env python3
"""Regenerate PROVIDERS.md from novamind/providers/catalog.py (the code the bot enforces).

Run after editing the catalog:  python tools/gen_providers_doc.py
A unit test checks that PROVIDERS.md lists every catalog model, denied model and excluded provider.
"""
from __future__ import annotations

import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from novamind.providers.catalog import (  # noqa: E402
    CF_NEURON_RATES,
    CF_NEURON_UPPER_BOUND,
    DENIED,
    EXCLUDED_PROVIDERS,
    PROVIDERS,
    STATIC_MODELS,
    VERIFIED,
)

NOTES = {
    "groq": ("Ongoing free plan, no card.",
             "OpenAI-compatible chat completions (tools, JSON mode and streaming exist but are not used here)."),
    "gemini": ("Ongoing free tier, no card; it applies to a Google project without Cloud Billing.",
               "Native `generateContent` REST API (system instruction, roles, safety blocks, thought parts). Search grounding and other billed tools are never sent."),
    "openrouter": ("Ongoing free variants (`:free` IDs). The daily limit depends on credits you bought: 50/day without, 1,000/day with 10+ credits.",
                   "OpenAI-compatible chat completions. Models are discovered live from `GET /api/v1/models`; only `:free` IDs with every price zero are accepted. The list rotates, so it is never hardcoded."),
    "mistral": ("Ongoing Free mode, no card. Mistral publishes no per-model free list and no numeric limits outside your console.",
                "OpenAI-compatible chat completions."),
    "cloudflare": ("Ongoing free allocation (10,000 Neurons/day) on the Workers Free plan.",
                   "Official Workers AI REST endpoint `.../accounts/{ACCOUNT_ID}/ai/run/{MODEL_ID}` with Cloudflare's own error codes (3036 daily allocation used, 5035 paid-plan model) and local Neuron accounting."),
    "freemodel": ("Ongoing free tier (1,000,000 free tokens/month, renewed every 30 days on dashboard; no card required).",
                  "OpenAI-compatible chat completions at `https://freemodel.in/v1`. Models are discovered live from `GET /v1/models` and verified for free eligibility before use."),
    "sambanova": ("Ongoing Free Tier, only while NO payment method is linked.",
                  "OpenAI-compatible chat completions."),
    "zai": ("Ongoing free: only the Flash models are priced at $0.",
            "OpenAI-compatible chat completions; Z.ai business error codes are mapped on a best-effort basis."),
    "cohere": ("Free TRIAL key: ongoing, but not for production or commercial use.",
               "Native Cohere v2 Chat API (typed content blocks, trial-key quota errors)."),
    "nvidia": ("Free hosted API catalog for development, testing and research. Serving real end-users counts as production.",
               "OpenAI-compatible chat completions at `https://integrate.api.nvidia.com/v1`. Reasoning models are asked for a larger output budget; a reply that is only hidden reasoning triggers fallback."),
}
VERIFY = {
    "groq": "Official docs read 2026-11-11 (rate-limits table). The qwen row was not re-read individually; check the table for your account.",
    "gemini": "Google's official pricing page: only the models below show free-of-charge input and output on the free tier (re-verified 2026-11-17, which added gemini-2.5-flash and gemini-2.5-flash-lite). Per-model rate limits are not in the docs.",
    "openrouter": "Official limits documentation; the free model list is verified live at runtime, never from this file.",
    "mistral": "Official Free-mode quickstarts name these two IDs. No official per-model free list exists.",
    "cloudflare": "Official changelog (2026-07-28) names three models available on Workers Free; Llama 3.1 8B is listed on Cloudflare's pricing page. Paid-only models are denied. Not re-read on 2026-11-17.",
    "freemodel": "Official docs (https://freemodel.in/docs): free plan includes 1M monthly tokens, 30 RPM, 400K TPM, and 3 concurrent requests across the account. Models are discovered live via GET /v1/models and checked for free eligibility.",
    "sambanova": "Official rate-limits page read 2026-11-11.",
    "zai": "Official pricing page read 2026-11-11.",
    "cohere": "Official models page (live models) and rate-limits page (trial key limits). The monthly reset date is not documented.",
    "nvidia": "NVIDIA's official FAQ (docs.api.nvidia.com) states the free-for-prototyping terms and defines serving real end-users as production. nemotron-3.5-super-vl-120b-a12b was checked on 2026-11-17 against its build.nvidia.com model page ('Free Endpoint: Available'); the other IDs rest on NVIDIA's catalog and docs. There is no machine-readable free flag per model. Used for the admin's private testing only.",
}
CARD = {
    "groq": "no", "gemini": "no (project must have no billing)", "openrouter": "no", "mistral": "no (Free mode)",
    "cloudflare": "no (Free plan)", "freemodel": "no (Free plan)", "sambanova": "no (must stay unlinked)", "zai": "no", "cohere": "no (trial key)", "nvidia": "no",
}
RESET = {"utc_daily": "daily at 00:00 UTC", "pacific_daily": "daily at 00:00 America/Los_Angeles", "utc_monthly": "monthly on the 1st at 00:00 UTC"}
RESET_ASSUMED = ("openrouter", "freemodel", "mistral", "sambanova", "zai", "cohere", "nvidia")


def build() -> str:
    out = []
    w = out.append
    w("# Free AI providers and models (verified catalog)")
    w("")
    w(f"Verified on **{VERIFIED}** against the sources linked below. Free tiers change without notice: re-verify before relying on a number. "
      "This file is generated from `novamind/providers/catalog.py`, which is what the bot actually enforces (a test checks they agree).")
    w("")
    w("## Policy in one paragraph")
    w("Only the models listed here (plus OpenRouter `:free` models that pass a live zero-price check) can ever be called. Paid models are never used, "
      "not even as a fallback. `AI_FREE_ONLY=true` and `AI_ALLOW_PAID=false` are locked: setting them otherwise is ignored with a warning. "
      "`AI_EXTRA_MODELS` can only add live-verified OpenRouter `:free` models. Cohere and NVIDIA are for the admin's private testing only. "
      "**Account-level billing is still your responsibility**: see the billing advice per provider.")
    w("")
    w("## Summary")
    w("")
    w("| Provider | Class | Needs card? | Key variables | Free models (static) |")
    w("|---|---|---|---|---|")
    for name, info in PROVIDERS.items():
        count = "live-discovered" if name in ("openrouter", "freemodel") else str(sum(1 for m in STATIC_MODELS if m.provider == name))
        cls = "private testing only" if info.kind == "nonproduction" else "ongoing free"
        keys = ", ".join("`" + k + "`" for k in info.env_keys)
        w(f"| {info.label} | {cls} | {CARD[name]} | {keys} | {count} |")
    w("")
    for name, info in PROVIDERS.items():
        status, features = NOTES[name]
        lim = info.limits
        caps = [f"{label} {value:,}" for label, value in (
            ("requests/min", lim.rpm), ("requests/day", lim.rpd), ("requests/month", lim.rpmonth),
            ("tokens/min", lim.tpm), ("tokens/day", lim.tpd), ("Neurons/day", lim.neurons_per_day)) if value]
        if caps:
            caps_text = ", ".join(caps) + " (applied " + lim.scope + "-wide)"
        else:
            caps_text = "none published, so the bot sets none and relies on the provider's 429 responses"
        assumed = " (assumed: the provider does not document the reset time)" if name in RESET_ASSUMED else ""
        klass = "PRIVATE TESTING ONLY (off by default; admin only when enabled)" if info.kind == "nonproduction" else "ongoing free tier"
        w(f"## {info.label}")
        w("")
        w(f"* **Free access:** {status}")
        w(f"* **Class:** {klass}")
        w("* **Environment variables:** " + ", ".join("`" + k + "`" for k in info.env_keys))
        w(f"* **API:** `{info.base_url}` - {features}")
        w(f"* **Official documentation:** {info.docs_url}")
        w(f"* **Limits used by the bot's local tracker:** {caps_text}")
        w(f"* **Limits note:** {info.limits_note}")
        w(f"* **Quota reset window:** {RESET[info.reset]}{assumed}")
        w(f"* **Billing protection (your account):** {info.billing_advisory}")
        if info.privacy_note:
            w(f"* **Privacy:** {info.privacy_note}")
        if info.terms_note:
            w(f"* **Terms / production use:** {info.terms_note}")
        w(f"* **Verification:** {VERIFY[name]}")
        w("")
        if name == "openrouter":
            w("Free models are discovered at startup and every 6 hours from `https://openrouter.ai/api/v1/models`. A model is accepted only if its ID "
              "ends with `:free`, every price field is zero, and it produces text. Nothing is hardcoded because the free list rotates.")
            w("")
        elif name == "freemodel":
            w("Free models are discovered at startup and every 6 hours from `https://freemodel.in/v1/models`. Only chat models with verified free "
              "eligibility are accepted: documented free-plan models without paid flags, or models marked free or priced at zero with no "
              "non-zero price. Unknown tiers are refused.")
            w("")
        else:
            w("| Model ID | Label | Status | Official source |")
            w("|---|---|---|---|")
            for m in STATIC_MODELS:
                if m.provider == name:
                    w(f"| `{m.model_id}` | {m.label} | {m.status} | {m.source} |")
            w("")
        if name == "cloudflare":
            rates = ", ".join(f"`{k}` {a:,}/{b:,}" for k, (a, b) in CF_NEURON_RATES.items())
            w(f"Neuron rates used for the local estimate (per million tokens, input/output): {rates}; any other model uses the conservative upper bound "
              f"{CF_NEURON_UPPER_BOUND[0]:,}/{CF_NEURON_UPPER_BOUND[1]:,}. These are estimates.")
            w("")
    w("## Models that are denied (never called)")
    w("")
    w("| Provider | Model ID | Why |")
    w("|---|---|---|")
    for provider, items in DENIED.items():
        for model, why in items.items():
            w(f"| {provider} | `{model}` | {why} |")
    w("")
    w("## Providers excluded entirely")
    w("")
    w("| Provider | Why |")
    w("|---|---|")
    for name, why in EXCLUDED_PROVIDERS.items():
        w(f"| {name} | {why} |")
    w("")
    w("Temporary signup credits are never counted as an ongoing free tier.")
    w("")
    w("## What the ranking scores mean")
    w("Quality and speed numbers in the catalog are ranking hints used to choose between free models. They are not benchmarks and not provider claims.")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    target = ROOT / "PROVIDERS.md"
    target.write_text(build())
    print(f"wrote {target} ({len(target.read_text().splitlines())} lines)")
