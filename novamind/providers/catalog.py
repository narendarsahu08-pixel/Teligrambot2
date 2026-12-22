"""Verified catalog of genuinely free AI providers and models.

Rules for this file:
* A model is listed ONLY if an official provider page (``source``) shows free access to it.
* Temporary signup credits, trials that need a card, and paid models are never listed.
* ``DENIED`` lists models that must never be called (known paid-only, or free status unverified).
* Quality/speed scores are ranking hints (judgement), not benchmarks or provider claims.
* Free tiers change. ``verified_on`` records when each page was read; re-verify before relying on it.

Nothing here proves your ACCOUNT will not be billed: see ``billing_advisory`` per provider and
DEPLOY.md "Account-level billing protections".
"""
from __future__ import annotations

from typing import Dict, FrozenSet, List, Tuple

from novamind.providers.types import ModelSpec, ProviderInfo, ProviderLimits

VERIFIED = "2026-11-11"

S = frozenset  # short alias for strength sets
CHAT = S({"chat"})

# --------------------------------------------------------------------------- providers
PROVIDERS: Dict[str, ProviderInfo] = {
    "groq": ProviderInfo(
        name="groq",
        label="Groq",
        kind="standard",
        env_keys=("GROQ_API_KEY",),
        base_url="https://api.groq.com/openai/v1",
        adapter="openai",
        limits=ProviderLimits(rpm=30, rpd=1000, tpm=8000, tpd=200000, scope="model"),
        reset="utc_daily",
        docs_url="https://console.groq.com/docs/rate-limits",
        list_models_url="https://api.groq.com/openai/v1/models",
        limits_note="Free plan limits per model as shown in Groq's rate-limits table (read 2026-11-11). Groq also returns live remaining-quota headers.",
        billing_advisory="Stay on the Free plan. Do not upgrade to the Developer plan, which needs a payment method.",
        terms_note="Check Groq's terms before serving the public.",
    ),
    "gemini": ProviderInfo(
        name="gemini",
        label="Google Gemini",
        kind="standard",
        env_keys=("GEMINI_API_KEY",),
        base_url="https://generativelanguage.googleapis.com/v1beta",
        adapter="gemini",
        limits=ProviderLimits(),  # per-model RPM/TPM/RPD are shown only in Google AI Studio
        reset="pacific_daily",
        docs_url="https://ai.google.dev/gemini-api/docs/pricing",
        list_models_url="https://generativelanguage.googleapis.com/v1beta/models",
        limits_note="Google no longer publishes per-model numbers in the docs (AI Studio only). Daily quotas reset at midnight Pacific.",
        billing_advisory="Create the key in a Google project WITHOUT Cloud Billing. Enabling billing moves the project to the paid tier.",
        privacy_note="Free-tier content may be used by Google to improve its products.",
    ),
    "openrouter": ProviderInfo(
        name="openrouter",
        label="OpenRouter (free models)",
        kind="standard",
        env_keys=("OPENROUTER_API_KEY",),
        base_url="https://openrouter.ai/api/v1",
        adapter="openai",
        limits=ProviderLimits(rpm=20, rpd=50, scope="provider"),
        reset="utc_daily",
        docs_url="https://openrouter.ai/docs/api-reference/limits",
        list_models_url="https://openrouter.ai/api/v1/models",
        limits_note="Free variants: 20 requests/min and 50/day (1000/day after buying 10+ credits; raise with AI_LIMIT_OPENROUTER_RPD). Shared by the whole account. Daily reset time is assumed UTC.",
        billing_advisory="Do not buy credits or enable auto top-up. Set a $0 credit limit on this API key in the OpenRouter dashboard. A negative balance also blocks free models.",
    ),
    "mistral": ProviderInfo(
        name="mistral",
        label="Mistral AI (Free mode)",
        kind="standard",
        env_keys=("MISTRAL_API_KEY",),
        base_url="https://api.mistral.ai/v1",
        adapter="openai",
        limits=ProviderLimits(),  # limits are shown only in the admin console
        reset="utc_daily",
        docs_url="https://docs.mistral.ai/getting-started/quickstarts/studio/activate-and-generate-api-key",
        list_models_url="https://api.mistral.ai/v1/models",
        limits_note="Mistral publishes no free-model list or numeric limits outside your console. Reset time not documented.",
        billing_advisory="Stay in Free mode: never add a payment method or enable pay-as-you-go.",
        privacy_note="Check Mistral's data-use settings for free-mode requests.",
    ),
    "cloudflare": ProviderInfo(
        name="cloudflare",
        label="Cloudflare Workers AI",
        kind="standard",
        env_keys=("CLOUDFLARE_API_TOKEN", "CLOUDFLARE_ACCOUNT_ID"),
        base_url="https://api.cloudflare.com/client/v4/accounts",
        adapter="cloudflare",
        limits=ProviderLimits(rpm=300, neurons_per_day=10000, scope="provider"),
        reset="utc_daily",
        docs_url="https://developers.cloudflare.com/workers-ai/platform/pricing/",
        limits_note="10,000 Neurons/day shared by all models, reset 00:00 UTC; text generation up to 300 requests/min. Past the allowance the Workers Free plan returns an error.",
        billing_advisory="Stay on the Workers FREE plan. On Workers Paid, usage above 10,000 Neurons/day is billed. This bot also stops at a local Neuron cap.",
    ),
    "freemodel": ProviderInfo(
        name="freemodel",
        label="FreeModel.in (free models)",
        kind="standard",
        env_keys=("FREEMODEL_API_KEY",),
        base_url="https://freemodel.in/v1",
        adapter="openai",
        limits=ProviderLimits(rpm=30, tpm=400000, scope="provider"),
        reset="utc_monthly",
        docs_url="https://freemodel.in/docs",
        list_models_url="https://freemodel.in/v1/models",
        limits_note="Free plan: 1,000,000 free tokens/month (renewed on dashboard every 30 days), 30 requests/min, 400K tokens/min, max 3 concurrent requests across the account.",
        billing_advisory="Stay on the Free plan (no payment method). FreeModel refuses paid-tier models with HTTP 403 (upgrade_required) and never auto-charges when free tokens run out.",
    ),
    "sambanova": ProviderInfo(
        name="sambanova",
        label="SambaNova Cloud (Free tier)",
        kind="standard",
        env_keys=("SAMBANOVA_API_KEY",),
        base_url="https://api.sambanova.ai/v1",
        adapter="openai",
        limits=ProviderLimits(rpm=20, rpd=20, tpd=200000, scope="model"),
        reset="utc_daily",
        docs_url="https://docs.sambanova.ai/docs/en/models/rate-limits",
        list_models_url="https://api.sambanova.ai/v1/models",
        limits_note="Free tier (no payment method): 20 requests/min, 20 requests/day, 200K tokens/day per model. Daily reset time assumed UTC; the provider also sends reset headers.",
        billing_advisory="NEVER add a payment method: linking one moves the account to the paid Developer tier.",
    ),
    "zai": ProviderInfo(
        name="zai",
        label="Z.ai (GLM Flash)",
        kind="standard",
        env_keys=("ZAI_API_KEY",),
        base_url="https://api.z.ai/api/paas/v4",
        adapter="openai",
        limits=ProviderLimits(),  # limits are visible only in the logged-in console
        reset="utc_daily",
        docs_url="https://docs.z.ai/guides/overview/pricing",
        limits_note="Only the Flash models are free. Rate limits are visible only in your Z.ai console. Reset time not documented.",
        billing_advisory="Do not top up the account balance. Every other GLM model is paid; this bot never calls them.",
    ),
    "cohere": ProviderInfo(
        name="cohere",
        label="Cohere (trial key)",
        kind="nonproduction",
        env_keys=("COHERE_API_KEY",),
        base_url="https://api.cohere.com/v2",
        adapter="cohere",
        limits=ProviderLimits(rpm=20, rpmonth=1000, scope="provider"),
        reset="utc_monthly",
        docs_url="https://docs.cohere.com/docs/rate-limits",
        limits_note="Trial key: 1,000 API calls per month and 20 requests/min per model. Monthly reset date assumed to be the 1st (UTC).",
        billing_advisory="Use a TRIAL key only. A production key is billed per token.",
        terms_note="Trial keys are NOT permitted for production or commercial use: private testing only.",
    ),
    "nvidia": ProviderInfo(
        name="nvidia",
        label="NVIDIA NIM (API catalog)",
        kind="nonproduction",
        env_keys=("NVIDIA_API_KEY",),
        base_url="https://integrate.api.nvidia.com/v1",
        adapter="openai",
        limits=ProviderLimits(),  # varies per model; shown in your build.nvidia.com account
        reset="utc_daily",
        docs_url="https://docs.api.nvidia.com/nim/docs/product",
        limits_note="Free hosted endpoints for prototyping. NVIDIA publishes no numeric rate limits: they vary per model and appear in your build.nvidia.com account, so this bot sets no local cap and relies on 429 responses.",
        billing_advisory="The hosted API catalog is not billed per token, but a production license (NVIDIA AI Enterprise) is paid.",
        terms_note="Developer Program access is for prototyping, development, testing and research only. NVIDIA's FAQ defines production as any non-testing activity, including serving real end-users, and that requires an NVIDIA AI Enterprise license. This bot therefore uses NVIDIA for the ADMIN's private testing only.",
    ),
}


# Preferred order when automatic fallback is on. Providers that are unconfigured, not allowed for the
# user, rate-limited or out of quota are skipped; the models inside each provider are ranked by the router.
FALLBACK_PRIORITY: Tuple[str, ...] = (
    "groq", "gemini", "openrouter", "cloudflare", "freemodel", "mistral", "sambanova", "zai", "cohere", "nvidia",
)


def _m(provider: str, model_id: str, label: str, quality: int, speed: int, context: int, **kw) -> ModelSpec:
    return ModelSpec(provider=provider, model_id=model_id, label=label, quality=quality, speed=speed, context=context, **kw)


_GROQ_SRC = "https://console.groq.com/docs/rate-limits"
_GROQ_BASIS = "Listed in Groq's free-plan rate-limits table."
_GEMINI_SRC = "https://ai.google.dev/gemini-api/docs/pricing"
_GEMINI_BASIS = "Google's pricing page shows free-of-charge input and output on the free tier."
_CF_SRC = "https://developers.cloudflare.com/changelog/post/2026-07-28-models-require-workers-paid/"
_CF_BASIS = "Cloudflare states this model remains available on the Workers Free plan (neuron-priced)."
_SN_SRC = "https://docs.sambanova.ai/docs/en/models/rate-limits"
_SN_BASIS = "Listed on SambaNova's Free Tier rate-limit table (no payment method)."

# --------------------------------------------------------------------------- static, verified models
STATIC_MODELS: Tuple[ModelSpec, ...] = (
    # ---- Groq
    _m("groq", "openai/gpt-oss-120b", "GPT-OSS 120B", 8, 8, 131072, strengths=S({"chat", "code", "reasoning", "long"}),
       req_token_cap=7000, source=_GROQ_SRC, verified_on=VERIFIED, free_basis=_GROQ_BASIS),
    _m("groq", "openai/gpt-oss-20b", "GPT-OSS 20B", 6, 9, 131072, strengths=S({"chat", "quick", "code"}),
       req_token_cap=7000, source=_GROQ_SRC, verified_on=VERIFIED, free_basis=_GROQ_BASIS),
    _m("groq", "qwen/qwen3.8-27b", "Qwen 3.8 27B", 7, 7, 32768, strengths=S({"chat", "code"}),
       source=_GROQ_SRC, verified_on=VERIFIED, free_basis=_GROQ_BASIS),
    # ---- Google Gemini (only models shown as free of charge on the official pricing page)
    _m("gemini", "gemini-3.8-flash", "Gemini 3.8 Flash", 8, 8, 128000, strengths=S({"chat", "code", "long"}),
       source=_GEMINI_SRC, verified_on=VERIFIED, free_basis=_GEMINI_BASIS),
    _m("gemini", "gemini-3.6-flash", "Gemini 3.6 Flash", 7, 8, 128000, strengths=S({"chat", "code", "long"}),
       source=_GEMINI_SRC, verified_on=VERIFIED, free_basis=_GEMINI_BASIS),
    _m("gemini", "gemini-3.5-flash-lite", "Gemini 3.5 Flash-Lite", 5, 9, 128000, strengths=S({"chat", "quick"}),
       source=_GEMINI_SRC, verified_on=VERIFIED, free_basis=_GEMINI_BASIS),
    _m("gemini", "gemini-3.1-flash-lite", "Gemini 3.1 Flash-Lite", 5, 9, 128000, strengths=S({"chat", "quick"}),
       source=_GEMINI_SRC, verified_on=VERIFIED, free_basis=_GEMINI_BASIS),
    _m("gemini", "gemini-3-flash-preview", "Gemini 3 Flash (preview)", 7, 8, 128000, strengths=S({"chat", "code"}),
       status="preview", source=_GEMINI_SRC, verified_on=VERIFIED, free_basis=_GEMINI_BASIS),
    _m("gemini", "gemini-2.5-pro", "Gemini 2.5 Pro", 9, 4, 128000, strengths=S({"chat", "code", "reasoning", "long"}),
       source=_GEMINI_SRC, verified_on=VERIFIED, free_basis=_GEMINI_BASIS),
    # Added after re-verification on 2026-11-17: Google's pricing page lists both with "Free of charge" input and output on the free tier.
    _m("gemini", "gemini-2.5-flash", "Gemini 2.5 Flash", 7, 8, 128000, strengths=S({"chat", "code", "long"}),
       source=_GEMINI_SRC, verified_on="2026-11-17", free_basis=_GEMINI_BASIS),
    _m("gemini", "gemini-2.5-flash-lite", "Gemini 2.5 Flash-Lite", 5, 9, 128000, strengths=S({"chat", "quick"}),
       source=_GEMINI_SRC, verified_on="2026-11-17", free_basis=_GEMINI_BASIS),
    # ---- Mistral (both IDs appear in Mistral's official Free-mode quickstarts)
    _m("mistral", "mistral-small-latest", "Mistral Small", 6, 8, 128000, strengths=S({"chat", "quick", "code"}),
       source="https://docs.mistral.ai/getting-started/quickstarts/studio/activate-and-generate-api-key",
       verified_on=VERIFIED, free_basis="Used in the official Free-mode quickstart (Free mode needs no card)."),
    _m("mistral", "mistral-large-latest", "Mistral Large", 8, 5, 128000, strengths=S({"chat", "code", "reasoning", "long"}),
       source="https://docs.mistral.ai/getting-started/quickstarts/developer/first-api-request",
       verified_on=VERIFIED, free_basis="Used in the official quickstart that targets Free mode keys."),
    # ---- Cloudflare Workers AI (free allocation: 10,000 Neurons/day)
    _m("cloudflare", "@cf/zai-org/glm-4.7-flash", "GLM 4.7 Flash (Cloudflare)", 7, 8, 32768, strengths=S({"chat", "code"}),
       source=_CF_SRC, verified_on=VERIFIED, free_basis=_CF_BASIS),
    _m("cloudflare", "@cf/google/gemma-4-26b-a4b-it", "Gemma 4 26B (Cloudflare)", 6, 8, 32768, strengths=CHAT,
       source=_CF_SRC, verified_on=VERIFIED, free_basis=_CF_BASIS),
    _m("cloudflare", "@cf/nvidia/nemotron-3-120b-a12b", "Nemotron 3 120B (Cloudflare)", 8, 5, 32768, strengths=S({"chat", "reasoning"}),
       source=_CF_SRC, verified_on=VERIFIED, free_basis=_CF_BASIS),
    _m("cloudflare", "@cf/meta/llama-3.1-8b-instruct", "Llama 3.1 8B (Cloudflare)", 4, 9, 8000, strengths=S({"chat", "quick"}),
       source="https://developers.cloudflare.com/workers-ai/platform/pricing/", verified_on=VERIFIED,
       free_basis="Neuron-priced model listed on Cloudflare's pricing page; covered by the free daily allocation."),
    # ---- SambaNova Cloud Free tier
    _m("sambanova", "gpt-oss-120b", "GPT-OSS 120B (SambaNova)", 8, 9, 65536, strengths=S({"chat", "code", "reasoning"}),
       source=_SN_SRC, verified_on=VERIFIED, free_basis=_SN_BASIS),
    _m("sambanova", "Meta-Llama-3.3-70B-Instruct", "Llama 3.3 70B (SambaNova)", 7, 8, 65536, strengths=S({"chat", "code"}),
       source=_SN_SRC, verified_on=VERIFIED, free_basis=_SN_BASIS),
    _m("sambanova", "DeepSeek-V3.1", "DeepSeek V3.1 (SambaNova)", 8, 6, 32768, strengths=S({"chat", "code", "reasoning"}),
       source=_SN_SRC, verified_on=VERIFIED, free_basis=_SN_BASIS),
    _m("sambanova", "DeepSeek-V3.2", "DeepSeek V3.2 (SambaNova, preview)", 8, 6, 32768, strengths=S({"chat", "code", "reasoning"}),
       status="preview", source=_SN_SRC, verified_on=VERIFIED, free_basis=_SN_BASIS),
    _m("sambanova", "gemma-4-31B-it", "Gemma 4 31B (SambaNova, preview)", 6, 8, 32768, strengths=CHAT,
       status="preview", source=_SN_SRC, verified_on=VERIFIED, free_basis=_SN_BASIS),
    # ---- Z.ai (official pricing page lists these two text models as free)
    _m("zai", "glm-4.7-flash", "GLM 4.7 Flash (Z.ai)", 6, 8, 128000, strengths=S({"chat", "code"}),
       source="https://docs.z.ai/guides/overview/pricing", verified_on=VERIFIED, free_basis="Official pricing page shows Free for input, cached input and output."),
    _m("zai", "glm-4.5-flash", "GLM 4.5 Flash (Z.ai)", 5, 8, 128000, strengths=CHAT,
       source="https://docs.z.ai/guides/overview/pricing", verified_on=VERIFIED, free_basis="Official pricing page shows Free for input, cached input and output."),
    # ---- Cohere trial key (NON-PRODUCTION: private testing only)
    _m("cohere", "command-a-plus-05-2026", "Command A+", 8, 6, 128000, strengths=S({"chat", "code", "reasoning"}),
       source="https://docs.cohere.com/v2/docs/models", verified_on=VERIFIED, free_basis="Live model; usable with a free trial key (1,000 calls/month)."),
    _m("cohere", "command-a-03-2025", "Command A", 7, 6, 128000, strengths=S({"chat", "code", "long"}),
       source="https://docs.cohere.com/v2/docs/models", verified_on=VERIFIED, free_basis="Live model; usable with a free trial key (1,000 calls/month)."),
    _m("cohere", "command-r-plus-08-2024", "Command R+", 6, 6, 128000, strengths=CHAT,
       source="https://docs.cohere.com/v2/docs/models", verified_on=VERIFIED, free_basis="Live model; usable with a free trial key (1,000 calls/month)."),
    _m("cohere", "command-r-08-2024", "Command R", 5, 7, 128000, strengths=CHAT,
       source="https://docs.cohere.com/v2/docs/models", verified_on=VERIFIED, free_basis="Live model; usable with a free trial key (1,000 calls/month)."),
    _m("cohere", "command-r7b-12-2024", "Command R7B", 4, 9, 128000, strengths=S({"chat", "quick"}),
       source="https://docs.cohere.com/v2/docs/models", verified_on=VERIFIED, free_basis="Live model; usable with a free trial key (1,000 calls/month)."),
    # ---- NVIDIA API catalog (NON-PRODUCTION: private testing only)
    _m("nvidia", "meta/llama-3.3-70b-instruct", "Llama 3.3 70B (NVIDIA)", 7, 7, 128000, strengths=S({"chat", "code"}),
       source="https://docs.api.nvidia.com/nim/docs/product", verified_on=VERIFIED,
       free_basis="Hosted API-catalog endpoint; NVIDIA says its endpoints are free for prototyping (not production)."),
    _m("nvidia", "nvidia/nemotron-3-super-120b-a12b", "Nemotron 3 Super 120B (NVIDIA)", 8, 5, 128000, strengths=S({"chat", "reasoning"}),
       source="https://docs.api.nvidia.com/nim/docs/product", verified_on=VERIFIED,
       free_basis="Hosted API-catalog endpoint; NVIDIA says its endpoints are free for prototyping (not production)."),
    _m("nvidia", "nvidia/nemotron-3-nano-30b-a3b", "Nemotron 3 Nano 30B (NVIDIA)", 5, 9, 128000, strengths=S({"chat", "quick"}),
       source="https://docs.api.nvidia.com/nim/docs/product", verified_on=VERIFIED,
       free_basis="Hosted API-catalog endpoint; NVIDIA says its endpoints are free for prototyping (not production)."),
    # Early-access vision-language reasoning model; used here for TEXT chat only. Its build.nvidia.com page shows
    # "Free Endpoint: Available" (verified 2026-11-17). Reasoning models may spend a small token budget on thinking,
    # so a larger output budget is requested (min_max_tokens) and an empty reply simply triggers fallback.
    _m("nvidia", "nvidia/nemotron-3.5-super-vl-120b-a12b", "Nemotron 3.5 Super VL 120B (NVIDIA, early access)", 8, 4, 128000,
       strengths=S({"chat", "reasoning", "code", "long"}), status="preview", min_max_tokens=2048,
       source="https://build.nvidia.com/nvidia/nemotron-3.5-super-vl-120b-a12b", verified_on="2026-11-17",
       free_basis="Model page on build.nvidia.com shows 'Free Endpoint: Available'; free access is via the NVIDIA Developer Program for prototyping only."),
)

# --------------------------------------------------------------------------- never call these
DENIED: Dict[str, Dict[str, str]] = {
    "gemini": {
        "gemini-4-argon": "No free tier on Google's pricing page.",
        "gemini-3.1-pro-preview": "No free tier on Google's pricing page.",
    },
    "cloudflare": {
        "@cf/moonshotai/kimi-k2.6": "Requires Workers Paid (Cloudflare changelog, 2026-07-28).",
        "@cf/moonshotai/kimi-k2.7-code": "Requires Workers Paid (Cloudflare changelog, 2026-07-28).",
        "@cf/zai-org/glm-5.2": "Requires Workers Paid (Cloudflare changelog, 2026-07-28).",
    },
    "groq": {
        "llama-3.3-70b-versatile": "Retired by Groq in August 2026.",
        "llama-3.1-8b-instant": "Retired by Groq in August 2026.",
    },
    "mistral": {},
    "sambanova": {},
    "zai": {
        "glm-5.1": "Paid model.", "glm-5": "Paid model.", "glm-5-turbo": "Paid model.", "glm-4.7": "Paid model.",
        "glm-4.7-flashx": "Paid model.", "glm-4.6": "Paid model.", "glm-4.5": "Paid model.", "glm-4.5-x": "Paid model.",
        "glm-4.5-air": "Paid model.", "glm-4.5-airx": "Paid model.", "glm-4.5v": "Paid model.",
    },
    "cohere": {},
    "nvidia": {},
    "openrouter": {},
    "freemodel": {},
}

# Providers excluded entirely (documented for transparency; no code path can reach them).
EXCLUDED_PROVIDERS: Dict[str, str] = {
    "cerebras": "No permanent free tier since 2026-07-21: only a one-time $5 credit that needs a payment method and expires in 30 days.",
    "github-models": "Retired on 2026-07-30.",
    "huggingface": "No free inference credits for free accounts.",
    "together": "Paid minimum; no ongoing free API tier.",
    "fireworks": "Trial credits only.",
    "nebius": "Trial credits only.",
    "scaleway": "Trial credits only.",
    "vercel-ai-gateway": "Credits, not an ongoing free tier.",
}

# Cloudflare neuron rates per million tokens (input, output). Models not listed use the
# conservative upper bound below so that the local daily cap errs on the safe side.
CF_NEURON_RATES: Dict[str, Tuple[int, int]] = {
    "@cf/meta/llama-3.1-8b-instruct": (25608, 75147),
}
CF_NEURON_UPPER_BOUND: Tuple[int, int] = (40909, 290909)


def provider_info(name: str) -> ProviderInfo:
    return PROVIDERS[name]


def static_models() -> List[ModelSpec]:
    return list(STATIC_MODELS)


def find_static(key: str) -> ModelSpec:
    for spec in STATIC_MODELS:
        if spec.key == key:
            return spec
    raise KeyError(key)


def denied_reason(provider: str, model_id: str) -> str:
    return DENIED.get(provider, {}).get(model_id, "")
