# Free AI providers and models (verified catalog)

Verified on **2026-11-11** against the sources linked below. Free tiers change without notice: re-verify before relying on a number. This file is generated from `novamind/providers/catalog.py`, which is what the bot actually enforces (a test checks they agree).

## Policy in one paragraph
Only the models listed here (plus OpenRouter `:free` models that pass a live zero-price check) can ever be called. Paid models are never used, not even as a fallback. `AI_FREE_ONLY=true` and `AI_ALLOW_PAID=false` are locked: setting them otherwise is ignored with a warning. `AI_EXTRA_MODELS` can only add live-verified OpenRouter `:free` models. Cohere and NVIDIA are for the admin's private testing only. **Account-level billing is still your responsibility**: see the billing advice per provider.

## Summary

| Provider | Class | Needs card? | Key variables | Free models (static) |
|---|---|---|---|---|
| Groq | ongoing free | no | `GROQ_API_KEY` | 3 |
| Google Gemini | ongoing free | no (project must have no billing) | `GEMINI_API_KEY` | 8 |
| OpenRouter (free models) | ongoing free | no | `OPENROUTER_API_KEY` | live-discovered |
| Mistral AI (Free mode) | ongoing free | no (Free mode) | `MISTRAL_API_KEY` | 2 |
| Cloudflare Workers AI | ongoing free | no (Free plan) | `CLOUDFLARE_API_TOKEN`, `CLOUDFLARE_ACCOUNT_ID` | 4 |
| FreeModel.in (free models) | ongoing free | no (Free plan) | `FREEMODEL_API_KEY` | live-discovered |
| SambaNova Cloud (Free tier) | ongoing free | no (must stay unlinked) | `SAMBANOVA_API_KEY` | 5 |
| Z.ai (GLM Flash) | ongoing free | no | `ZAI_API_KEY` | 2 |
| Cohere (trial key) | private testing only | no (trial key) | `COHERE_API_KEY` | 5 |
| NVIDIA NIM (API catalog) | private testing only | no | `NVIDIA_API_KEY` | 4 |

## Groq

* **Free access:** Ongoing free plan, no card.
* **Class:** ongoing free tier
* **Environment variables:** `GROQ_API_KEY`
* **API:** `https://api.groq.com/openai/v1` - OpenAI-compatible chat completions (tools, JSON mode and streaming exist but are not used here).
* **Official documentation:** https://console.groq.com/docs/rate-limits
* **Limits used by the bot's local tracker:** requests/min 30, requests/day 1,000, tokens/min 8,000, tokens/day 200,000 (applied model-wide)
* **Limits note:** Free plan limits per model as shown in Groq's rate-limits table (read 2026-11-11). Groq also returns live remaining-quota headers.
* **Quota reset window:** daily at 00:00 UTC
* **Billing protection (your account):** Stay on the Free plan. Do not upgrade to the Developer plan, which needs a payment method.
* **Terms / production use:** Check Groq's terms before serving the public.
* **Verification:** Official docs read 2026-11-11 (rate-limits table). The qwen row was not re-read individually; check the table for your account.

| Model ID | Label | Status | Official source |
|---|---|---|---|
| `openai/gpt-oss-120b` | GPT-OSS 120B | production | https://console.groq.com/docs/rate-limits |
| `openai/gpt-oss-20b` | GPT-OSS 20B | production | https://console.groq.com/docs/rate-limits |
| `qwen/qwen3.8-27b` | Qwen 3.8 27B | production | https://console.groq.com/docs/rate-limits |

## Google Gemini

* **Free access:** Ongoing free tier, no card; it applies to a Google project without Cloud Billing.
* **Class:** ongoing free tier
* **Environment variables:** `GEMINI_API_KEY`
* **API:** `https://generativelanguage.googleapis.com/v1beta` - Native `generateContent` REST API (system instruction, roles, safety blocks, thought parts). Search grounding and other billed tools are never sent.
* **Official documentation:** https://ai.google.dev/gemini-api/docs/pricing
* **Limits used by the bot's local tracker:** none published, so the bot sets none and relies on the provider's 429 responses
* **Limits note:** Google no longer publishes per-model numbers in the docs (AI Studio only). Daily quotas reset at midnight Pacific.
* **Quota reset window:** daily at 00:00 America/Los_Angeles
* **Billing protection (your account):** Create the key in a Google project WITHOUT Cloud Billing. Enabling billing moves the project to the paid tier.
* **Privacy:** Free-tier content may be used by Google to improve its products.
* **Verification:** Google's official pricing page: only the models below show free-of-charge input and output on the free tier (re-verified 2026-11-17, which added gemini-2.5-flash and gemini-2.5-flash-lite). Per-model rate limits are not in the docs.

| Model ID | Label | Status | Official source |
|---|---|---|---|
| `gemini-3.8-flash` | Gemini 3.8 Flash | production | https://ai.google.dev/gemini-api/docs/pricing |
| `gemini-3.6-flash` | Gemini 3.6 Flash | production | https://ai.google.dev/gemini-api/docs/pricing |
| `gemini-3.5-flash-lite` | Gemini 3.5 Flash-Lite | production | https://ai.google.dev/gemini-api/docs/pricing |
| `gemini-3.1-flash-lite` | Gemini 3.1 Flash-Lite | production | https://ai.google.dev/gemini-api/docs/pricing |
| `gemini-3-flash-preview` | Gemini 3 Flash (preview) | preview | https://ai.google.dev/gemini-api/docs/pricing |
| `gemini-2.5-pro` | Gemini 2.5 Pro | production | https://ai.google.dev/gemini-api/docs/pricing |
| `gemini-2.5-flash` | Gemini 2.5 Flash | production | https://ai.google.dev/gemini-api/docs/pricing |
| `gemini-2.5-flash-lite` | Gemini 2.5 Flash-Lite | production | https://ai.google.dev/gemini-api/docs/pricing |

## OpenRouter (free models)

* **Free access:** Ongoing free variants (`:free` IDs). The daily limit depends on credits you bought: 50/day without, 1,000/day with 10+ credits.
* **Class:** ongoing free tier
* **Environment variables:** `OPENROUTER_API_KEY`
* **API:** `https://openrouter.ai/api/v1` - OpenAI-compatible chat completions. Models are discovered live from `GET /api/v1/models`; only `:free` IDs with every price zero are accepted. The list rotates, so it is never hardcoded.
* **Official documentation:** https://openrouter.ai/docs/api-reference/limits
* **Limits used by the bot's local tracker:** requests/min 20, requests/day 50 (applied provider-wide)
* **Limits note:** Free variants: 20 requests/min and 50/day (1000/day after buying 10+ credits; raise with AI_LIMIT_OPENROUTER_RPD). Shared by the whole account. Daily reset time is assumed UTC.
* **Quota reset window:** daily at 00:00 UTC (assumed: the provider does not document the reset time)
* **Billing protection (your account):** Do not buy credits or enable auto top-up. Set a $0 credit limit on this API key in the OpenRouter dashboard. A negative balance also blocks free models.
* **Verification:** Official limits documentation; the free model list is verified live at runtime, never from this file.

Free models are discovered at startup and every 6 hours from `https://openrouter.ai/api/v1/models`. A model is accepted only if its ID ends with `:free`, every price field is zero, and it produces text. Nothing is hardcoded because the free list rotates.

## Mistral AI (Free mode)

* **Free access:** Ongoing Free mode, no card. Mistral publishes no per-model free list and no numeric limits outside your console.
* **Class:** ongoing free tier
* **Environment variables:** `MISTRAL_API_KEY`
* **API:** `https://api.mistral.ai/v1` - OpenAI-compatible chat completions.
* **Official documentation:** https://docs.mistral.ai/getting-started/quickstarts/studio/activate-and-generate-api-key
* **Limits used by the bot's local tracker:** none published, so the bot sets none and relies on the provider's 429 responses
* **Limits note:** Mistral publishes no free-model list or numeric limits outside your console. Reset time not documented.
* **Quota reset window:** daily at 00:00 UTC (assumed: the provider does not document the reset time)
* **Billing protection (your account):** Stay in Free mode: never add a payment method or enable pay-as-you-go.
* **Privacy:** Check Mistral's data-use settings for free-mode requests.
* **Verification:** Official Free-mode quickstarts name these two IDs. No official per-model free list exists.

| Model ID | Label | Status | Official source |
|---|---|---|---|
| `mistral-small-latest` | Mistral Small | production | https://docs.mistral.ai/getting-started/quickstarts/studio/activate-and-generate-api-key |
| `mistral-large-latest` | Mistral Large | production | https://docs.mistral.ai/getting-started/quickstarts/developer/first-api-request |

## Cloudflare Workers AI

* **Free access:** Ongoing free allocation (10,000 Neurons/day) on the Workers Free plan.
* **Class:** ongoing free tier
* **Environment variables:** `CLOUDFLARE_API_TOKEN`, `CLOUDFLARE_ACCOUNT_ID`
* **API:** `https://api.cloudflare.com/client/v4/accounts` - Official Workers AI REST endpoint `.../accounts/{ACCOUNT_ID}/ai/run/{MODEL_ID}` with Cloudflare's own error codes (3036 daily allocation used, 5035 paid-plan model) and local Neuron accounting.
* **Official documentation:** https://developers.cloudflare.com/workers-ai/platform/pricing/
* **Limits used by the bot's local tracker:** requests/min 300, Neurons/day 10,000 (applied provider-wide)
* **Limits note:** 10,000 Neurons/day shared by all models, reset 00:00 UTC; text generation up to 300 requests/min. Past the allowance the Workers Free plan returns an error.
* **Quota reset window:** daily at 00:00 UTC
* **Billing protection (your account):** Stay on the Workers FREE plan. On Workers Paid, usage above 10,000 Neurons/day is billed. This bot also stops at a local Neuron cap.
* **Verification:** Official changelog (2026-07-28) names three models available on Workers Free; Llama 3.1 8B is listed on Cloudflare's pricing page. Paid-only models are denied. Not re-read on 2026-11-17.

| Model ID | Label | Status | Official source |
|---|---|---|---|
| `@cf/zai-org/glm-4.7-flash` | GLM 4.7 Flash (Cloudflare) | production | https://developers.cloudflare.com/changelog/post/2026-07-28-models-require-workers-paid/ |
| `@cf/google/gemma-4-26b-a4b-it` | Gemma 4 26B (Cloudflare) | production | https://developers.cloudflare.com/changelog/post/2026-07-28-models-require-workers-paid/ |
| `@cf/nvidia/nemotron-3-120b-a12b` | Nemotron 3 120B (Cloudflare) | production | https://developers.cloudflare.com/changelog/post/2026-07-28-models-require-workers-paid/ |
| `@cf/meta/llama-3.1-8b-instruct` | Llama 3.1 8B (Cloudflare) | production | https://developers.cloudflare.com/workers-ai/platform/pricing/ |

Neuron rates used for the local estimate (per million tokens, input/output): `@cf/meta/llama-3.1-8b-instruct` 25,608/75,147; any other model uses the conservative upper bound 40,909/290,909. These are estimates.

## FreeModel.in (free models)

* **Free access:** Ongoing free tier (1,000,000 free tokens/month, renewed every 30 days on dashboard; no card required).
* **Class:** ongoing free tier
* **Environment variables:** `FREEMODEL_API_KEY`
* **API:** `https://freemodel.in/v1` - OpenAI-compatible chat completions at `https://freemodel.in/v1`. Models are discovered live from `GET /v1/models` and verified for free eligibility before use.
* **Official documentation:** https://freemodel.in/docs
* **Limits used by the bot's local tracker:** requests/min 30, tokens/min 400,000 (applied provider-wide)
* **Limits note:** Free plan: 1,000,000 free tokens/month (renewed on dashboard every 30 days), 30 requests/min, 400K tokens/min, max 3 concurrent requests across the account.
* **Quota reset window:** monthly on the 1st at 00:00 UTC (assumed: the provider does not document the reset time)
* **Billing protection (your account):** Stay on the Free plan (no payment method). FreeModel refuses paid-tier models with HTTP 403 (upgrade_required) and never auto-charges when free tokens run out.
* **Verification:** Official docs (https://freemodel.in/docs): free plan includes 1M monthly tokens, 30 RPM, 400K TPM, and 3 concurrent requests across the account. Models are discovered live via GET /v1/models and checked for free eligibility.

Free models are discovered at startup and every 6 hours from `https://freemodel.in/v1/models`. Only chat models with verified free eligibility are accepted: documented free-plan models without paid flags, or models marked free or priced at zero with no non-zero price. Unknown tiers are refused.

## SambaNova Cloud (Free tier)

* **Free access:** Ongoing Free Tier, only while NO payment method is linked.
* **Class:** ongoing free tier
* **Environment variables:** `SAMBANOVA_API_KEY`
* **API:** `https://api.sambanova.ai/v1` - OpenAI-compatible chat completions.
* **Official documentation:** https://docs.sambanova.ai/docs/en/models/rate-limits
* **Limits used by the bot's local tracker:** requests/min 20, requests/day 20, tokens/day 200,000 (applied model-wide)
* **Limits note:** Free tier (no payment method): 20 requests/min, 20 requests/day, 200K tokens/day per model. Daily reset time assumed UTC; the provider also sends reset headers.
* **Quota reset window:** daily at 00:00 UTC (assumed: the provider does not document the reset time)
* **Billing protection (your account):** NEVER add a payment method: linking one moves the account to the paid Developer tier.
* **Verification:** Official rate-limits page read 2026-11-11.

| Model ID | Label | Status | Official source |
|---|---|---|---|
| `gpt-oss-120b` | GPT-OSS 120B (SambaNova) | production | https://docs.sambanova.ai/docs/en/models/rate-limits |
| `Meta-Llama-3.3-70B-Instruct` | Llama 3.3 70B (SambaNova) | production | https://docs.sambanova.ai/docs/en/models/rate-limits |
| `DeepSeek-V3.1` | DeepSeek V3.1 (SambaNova) | production | https://docs.sambanova.ai/docs/en/models/rate-limits |
| `DeepSeek-V3.2` | DeepSeek V3.2 (SambaNova, preview) | preview | https://docs.sambanova.ai/docs/en/models/rate-limits |
| `gemma-4-31B-it` | Gemma 4 31B (SambaNova, preview) | preview | https://docs.sambanova.ai/docs/en/models/rate-limits |

## Z.ai (GLM Flash)

* **Free access:** Ongoing free: only the Flash models are priced at $0.
* **Class:** ongoing free tier
* **Environment variables:** `ZAI_API_KEY`
* **API:** `https://api.z.ai/api/paas/v4` - OpenAI-compatible chat completions; Z.ai business error codes are mapped on a best-effort basis.
* **Official documentation:** https://docs.z.ai/guides/overview/pricing
* **Limits used by the bot's local tracker:** none published, so the bot sets none and relies on the provider's 429 responses
* **Limits note:** Only the Flash models are free. Rate limits are visible only in your Z.ai console. Reset time not documented.
* **Quota reset window:** daily at 00:00 UTC (assumed: the provider does not document the reset time)
* **Billing protection (your account):** Do not top up the account balance. Every other GLM model is paid; this bot never calls them.
* **Verification:** Official pricing page read 2026-11-11.

| Model ID | Label | Status | Official source |
|---|---|---|---|
| `glm-4.7-flash` | GLM 4.7 Flash (Z.ai) | production | https://docs.z.ai/guides/overview/pricing |
| `glm-4.5-flash` | GLM 4.5 Flash (Z.ai) | production | https://docs.z.ai/guides/overview/pricing |

## Cohere (trial key)

* **Free access:** Free TRIAL key: ongoing, but not for production or commercial use.
* **Class:** PRIVATE TESTING ONLY (off by default; admin only when enabled)
* **Environment variables:** `COHERE_API_KEY`
* **API:** `https://api.cohere.com/v2` - Native Cohere v2 Chat API (typed content blocks, trial-key quota errors).
* **Official documentation:** https://docs.cohere.com/docs/rate-limits
* **Limits used by the bot's local tracker:** requests/min 20, requests/month 1,000 (applied provider-wide)
* **Limits note:** Trial key: 1,000 API calls per month and 20 requests/min per model. Monthly reset date assumed to be the 1st (UTC).
* **Quota reset window:** monthly on the 1st at 00:00 UTC (assumed: the provider does not document the reset time)
* **Billing protection (your account):** Use a TRIAL key only. A production key is billed per token.
* **Terms / production use:** Trial keys are NOT permitted for production or commercial use: private testing only.
* **Verification:** Official models page (live models) and rate-limits page (trial key limits). The monthly reset date is not documented.

| Model ID | Label | Status | Official source |
|---|---|---|---|
| `command-a-plus-05-2026` | Command A+ | production | https://docs.cohere.com/v2/docs/models |
| `command-a-03-2025` | Command A | production | https://docs.cohere.com/v2/docs/models |
| `command-r-plus-08-2024` | Command R+ | production | https://docs.cohere.com/v2/docs/models |
| `command-r-08-2024` | Command R | production | https://docs.cohere.com/v2/docs/models |
| `command-r7b-12-2024` | Command R7B | production | https://docs.cohere.com/v2/docs/models |

## NVIDIA NIM (API catalog)

* **Free access:** Free hosted API catalog for development, testing and research. Serving real end-users counts as production.
* **Class:** PRIVATE TESTING ONLY (off by default; admin only when enabled)
* **Environment variables:** `NVIDIA_API_KEY`
* **API:** `https://integrate.api.nvidia.com/v1` - OpenAI-compatible chat completions at `https://integrate.api.nvidia.com/v1`. Reasoning models are asked for a larger output budget; a reply that is only hidden reasoning triggers fallback.
* **Official documentation:** https://docs.api.nvidia.com/nim/docs/product
* **Limits used by the bot's local tracker:** none published, so the bot sets none and relies on the provider's 429 responses
* **Limits note:** Free hosted endpoints for prototyping. NVIDIA publishes no numeric rate limits: they vary per model and appear in your build.nvidia.com account, so this bot sets no local cap and relies on 429 responses.
* **Quota reset window:** daily at 00:00 UTC (assumed: the provider does not document the reset time)
* **Billing protection (your account):** The hosted API catalog is not billed per token, but a production license (NVIDIA AI Enterprise) is paid.
* **Terms / production use:** Developer Program access is for prototyping, development, testing and research only. NVIDIA's FAQ defines production as any non-testing activity, including serving real end-users, and that requires an NVIDIA AI Enterprise license. This bot therefore uses NVIDIA for the ADMIN's private testing only.
* **Verification:** NVIDIA's official FAQ (docs.api.nvidia.com) states the free-for-prototyping terms and defines serving real end-users as production. nemotron-3.5-super-vl-120b-a12b was checked on 2026-11-17 against its build.nvidia.com model page ('Free Endpoint: Available'); the other IDs rest on NVIDIA's catalog and docs. There is no machine-readable free flag per model. Used for the admin's private testing only.

| Model ID | Label | Status | Official source |
|---|---|---|---|
| `meta/llama-3.3-70b-instruct` | Llama 3.3 70B (NVIDIA) | production | https://docs.api.nvidia.com/nim/docs/product |
| `nvidia/nemotron-3-super-120b-a12b` | Nemotron 3 Super 120B (NVIDIA) | production | https://docs.api.nvidia.com/nim/docs/product |
| `nvidia/nemotron-3-nano-30b-a3b` | Nemotron 3 Nano 30B (NVIDIA) | production | https://docs.api.nvidia.com/nim/docs/product |
| `nvidia/nemotron-3.5-super-vl-120b-a12b` | Nemotron 3.5 Super VL 120B (NVIDIA, early access) | preview | https://build.nvidia.com/nvidia/nemotron-3.5-super-vl-120b-a12b |

## Models that are denied (never called)

| Provider | Model ID | Why |
|---|---|---|
| gemini | `gemini-4-argon` | No free tier on Google's pricing page. |
| gemini | `gemini-3.1-pro-preview` | No free tier on Google's pricing page. |
| cloudflare | `@cf/moonshotai/kimi-k2.6` | Requires Workers Paid (Cloudflare changelog, 2026-07-28). |
| cloudflare | `@cf/moonshotai/kimi-k2.7-code` | Requires Workers Paid (Cloudflare changelog, 2026-07-28). |
| cloudflare | `@cf/zai-org/glm-5.2` | Requires Workers Paid (Cloudflare changelog, 2026-07-28). |
| groq | `llama-3.3-70b-versatile` | Retired by Groq in August 2026. |
| groq | `llama-3.1-8b-instant` | Retired by Groq in August 2026. |
| zai | `glm-5.1` | Paid model. |
| zai | `glm-5` | Paid model. |
| zai | `glm-5-turbo` | Paid model. |
| zai | `glm-4.7` | Paid model. |
| zai | `glm-4.7-flashx` | Paid model. |
| zai | `glm-4.6` | Paid model. |
| zai | `glm-4.5` | Paid model. |
| zai | `glm-4.5-x` | Paid model. |
| zai | `glm-4.5-air` | Paid model. |
| zai | `glm-4.5-airx` | Paid model. |
| zai | `glm-4.5v` | Paid model. |

## Providers excluded entirely

| Provider | Why |
|---|---|
| cerebras | No permanent free tier since 2026-07-21: only a one-time $5 credit that needs a payment method and expires in 30 days. |
| github-models | Retired on 2026-07-30. |
| huggingface | No free inference credits for free accounts. |
| together | Paid minimum; no ongoing free API tier. |
| fireworks | Trial credits only. |
| nebius | Trial credits only. |
| scaleway | Trial credits only. |
| vercel-ai-gateway | Credits, not an ongoing free tier. |

Temporary signup credits are never counted as an ongoing free tier.

## What the ranking scores mean
Quality and speed numbers in the catalog are ranking hints used to choose between free models. They are not benchmarks and not provider claims.
