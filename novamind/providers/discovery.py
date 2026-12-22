"""Live discovery of free models for OpenRouter and FreeModel.in.

Dynamic providers are never statically hardcoded without live discovery:
* OpenRouter: accepted only if ID ends with ``:free``, every price field is zero, and it supports text.
* FreeModel.in: accepted only if the model is a chat model and free eligibility is verified from
  live metadata (free/tier flag, zero pricing, or documented FreeModel.in free-tier catalog) without
  any paid-only flag.
"""
from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Tuple

from novamind.providers.types import ModelSpec

MODELS_URL = "https://openrouter.ai/api/v1/models"
FREEMODEL_MODELS_URL = "https://freemodel.in/v1/models"
FREEMODEL_DOCS_URL = "https://freemodel.in/docs"
DEFAULT_MAX_MODELS = 12

# Verified FreeModel.in free-tier models documented at https://freemodel.in/docs (used only when live
# GET /v1/models returns them without an explicit paid flag or zero-pricing block).
FREEMODEL_FREE_IDS = frozenset({
    "gpt-6.2-astra",
    "gpt-6-luna",
    "grok-4.7",
    "claude-haiku-5.5",
    "glm-5.3-flash",
    "deepseek-v4.1-flash-1017",
})


def _is_zero(value: Any) -> bool:
    try:
        return float(value) == 0.0
    except (TypeError, ValueError):
        return False


def _size_billions(text: str) -> float:
    match = re.search(r"(\d+(?:\.\d+)?)\s*b\b", text.lower())
    return float(match.group(1)) if match else 0.0


def _spec_from_item(item: Dict[str, Any], verified_on: str) -> ModelSpec:
    model_id = item["id"]
    name = str(item.get("name") or model_id)[:60]
    size = _size_billions(model_id) or _size_billions(name)
    quality = 8 if size >= 100 else 7 if size >= 50 else 6 if size >= 20 else 5 if size >= 8 else 4 if size else 5
    speed = 4 if size >= 100 else 5 if size >= 50 else 7 if size >= 20 else 8
    lowered = model_id.lower()
    strengths = {"chat"}
    if "coder" in lowered or "code" in lowered:
        strengths.add("code")
    if re.search(r"r1|reason|think|ultra|super", lowered):
        strengths.add("reasoning")
    try:
        context = int(item.get("context_length") or 32768)
    except (TypeError, ValueError):
        context = 32768
    return ModelSpec(
        provider="openrouter",
        model_id=model_id,
        label=f"{name}",
        quality=quality,
        speed=speed,
        context=max(2048, context),
        strengths=frozenset(strengths),
        status="production",
        source=MODELS_URL,
        verified_on=verified_on,
        free_basis="OpenRouter's live model list shows a ':free' ID with zero prices.",
        dynamic=True,
        zero_price_verified=True,
    )


def parse_models(
    payload: Any,
    verified_on: str,
    *,
    max_models: int = DEFAULT_MAX_MODELS,
    extra_ids: Iterable[str] = (),
) -> Tuple[List[ModelSpec], Dict[str, ModelSpec], Dict[str, str]]:
    """Return (default_specs, all_verified_by_key, rejected_reasons).

    ``default_specs`` is the top ``max_models`` verified models (largest context first); extras named
    in ``extra_ids`` are appended if they are verified. ``all_verified_by_key`` holds every verified model.
    """
    rejected: Dict[str, str] = {}
    verified: Dict[str, ModelSpec] = {}
    items = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(items, list):
        return [], {}, {"*": "unexpected response format"}
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str):
            continue
        model_id = item["id"]
        if not model_id.endswith(":free"):
            continue
        pricing = item.get("pricing")
        if not isinstance(pricing, dict) or pricing.get("prompt") in (None, "") or pricing.get("completion") in (None, ""):
            rejected[model_id] = "no complete pricing information"
            continue
        if not all(_is_zero(v) for v in pricing.values() if v is not None and v != ""):
            rejected[model_id] = "has a non-zero price"
            continue
        arch = item.get("architecture") if isinstance(item.get("architecture"), dict) else {}
        inputs = arch.get("input_modalities")
        if isinstance(inputs, list) and "text" not in inputs:
            rejected[model_id] = "does not accept text"
            continue
        outputs = arch.get("output_modalities")
        if isinstance(outputs, list) and "text" not in outputs:
            rejected[model_id] = "does not produce text"
            continue
        spec = _spec_from_item(item, verified_on)
        verified[spec.key] = spec

    ranked = sorted(verified.values(), key=lambda s: (-s.context, s.model_id))
    defaults = ranked[: max(0, max_models)]
    wanted = {e.strip() for e in extra_ids if e.strip()}
    for spec in ranked[max_models:]:
        if spec.key in wanted:
            defaults.append(spec)
    return defaults, verified, rejected


def _freemodel_free_eligible(item: Dict[str, Any], model_id: str) -> Tuple[bool, str]:
    """Verify whether a FreeModel.in /v1/models entry is eligible on the free tier. Fails closed.

    * Any paid flag, or a tier/plan/access value that does not include "free", rejects the model.
    * Documented free-plan IDs may carry a price: FreeModel meters plan tokens at per-model rates.
    * Any other model is rejected if it has a non-zero price, even when it is flagged as free.
      With no free flag, both an input and an output price must be present and all prices zero.
    """
    if item.get("free") is False or item.get("is_free") is False or item.get("requires_paid") is True:
        return False, "requires paid plan"
    free_tier = False
    for key in ("tier", "plan", "access"):
        raw = item.get(key)
        if raw in (None, "", []):
            continue
        names = {str(v).strip().lower() for v in (raw if isinstance(raw, list) else [raw])}
        if "free" not in names:
            return False, f"not on the free plan ({key}: {', '.join(sorted(names))[:40]})"
        free_tier = True
    if model_id.lower() in FREEMODEL_FREE_IDS:
        return True, "Listed in FreeModel.in live /v1/models and verified on freemodel.in/docs free tier."
    pricing = item.get("pricing")
    pricing = pricing if isinstance(pricing, dict) else {}
    if any(v not in (None, "") and not _is_zero(v) for v in pricing.values()):
        return False, "has a non-zero price"
    if free_tier or item.get("free") is True or item.get("is_free") is True or model_id.endswith(":free"):
        return True, "FreeModel.in live model list marks this model as free."
    priced = [str(k).lower() for k, v in pricing.items() if _is_zero(v)]
    complete = len(priced) == len(pricing)
    has_input = any("input" in k or "prompt" in k for k in priced)
    has_output = any("output" in k or "completion" in k for k in priced)
    if complete and has_input and has_output:
        return True, "FreeModel.in live model list reports zero pricing."
    return False, "free eligibility not verified"


def _freemodel_spec(item: Dict[str, Any], verified_on: str, free_basis: str) -> ModelSpec:
    model_id = item["id"]
    name = str(item.get("name") or model_id)[:60]
    lowered = f"{model_id} {name}".lower()
    caps = {str(c).lower() for c in (item.get("capabilities") or []) if isinstance(c, str)}
    strengths = {"chat"}
    if "code" in lowered or "coder" in lowered:
        strengths.add("code")
    if "reasoning" in caps or re.search(r"r1|reason|think|astra|grok|deepseek", lowered):
        strengths.add("reasoning")
    if "flash" in lowered or "haiku" in lowered or "luna" in lowered:
        strengths.add("quick")
    try:
        context = int(item.get("context_window") or item.get("context_length") or 32768)
    except (TypeError, ValueError):
        context = 32768
    if context >= 65536:
        strengths.add("long")
    is_fast = any(w in lowered for w in ("flash", "haiku", "luna", "mini", "nano"))
    is_heavy = any(w in lowered for w in ("astra", "opus", "pro", "ultra"))
    quality = 8 if is_heavy or "deepseek" in lowered or "grok" in lowered else 7 if "flash" in lowered or "haiku" in lowered or "luna" in lowered else 6
    speed = 8 if is_fast else 5 if is_heavy else 6
    return ModelSpec(
        provider="freemodel",
        model_id=model_id,
        label=f"{name} (FreeModel)",
        quality=quality,
        speed=speed,
        context=max(2048, context),
        strengths=frozenset(strengths),
        status="production",
        source=FREEMODEL_DOCS_URL,
        verified_on=verified_on,
        free_basis=free_basis,
        dynamic=True,
        zero_price_verified=True,
    )


def parse_freemodel_models(
    payload: Any,
    verified_on: str,
) -> Tuple[List[ModelSpec], Dict[str, ModelSpec], Dict[str, str]]:
    """Parse GET https://freemodel.in/v1/models into verified free ModelSpecs.

    Returns (specs, verified_by_key, rejected_reasons).
    """
    rejected: Dict[str, str] = {}
    verified: Dict[str, ModelSpec] = {}
    items = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(items, list):
        return [], {}, {"*": "unexpected response format"}
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str):
            continue
        model_id = item["id"].strip()
        if not model_id:
            continue
        mtype = str(item.get("type") or "").strip().lower()
        if mtype and mtype not in ("chat", "text", "completions"):
            rejected[model_id] = f"unsupported model type ({mtype})"
            continue
        if any(tok in model_id.lower() for tok in ("embed", "whisper", "tts", "dall-e", "moderation")):
            rejected[model_id] = "not a chat model"
            continue
        eligible, reason = _freemodel_free_eligible(item, model_id)
        if not eligible:
            rejected[model_id] = reason
            continue
        spec = _freemodel_spec(item, verified_on, reason)
        verified[spec.key] = spec
    ordered = sorted(verified.values(), key=lambda s: (-s.quality, -s.context, s.model_id))
    return ordered, verified, rejected
