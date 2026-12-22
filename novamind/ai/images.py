"""Image generation: Cloudflare Workers AI (FLUX.1 schnell) first, Pollinations as backup.

Cloudflare images use the same free daily Neuron allowance as Cloudflare chat models, so every image
is checked against, and recorded in, the bot's local Neuron counter.
"""
from __future__ import annotations

import base64
import logging
from dataclasses import replace
from typing import Callable, Optional, Tuple

import requests

from novamind.providers.catalog import STATIC_MODELS

logger = logging.getLogger("novamind.images")

# Tried in order. Neuron figures are rounded-up estimates for one 1024x1024 image.
CF_IMAGE_MODEL = "@cf/black-forest-labs/flux-2-klein-4b"
CF_BACKUP_MODEL = "@cf/black-forest-labs/flux-1-schnell"
CF_IMAGE_NEURONS = {CF_IMAGE_MODEL: 110, CF_BACKUP_MODEL: 60}

ENHANCE_PROMPT = (
    "Rewrite the user's image request (it may be Hindi or Hinglish) as ONE English prompt for an image model, "
    "at most 70 words. Keep their subject, colours, setting and style. If they name no style, make it a realistic "
    "photograph with natural light, true textures and a named camera lens. Unless they ask for more, show exactly "
    "one main subject, fully in frame, seen from one clear and simple angle. Vehicles: one complete vehicle, "
    "correct wheels, small logo in its real place. Add no written text. Reply with the prompt only."
)


async def enhance_prompt(ai, prompt: str, user_id: int) -> str:
    """Expand a short request into a detailed one. Any problem returns the user's own words."""
    if len(prompt) > 200:
        return prompt
    messages = [{"role": "system", "content": ENHANCE_PROMPT}, {"role": "user", "content": prompt}]
    try:
        result = await ai.complete(messages, user_id=user_id, purpose="router", max_tokens=500, timeout=12.0)
    except Exception as exc:
        logger.warning("Prompt enhancement failed: %s", type(exc).__name__)
        return prompt
    text = (result.text or "").strip().strip('"')
    if result.error or len(text) <= len(prompt) or text.lower().startswith(("i ", "i'm", "i can", "sorry")):
        return prompt
    return text[:800]


Result = Tuple[Optional[bytes], Optional[str]]


def fetch_cloudflare_image(prompt: str, token: str, account: str, model: str, *, timeout: float = 60.0) -> Result:
    """One blocking request (run it with ``asyncio.to_thread``). Returns (bytes, None) or (None, why)."""
    url = f"https://api.cloudflare.com/client/v4/accounts/{account}/ai/run/{model}"
    if "flux-2" in model:  # FLUX.2 models only accept multipart form data
        body = {"files": {"prompt": (None, prompt), "width": (None, "1024"), "height": (None, "1024")}}
    else:
        body = {"json": {"prompt": prompt, "steps": 4}}
    try:
        response = requests.post(url, headers={"Authorization": f"Bearer {token}"}, timeout=timeout, **body)
        if response.status_code != 200:
            return None, f"HTTP {response.status_code}"
        image = base64.b64decode(response.json()["result"]["image"], validate=True)
    except requests.RequestException as exc:
        return None, type(exc).__name__
    except (ValueError, KeyError, TypeError):
        return None, "unexpected response"
    return (image, None) if image else (None, "empty image")


def _cloudflare_room(tracker, spec, neurons: int) -> bool:
    if tracker is None:
        return True
    cap = tracker.limits_for("cloudflare").neurons_per_day
    if cap and tracker.usage("cloudflare", "day").est_neurons + neurons > cap:
        return False
    return tracker.check(spec) is None


def create_image(prompt: str, config, tracker, fallback: Callable[[str], Result], loop=None) -> Result:
    """Blocking. Try Cloudflare when configured and within quota, otherwise use ``fallback``."""
    creds = config.provider_credentials.get("cloudflare") or {}
    token, account = creds.get("CLOUDFLARE_API_TOKEN"), creds.get("CLOUDFLARE_ACCOUNT_ID")
    if token and account and "cloudflare" not in config.ai_disabled_providers:
        base = next(m for m in STATIC_MODELS if m.provider == "cloudflare")
        for model in (CF_IMAGE_MODEL, CF_BACKUP_MODEL):
            spec, neurons = replace(base, model_id=model), CF_IMAGE_NEURONS[model]
            if not _cloudflare_room(tracker, spec, neurons):
                logger.info("Cloudflare free allowance not available for %s", model)
                continue
            image, error = fetch_cloudflare_image(prompt, token, account, model)
            if not image:
                logger.warning("Cloudflare image failed with %s (%s)", model, error)
                continue
            logger.info("Image made with %s", model)
            if tracker is not None:
                record = lambda: tracker.record_success(spec, est_neurons=neurons)
                # The tracker saves usage with asyncio tasks, so record on the event loop.
                loop.call_soon_threadsafe(record) if loop else record()
            return image, None
    return fallback(prompt)
