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

CF_IMAGE_MODEL = "@cf/black-forest-labs/flux-1-schnell"
# Deliberately high estimate for one 1024x1024, 4-step image (Cloudflare's dashboard is the truth).
CF_IMAGE_NEURONS = 173

Result = Tuple[Optional[bytes], Optional[str]]


def fetch_cloudflare_image(prompt: str, token: str, account: str, *, timeout: float = 60.0) -> Result:
    """One blocking request (run it with ``asyncio.to_thread``). Returns (bytes, None) or (None, why)."""
    url = f"https://api.cloudflare.com/client/v4/accounts/{account}/ai/run/{CF_IMAGE_MODEL}"
    try:
        response = requests.post(
            url, headers={"Authorization": f"Bearer {token}"}, json={"prompt": prompt, "steps": 4}, timeout=timeout
        )
        if response.status_code != 200:
            return None, f"HTTP {response.status_code}"
        image = base64.b64decode(response.json()["result"]["image"], validate=True)
    except requests.RequestException as exc:
        return None, type(exc).__name__
    except (ValueError, KeyError, TypeError):
        return None, "unexpected response"
    return (image, None) if image else (None, "empty image")


def _cloudflare_room(tracker, spec) -> bool:
    if tracker is None:
        return True
    cap = tracker.limits_for("cloudflare").neurons_per_day
    if cap and tracker.usage("cloudflare", "day").est_neurons + CF_IMAGE_NEURONS > cap:
        return False
    return tracker.check(spec) is None


def create_image(prompt: str, config, tracker, fallback: Callable[[str], Result], loop=None) -> Result:
    """Blocking. Try Cloudflare when configured and within quota, otherwise use ``fallback``."""
    creds = config.provider_credentials.get("cloudflare") or {}
    token, account = creds.get("CLOUDFLARE_API_TOKEN"), creds.get("CLOUDFLARE_ACCOUNT_ID")
    if token and account and "cloudflare" not in config.ai_disabled_providers:
        base = next(m for m in STATIC_MODELS if m.provider == "cloudflare")
        spec = replace(base, model_id=CF_IMAGE_MODEL)
        if _cloudflare_room(tracker, spec):
            image, error = fetch_cloudflare_image(prompt, token, account)
            if image:
                if tracker is not None:
                    record = lambda: tracker.record_success(spec, est_neurons=CF_IMAGE_NEURONS)
                    # The tracker saves usage with asyncio tasks, so record on the event loop.
                    loop.call_soon_threadsafe(record) if loop else record()
                return image, None
            logger.warning("Cloudflare image failed (%s); using the backup service", error)
        else:
            logger.info("Cloudflare free allowance not available; using the backup image service")
    return fallback(prompt)
