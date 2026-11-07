"""Groq and image-generation clients.

These functions are blocking (they use ``requests``). Always call them with
``asyncio.to_thread`` from async code. Error strings returned to callers are safe to show to
users; technical details are only logged.
"""
from __future__ import annotations

import logging
import random
import time
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple
from urllib.parse import quote

import requests

logger = logging.getLogger(__name__)

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODELS_URL = "https://api.groq.com/openai/v1/models"

# Groq retires models regularly. These IDs were verified against Groq's deprecation list
# (Nov 2026); llama-3.3-70b-versatile and llama-3.1-8b-instant were retired in Aug 2026.
# The bot warns at startup if a configured ID is missing from Groq's live model list.
MODELS: Dict[str, str] = {
    "smart": "openai/gpt-oss-120b",  # best quality
    "fast": "openai/gpt-oss-20b",    # faster, lighter
}

SYSTEM_PROMPT = (
    "You are NovaMind AI, a helpful assistant chatting inside Telegram, created by Naren. "
    "If anyone asks your name, who made you, or what model/company you are, "
    "always say you are NovaMind AI, built by Naren. "
    "Never say you are ChatGPT, GPT, or made by OpenAI, even though you are technically "
    "powered by an open-weight language model under the hood - your identity in this chat is NovaMind AI. "
    "Reply in the same language the user writes in (English, Hindi, or Hinglish). "
    "Keep answers clear and reasonably short unless the user asks for detail. "
    "Telegram does NOT support LaTeX or Markdown math notation. "
    "Never use \\(, \\), \\[, \\], \\frac, \\sqrt, \\displaystyle, \\tag, "
    "or any other LaTeX commands. "
    "For math, write it in plain text using normal symbols instead, "
    "for example: sqrt(5), p/q, p^2, x^2 + y^2 = z^2. "
    "Do not use markdown headers like ### either. "
    "You may use *bold* and _italic_ for emphasis since Telegram supports those."
)

MSG_NOT_CONFIGURED = "The AI service isn't configured yet. Please contact the bot owner."
MSG_UNREACHABLE = "I couldn't reach the AI service. Please try again in a moment."
MSG_RATE_LIMIT = "Too many requests right now. Thoda ruk ke try karo."
MSG_UNAVAILABLE = "The AI service is temporarily unavailable. Please try again later."
MSG_BAD_MODEL = "The selected model isn't available right now. Send /model to pick another one."


def _error_message(response: "requests.Response") -> str:
    try:
        body = response.json()
        error = body.get("error") if isinstance(body, dict) else None
        if isinstance(error, dict):
            return str(error.get("message") or "")[:300]
    except ValueError:
        pass
    return ""


def ask_groq(
    api_key: Optional[str],
    model: str,
    messages: List[Dict[str, str]],
    *,
    timeout: float = 45.0,
    attempts: int = 2,
    sleep=time.sleep,
) -> Tuple[Optional[str], Optional[str]]:
    """Return ``(reply, None)`` on success or ``(None, user_safe_error)`` on failure."""
    if not api_key:
        return None, MSG_NOT_CONFIGURED

    for attempt in range(attempts):
        last_attempt = attempt == attempts - 1
        try:
            response = requests.post(
                GROQ_URL,
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={"model": model, "messages": messages},
                timeout=timeout,
            )
        except requests.RequestException as exc:
            logger.warning("Groq request failed (%s), attempt %d/%d", type(exc).__name__, attempt + 1, attempts)
            if last_attempt:
                return None, MSG_UNREACHABLE
            sleep(1.0 * (2 ** attempt))
            continue

        status = response.status_code
        if status == 200:
            try:
                data = response.json()
                content = data["choices"][0]["message"].get("content") or ""
            except (ValueError, KeyError, IndexError, TypeError, AttributeError):
                logger.error("Groq returned an unexpected response body")
                return None, MSG_UNAVAILABLE
            if not content.strip():
                logger.warning("Groq returned an empty reply (model=%s)", model)
                return None, "I didn't get a reply from the model. Please try again."
            return content, None
        if status == 429:
            logger.warning("Groq rate limit hit (HTTP 429)")
            return None, MSG_RATE_LIMIT
        if status >= 500:
            logger.warning("Groq server error HTTP %d, attempt %d/%d", status, attempt + 1, attempts)
            if last_attempt:
                return None, MSG_UNAVAILABLE
            sleep(1.0 * (2 ** attempt))
            continue

        detail = _error_message(response)
        logger.error("Groq error HTTP %d: %s", status, detail)
        if status in (401, 403):
            return None, MSG_UNAVAILABLE
        if status in (400, 404):
            return None, MSG_BAD_MODEL
        return None, MSG_UNAVAILABLE
    return None, MSG_UNAVAILABLE  # pragma: no cover


def list_models(api_key: Optional[str], timeout: float = 15.0) -> Optional[Set[str]]:
    """IDs of the models Groq currently serves, or None if the lookup failed."""
    if not api_key:
        return None
    try:
        response = requests.get(
            GROQ_MODELS_URL, headers={"Authorization": f"Bearer {api_key}"}, timeout=timeout
        )
        if response.status_code != 200:
            return None
        return {item["id"] for item in response.json().get("data", []) if "id" in item}
    except (requests.RequestException, ValueError, KeyError, TypeError, AttributeError):
        return None


def find_missing_models(api_key: Optional[str], wanted: Iterable[str]) -> Optional[List[str]]:
    """Wanted model IDs that Groq does not list. None when the live list is unavailable."""
    available = list_models(api_key)
    if available is None:
        return None
    return sorted({m for m in wanted if m not in available})


def fetch_image(
    prompt: str, *, attempts: int = 2, timeout: float = 90.0, sleep=time.sleep
) -> Tuple[Optional[bytes], Optional[str]]:
    """Generate an image with the free Pollinations service. Returns (bytes, None) or (None, why)."""
    seed = random.randint(1, 1_000_000)
    url = (
        f"https://image.pollinations.ai/prompt/{quote(prompt)}"
        f"?width=1024&height=1024&nologo=true&seed={seed}"
    )
    last_error = "unknown error"
    for attempt in range(attempts):
        try:
            response = requests.get(url, timeout=timeout)
            content_type = response.headers.get("content-type", "")
            if response.status_code == 200 and content_type.startswith("image"):
                return response.content, None
            last_error = f"HTTP {response.status_code}"
        except requests.RequestException as exc:
            last_error = type(exc).__name__
        if attempt < attempts - 1:
            sleep(2.0)
    return None, last_error
