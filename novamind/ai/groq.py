"""System prompt and the free image generator.

Chat completions now go through ``novamind.providers`` (multi-provider, free-only). This module keeps
the bot persona prompt and the blocking Pollinations image helper (run it with ``asyncio.to_thread``).
"""
from __future__ import annotations

import logging
import random
import time
from typing import Optional, Tuple
from urllib.parse import quote

import requests

logger = logging.getLogger(__name__)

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
