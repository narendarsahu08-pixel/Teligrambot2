"""Secure logging: every log line is scrubbed of tokens and API keys.

Redaction happens in the formatter, so it also covers exception tracebacks and
third-party libraries (for example URLs that contain the Telegram bot token).
"""
from __future__ import annotations

import logging
import re
import sys
from typing import Iterable, List, Tuple

_secrets: List[str] = []

_PATTERNS: List[Tuple["re.Pattern[str]", str]] = [
    # Telegram bot token, also when embedded in a URL such as /bot123456:ABC.../getMe
    (re.compile(r"\d{6,12}:[A-Za-z0-9_-]{30,}"), "[REDACTED_TELEGRAM_TOKEN]"),
    # Groq API keys
    (re.compile(r"gsk_[A-Za-z0-9]{10,}"), "[REDACTED_GROQ_KEY]"),
    # Tavily API keys
    (re.compile(r"tvly-[A-Za-z0-9_-]{8,}"), "[REDACTED_TAVILY_KEY]"),
    # Google Gemini API keys
    (re.compile(r"AIza[0-9A-Za-z_-]{20,}"), "[REDACTED_GEMINI_KEY]"),
    # OpenRouter / NVIDIA / FreeModel API keys
    (re.compile(r"sk-or-v1-[A-Za-z0-9]{16,}"), "[REDACTED_OPENROUTER_KEY]"),
    (re.compile(r"nvapi-[A-Za-z0-9_-]{10,}"), "[REDACTED_NVIDIA_KEY]"),
    (re.compile(r"fm_[A-Za-z0-9_-]{10,}"), "[REDACTED_FREEMODEL_KEY]"),
    # Authorization headers
    (re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{8,}"), "Bearer [REDACTED]"),
    # JWT-style tokens (Turso auth tokens)
    (re.compile(r"eyJ[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]{5,}"), "[REDACTED_JWT]"),
    # key=value / key: value pairs that look like credentials
    (
        re.compile(
            r"(?i)\b(api[_-]?key|auth[_-]?token|token|secret|password|authorization)"
            r"(\s*[=:]\s*)([^\s,;&'\"]+)"
        ),
        r"\1\2[REDACTED]",
    ),
]


def register_secrets(values: Iterable[str]) -> None:
    """Register exact secret values that must be masked wherever they appear."""
    for value in values:
        if value and len(value) >= 8 and value not in _secrets:
            _secrets.append(value)
    _secrets.sort(key=len, reverse=True)


def redact(text: str) -> str:
    """Return text with all known secrets and credential-looking strings masked."""
    if not text:
        return text
    for secret in _secrets:
        text = text.replace(secret, "[REDACTED]")
    for pattern, replacement in _PATTERNS:
        text = pattern.sub(replacement, text)
    return text


class RedactingFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return redact(super().format(record))


def setup_logging(level: str = "INFO", secrets: Iterable[str] = ()) -> None:
    """Configure root logging with redaction. Safe to call more than once."""
    register_secrets(secrets)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        RedactingFormatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    )
    root = logging.getLogger()
    for existing in list(root.handlers):
        root.removeHandler(existing)
    root.addHandler(handler)
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    # These libraries log full request URLs (which contain the bot token) at INFO.
    for noisy in ("httpx", "httpcore", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
