"""Configuration loading and validation.

All configuration comes from environment variables. Nothing is hardcoded and
no secret value is ever written to a file.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Callable, List, Mapping, Optional
from urllib.parse import urlparse

DEFAULT_MODEL = "openai/gpt-oss-120b"
LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")
_LOCAL_HOSTS = ("localhost", "127.0.0.1", "::1")


def normalize_turso_url(url: str) -> str:
    """Convert a Turso dashboard URL (libsql://...) to the https:// URL of its HTTP API."""
    value = (url or "").strip().rstrip("/")
    lowered = value.lower()
    for old, new in (("libsql://", "https://"), ("wss://", "https://"), ("ws://", "http://")):
        if lowered.startswith(old):
            value = new + value[len(old):]
            break
    parsed = urlparse(value)
    if parsed.scheme not in ("https", "http") or not parsed.hostname:
        raise ValueError(
            "Turso URL must look like libsql://your-db.turso.io or https://your-db.turso.io"
        )
    if parsed.scheme == "http" and parsed.hostname not in _LOCAL_HOSTS:
        raise ValueError("refusing to send credentials over plain http; use libsql:// or https://")
    return value


@dataclass
class Config:
    telegram_token: Optional[str] = None
    groq_api_key: Optional[str] = None
    groq_model: str = DEFAULT_MODEL
    admin_id: Optional[int] = None
    turso_url: Optional[str] = None
    turso_token: Optional[str] = None
    sqlite_path: str = "novamind.db"
    backup_interval_hours: float = 24.0
    retention_days: int = 30
    log_level: str = "INFO"
    render_external_url: Optional[str] = None
    port: int = 8080
    history_limit: int = 12
    max_cached_chats: int = 500
    chat_cooldown: float = 2.0
    image_cooldown: float = 15.0
    max_input_chars: int = 4000
    max_backup_bytes: int = 15_000_000
    tavily_api_key: Optional[str] = None
    search_enabled: bool = True
    search_max_results: int = 5
    search_monthly_budget: int = 900
    search_user_daily_limit: int = 20
    search_router_model: str = "openai/gpt-oss-20b"
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    @property
    def uses_turso(self) -> bool:
        return bool(self.turso_url and self.turso_token)

    @property
    def search_active(self) -> bool:
        """Live web search runs only when it is enabled AND a Tavily key is configured."""
        return bool(self.search_enabled and self.tavily_api_key)

    def secrets(self) -> List[str]:
        """Values that must never appear in logs."""
        return [
            s
            for s in (self.telegram_token, self.groq_api_key, self.turso_token, self.tavily_api_key)
            if s
        ]


def _clean(env: Mapping[str, str], name: str) -> Optional[str]:
    value = env.get(name)
    if value is None:
        return None
    value = value.strip()
    return value or None


def _flag(env: Mapping[str, str], name: str, default: bool, warnings: List[str]) -> bool:
    raw = _clean(env, name)
    if raw is None:
        return default
    lowered = raw.lower()
    if lowered in ("1", "true", "yes", "on"):
        return True
    if lowered in ("0", "false", "no", "off"):
        return False
    warnings.append(f"{name} must be true or false; using the default ({default}).")
    return default


def _number(
    env: Mapping[str, str],
    name: str,
    default,
    cast: Callable,
    minimum,
    warnings: List[str],
):
    raw = _clean(env, name)
    if raw is None:
        return default
    try:
        value = cast(raw)
    except ValueError:
        warnings.append(f"{name} must be a number; using the default ({default}).")
        return default
    if value < minimum:
        warnings.append(f"{name} must be >= {minimum}; using the default ({default}).")
        return default
    return value


def load_config(env: Optional[Mapping[str, str]] = None) -> Config:
    """Build a Config from environment variables (or the mapping given)."""
    env = os.environ if env is None else env
    warnings: List[str] = []
    errors: List[str] = []

    token = _clean(env, "TELEGRAM_BOT_TOKEN")
    if not token:
        errors.append("TELEGRAM_BOT_TOKEN is not set.")

    groq_key = _clean(env, "GROQ_API_KEY")
    if not groq_key:
        warnings.append("GROQ_API_KEY is not set: AI replies will not work.")

    model = _clean(env, "GROQ_MODEL") or DEFAULT_MODEL

    admin_id: Optional[int] = None
    raw_admin = _clean(env, "ADMIN_ID")
    if raw_admin is None:
        warnings.append("ADMIN_ID is not set: admin commands and automatic backups are disabled.")
    else:
        try:
            admin_id = int(raw_admin)
            if admin_id <= 0:
                raise ValueError("not positive")
        except ValueError:
            admin_id = None
            warnings.append(
                "ADMIN_ID must be your numeric Telegram user id; admin features are disabled."
            )

    turso_url = _clean(env, "TURSO_DATABASE_URL")
    turso_token = _clean(env, "TURSO_AUTH_TOKEN")
    if bool(turso_url) != bool(turso_token):
        warnings.append(
            "Both TURSO_DATABASE_URL and TURSO_AUTH_TOKEN are required. Falling back to local "
            "SQLite: data will NOT persist across Render restarts."
        )
        turso_url = turso_token = None
    elif turso_url:
        try:
            turso_url = normalize_turso_url(turso_url)
        except ValueError as exc:
            warnings.append(
                f"TURSO_DATABASE_URL is invalid ({exc}). Falling back to local SQLite: data "
                "will NOT persist across Render restarts."
            )
            turso_url = turso_token = None
    else:
        warnings.append(
            "Turso is not configured: using a local SQLite file. Data will NOT persist across "
            "Render restarts."
        )

    log_level = (_clean(env, "LOG_LEVEL") or "INFO").upper()
    if log_level not in LOG_LEVELS:
        warnings.append(f"LOG_LEVEL must be one of {', '.join(LOG_LEVELS)}; using INFO.")
        log_level = "INFO"

    backup_hours = _number(env, "BACKUP_INTERVAL_HOURS", 24.0, float, 0.0, warnings)
    retention = _number(env, "RETENTION_DAYS", 30, int, 0, warnings)
    port = _number(env, "PORT", 8080, int, 1, warnings)

    tavily_key = _clean(env, "TAVILY_API_KEY")
    search_enabled = _flag(env, "SEARCH_ENABLED", True, warnings)
    max_results = _number(env, "SEARCH_MAX_RESULTS", 5, int, 1, warnings)
    if max_results > 10:
        warnings.append("SEARCH_MAX_RESULTS is capped at 10.")
        max_results = 10
    budget = _number(env, "SEARCH_MONTHLY_BUDGET", 900, int, 0, warnings)
    user_limit = _number(env, "SEARCH_USER_DAILY_LIMIT", 20, int, 0, warnings)
    if not tavily_key:
        warnings.append("TAVILY_API_KEY is not set: live web search is disabled.")
    elif not search_enabled:
        warnings.append("SEARCH_ENABLED is off: live web search is disabled.")

    return Config(
        telegram_token=token,
        groq_api_key=groq_key,
        groq_model=model,
        admin_id=admin_id,
        turso_url=turso_url,
        turso_token=turso_token,
        sqlite_path=_clean(env, "SQLITE_PATH") or "novamind.db",
        backup_interval_hours=backup_hours,
        retention_days=retention,
        log_level=log_level,
        render_external_url=_clean(env, "RENDER_EXTERNAL_URL"),
        port=port,
        tavily_api_key=tavily_key,
        search_enabled=search_enabled,
        search_max_results=max_results,
        search_monthly_budget=budget,
        search_user_daily_limit=user_limit,
        search_router_model=_clean(env, "SEARCH_ROUTER_MODEL") or "openai/gpt-oss-20b",
        warnings=warnings,
        errors=errors,
    )
