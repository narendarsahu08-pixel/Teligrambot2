"""NovaMind AI - Telegram bot entry point (Render start command: ``python bot.py``)."""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from telegram import BotCommand, BotCommandScopeChat, Update
from telegram.ext import Application, ContextTypes

from novamind.config import Config, load_config
from novamind.db.backup import backup_loop, create_backup_file
from novamind.db.client import DatabaseError, create_database
from novamind.db.migrations import LATEST_VERSION
from novamind.db.repo import Repository, cleanup_loop
from novamind.handlers import AppContext
from novamind.handlers.admin import register_admin_handlers
from novamind.handlers.models import register_model_handlers
from novamind.handlers.user import register_user_handlers
from novamind.logging_setup import redact, setup_logging
from novamind.providers.adapters import build_adapters
from novamind.providers.catalog import PROVIDERS
from novamind.providers.http import HttpxClient
from novamind.providers.policy import FreePolicy
from novamind.providers.quota import QuotaTracker, apply_overrides
from novamind.providers.router import AIRouter
from novamind.search.service import SearchService
from novamind.web import start_web_threads

logger = logging.getLogger("novamind")

USER_COMMANDS = [
    BotCommand("start", "Start the bot"),
    BotCommand("search", "Search the live web: /search <question>"),
    BotCommand("image", "Generate an image: /image <description>"),
    BotCommand("reset", "Clear chat memory"),
    BotCommand("model", "Choose the AI model (try /model smart)"),
    BotCommand("models", "List the free AI models available"),
    BotCommand("help", "Show help"),
]
ADMIN_COMMANDS = USER_COMMANDS + [
    BotCommand("stats", "Bot statistics (admin)"),
    BotCommand("health", "Health check (admin)"),
    BotCommand("providers", "AI provider usage and quota (admin)"),
    BotCommand("backup", "Send a database backup (admin)"),
    BotCommand("restore", "Restore a backup (admin)"),
]


async def _ai_maintenance(ctx: AppContext) -> None:
    """Re-check provider model lists / OpenRouter free models every 6 hours (10 min after a failed discovery)."""
    while True:
        await asyncio.sleep(600 if ctx.ai.discovery_pending() else 6 * 3600)
        try:
            await ctx.ai.refresh_models()
            if ctx.repo is not None:
                await ctx.repo.cleanup_provider_usage()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("AI maintenance failed: %s", type(exc).__name__)


async def _close_db(ctx: AppContext) -> None:
    for task in ctx.background:
        task.cancel()
    if ctx.background:
        await asyncio.gather(*ctx.background, return_exceptions=True)
    ctx.background = []
    if ctx.tasks:
        await asyncio.wait(list(ctx.tasks), timeout=5)
    if ctx.search is not None:
        await ctx.search.drain()
    if ctx.ai is not None:
        await ctx.ai.tracker.drain()
    if ctx.http is not None:
        await ctx.http.aclose()
        ctx.http = None
    if ctx.db is not None:
        await ctx.db.close()
        ctx.db = None


async def post_init(application: Application) -> None:
    ctx: AppContext = application.bot_data["ctx"]
    config = ctx.config
    if ctx.db is not None:  # restarting after a crash
        await _close_db(ctx)

    ctx.db = create_database(config)
    ctx.repo = Repository(
        ctx.db, history_limit=config.history_limit, max_cached_chats=config.max_cached_chats
    )
    # ---- multi-provider, free-only AI (async httpx client shared by every provider)
    ctx.http = HttpxClient()
    adapters = build_adapters(config.provider_credentials, ctx.http)
    policy = FreePolicy(
        allow_nonproduction=config.ai_allow_nonproduction,
        admin_id=config.admin_id,
        disabled=config.ai_disabled_providers,
    )
    limits = apply_overrides({n: p.limits for n, p in PROVIDERS.items()}, config.ai_limit_overrides)
    ctx.ai = AIRouter(config, policy, adapters, QuotaTracker(ctx.repo, limits=limits))
    ctx.search = SearchService(config, ctx.repo, ai=ctx.ai) if config.search_active else None
    if ctx.search is not None:
        logger.info("Live web search enabled (Tavily, monthly budget %s credits).", config.search_monthly_budget or "unlimited")
    else:
        logger.info("Live web search is disabled.")
    try:
        await ctx.repo.ensure_ready()
        logger.info("Database connected (%s), schema v%d.", ctx.db.backend_name, LATEST_VERSION)
    except DatabaseError as exc:
        logger.error(
            "Database NOT ready at startup (%s). The bot keeps running and will retry.",
            redact(str(exc)),
        )

    try:
        await ctx.ai.start()
        enabled = {name: sum(1 for m in policy.all_models() if m.provider == name) for name in ctx.ai.adapters}
        logger.info("AI providers enabled: %s", ", ".join(f"{n} ({c} models)" for n, c in sorted(enabled.items())) or "none")
    except Exception as exc:  # starting the router must never stop the bot
        logger.error("AI router start-up problem: %s: %s", type(exc).__name__, redact(str(exc)))

    try:
        await application.bot.set_my_commands(USER_COMMANDS)
        if config.admin_id is not None:
            await application.bot.set_my_commands(
                ADMIN_COMMANDS, scope=BotCommandScopeChat(config.admin_id)
            )
    except Exception as exc:  # e.g. the admin never opened the bot yet
        logger.warning("Could not set the command menu: %s", redact(str(exc)))

    me = await application.bot.get_me()
    logger.info("Bot online as @%s", me.username)

    async def send_to_admin(filename: str, data: bytes, caption: str) -> None:
        await application.bot.send_document(
            chat_id=config.admin_id, document=data, filename=filename, caption=caption
        )

    loop = asyncio.get_running_loop()
    if config.admin_id is not None:
        ctx.background.append(
            loop.create_task(
                backup_loop(ctx.repo, ctx.db, config.backup_interval_hours, send_to_admin),
                name="backup-loop",
            )
        )
    else:
        logger.info("Automatic backups need ADMIN_ID; they are disabled.")
    ctx.background.append(
        loop.create_task(cleanup_loop(ctx.repo, config.retention_days), name="cleanup-loop")
    )
    ctx.background.append(loop.create_task(_ai_maintenance(ctx), name="ai-maintenance"))


async def post_shutdown(application: Application) -> None:
    await _close_db(application.bot_data["ctx"])


async def on_error(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    error = context.error
    logger.error("Unhandled exception: %s: %s", type(error).__name__, redact(str(error)))


def build_application(ctx: AppContext) -> Application:
    application = (
        Application.builder()
        .token(ctx.config.telegram_token)
        .post_init(post_init)
        .post_shutdown(post_shutdown)
        .build()
    )
    application.bot_data["ctx"] = ctx
    register_user_handlers(application)
    register_model_handlers(application)
    register_admin_handlers(application)
    application.add_error_handler(on_error)
    return application


def main() -> None:
    config = load_config()
    setup_logging(config.log_level, config.secrets())
    for warning in config.warnings:
        logger.warning(warning)
    if config.errors:
        for error in config.errors:
            logger.error(error)
        raise SystemExit(1)

    start_web_threads(config)
    ctx = AppContext(config)

    while True:
        try:
            # A fresh event loop per attempt avoids "Event loop is closed" after a crash.
            asyncio.set_event_loop(asyncio.new_event_loop())
            logger.info("Starting Telegram bot polling...")
            build_application(ctx).run_polling()
            logger.info("Polling stopped cleanly. Exiting.")
            break
        except Exception as exc:
            logger.error(
                "Bot crashed: %s: %s. Restarting in 10 seconds...",
                type(exc).__name__,
                redact(str(exc)),
            )
            time.sleep(10)


if __name__ == "__main__":
    main()
