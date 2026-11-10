"""NovaMind AI - Telegram bot entry point (Render start command: ``python bot.py``)."""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from telegram import BotCommand, BotCommandScopeChat, Update
from telegram.ext import Application, ContextTypes

from novamind.ai.groq import MODELS, find_missing_models
from novamind.config import Config, load_config
from novamind.db.backup import backup_loop, create_backup_file
from novamind.db.client import DatabaseError, create_database
from novamind.db.migrations import LATEST_VERSION
from novamind.db.repo import Repository, cleanup_loop
from novamind.handlers import AppContext
from novamind.handlers.admin import register_admin_handlers
from novamind.handlers.user import register_user_handlers
from novamind.logging_setup import redact, setup_logging
from novamind.search.service import SearchService
from novamind.web import start_web_threads

logger = logging.getLogger("novamind")

USER_COMMANDS = [
    BotCommand("start", "Start the bot"),
    BotCommand("search", "Search the live web: /search <question>"),
    BotCommand("image", "Generate an image: /image <description>"),
    BotCommand("reset", "Clear chat memory"),
    BotCommand("model", "Change AI model"),
    BotCommand("help", "Show help"),
]
ADMIN_COMMANDS = USER_COMMANDS + [
    BotCommand("stats", "Bot statistics (admin)"),
    BotCommand("health", "Health check (admin)"),
    BotCommand("backup", "Send a database backup (admin)"),
    BotCommand("restore", "Restore a backup (admin)"),
]


async def _check_models(config: Config) -> None:
    wanted = {config.groq_model, *MODELS.values()}
    if config.search_active:
        wanted.add(config.search_router_model)
    missing = await asyncio.to_thread(find_missing_models, config.groq_api_key, wanted)
    if missing is None:
        logger.info("Could not verify model availability with Groq (will find out on first use).")
    elif missing:
        logger.warning(
            "These models are NOT in Groq's current model list: %s. Update GROQ_MODEL or the "
            "model list (Groq retires models regularly).",
            ", ".join(missing),
        )
    else:
        logger.info("All configured models are available on Groq.")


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
    ctx.search = SearchService(config, ctx.repo) if config.search_active else None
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
    ctx.spawn(_check_models(config), "check-models")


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
