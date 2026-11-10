"""Admin-only handlers: /stats, /health, /backup and a confirmed /restore.

Security rules:
* Every handler is wrapped by ``admin_only``: it checks the sender against ADMIN_ID and requires a
  PRIVATE chat (so a backup can never be posted into a group). Everyone else is ignored silently,
  so the commands are not revealed to normal users.
* The restore confirmation callback re-checks authorisation, and its single-use token expires.
"""
from __future__ import annotations

import asyncio
import functools
import logging
import secrets
import time
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Optional

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.ext import CallbackQueryHandler, CommandHandler, ContextTypes

from novamind.db.backup import BackupError, create_backup_file, restore_backup
from novamind.db.client import DatabaseError
from novamind.db.migrations import LATEST_VERSION
from novamind.handlers import AppContext, get_ctx
from novamind.logging_setup import redact

logger = logging.getLogger(__name__)

RESTORE_TTL_SECONDS = 300
TELEGRAM_UPLOAD_LIMIT = 45_000_000


def is_admin(config: Any, user_id: Optional[int], chat_type: Optional[str]) -> bool:
    return (
        config.admin_id is not None
        and user_id is not None
        and user_id == config.admin_id
        and chat_type == "private"
    )


def admin_only(func: Callable[..., Awaitable[Any]]) -> Callable[..., Awaitable[Any]]:
    @functools.wraps(func)
    async def wrapper(update: Update, context: ContextTypes.DEFAULT_TYPE) -> Any:
        ctx = get_ctx(context)
        user = update.effective_user
        chat = update.effective_chat
        if not is_admin(ctx.config, user.id if user else None, chat.type if chat else None):
            return None  # silently ignore: do not reveal that admin commands exist
        return await func(update, context)

    return wrapper


def _fmt_duration(seconds: float) -> str:
    hours, rest = divmod(int(seconds), 3600)
    return f"{hours}h {rest // 60}m"


def _fmt_time(timestamp: Optional[str]) -> str:
    if not timestamp:
        return "never"
    try:
        moment = datetime.fromtimestamp(float(timestamp), tz=timezone.utc)
    except (ValueError, OverflowError, OSError):
        return "unknown"
    return moment.strftime("%Y-%m-%d %H:%M UTC")


# --------------------------------------------------------------------------- /stats
@admin_only
async def stats_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    ctx = get_ctx(context)
    msg = update.effective_message
    lines = [f"Uptime: {_fmt_duration(time.time() - ctx.started)}"]
    try:
        users = await ctx.repo.count_users()
        counters = await ctx.repo.get_counters()
        lines += [
            f"Users: {users}",
            f"Messages: {counters['messages']}",
            f"Images: {counters['images']}",
            f"Web searches: {counters['searches']}",
            f"Errors: {counters['errors']}",
        ]
    except DatabaseError as exc:
        lines.append(f"Totals unavailable: database error ({type(exc).__name__})")
    lines.append(f"Chats in RAM cache: {ctx.repo.cached_chats}")
    health = ctx.db.health()
    lines.append(f"Storage: {health.backend} ({'ok' if health.ok else 'DEGRADED'})")
    await msg.reply_text("\n".join(lines))


# --------------------------------------------------------------------------- /health
@admin_only
async def health_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    ctx = get_ctx(context)
    config = ctx.config
    msg = update.effective_message
    live = await ctx.db.ping()
    health = ctx.db.health()
    lines = [
        f"Bot: running, uptime {_fmt_duration(time.time() - ctx.started)}",
        f"Storage: {health.backend}" + ("" if ctx.db.is_persistent else " (LOCAL - not persistent on Render!)"),
        f"Database reachable now: {'yes' if live else 'NO'}",
        f"Failures in a row: {health.consecutive_failures}",
    ]
    if health.last_error:
        lines.append(f"Last error: {redact(health.last_error)}")
    if live:
        try:
            lines.append(f"Schema version: {LATEST_VERSION}")
            lines.append(f"Last backup: {_fmt_time(await ctx.repo.get_meta('last_backup_at'))}")
            counts = await ctx.repo.table_counts()
            lines.append("Rows: " + ", ".join(f"{k} {v}" for k, v in counts.items()))
        except DatabaseError as exc:
            lines.append(f"Details unavailable ({type(exc).__name__})")
    interval = config.backup_interval_hours
    lines.append("Auto backup: " + (f"every {interval:g}h" if interval > 0 else "disabled"))
    lines.append(f"Groq key: {'configured' if config.groq_api_key else 'MISSING'}")
    search = ctx.search
    if search is not None and search.enabled:
        used = await search.credits_used()
        budget = config.search_monthly_budget
        lines.append(
            "Web search: on (Tavily), credits this month "
            + (f"{used}/{budget}" if budget > 0 else f"{used} (no local cap)")
        )
        if search.last_error:
            lines.append(f"Last search problem: {redact(search.last_error)}")
    else:
        lines.append("Web search: off (set TAVILY_API_KEY to enable)")
    lines.append(f"Default model: {config.groq_model}")
    await msg.reply_text("\n".join(lines))


# --------------------------------------------------------------------------- /backup
@admin_only
async def backup_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    ctx = get_ctx(context)
    msg = update.effective_message
    try:
        filename, data, caption = await create_backup_file(ctx.db)
    except DatabaseError as exc:
        logger.warning("Manual backup failed: %s", type(exc).__name__)
        await msg.reply_text(f"Backup failed: the database is not reachable ({type(exc).__name__}).")
        return
    if len(data) > TELEGRAM_UPLOAD_LIMIT:
        await msg.reply_text("The backup is too large to send through Telegram.")
        return
    await msg.reply_document(document=data, filename=filename, caption=caption)
    try:
        await ctx.repo.set_meta("last_backup_at", str(int(time.time())))
    except DatabaseError:
        pass


# --------------------------------------------------------------------------- /restore
def _purge_expired(ctx: AppContext) -> None:
    now = time.time()
    for token in [t for t, p in ctx.pending_restores.items() if p["expires"] < now]:
        ctx.pending_restores.pop(token, None)


@admin_only
async def restore_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    ctx = get_ctx(context)
    msg = update.effective_message
    replied = msg.reply_to_message
    document = replied.document if replied is not None else None
    if document is None:
        await msg.reply_text(
            "To restore: send /backup, then reply to the backup file with /restore.\n"
            "You can also reply with /restore to an older backup file."
        )
        return
    if document.file_size and document.file_size > ctx.config.max_backup_bytes:
        await msg.reply_text("That file is too large to be a valid backup.")
        return

    _purge_expired(ctx)
    token = secrets.token_hex(4)
    ctx.pending_restores[token] = {
        "file_id": document.file_id,
        "admin_id": ctx.config.admin_id,
        "expires": time.time() + RESTORE_TTL_SECONDS,
    }
    keyboard = InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton("Yes, replace all data", callback_data=f"restore:yes:{token}"),
                InlineKeyboardButton("Cancel", callback_data=f"restore:no:{token}"),
            ]
        ]
    )
    await msg.reply_text(
        "WARNING: restoring REPLACES all stored data (chat memory, model choices, counters) with "
        "the contents of this file. This cannot be undone.\n\nContinue?",
        reply_markup=keyboard,
    )


async def restore_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    ctx = get_ctx(context)
    query = update.callback_query
    if query is None:
        return
    if ctx.config.admin_id is None or query.from_user.id != ctx.config.admin_id:
        await query.answer("Not allowed.", show_alert=True)
        return
    await query.answer()

    parts = (query.data or "").split(":")
    if len(parts) != 3 or parts[0] != "restore" or parts[1] not in ("yes", "no"):
        return
    action, token = parts[1], parts[2]

    _purge_expired(ctx)
    pending = ctx.pending_restores.pop(token, None)  # single use: a second tap finds nothing
    if pending is None or pending["admin_id"] != query.from_user.id:
        await query.edit_message_text("This restore request has expired or was already used.")
        return
    if action == "no":
        await query.edit_message_text("Restore cancelled. Nothing was changed.")
        return

    if ctx.restore_lock is None:
        ctx.restore_lock = asyncio.Lock()
    if ctx.restore_lock.locked():
        await query.edit_message_text("Another restore is already running.")
        return
    async with ctx.restore_lock:
        await query.edit_message_text("Restoring...")
        try:
            tg_file = await context.bot.get_file(pending["file_id"])
            data = bytes(await tg_file.download_as_bytearray())
            counts = await restore_backup(ctx.db, data, ctx.config.max_backup_bytes)
        except BackupError as exc:
            await query.edit_message_text(f"Restore failed: {exc} Nothing was changed.")
            return
        except DatabaseError as exc:
            logger.warning("Restore failed: %s", type(exc).__name__)
            await query.edit_message_text(
                f"Restore failed: database error ({type(exc).__name__}). Nothing was changed."
            )
            return
        except Exception as exc:
            logger.warning("Restore could not download the file: %s", type(exc).__name__)
            await query.edit_message_text("Restore failed: could not download the file.")
            return
        ctx.repo.clear_caches()
    await query.edit_message_text(
        "Restore complete: "
        + ", ".join(f"{table} {count}" for table, count in counts.items())
    )


def register_admin_handlers(application: Any) -> None:
    application.add_handler(CommandHandler("stats", stats_cmd))
    application.add_handler(CommandHandler("health", health_cmd))
    application.add_handler(CommandHandler("backup", backup_cmd))
    application.add_handler(CommandHandler("restore", restore_cmd))
    application.add_handler(CallbackQueryHandler(restore_callback, pattern=r"^restore:"))
