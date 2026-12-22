"""Handlers for normal users: /start, /help, /reset, /model, /image, /imagine and AI chat."""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import logging
import re
from typing import Any, List

from telegram import Update
from telegram.constants import ChatAction
from telegram.ext import CommandHandler, ContextTypes, MessageHandler, filters

from novamind.ai.groq import SYSTEM_PROMPT, fetch_image
from novamind.ai.images import create_image, enhance_prompt
from novamind.ai.text import IDENTITY_Q, clean_latex, fix_identity, split_message
from novamind.db.client import DatabaseError
from novamind.handlers import AppContext, get_ctx
from novamind.providers.types import AIResult, UserPref
from novamind.search.service import ANSWER, FAILED, SearchOutcome

try:  # python-telegram-bot >= 20.8
    from telegram import LinkPreviewOptions
except ImportError:  # pragma: no cover - older library versions
    LinkPreviewOptions = None

logger = logging.getLogger(__name__)

HELP_TEXT = (
    "NovaMind AI - commands:\n\n"
    "/image <description> - generate an image\n"
    "/search <question> - search the live web (I also do this automatically for news, scores, "
    "weather, prices and other current topics)\n"
    "/reset - clear my memory of this chat\n"
    "/model - see or change the AI model (try /model smart)\n"
    "/model fallback on|off|status - switch to another free model when yours is temporarily unavailable\n"
    "/models - list the free AI models available right now\n"
    "/help - show this message\n\n"
    "Just send any message to chat with me. "
    "In groups, mention me or reply to my message."
)


# --------------------------------------------------------------------------- helpers
async def send_long_message(message: Any, text: str) -> None:
    """Send text in chunks (Telegram's limit is 4096 chars); fall back to plain text if the
    Markdown is malformed."""
    for chunk in split_message(text):
        try:
            await message.reply_text(chunk, parse_mode="Markdown")
        except Exception:
            await message.reply_text(chunk)


async def keep_typing(chat: Any, action: str, stop: asyncio.Event) -> None:
    """Keep the 'typing...' indicator alive while we wait for the API."""
    while not stop.is_set():
        try:
            await chat.send_action(action)
        except Exception:
            pass
        try:
            await asyncio.wait_for(stop.wait(), timeout=4)
        except asyncio.TimeoutError:
            pass


async def _persist_exchange(ctx: AppContext, chat_id: int, user_id: int, text: str, reply: str) -> None:
    try:
        await ctx.repo.persist_exchange(chat_id, user_id, text, reply)
    except DatabaseError as exc:
        logger.warning("Could not save the conversation (%s); it stays in memory only.", type(exc).__name__)


async def _bump(ctx: AppContext, counter: str) -> None:
    try:
        await ctx.repo.incr_counter(counter)
    except DatabaseError as exc:
        logger.warning("Could not update counter '%s' (%s)", counter, type(exc).__name__)


async def _touch(ctx: AppContext, user_id: int) -> None:
    try:
        await ctx.repo.touch_user(user_id)
    except DatabaseError as exc:
        logger.warning("Could not record user (%s)", type(exc).__name__)


async def _history(ctx: AppContext, chat_id: int) -> List[dict]:
    try:
        return await ctx.repo.get_history(chat_id)
    except DatabaseError as exc:
        logger.warning("History unavailable (%s); continuing without stored context.", type(exc).__name__)
        return []


async def _pref(ctx: AppContext, user_id: int) -> UserPref:
    """The user's own model preference (per Telegram user id). Falls back to the default on DB trouble."""
    try:
        return await ctx.repo.get_user_pref(user_id) or UserPref()
    except DatabaseError as exc:
        logger.warning("Model preference unavailable (%s); using the default.", type(exc).__name__)
        return UserPref()


# --------------------------------------------------------------------------- commands
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    ctx = get_ctx(context)
    msg = update.effective_message
    user = update.effective_user
    if msg is None or user is None:
        return
    ctx.spawn(_touch(ctx, user.id), "touch-user")
    name = user.first_name or "there"
    await msg.reply_text(f"Hello {name}! I am NovaMind AI. Ask me anything.\n\n" + HELP_TEXT)


async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    msg = update.effective_message
    if msg is not None:
        await msg.reply_text(HELP_TEXT)


async def reset_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    ctx = get_ctx(context)
    msg = update.effective_message
    chat = update.effective_chat
    if msg is None or chat is None:
        return
    try:
        await ctx.repo.clear_history(chat.id)
    except DatabaseError as exc:
        logger.warning("Reset could not delete stored history (%s)", type(exc).__name__)
        await msg.reply_text(
            "I cleared my short-term memory, but couldn't delete the saved copy right now. "
            "Please try /reset again in a minute."
        )
        return
    await msg.reply_text("Memory cleared. Fresh start!")


# --------------------------------------------------------------------------- chat
def _no_preview() -> dict:
    """Keyword arguments that stop Telegram from expanding link previews."""
    if LinkPreviewOptions is not None:
        return {"link_preview_options": LinkPreviewOptions(is_disabled=True)}
    return {"disable_web_page_preview": True}


async def send_sources(message: Any, outcome: SearchOutcome) -> None:
    """Send the clickable source list (HTML links built from real search results)."""
    if not outcome.sources_html:
        return
    try:
        await message.reply_text(outcome.sources_html, parse_mode="HTML", **_no_preview())
    except Exception:
        try:
            await message.reply_text(outcome.sources_plain, **_no_preview())
        except Exception:
            await message.reply_text(outcome.sources_plain)


async def chat(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    config = get_ctx(context).config
    msg = update.message
    if not msg or not msg.text:
        return
    text = msg.text

    # In groups: only answer when mentioned or when someone replies to the bot.
    if msg.chat.type in ("group", "supergroup"):
        bot_username = context.bot.username
        mentioned = bool(bot_username) and f"@{bot_username}".lower() in text.lower()
        replied = bool(
            msg.reply_to_message
            and msg.reply_to_message.from_user
            and msg.reply_to_message.from_user.id == context.bot.id
        )
        if not (mentioned or replied):
            return
        if bot_username:
            text = re.sub(re.escape(f"@{bot_username}"), "", text, flags=re.IGNORECASE)
        text = text.strip()
        if not text:
            return

    await _respond(update, context, text[: config.max_input_chars])


async def search_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/search <question>: always runs a live web search."""
    ctx = get_ctx(context)
    msg = update.effective_message
    if msg is None:
        return
    question = " ".join(context.args or []).strip()
    if not question:
        await msg.reply_text("Usage: /search <question>\nExample: /search today's India vs Australia score")
        return
    if ctx.search is None or not ctx.search.enabled:
        await msg.reply_text("Live web search isn't enabled on this bot.")
        return
    await _respond(update, context, question[: ctx.config.max_input_chars], force_search=True)


async def _respond(update: Update, context: Any, text: str, *, force_search: bool = False) -> None:
    ctx = get_ctx(context)
    config = ctx.config
    msg = update.message or update.effective_message
    user = update.effective_user
    chat_obj = update.effective_chat
    if msg is None or user is None or chat_obj is None:
        return
    user_id, chat_id = user.id, chat_obj.id

    if ctx.too_fast(user_id, "chat", config.chat_cooldown):
        await msg.reply_text("Thoda slow, ek ek karke bhejo.")
        return

    history = await _history(ctx, chat_id)
    pref = await _pref(ctx, user_id)

    outcome = None
    ai: AIResult = AIResult()
    stop = asyncio.Event()
    typing_task = asyncio.create_task(keep_typing(msg.chat, ChatAction.TYPING, stop))
    try:
        if ctx.search is not None and ctx.search.enabled:
            outcome = await ctx.search.handle(
                text, history, user_id=user_id, chat_id=chat_id, pref=pref, force=force_search
            )
        if outcome is None or outcome.kind not in (ANSWER, FAILED):
            messages = [{"role": "system", "content": SYSTEM_PROMPT}] + history
            messages.append({"role": "user", "content": text})
            if ctx.ai is None:
                ai = AIResult(error="No AI provider is configured.")
            else:
                ai = await ctx.ai.complete(messages, user_id=user_id, pref=pref)
    finally:
        stop.set()
        await typing_task

    # Live search was needed but could not be completed: say so, never guess.
    if outcome is not None and outcome.kind == FAILED:
        ctx.spawn(_bump(ctx, "errors"), "count-error")
        await msg.reply_text(outcome.text)
        await send_sources(msg, outcome)
        return

    searched = outcome is not None and outcome.kind == ANSWER
    notice = ""
    if searched:
        reply = outcome.text
        notice = outcome.notice
    elif ai.text is None:
        ctx.spawn(_bump(ctx, "errors"), "count-error")
        await msg.reply_text(ai.error or "Something went wrong. Please try again.")
        return
    else:
        reply = ai.text
        notice = ai.notice or ""

    # Remember the exchange: RAM now, database in the background (never delays the reply).
    ctx.repo.remember_exchange(chat_id, text, reply)
    ctx.spawn(_persist_exchange(ctx, chat_id, user_id, text, reply), "persist-exchange")

    suffix = f"\n\n{notice}" if notice else ""
    if searched:
        # No identity rewriting here: search answers may legitimately mention other companies.
        await send_long_message(msg, clean_latex(reply) + suffix)
        await send_sources(msg, outcome)
        return
    if IDENTITY_Q.search(text):
        reply = fix_identity(reply)
    await send_long_message(msg, clean_latex(reply) + suffix)


_image_usage: dict = {}


async def generate_image(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    ctx = get_ctx(context)
    config = ctx.config
    msg = update.effective_message
    user = update.effective_user
    if msg is None or user is None:
        return

    prompt = " ".join(context.args or []).strip()
    if not prompt:
        await msg.reply_text("Please provide a description. Example: /image a cat riding a bicycle")
        return
    prompt = prompt[:500]

    if ctx.too_fast(user.id, "image", config.image_cooldown):
        await msg.reply_text("Ek image ke baad thoda ruko, phir dobara try karo.")
        return

    # Per-user daily limit (kept in memory; the admin is exempt; 0 means no limit).
    today = datetime.now(timezone.utc).date()
    if _image_usage.get("day") != today:
        _image_usage.clear()
        _image_usage["day"] = today
    counted = bool(config.image_daily_limit) and user.id != config.admin_id
    if counted:
        if _image_usage.get(user.id, 0) >= config.image_daily_limit:
            await msg.reply_text(f"Aaj ki image limit ({config.image_daily_limit}) poori ho gayi. Kal try karo.")
            return
        _image_usage[user.id] = _image_usage.get(user.id, 0) + 1

    status = await msg.reply_text("Generating image, please wait...")
    stop = asyncio.Event()
    action_task = asyncio.create_task(keep_typing(msg.chat, ChatAction.UPLOAD_PHOTO, stop))
    try:
        detailed = await enhance_prompt(ctx.ai, prompt, user.id)
        image_bytes, error = await asyncio.to_thread(
            create_image, detailed, config, getattr(ctx.ai, "tracker", None), fetch_image, asyncio.get_running_loop()
        )
    finally:
        stop.set()
        await action_task

    if error or not image_bytes:
        if counted:
            _image_usage[user.id] -= 1
        logger.warning("Image generation failed: %s", error)
        ctx.spawn(_bump(ctx, "errors"), "count-error")
        await status.edit_text("Sorry, image generation failed. Try again in a minute.")
        return

    try:
        await msg.reply_photo(photo=image_bytes, caption=prompt[:1000])
    except Exception as exc:
        logger.warning("Sending the image failed: %s", type(exc).__name__)
        await status.edit_text("I generated the image but couldn't send it. Please try again.")
        return
    ctx.spawn(_bump(ctx, "images"), "count-image")
    try:
        await status.delete()
    except Exception:
        pass


def register_user_handlers(application: Any) -> None:
    application.add_handler(CommandHandler("start", start))
    application.add_handler(CommandHandler("help", help_cmd))
    application.add_handler(CommandHandler("reset", reset_cmd))
    application.add_handler(CommandHandler("search", search_cmd))
    application.add_handler(CommandHandler(["image", "imagine"], generate_image))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, chat))
