"""/model and /models: choose and list free AI models.

Preferences are stored per Telegram USER id. In a group, /model changes only the sender's own
choice; other members keep theirs, and group conversation history is unaffected.
"""
from __future__ import annotations

import dataclasses
import logging
from datetime import datetime, timezone
from typing import Any, List

from telegram import Update
from telegram.ext import CommandHandler, ContextTypes

from novamind.ai.text import split_message
from novamind.db.client import DatabaseError
from novamind.handlers import AppContext, get_ctx
from novamind.providers.catalog import PROVIDERS
from novamind.providers.types import UserPref

logger = logging.getLogger(__name__)

HELP = (
    "Choose how I pick the AI model:\n"
    "/model smart - automatic: the best free model for each question, switching providers when one is limited\n"
    "/model default - the default Groq model with automatic fallback (how I worked before v2.3)\n"
    "/model fast - Groq gpt-oss-20b (unchanged)\n"
    "/model <provider> - for example /model gemini\n"
    "/model <number> or /model <provider>:<model-id> - a specific model from /models\n"
    "/model fallback on|off|status - allow other free models when your choice is temporarily unavailable, or show the setting\n"
    "/models - list every free model available right now"
)


def _utc(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, tz=timezone.utc).strftime("%H:%M UTC")


def describe_pref(ctx: AppContext, pref: UserPref) -> str:
    router = ctx.ai
    if pref.mode == "auto":
        text = "automatic (smart)"
    elif pref.mode == "provider" and pref.provider:
        label = PROVIDERS[pref.provider].label if pref.provider in PROVIDERS else pref.provider
        text = f"{label} (best model for each question)"
    elif pref.mode == "model" and pref.model_key:
        text = pref.model_key
    else:
        text = f"default ({router._default_label()})"
    return text


_OUTCOME_WORDS = {
    "ok": "answered",
    "rate_limited": "rate limited",
    "unavailable": "model unavailable",
    "auth": "credentials rejected",
    "down": "temporarily unavailable (timeout or server error)",
    "bad_request": "request rejected",
    "blocked": "blocked by the provider's safety filter",
    "skipped": "skipped",
}


def describe_attempts(attempts) -> str:
    """Safe one-line summary of the last request: provider:model and an outcome category, nothing else."""
    parts = []
    for a in attempts:
        if not a.provider:
            continue
        word = _OUTCOME_WORDS.get(a.outcome, a.outcome)
        extra = f": {a.detail}" if a.outcome == "skipped" and a.detail else ""
        parts.append(f"{a.provider}:{a.model} ({word}{extra})")
    return " -> ".join(parts)


def fallback_status_text(ctx: AppContext, pref: UserPref, user_id: int) -> str:
    router = ctx.ai
    chain = router.fallback_chain(user_id)
    lines = [f"Fallback to other free models: {'ON' if pref.fallback else 'OFF'} (saved for you)"]
    if pref.fallback:
        names = " -> ".join(
            f"{'✅' if ok else '⏳'} {PROVIDERS[p].label if p in PROVIDERS else p}" for p, ok in chain
        ) or "no provider available"
        lines += [
            "If your model is rate-limited, times out, returns a server error or is out of quota, I try the next free model, one at a time:",
            "Your choice -> " + names,
            "(only providers that are configured and allowed for you; ⏳ = cooling down)",
        ]
    else:
        lines.append("If your model is unavailable I will tell you instead of switching.")
    lines.append("I never fall back for invalid API credentials, invalid requests or blocked prompts, and I never use paid models.")
    last = describe_attempts(router.last_attempts(user_id))
    lines.append(f"Last request: {last}" if last else "Last request: none yet")
    return "\n".join(lines)


async def _save(ctx: AppContext, user_id: int, pref: UserPref) -> bool:
    try:
        await ctx.repo.set_user_pref(user_id, pref)
        return True
    except DatabaseError as exc:
        logger.warning("Could not save the model preference (%s)", type(exc).__name__)
        return False


async def _plain(message: Any, text: str) -> None:
    for chunk in split_message(text):
        await message.reply_text(chunk)


async def model_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    ctx = get_ctx(context)
    msg, user, chat = update.effective_message, update.effective_user, update.effective_chat
    if msg is None or user is None:
        return
    if ctx.ai is None:
        await msg.reply_text("The AI router isn't available right now.")
        return
    from novamind.handlers.user import _pref  # local import: avoids a circular import at module load

    current = await _pref(ctx, user.id)
    in_group = chat is not None and chat.type in ("group", "supergroup")
    scope_note = "\n(This applies to your own messages in this group.)" if in_group else ""
    args = [a for a in (context.args or []) if a]

    if not args:
        last = ctx.ai.last_used(user.id)
        lines = [
            f"Current setting: {describe_pref(ctx, current)}",
            f"Fallback to other free models: {'on' if current.fallback else 'off'}",
        ]
        if last:
            lines.append(f"Last answered by: {last}")
        recent = describe_attempts(ctx.ai.last_attempts(user.id))
        if recent:
            lines.append(f"Last request: {recent}")
        await _plain(msg, "\n".join(lines) + scope_note + "\n\n" + HELP)
        return

    if args[0].lower() == "fallback":
        value = args[1].lower() if len(args) > 1 else "status"
        if value == "status":
            await _plain(msg, fallback_status_text(ctx, current, user.id) + scope_note)
            return
        if value not in ("on", "off"):
            await msg.reply_text("Use /model fallback on, /model fallback off or /model fallback status.")
            return
        updated = dataclasses.replace(current, fallback=(value == "on"))
        saved = await _save(ctx, user.id, updated)
        note = "" if saved else " (I couldn't save it permanently right now.)"
        extra = (" If your model is unavailable I will tell you instead of switching." if value == "off" else
                 " If your model is unavailable I will use another free model and say so.")
        await msg.reply_text(f"Fallback is now {value}.{extra}{note}{scope_note}")
        return

    pref, text = ctx.ai.resolve_choice(" ".join(args), user.id)
    if pref is None:
        await msg.reply_text(text)
        return
    pref = dataclasses.replace(pref, fallback=current.fallback)
    saved = await _save(ctx, user.id, pref)
    note = "" if saved else "\n(Set for now, but I couldn't save it permanently right now.)"
    await _plain(msg, text + note + scope_note)


async def models_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    ctx = get_ctx(context)
    msg, user = update.effective_message, update.effective_user
    if msg is None or user is None:
        return
    if ctx.ai is None:
        await msg.reply_text("The AI router isn't available right now.")
        return
    from novamind.handlers.user import _pref

    pref = await _pref(ctx, user.id)
    router = ctx.ai
    listing = router.numbered_models(user.id)
    if not listing:
        await msg.reply_text("No free AI models are available right now.")
        return
    lines: List[str] = [f"Free AI models available now ({len(listing)}). Current setting: {describe_pref(ctx, pref)}",
                        "Legend: ✅ ready, ⏳ cooling down, ⚠ not listed by the provider", ""]
    last_provider = None
    for number, spec in enumerate(listing, start=1):
        if spec.provider != last_provider:
            last_provider = spec.provider
            info = PROVIDERS[spec.provider]
            tag = "  [private testing only]" if info.kind == "nonproduction" else ""
            lines.append(f"{info.label}{tag}")
        status = router.tracker.status(spec)
        icon = "✅" if status.ok else "⏳"
        extras = []
        if spec.status == "preview":
            extras.append("preview")
        if not status.ok:
            extras.append(f"{status.reason}, back after {_utc(status.until)}")
        if not router.listed(spec):
            extras.append("⚠ not listed by provider")
        if pref.mode == "model" and pref.model_key == spec.key:
            extras.append("your choice")
        suffix = f" - {'; '.join(extras)}" if extras else ""
        lines.append(f"{number}. {icon} {spec.label} ({spec.model_id}){suffix}")
    lines += ["", "Use /model <number> or /model <provider>:<model-id>. Send /model for all options."]
    await _plain(msg, "\n".join(lines))


def register_model_handlers(application: Any) -> None:
    application.add_handler(CommandHandler("model", model_cmd))
    application.add_handler(CommandHandler("models", models_cmd))
