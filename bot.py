import os
import re
import time
import random
import asyncio
import logging
import threading
from collections import OrderedDict
from urllib.parse import quote

import requests
from flask import Flask
from telegram import Update, BotCommand
from telegram.constants import ChatAction
from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    filters,
    ContextTypes,
)

# ----------------------------------------------------------------------------
# Logging
# ----------------------------------------------------------------------------
logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

# ----------------------------------------------------------------------------
# Config (set these in Render -> Environment)
# ----------------------------------------------------------------------------
TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN")
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
DEFAULT_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
ADMIN_ID = os.environ.get("ADMIN_ID")  # optional: your Telegram numeric user id
SELF_URL = os.environ.get("RENDER_EXTERNAL_URL")  # Render sets this automatically

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

MODELS = {
    "smart": "openai/gpt-oss-120b",  # best quality
    "fast": "openai/gpt-oss-20b",    # faster, lighter
}

HISTORY_LIMIT = 12   # messages remembered per chat (6 questions + 6 answers)
MAX_CHATS = 500      # max chats kept in memory
CHAT_COOLDOWN = 2    # seconds between messages per user
IMAGE_COOLDOWN = 15  # seconds between /image per user

# ----------------------------------------------------------------------------
# In-memory state (resets when Render restarts / sleeps the service)
# ----------------------------------------------------------------------------
histories: "OrderedDict[int, list]" = OrderedDict()
chat_models: dict = {}
last_used: dict = {}
stats = {"messages": 0, "images": 0, "users": set(), "started": time.time()}


def get_history(chat_id: int) -> list:
    if chat_id in histories:
        histories.move_to_end(chat_id)
    else:
        histories[chat_id] = []
        if len(histories) > MAX_CHATS:
            old_id, _ = histories.popitem(last=False)
            chat_models.pop(old_id, None)
    return histories[chat_id]


def too_fast(user_id: int, key: str, seconds: float) -> bool:
    now = time.monotonic()
    if len(last_used) > 5000:
        last_used.clear()
    k = (user_id, key)
    if now - last_used.get(k, 0) < seconds:
        return True
    last_used[k] = now
    return False


# ----------------------------------------------------------------------------
# Flask keep-alive server (for Render free web service + UptimeRobot)
# ----------------------------------------------------------------------------
app = Flask(__name__)


@app.route("/")
def home():
    return "Bot is alive!"


@app.route("/health")
def health():
    return "ok"


def run_flask():
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8080)))


def self_ping_loop():
    """Pings our own public URL every 10 min so Render doesn't put us to sleep.
    (Works together with UptimeRobot - keep both.)"""
    if not SELF_URL:
        logger.info("RENDER_EXTERNAL_URL not set - self-ping disabled.")
        return
    time.sleep(60)
    while True:
        try:
            r = requests.get(SELF_URL.rstrip("/") + "/health", timeout=30)
            logger.info(f"Self-ping OK ({r.status_code})")
        except Exception as e:
            logger.warning(f"Self-ping failed: {e}")
        time.sleep(600)


# ----------------------------------------------------------------------------
# Text helpers
# ----------------------------------------------------------------------------
def clean_latex(text: str) -> str:
    """Convert common LaTeX math into clean, human-readable Unicode math."""

    # Square roots
    text = re.sub(r"\\sqrt\{([^{}]*)\}", r"√\1", text)
    text = re.sub(r"\\sqrt\s*([A-Za-z0-9]+)", r"√\1", text)

    # Fractions
    text = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"\1/\2", text)

    # Common LaTeX symbols (lookahead stops "\in" from eating "\infty" etc.)
    replacements = {
        r"\neq": "≠",
        r"\notin": "∉",
        r"\in": "∈",
        r"\leq": "≤",
        r"\geq": "≥",
        r"\le": "≤",
        r"\ge": "≥",
        r"\times": "×",
        r"\cdot": "·",
        r"\pm": "±",
        r"\rightarrow": "→",
        r"\Rightarrow": "⇒",
        r"\Longrightarrow": "⟹",
        r"\infty": "∞",
        r"\pi": "π",
        r"\mathbb": "",
        r"\displaystyle": "",
        r"\qquad": "  ",
        r"\quad": " ",
    }
    for latex, symbol in replacements.items():
        text = re.sub(re.escape(latex) + r"(?![A-Za-z])", symbol, text)

    # Superscripts
    superscripts = str.maketrans("0123456789+-=()n", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿ")
    text = re.sub(r"\^\{([^{}]+)\}", lambda m: m.group(1).translate(superscripts), text)
    text = re.sub(r"\^([0-9+\-=()n]+)", lambda m: m.group(1).translate(superscripts), text)

    # Subscripts
    subscripts = str.maketrans("0123456789+-=()", "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎")
    text = re.sub(r"_\{([^{}]+)\}", lambda m: m.group(1).translate(subscripts), text)
    text = re.sub(r"_([0-9]+)", lambda m: m.group(1).translate(subscripts), text)

    # \text{something} -> something
    text = re.sub(r"\\text\{([^{}]*)\}", r"\1", text)

    # Remove LaTeX math delimiters
    for d in (r"\(", r"\)", r"\[", r"\]"):
        text = text.replace(d, "")

    # Remove leftover common LaTeX commands
    text = re.sub(r"\\(?:mathrm|mathbf|mathit|textbf|textit)\{([^{}]*)\}", r"\1", text)

    # Remove Markdown headers
    text = re.sub(r"^#{1,6}\s*", "", text, flags=re.MULTILINE)

    return text.strip()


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

IDENTITY_Q = re.compile(
    r"(who are you|who made you|who created you|who built you|your name|"
    r"which model|what model|which company|are you (chat)?gpt|"
    r"tum kaun|aap kaun|tu kaun|tumhara naam|tera naam|aapka naam|"
    r"kisne banaya|kisne banaaya|tumhe kisne|tujhe kisne)",
    re.IGNORECASE,
)


def fix_identity(text: str) -> str:
    """Safety net: the underlying model sometimes claims to be ChatGPT/OpenAI.
    Only applied when the user actually asked about the bot's identity."""
    replacements = [
        (r"\bChatGPT\b", "NovaMind AI"),
        (r"\bGPT-4\b", "NovaMind AI"),
        (r"\bGPT\b", "NovaMind AI"),
        (r"\bOpenAI\b", "Naren"),
    ]
    for pattern, repl in replacements:
        text = re.sub(pattern, repl, text, flags=re.IGNORECASE)
    return text


async def send_long_message(update: Update, text: str) -> None:
    """Telegram limit is 4096 chars per message. Split long replies."""
    msg = update.message
    if not text:
        text = "(empty reply)"
    max_len = 4000
    for i in range(0, len(text), max_len):
        chunk = text[i:i + max_len]
        try:
            await msg.reply_text(chunk, parse_mode="Markdown")
        except Exception:
            # Markdown failed (unbalanced * or _) -> plain text
            await msg.reply_text(chunk)


async def keep_typing(chat, action, stop: asyncio.Event) -> None:
    """Keeps the 'typing...' indicator alive while we wait for the API."""
    while not stop.is_set():
        try:
            await chat.send_action(action)
        except Exception:
            pass
        try:
            await asyncio.wait_for(stop.wait(), timeout=4)
        except asyncio.TimeoutError:
            pass


# ----------------------------------------------------------------------------
# API calls (blocking - always run with asyncio.to_thread)
# ----------------------------------------------------------------------------
def ask_groq(model: str, messages: list):
    try:
        resp = requests.post(
            GROQ_URL,
            headers={
                "Authorization": f"Bearer {GROQ_API_KEY}",
                "Content-Type": "application/json",
            },
            json={"model": model, "messages": messages},
            timeout=60,
        )
    except requests.RequestException as e:
        logger.error(f"Groq request failed: {e}")
        return None, "Network problem while contacting the AI. Please try again."

    if resp.status_code == 429:
        return None, "Too many requests right now. Thoda ruk ke try karo."

    try:
        data = resp.json()
    except ValueError:
        logger.error(f"Groq returned non-JSON (HTTP {resp.status_code})")
        return None, f"AI service error (HTTP {resp.status_code})."

    choices = data.get("choices")
    if choices:
        content = choices[0].get("message", {}).get("content") or ""
        return content, None

    err = data.get("error")
    err_msg = err.get("message") if isinstance(err, dict) else str(data)
    logger.error(f"Groq error: {err_msg}")
    return None, f"AI error: {err_msg}"


def fetch_image(prompt: str):
    seed = random.randint(1, 1_000_000)
    url = (
        f"https://image.pollinations.ai/prompt/{quote(prompt)}"
        f"?width=1024&height=1024&nologo=true&seed={seed}"
    )
    last_err = "unknown error"
    for _ in range(2):
        try:
            r = requests.get(url, timeout=90)
            ctype = r.headers.get("content-type", "")
            if r.status_code == 200 and ctype.startswith("image"):
                return r.content, None
            last_err = f"HTTP {r.status_code}"
        except requests.RequestException as e:
            last_err = str(e)
        time.sleep(2)
    return None, last_err


# ----------------------------------------------------------------------------
# Command handlers
# ----------------------------------------------------------------------------
HELP_TEXT = (
    "NovaMind AI - commands:\n\n"
    "/image <description> - generate an image\n"
    "/reset - clear my memory of this chat\n"
    "/model - see or change the AI model\n"
    "/help - show this message\n\n"
    "Just send any message to chat with me. "
    "In groups, mention me or reply to my message."
)


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user = update.effective_user
    stats["users"].add(user.id)
    name = user.first_name or "there"
    await update.message.reply_text(
        f"Hello {name}! I am NovaMind AI. Ask me anything.\n\n" + HELP_TEXT
    )


async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(HELP_TEXT)


async def reset_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    histories.pop(update.effective_chat.id, None)
    await update.message.reply_text("Memory cleared. Fresh start!")


async def model_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    chat_id = update.effective_chat.id
    current = chat_models.get(chat_id, DEFAULT_MODEL)
    if not context.args:
        lines = ["Available models:"]
        lines += [f"/model {k} - {v}" for k, v in MODELS.items()]
        lines.append(f"\nCurrent: {current}")
        await update.message.reply_text("\n".join(lines))
        return
    key = context.args[0].lower()
    if key not in MODELS:
        await update.message.reply_text("Unknown model. Send /model to see the list.")
        return
    chat_models[chat_id] = MODELS[key]
    await update.message.reply_text(f"Model changed to {MODELS[key]}")


async def stats_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not ADMIN_ID or str(update.effective_user.id) != str(ADMIN_ID):
        return
    up = int(time.time() - stats["started"])
    h, rem = divmod(up, 3600)
    m, _ = divmod(rem, 60)
    await update.message.reply_text(
        f"Uptime: {h}h {m}m\n"
        f"Users since start: {len(stats['users'])}\n"
        f"Messages: {stats['messages']}\n"
        f"Images: {stats['images']}\n"
        f"Chats in memory: {len(histories)}"
    )


async def chat(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    msg = update.message
    if not msg or not msg.text:
        return

    text = msg.text

    # In groups: only answer when mentioned or when someone replies to the bot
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

    text = text[:4000]
    user_id = update.effective_user.id
    chat_id = update.effective_chat.id
    stats["users"].add(user_id)

    if too_fast(user_id, "chat", CHAT_COOLDOWN):
        await msg.reply_text("Thoda slow, ek ek karke bhejo.")
        return

    history = get_history(chat_id)
    model = chat_models.get(chat_id, DEFAULT_MODEL)
    messages = (
        [{"role": "system", "content": SYSTEM_PROMPT}]
        + history
        + [{"role": "user", "content": text}]
    )

    stop = asyncio.Event()
    typing_task = asyncio.create_task(keep_typing(msg.chat, ChatAction.TYPING, stop))
    try:
        reply, err = await asyncio.to_thread(ask_groq, model, messages)
    finally:
        stop.set()
        await typing_task

    if err:
        await msg.reply_text(err)
        return

    stats["messages"] += 1

    # Remember this exchange (raw model text, before cosmetic fixes)
    history.append({"role": "user", "content": text})
    history.append({"role": "assistant", "content": reply})
    del history[:-HISTORY_LIMIT]

    if IDENTITY_Q.search(text):
        reply = fix_identity(reply)
    reply = clean_latex(reply)
    await send_long_message(update, reply)


async def generate_image(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    msg = update.message
    if not msg:
        return

    prompt = " ".join(context.args).strip()
    if not prompt:
        await msg.reply_text(
            "Please provide a description. Example: /image a cat riding a bicycle"
        )
        return

    if too_fast(update.effective_user.id, "image", IMAGE_COOLDOWN):
        await msg.reply_text("Ek image ke baad thoda ruko, phir dobara try karo.")
        return

    status = await msg.reply_text("Generating image, please wait...")
    stop = asyncio.Event()
    action_task = asyncio.create_task(
        keep_typing(msg.chat, ChatAction.UPLOAD_PHOTO, stop)
    )
    try:
        image_bytes, err = await asyncio.to_thread(fetch_image, prompt)
    finally:
        stop.set()
        await action_task

    if err or not image_bytes:
        logger.error(f"Image generation failed: {err}")
        await status.edit_text("Sorry, image generation failed. Try again in a minute.")
        return

    try:
        await msg.reply_photo(photo=image_bytes, caption=prompt[:1000])
        stats["images"] += 1
        await status.delete()
    except Exception as e:
        logger.error(f"Sending image failed: {e}")
        await status.edit_text(f"Could not send the image: {e}")


async def error_handler(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    logger.error(f"Unhandled exception: {context.error}")


async def post_init(application: Application) -> None:
    await application.bot.set_my_commands(
        [
            BotCommand("start", "Start the bot"),
            BotCommand("image", "Generate an image: /image <description>"),
            BotCommand("reset", "Clear chat memory"),
            BotCommand("model", "Change AI model"),
            BotCommand("help", "Show help"),
        ]
    )
    me = await application.bot.get_me()
    logger.info(f"Bot online as @{me.username}")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main() -> None:
    if not TOKEN:
        logger.error("TELEGRAM_BOT_TOKEN is not set in Environment variables. Exiting.")
        raise SystemExit(1)
    if not GROQ_API_KEY:
        logger.warning("GROQ_API_KEY is not set - AI replies will fail.")

    threading.Thread(target=run_flask, daemon=True).start()
    threading.Thread(target=self_ping_loop, daemon=True).start()

    while True:
        try:
            # Fresh event loop per attempt avoids "Event loop is closed" on restart
            asyncio.set_event_loop(asyncio.new_event_loop())

            logger.info("Starting Telegram bot polling...")
            application = Application.builder().token(TOKEN).post_init(post_init).build()
            application.add_handler(CommandHandler("start", start))
            application.add_handler(CommandHandler("help", help_cmd))
            application.add_handler(CommandHandler("reset", reset_cmd))
            application.add_handler(CommandHandler("model", model_cmd))
            application.add_handler(CommandHandler("stats", stats_cmd))
            application.add_handler(CommandHandler(["image", "imagine"], generate_image))
            application.add_handler(
                MessageHandler(filters.TEXT & ~filters.COMMAND, chat)
            )
            application.add_error_handler(error_handler)
            application.run_polling()

            logger.info("Polling stopped cleanly. Exiting.")
            break
        except Exception as e:
            logger.error(f"Bot crashed with error: {e}. Restarting in 10 seconds...")
            time.sleep(10)


if __name__ == "__main__":
    main()
