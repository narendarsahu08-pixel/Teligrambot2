import os
import re
import time
import logging
import requests
import threading
from flask import Flask
from telegram import Update
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO
)
logger = logging.getLogger(__name__)

TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN")
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")

app = Flask(__name__)

@app.route('/')
def home():
    return "Bot is alive!"

def run_flask():
    app.run(host='0.0.0.0', port=int(os.environ.get("PORT", 8080)))


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        'Hello! I am your AI bot. Ask me anything.\n'
        'Use /image <description> to generate an image.'
    )

async def send_long_message(update: Update, text: str) -> None:
    """Telegram has a 4096 character limit per message. Split long replies into chunks."""
    max_len = 4000
    for i in range(0, len(text), max_len):
        chunk = text[i:i + max_len]
        try:
            await update.message.reply_text(chunk, parse_mode="Markdown")
        except Exception:
            # If Markdown parsing fails (unbalanced * or _), fall back to plain text
            await update.message.reply_text(chunk)

def clean_latex(text: str) -> str:
    """Convert common LaTeX math into clean, human-readable Unicode math."""

    # Square roots
    text = re.sub(r'\\sqrt\{([^{}]*)\}', r'√\1', text)
    text = re.sub(r'\\sqrt\s*([A-Za-z0-9]+)', r'√\1', text)

    # Fractions
    text = re.sub(r'\\frac\{([^{}]*)\}\{([^{}]*)\}', r'\1/\2', text)

    # Common LaTeX symbols
    replacements = {
        r'\neq': '≠',
        r'\notin': '∉',
        r'\in': '∈',
        r'\leq': '≤',
        r'\geq': '≥',
        r'\le': '≤',
        r'\ge': '≥',
        r'\times': '×',
        r'\cdot': '·',
        r'\pm': '±',
        r'\rightarrow': '→',
        r'\Rightarrow': '⇒',
        r'\Longrightarrow': '⟹',
        r'\infty': '∞',
        r'\pi': 'π',
        r'\mathbb': '',
        r'\displaystyle': '',
        r'\qquad': '  ',
        r'\quad': ' ',
    }

    for latex, symbol in replacements.items():
        text = text.replace(latex, symbol)

    # Superscripts
    superscripts = str.maketrans(
        "0123456789+-=()n",
        "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿ"
    )

    def convert_power(match):
        value = match.group(1)
        return value.translate(superscripts)

    text = re.sub(r'\^\{([^{}]+)\}', convert_power, text)
    text = re.sub(r'\^([0-9+\-=()n]+)', convert_power, text)

    # Subscripts
    subscripts = str.maketrans(
        "0123456789+-=()",
        "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎"
    )

    def convert_subscript(match):
        value = match.group(1)
        return value.translate(subscripts)

    text = re.sub(r'_\{([^{}]+)\}', convert_subscript, text)
    text = re.sub(r'_([0-9]+)', convert_subscript, text)

    # \text{something} → something
    text = re.sub(r'\\text\{([^{}]*)\}', r'\1', text)

    # Remove LaTeX math delimiters
    text = text.replace(r'\(', '')
    text = text.replace(r'\)', '')
    text = text.replace(r'\[', '')
    text = text.replace(r'\]', '')

    # Remove leftover common LaTeX commands
    text = re.sub(r'\\(?:mathrm|mathbf|mathit|textbf|textit)\{([^{}]*)\}', r'\1', text)

    # Remove Markdown headers
    text = re.sub(r'^#{1,6}\s*', '', text, flags=re.MULTILINE)

    return text.strip()

SYSTEM_PROMPT = (
    "You are a helpful assistant chatting inside Telegram. "
    "Telegram does NOT support LaTeX or Markdown math notation. "
    "Never use \\(, \\), \\[, \\], \\frac, \\sqrt, \\displaystyle, \\tag, "
    "or any other LaTeX commands. "
    "For math, write it in plain text using normal symbols instead, "
    "for example: sqrt(5), p/q, p^2, x^2 + y^2 = z^2. "
    "Do not use markdown headers like ### either. "
    "You may use *bold* and _italic_ for emphasis since Telegram supports those."
)

async def chat(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_message = update.message.text
    try:
        response = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {GROQ_API_KEY}",
                "Content-Type": "application/json"
            },
            json={
                "model": "openai/gpt-oss-120b",
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_message}
                ]
            },
            timeout=60
        )
        data = response.json()
        print(data)
        if "choices" in data:
            reply = data["choices"][0]["message"]["content"]
        else:
            reply = f"Error: {data}"
    except Exception as e:
        reply = f"Something went wrong: {e}"

    reply = clean_latex(reply)
    await send_long_message(update, reply)

async def generate_image(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    prompt = " ".join(context.args)
    if not prompt:
        await update.message.reply_text("Please provide a description. Example: /image a cat riding a bicycle")
        return

    await update.message.reply_text("Generating image, please wait...")
    try:
        encoded_prompt = requests.utils.quote(prompt)
        image_url = f"https://image.pollinations.ai/prompt/{encoded_prompt}"
        img_response = requests.get(image_url, timeout=60)
        if img_response.status_code == 200:
            await update.message.reply_photo(photo=img_response.content, caption=prompt)
        else:
            await update.message.reply_text("Sorry, image generation failed. Try again.")
    except Exception as e:
        await update.message.reply_text(f"Image generation error: {e}")

async def error_handler(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    logger.error(f"Unhandled exception: {context.error}")

def main() -> None:
    threading.Thread(target=run_flask, daemon=True).start()

    while True:
        try:
            logger.info("Starting Telegram bot polling...")
            application = Application.builder().token(TOKEN).build()
            application.add_handler(CommandHandler("start", start))
            application.add_handler(CommandHandler("image", generate_image))
            application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, chat))
            application.add_error_handler(error_handler)
            application.run_polling()
        except Exception as e:
            logger.error(f"Bot crashed with error: {e}. Restarting in 10 seconds...")
            time.sleep(10)

if __name__ == "__main__":
    main()
import os
import re
import requests
import threading
from flask import Flask
from telegram import Update
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes

TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN")
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")

app = Flask(__name__)

@app.route('/')
def home():
    return "Bot is alive!"

def run_flask():
    app.run(host='0.0.0.0', port=int(os.environ.get("PORT", 8080)))

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        'Hello! I am your AI bot. Ask me anything.\n'
        'Use /image <description> to generate an image.'
    )

async def send_long_message(update: Update, text: str) -> None:
    """Telegram has a 4096 character limit per message. Split long replies into chunks."""
    max_len = 4000
    for i in range(0, len(text), max_len):
rror: {e}")

def main() -> None:
    threading.Thread(target=run_flask).start()

    application = Application.builder().token(TOKEN).build()
    application.add_handler(CommandHandler("start", start))
    application.add_handler(CommandHandler("image", generate_image))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, chat))
    application.run_polling()

if __name__ == "__main__":
    main()
