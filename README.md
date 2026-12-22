# NovaMind AI — Telegram Multi-Provider Free AI Bot (v2.5.0)

NovaMind AI is a Python Telegram assistant (`python bot.py`) built around a strict **free-only** multi-provider AI router, live Tavily web search with citation grounding, persistent Turso/SQLite memory, and automated encrypted/compressed Telegram backups.

## Key Features

- **10 Free AI Providers (Strict Free-Only Policy)**:
  - **Production / Standard**: Groq, Google Gemini, OpenRouter (`:free` live-discovered), Cloudflare Workers AI, FreeModel.in (live-discovered), Mistral AI (Free mode), SambaNova Cloud (Free tier), and Z.ai (GLM Flash).
  - **Private Admin-Only Testing** (`AI_ALLOW_NONPRODUCTION=true` + `ADMIN_ID`): Cohere (trial key) and NVIDIA NIM (API catalog).
  - `AI_FREE_ONLY=true` and `AI_ALLOW_PAID=false` are locked in configuration; every outbound request passes `FreePolicy.check()` immediately before calling a provider. Paid models are never used, even during fallback.
- **Intelligent Model Router & Fallback**:
  - Automatic request classification (`chat`, `code`, `reasoning`, `quick`, `long`), quota/headroom-aware ranking, per-user `/model` choices (`smart`, `default`, `fast`, `<provider>`, `<number>`, `<provider>:<model-id>`), and `/model fallback on|off|status`.
  - Sequential fallback on temporary errors (rate limits, timeouts, 5xx, model unavailability) with persistent cooldowns; never falls back on invalid credentials, invalid requests, or safety blocks.
- **Live Web Search**: Tavily integration (`/search` and automatic detection for current news, sports, weather, prices, etc.) with LLM routing, keyword fallback, URL/citation verification, and monthly/daily credit caps.
- **Telegram Chat & Utilities**: Conversation memory (`/reset`), group `@mention`/reply support, `/image` (automatic prompt improvement, Cloudflare FLUX.2 klein, then FLUX schnell, then Pollinations, daily per-user limit), LaTeX-to-Unicode cleanup, identity normalization, and admin commands (`/stats`, `/health`, `/providers`, `/backup`, `/restore`).
- **Storage**: Turso Cloud (`libsql://` / Hrana over HTTP) with circuit breaker and retries, plus local SQLite fallback (`novamind.db`).

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# Add TELEGRAM_BOT_TOKEN and at least one free provider key (e.g. GROQ_API_KEY, GEMINI_API_KEY, OPENROUTER_API_KEY, FREEMODEL_API_KEY)
set -a; source .env; set +a

# Run unit tests (mocked providers)
python -m unittest discover -s tests -t .

# Optional: send one tiny 20-token live check to configured providers
python tools/live_check.py --dry-run
python tools/live_check.py

# Start the bot
python bot.py
```

## Documentation

- [PROVIDERS.md](PROVIDERS.md) — Verified free-tier provider catalog, limits, billing protections, and denied/excluded models.
- [DEPLOY.md](DEPLOY.md) — Render & Termux setup, environment variables, Turso/Tavily configuration, backups, and troubleshooting.
- [.env.example](.env.example) — Complete commented environment template.
