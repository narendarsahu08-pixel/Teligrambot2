# NovaMind AI: Deployment Guide (Phase 2 + live web search)

Telegram bot on **Render (free)** with **Groq** for AI, **Turso** for persistent storage and **Tavily** for live web search.
Entry point: `python bot.py`.

---

## 1. What you need

| Item | Where | Cost |
|---|---|---|
| Telegram bot token | @BotFather → `/mybots` → your bot → API Token | free |
| Groq API key | console.groq.com → API Keys | free tier (rate limits apply) |
| Turso database | turso.tech (sign in with GitHub) | free plan, **no card** |
| Tavily API key (live web search) | app.tavily.com | free plan: 1,000 credits/month, **no card** (verified Nov 2026) |
| Your Telegram user ID | message @userinfobot | free |
| GitHub repo + Render account | github.com / render.com | free |

Free tiers have limits and can change. Check each provider's current limits. Do not add a payment method to Turso or Render if you want to stay free.

---

## 2. Turso setup (works from a phone browser)

1. Sign up at **turso.tech** with GitHub.
2. Create a database (any name, e.g. `novamind`). Choose a region close to Render's Ohio region (US East).
3. Open the database page and copy its URL. It looks like `libsql://novamind-yourname.turso.io`.
4. Create a **database token** (read/write, no expiry) from the same page and copy it.
5. Keep both values private. Put them **only** in Render's Environment settings (next section). Never commit them to GitHub or paste them into chats.

The bot creates its own tables on first start. You do not need to run any SQL.

---

## 2b. Live web search setup (Tavily)

Why Tavily: it is a search API built for AI apps, with a free plan of 1,000 API credits per month and no credit card. A basic search costs 1 credit, so the free plan is roughly 1,000 searches a month. Brave replaced its free plan with $5 monthly credits and asks for a card, so it was not chosen. Free tiers change; check tavily.com/pricing.

1. Sign up at **app.tavily.com** (no card needed).
2. Copy your API key. It starts with `tvly-`.
3. Add it in Render as `TAVILY_API_KEY` (never in GitHub or chat).
4. Redeploy. The log should say `Live web search enabled (Tavily, monthly budget 900 credits).`

Without `TAVILY_API_KEY` the bot works exactly as before (no web search).

How it works for users:
* They just ask naturally: "India vs Australia score today", "weather in Pune", "latest iPhone price", "aaj ka news".
* Each message first goes to a small, fast Groq model (`SEARCH_ROUTER_MODEL`) that decides whether live information is needed and rewrites follow-ups into standalone queries. Keyword rules back this up if that model is unavailable.
* If a search is needed, the bot searches the live web, then answers **only from the results it found**, citing `[1]`, `[2]`. A second message lists the **clickable source links**, built by the bot from the real results (the AI cannot add links; any link it invents is deleted).
* Follow-ups ("and who is batting?") reuse the earlier results for 15 minutes, or run a fresh search if needed.
* `/search <question>` forces a live search.
* If the search fails, or finds nothing, the bot says so plainly and does **not** answer a live question from memory.

Protection for the free quota (all configurable): identical queries are cached for 10 minutes; at most `SEARCH_USER_DAILY_LIMIT` (default 20) live searches per user per day; and a monthly cap `SEARCH_MONTHLY_BUDGET` (default 900 credits, kept under the 1,000 free credits) stored in the database so restarts do not reset it. When the cap is reached the bot says search is paused.

---

## 3. Environment variables (Render → your service → Environment)

| Variable | Required | Example / meaning |
|---|---|---|
| `TELEGRAM_BOT_TOKEN` | **yes** | token from @BotFather |
| `GROQ_API_KEY` | **yes** | key from console.groq.com |
| `TURSO_DATABASE_URL` | recommended | `libsql://novamind-yourname.turso.io` |
| `TURSO_AUTH_TOKEN` | recommended | the Turso database token |
| `ADMIN_ID` | recommended | your numeric Telegram ID. Enables admin commands and backups |
| `TAVILY_API_KEY` | for web search | Tavily key (`tvly-...`). Leave unset to disable web search |
| `SEARCH_ENABLED` | optional | `true` (default) or `false` to switch web search off without removing the key |
| `SEARCH_MAX_RESULTS` | optional | results per search, default `5`, max `10` |
| `SEARCH_MONTHLY_BUDGET` | optional | max Tavily credits per month, default `900`; `0` = no local cap |
| `SEARCH_USER_DAILY_LIMIT` | optional | live searches per user per day, default `20`; `0` = unlimited |
| `SEARCH_ROUTER_MODEL` | optional | Groq model that decides when to search, default `openai/gpt-oss-20b` |
| `GROQ_MODEL` | optional | default `openai/gpt-oss-120b` |
| `BACKUP_INTERVAL_HOURS` | optional | default `24`; `0` disables automatic backups |
| `RETENTION_DAYS` | optional | default `30`; deletes stored messages older than this; `0` keeps them |
| `LOG_LEVEL` | optional | `DEBUG`, `INFO` (default), `WARNING`, `ERROR` |
| `SQLITE_PATH` | optional | local fallback file, default `novamind.db` |
| `PYTHON_VERSION` | optional | e.g. `3.12.8` to pin Render's Python version |
| `RENDER_EXTERNAL_URL` | automatic | Render sets it; used for self-ping |
| `PORT` | automatic | Render sets it |

If the two Turso variables are missing, the bot **still runs** using a local SQLite file, but that file is wiped on every Render restart. The startup log and `/health` tell you when this is the case.

---

## 4. Put the code on GitHub

Replace the files in your repository with this project. The final layout:

```
bot.py
requirements.txt
DEPLOY.md
novamind/
  __init__.py  config.py  logging_setup.py  web.py
  ai/        __init__.py  groq.py  text.py
  search/    __init__.py  tavily.py  router.py  answer.py  service.py
  db/        __init__.py  client.py  migrations.py  repo.py  backup.py
  handlers/  __init__.py  user.py  admin.py
tests/       (optional on the server, but keep it in the repo)
```

* **On a computer:** unzip, then drag the contents into the GitHub repo page ("Add file → Upload files"), commit.
* **On a phone:** in the GitHub web page choose "Add file → Create new file". Type the path with slashes (for example `novamind/db/client.py`). GitHub creates the folders. Paste the file's contents and commit. Repeat for each file.
* Do not commit `.env` files or any secret.

---

## 5. Render settings

* **Service type:** Web Service (free instance)
* **Runtime:** Python 3
* **Build command:** `pip install -r requirements.txt`
* **Start command:** `python bot.py`
* **Environment:** the variables above
* **Health check path (optional):** `/health`

Then press **Manual Deploy → Deploy latest commit**.

### Keep it awake (free plan)

Render's free web services sleep after about 15 minutes without **inbound** web traffic, and a sleeping service cannot answer Telegram messages. Two layers keep it awake:

1. The bot pings its own public URL every 10 minutes (log line `Self-ping OK`).
2. Also keep **UptimeRobot** (free): HTTP(s) monitor on `https://<your-service>.onrender.com/health`, every 5 minutes.

Neither is a guarantee. Render free instances can still restart, which is why persistent storage and backups exist.

---

## 6. First start: what the logs should say

Render → your service → **Logs**:

```
Using Turso database at <your-db>.turso.io
Database connected (turso), schema v1.
Live web search enabled (Tavily, monthly budget 900 credits).
Bot online as @Pinkuuh1_bot
All configured models are available on Groq.
```

* `Live web search is disabled.` means `TAVILY_API_KEY` is missing or `SEARCH_ENABLED` is false.
* `Using LOCAL SQLite file ...` means the Turso variables are missing or invalid.
* `Database NOT ready at startup` means Turso is unreachable or the token is wrong. The bot keeps running and retries.
* `These models are NOT in Groq's current model list` means update `GROQ_MODEL`, or the `MODELS` list in `novamind/ai/groq.py`.

---

## 7. Testing checklist

### Automated (run on a computer or any machine with Python 3.10+)
```
pip install -r requirements.txt
python -m unittest discover -s tests -t . -v
```
Covers the database layer, migrations, user isolation, retries and circuit breaker, Turso request/response handling (with a fake transport), log redaction, backups, text utilities and handler logic. Tests that need `python-telegram-bot` are skipped if it is not installed.

### Live checks (in Telegram)
Normal user:
- [ ] `/start` shows the welcome and command list
- [ ] Send a normal message and get a reply
- [ ] Send a follow-up that depends on the first one (e.g. "explain that shorter") to confirm memory
- [ ] `/model` lists models; `/model fast` switches; the next reply still works
- [ ] `/image a red bicycle` returns a picture (a second one within 15 s is refused)
- [ ] `/reset`, then ask "what did I just ask?" to confirm memory is cleared
- [ ] Send 3 messages quickly and get the "slow down" notice
- [ ] In a group: ignored unless you @mention the bot or reply to it
- [ ] `/stats`, `/health`, `/backup`, `/restore` do **nothing** for non-admin accounts

Live web search (needs `TAVILY_API_KEY`):
- [ ] Ask "What is today's weather in Delhi?". You get an answer with `[1]` style citations and a second message **Sources** with tappable links
- [ ] Tap a source link and check that it really supports the answer
- [ ] Ask a follow-up ("and tomorrow?" or "what about Mumbai?") and get a sensible answer. Reusing sources shows "earlier search" on the sources message
- [ ] Ask "latest news" in Hinglish ("aaj ki taaza khabar") and get results
- [ ] Ask something timeless ("explain photosynthesis"): answered normally, **no** Sources message
- [ ] `/search capital of Australia` forces a search; `/search` alone shows usage
- [ ] `/health` (admin) shows "Web search: on (Tavily), credits this month N/900"
- [ ] Failure behaviour: set `TAVILY_API_KEY` to a wrong value and redeploy, then ask for today's news. The bot must say it **couldn't search the web** and must NOT invent an answer. Restore the real key afterwards

Persistence (the important new part):
- [ ] Chat a few messages, then Render → **Manual Deploy → Restart**. After it is back, a follow-up question still has context.
- [ ] `/model fast`, restart, `/model` still shows `fast`

Admin (your account, in a private chat with the bot):
- [ ] `/health`: storage is `turso`, "Database reachable now: yes"
- [ ] `/stats`: counts look right
- [ ] `/backup` sends a `.json.gz` file
- [ ] Reply to that file with `/restore`. You get a warning with **Yes / Cancel** buttons. Tap **Cancel** first and confirm nothing changes.
- [ ] Admin commands sent from a group are ignored

Failure behaviour:
- [ ] In Render, temporarily set `TURSO_AUTH_TOKEN` to a wrong value and redeploy. The bot should still answer messages (memory only), `/health` should report the problem, and the logs must not show any token. Restore the right value afterwards.

---

## 8. Backups and restore

* **Automatic:** every `BACKUP_INTERVAL_HOURS` (default 24) the bot sends a `.json.gz` file to your private chat with the bot. The time of the last backup is stored in the database, so restarts do not reset the schedule. You must have started the bot at least once (`/start`) so it can message you.
* **Manual:** `/backup`.
* **Restore:** reply to a backup file with `/restore`, then confirm. This **replaces all stored data** in one transaction. If anything is wrong with the file, nothing is changed. The confirmation expires after 5 minutes and works once.
* Turso also offers its own point-in-time restore on the free plan (short window). Check its dashboard.
* Backup files contain stored conversations. Keep them private. They are only ever sent to the admin's private chat.

---

## 9. Privacy and data handling

* Stored: Telegram user IDs, the last 12 messages per chat (for context), the chosen model, and anonymous counters (including a monthly web-search credit count). Names and usernames are not stored.
* Third parties: Groq receives your messages and conversation context to write replies. When web search runs, a rewritten search query (derived from the user's message) is sent to Tavily; search results come back and are shown to the user. Do not use the bot for secrets.
* `/reset` deletes a chat's stored messages. Messages older than `RETENTION_DAYS` are deleted automatically.
* Logs never contain tokens or API keys (redacted at the logging layer), and the bot does not log message text.
* Group chats share one history per group (the group's chat ID is the isolation key). Private chats are isolated per user.

---

## 10. Troubleshooting

| Symptom | Likely cause and fix |
|---|---|
| Bot never replies, no new logs | Service is asleep or crashed. Open `https://<service>.onrender.com/`, check the UptimeRobot monitor, check Render status and Logs. |
| `TELEGRAM_BOT_TOKEN is not set` | Add it in Render → Environment, then redeploy. |
| `Conflict: terminated by other getUpdates request` | The same bot token is running somewhere else (old service, your PC). Stop the other instance. |
| `Unauthorized` / `InvalidToken` | Token revoked or wrong. Get a new one from @BotFather and update Render. |
| `Using LOCAL SQLite file...` | `TURSO_DATABASE_URL` / `TURSO_AUTH_TOKEN` missing or one of them invalid. Data will not persist until fixed. |
| `Turso rejected the credentials (HTTP 401)` | Token wrong or expired. Create a new database token and update Render. |
| `Database temporarily unavailable` | Circuit breaker: Turso failed several times in a row. It retries automatically after about 30 s. Check turso.tech status. |
| Replies say "selected model isn't available" | Groq retired the model. Send `/model`, or change `GROQ_MODEL`. |
| Replies say "Too many requests" | Groq free-tier rate limit. Wait a little. |
| "I couldn't search the web: ... service is not responding" | Tavily unreachable or erroring. Retry later; check status.tavily.com. |
| "free web-search quota ... used up" | Tavily returned a plan-limit error. Wait for the monthly reset or upgrade. |
| "Live web search is paused because this month's free search quota is used up" | The local `SEARCH_MONTHLY_BUDGET` cap was hit. Raise it (stay under your real Tavily credits) or wait for next month. |
| Search never triggers | `TAVILY_API_KEY` missing, `SEARCH_ENABLED=false`, or the message was too short, too long (over 500 characters) or small talk. Use `/search`. |
| Search triggers too often | Lower `SEARCH_USER_DAILY_LIMIT`, or set `SEARCH_ENABLED=false`. |
| Logs: `Tavily rejected the API key (HTTP 401)` | Wrong or revoked key. Create a new one at app.tavily.com and update Render. |
| `/image` fails | The free image service is slow or down. The bot retries once; try again later. |
| `ModuleNotFoundError: httpx` (or telegram, flask) | Build did not install requirements. Check the build command and `requirements.txt`. |
| `no current event loop` on startup | Very new Python version. Set env var `PYTHON_VERSION` to `3.12.8` and redeploy. |
| Backups not arriving | `ADMIN_ID` missing or wrong, or you never pressed `/start` in a private chat with the bot. |
| `This backup was made by a newer bot version` | Deploy the newer bot code before restoring. |
| `/restore` says expired | Reply to the file with `/restore` again and confirm within 5 minutes. |

---

## 11. Known limits (honest list)

* Render free can restart or sleep at any time. Conversations in progress survive (stored in Turso), but a message sent while the service is asleep is answered only after it wakes (Telegram holds undelivered updates for a limited time).
* Writes happen in the background after a reply. If the database is down at that moment, that single exchange stays in RAM only and is lost on restart.
* Backups are not a single database snapshot (tables are read one after another). That is fine for this data, and restore is atomic.
* Restore is capped at 50,000 rows and 15 MB.
* Web search answers are only as good as the pages found. The bot cites its sources so you can check them. Live scores or prices may lag the real world by minutes, and the answer states the time of the search.
* Every normal message now costs one extra small Groq call (the "should I search?" check). If you hit Groq's free-tier limits, set `SEARCH_ENABLED=false`.
* The previous-search context for follow-ups is kept in RAM for 15 minutes and is lost on restart. Normal conversation memory (the last 12 messages) still persists.
* The monthly credit counter is a local estimate of your Tavily usage. Your Tavily dashboard is the source of truth.
* Free-tier quotas (Groq, Turso, Render, Pollinations) can change; none are unlimited.
