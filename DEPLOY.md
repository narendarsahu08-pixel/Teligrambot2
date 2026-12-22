# NovaMind AI v2.3.2: Deployment Guide (free multi-provider AI + live web search)

Telegram bot on **Render (free)**. AI answers come from up to **ten free AI providers** (Groq, Google Gemini, OpenRouter free models, FreeModel.in free models, Mistral, Cloudflare Workers AI, SambaNova, Z.ai, and the private-testing-only Cohere and NVIDIA). **Turso** gives persistent storage and **Tavily** gives live web search. The exact free model IDs, limits and sources are in **PROVIDERS.md**.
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

## 2c. Free multi-provider AI (v2.3)

**You only need ONE provider key.** Each extra provider adds free capacity and a fallback when another is rate-limited. Never call anything paid: the bot only uses the verified free models in PROVIDERS.md.

How requests are routed:
* Users who never used `/model` get **exactly the old behaviour**: Groq with `GROQ_MODEL` first. If Groq is limited or down, another free provider answers and the reply says so ("Note: answered by ...").
* `/model smart` = automatic: the bot classifies each question (code, reasoning, long, quick, chat) and picks the best available free model, spreading load so no provider runs dry.
* `/model fast` = Groq `openai/gpt-oss-20b`, unchanged. `/model <provider>`, `/model <number>`, `/model provider:model-id` pick a provider or a specific model. `/model fallback off` means "tell me instead of switching". `/models` lists everything available now with live status.
* **Fallback order** (when fallback is ON): your choice first, then **Groq -> Google Gemini -> OpenRouter -> Cloudflare Workers AI -> FreeModel.in**, then Mistral, SambaNova and Z.ai (NVIDIA and Cohere only ever for the admin, and only when enabled). Unconfigured providers, providers without a key and providers whose quota is used up are skipped. Inside each provider the router picks the best model for the question. Other providers are tried before a second model of the same provider.
* **Fallback happens for:** a rate limit, a timeout, a server error, a temporarily unavailable or removed model, and an exhausted daily/monthly quota. **Fallback never happens for:** invalid or rejected API credentials (a configuration problem: the user gets a clear message and the bot owner sees it in `/providers` and the logs), invalid or unsupported requests, and prompts blocked by a provider's safety filter. A request never goes to the same model twice and is limited to `AI_MAX_ATTEMPTS` (default 4).
* `/model fallback on`, `/model fallback off` and `/model fallback status` control it per user (saved in the database, kept across restarts). Status shows the order, who is cooling down, and the last request's chain (provider:model and a safe outcome word, no keys or message text). When another model answers, the reply says which one and why.
* Requests go to **one model at a time** (never to several providers at once). A rate-limited provider, a used-up daily or monthly quota, a removed model or a provider outage is skipped until its reset time. The usage counters and blocks are stored in the database, so a restart does not forget them.
* Preferences are stored **per Telegram user ID**. In a group each member has their own choice; the group's conversation history stays shared per group, as before.

Where to get each free key (do these only for providers you want):
1. **Groq**: console.groq.com, API Keys. Stay on the Free plan.
2. **Google Gemini**: aistudio.google.com, Get API key. Pick a project **without billing**.
3. **OpenRouter**: openrouter.ai, Keys. Do not buy credits. In the key's settings set a **$0 credit limit**.
4. **Mistral**: console.mistral.ai, API keys, Free mode. Never add a payment method.
5. **Cloudflare**: dash.cloudflare.com, Workers AI. Create an API token with the "Workers AI" permission and copy your Account ID. Stay on the Workers Free plan.
6. **SambaNova**: cloud.sambanova.ai, API keys. **Do not link a payment method** (it moves you to the paid tier).
7. **Z.ai**: z.ai API keys. Do not top up the balance.
8. **Cohere / NVIDIA** (private testing only): see the rules below.

### Exact Render configuration for this release
Nothing about the service itself changes: **Build command** `pip install -r requirements.txt`, **Start command** `python bot.py`, health path `/health`, Python version as before. Only environment variables are added, and each one is optional:
1. Render -> your service -> **Environment** -> **Add Environment Variable**.
2. Add the keys for the providers you want: `GEMINI_API_KEY`, `OPENROUTER_API_KEY`, `CLOUDFLARE_ACCOUNT_ID` **and** `CLOUDFLARE_API_TOKEN`, `FREEMODEL_API_KEY`, and optionally `MISTRAL_API_KEY`, `SAMBANOVA_API_KEY`, `ZAI_API_KEY` (your existing `GROQ_API_KEY` stays as is).
3. Do **not** add `NVIDIA_API_KEY` or `COHERE_API_KEY` unless you intend private admin-only testing, and then also set `ADMIN_ID` and `AI_ALLOW_NONPRODUCTION=true`.
4. Leave `AI_FREE_ONLY=true`, `AI_ALLOW_PAID=false` and `GROQ_MODEL=openai/gpt-oss-120b` as they are (they are the defaults; you do not have to add them).
5. Save. Render redeploys. Check the logs for the line `AI providers enabled: ...` and `/providers` in Telegram.
A missing or wrong provider key never stops the bot: that provider is simply skipped.

### Cohere and NVIDIA NIM: private testing only
Both providers forbid production use (Cohere trial keys: no production or commercial use; NVIDIA's free API catalog: development, testing and research, and serving real end-users counts as production). Because your bot serves other people:
* they are **off by default** (`AI_ALLOW_NONPRODUCTION=false`);
* if you switch them on, the bot uses them **only for the admin's own messages** (`ADMIN_ID`) and never for anyone else, and other users cannot select them or see them in `/models`.

### Account-level billing protections (read this)
Code settings alone do not guarantee zero billing: your **accounts** decide what can be charged. The bot refuses to call paid models, but check these once:
* **Groq**: remain on the Free plan; do not upgrade to Developer.
* **Gemini**: the Google project of your key must not have Cloud Billing enabled (billing makes it the paid tier). Add a budget alert in Google Cloud if you ever enable billing for other reasons.
* **OpenRouter**: do not buy credits or enable auto top-up; set the key's credit limit to $0. A negative balance also blocks free models. The bot warns at startup if the key's account has credits.
* **Mistral**: Free mode, no payment method, no pay-as-you-go.
* **Cloudflare**: stay on Workers Free. On Workers Paid, usage above 10,000 Neurons/day is billed. The bot also stops at a local Neuron estimate cap (`AI_LIMIT_CLOUDFLARE_NEURONS`), but Cloudflare's dashboard is the source of truth.
* **SambaNova**: never add a card.
* **Z.ai**: do not top up; every non-Flash model is paid and is never called.
* **Cohere**: use a *trial* key, never a production key.
Use `/providers` (admin) to see per-provider billing advice, usage and any quota the provider reports.

---

## 3. Environment variables

A complete, commented template is in **`.env.example`** (copy it to `.env` for Termux, or copy the names into Render → Environment). It contains no secrets. Never commit a real `.env`; the included `.gitignore` already excludes it.
 (Render → your service → Environment)

| Variable | Required | Example / meaning |
|---|---|---|
| `TELEGRAM_BOT_TOKEN` | **yes** | token from @BotFather |
| `GROQ_API_KEY` | at least one AI key | key from console.groq.com. **Any one** provider key below is enough; more keys = more free capacity |
| `GEMINI_API_KEY` | optional | Google AI Studio key. Create it in a project **without Cloud Billing** |
| `OPENROUTER_API_KEY` | optional | OpenRouter key. Only live-verified `:free` models are used |
| `FREEMODEL_API_KEY` | optional | FreeModel.in key (`https://freemodel.in/v1`). Only live-discovered free-tier chat models are used |
| `MISTRAL_API_KEY` | optional | Mistral La Plateforme key in **Free mode** (no payment method) |
| `CLOUDFLARE_API_TOKEN` + `CLOUDFLARE_ACCOUNT_ID` | optional (both) | Workers AI token and account ID. Stay on the Workers **Free** plan |
| `SAMBANOVA_API_KEY` | optional | SambaNova Cloud key. **Never add a payment method** |
| `ZAI_API_KEY` | optional | Z.ai key (only the free GLM Flash models are called) |
| `COHERE_API_KEY` | private testing only | Trial key. Ignored unless `AI_ALLOW_NONPRODUCTION=true`, and then used **only for the admin** |
| `NVIDIA_API_KEY` | private testing only | NVIDIA API catalog key (`https://integrate.api.nvidia.com/v1`, OpenAI-compatible). Same rules as Cohere. Includes `nvidia/nemotron-3.5-super-vl-120b-a12b` (early access) |
| `AI_FREE_ONLY` | safety flag | `true`. Locked: `false` is ignored with a warning |
| `AI_ALLOW_PAID` | safety flag | `false`. Locked: `true` is ignored with a warning. This version never calls paid models |
| `AI_ALLOW_NONPRODUCTION` | safety flag | `false` (default). `true` needs `ADMIN_ID` and enables Cohere/NVIDIA **for the admin's private testing only** |
| `AI_DISABLED_PROVIDERS` | optional | comma list to switch providers off, e.g. `gemini,mistral` (for privacy or preference) |
| `AI_EXTRA_MODELS` | optional | comma list of extra **OpenRouter** `:free` models, e.g. `openrouter:vendor/model:free`. Accepted only if OpenRouter's live list shows a zero price. Everything else is rejected |
| `AI_LIMIT_<PROVIDER>_RPD` / `_RPM` / `_RPMONTH` / `_TPD` / `_NEURONS` | optional | override a local cap, e.g. `AI_LIMIT_OPENROUTER_RPD=1000` if you bought OpenRouter credits (not recommended). `0` = no local cap |
| `AI_REQUEST_TIMEOUT` / `AI_OVERALL_TIMEOUT` / `AI_MAX_ATTEMPTS` / `AI_DEFAULT_MAX_TOKENS` | optional | defaults `30`, `50`, `4`, `1024` |
| `TURSO_DATABASE_URL` | recommended | `libsql://novamind-yourname.turso.io` |
| `TURSO_AUTH_TOKEN` | recommended | the Turso database token |
| `ADMIN_ID` | recommended | your numeric Telegram ID. Enables admin commands and backups |
| `TAVILY_API_KEY` | for web search | Tavily key (`tvly-...`). Leave unset to disable web search |
| `SEARCH_ENABLED` | optional | `true` (default) or `false` to switch web search off without removing the key |
| `SEARCH_MAX_RESULTS` | optional | results per search, default `5`, max `10` |
| `SEARCH_MONTHLY_BUDGET` | optional | max Tavily credits per month, default `900`; `0` = no local cap |
| `SEARCH_USER_DAILY_LIMIT` | optional | live searches per user per day, default `20`; `0` = unlimited |
| `SEARCH_ROUTER_MODEL` | optional | model that decides when to search, default `openai/gpt-oss-20b` (bare ID = Groq; or `provider:model`). If it is limited, another fast free model is used |
| `GROQ_MODEL` | optional | the **default** model for users who never chose one, default `openai/gpt-oss-120b` (must be in the verified catalog) |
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
  providers/ __init__.py  adapters.py  catalog.py  classify.py  discovery.py  http.py  policy.py  quota.py  router.py  types.py
  search/    __init__.py  tavily.py  router.py  answer.py  service.py
  db/        __init__.py  client.py  migrations.py  repo.py  backup.py
  handlers/  __init__.py  user.py  models.py  admin.py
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
Database connected (turso), schema v2.
Live web search enabled (Tavily, monthly budget 900 credits).
Bot online as @Pinkuuh1_bot
```

* `Live web search is disabled.` means `TAVILY_API_KEY` is missing or `SEARCH_ENABLED` is false.
* `Using LOCAL SQLite file ...` means the Turso variables are missing or invalid.
* `Database NOT ready at startup` means Turso is unreachable or the token is wrong. The bot keeps running and retries.
* `<provider> does not list these catalog models` means update the catalog in `novamind/providers/catalog.py` or `GROQ_MODEL`.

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

Multi-provider AI (needs at least one key; ideally two or more):
- [ ] `/models` shows numbered free models with status; no Cohere/NVIDIA for normal users
- [ ] `/model smart` then a normal question, then `/model` shows "automatic (smart)"
- [ ] `/model fast` still selects Groq `openai/gpt-oss-20b`
- [ ] `/model <number>` pins a model; ask a question; `/model fallback off` then `/model default` behave as described
- [ ] A second user (another account) keeps their own setting; in a group each member keeps theirs
- [ ] Remove one provider key in Render (or wait for a rate limit): the answer still arrives and says which model answered and why
- [ ] `/providers` (admin) shows usage, local caps, any provider-reported quota, billing advice, and **no keys**
- [ ] Run `python tools/live_check.py` on your phone/PC and read the real results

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

## 7b. Real-API check, Termux and GitHub

**Mocked tests vs real tests.** `python -m unittest discover -s tests -t .` uses **mocked** provider responses only: it proves the logic (routing, quota, free-only policy, fallbacks), not that a provider is up today. `tools/live_check.py` is the **only real-API test**: it sends one tiny request (20 output tokens) per configured provider and counts toward that provider's free quota.

### Termux (Android) quick start
```
pkg update && pkg upgrade -y
pkg install python git -y
git clone https://github.com/<you>/<your-repo>.git && cd <your-repo>
pip install -r requirements.txt
python -m unittest discover -s tests -t .        # mocked tests
cp .env.example .env && nano .env                  # fill in only the providers you use (never commit .env)
set -a; source .env; set +a                        # export them for this shell session
python tools/live_check.py --dry-run               # shows the plan, sends nothing
python tools/live_check.py                         # REAL request to each configured provider
```
Notes: keep the keys out of files you commit; `history -c` clears your shell history if you pasted a key. Do not run the bot in Termux with the same Telegram token while Render is running (Telegram allows one poller: you would get `Conflict` errors).

### Updating GitHub from Termux
```
git add -A
git commit -m "NovaMind v2.3 free multi-provider AI"
git push
```
Render then redeploys (or use Manual Deploy). If git asks for a password, use a GitHub personal access token. From a phone browser you can instead use "Add file → Upload files" on desktop mode, or "Create new file" with a path like `novamind/providers/router.py`.

### After deploying: what the logs should show
```
AI providers enabled: gemini (6 models), groq (3 models), ...
OpenRouter: N live-verified free models available.     (only if OPENROUTER_API_KEY is set)
```
and warnings only for things you should know (for example provider model lists, a missing quota number).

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
| `<Provider> rejected its API credentials ... I did not switch to another provider` | That provider's key is wrong, revoked or from the wrong account. Fix the key in Render (see `/providers`). Fallback is deliberately NOT used for credential problems. |
| `The AI provider could not process this request` | The provider refused the request itself (too long or unsupported format). Rephrase or shorten it. It is not retried elsewhere. |
| `The AI provider's safety filter blocked this request` | The prompt was blocked by the provider's safety system. Rephrase it. It is not retried elsewhere. |
| NVIDIA reasoning model answers rarely | `nemotron-3.5-super-vl-120b-a12b` is an early-access reasoning model; if it spends its whole output budget on hidden reasoning the reply counts as unavailable and the next free model answers. |
| `No free AI provider is available right now` | No provider key is set (or all were rejected). Set at least one key; check `/providers`. |
| `All free AI providers are at their limits right now` | Every configured provider hit its rate/daily/monthly limit. The message says when to retry. Add another provider key for more capacity. |
| `Your selected model (...) is unavailable` | You pinned a model and turned fallback off. Use `/model smart`, or `/model fallback on`. |
| A model says "not listed by provider" in `/models` | The provider's live model list no longer shows it; it is de-prioritised. It may have been retired. |
| `OpenRouter model discovery failed` in logs | OpenRouter's model list could not be fetched; OpenRouter stays off until it succeeds (retried every 10 minutes). |
| `Free-only policy refused ...` in logs | A model failed the free-only check and was NOT called. This is the guard working; report it if unexpected. |
| `AI_ALLOW_PAID=true is ignored` / `AI_FREE_ONLY=false is ignored` | These flags are locked on purpose. Paid models are not supported. |
| Cohere/NVIDIA never used | They are off unless `AI_ALLOW_NONPRODUCTION=true` and `ADMIN_ID` is set, and then only answer the admin. |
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
* Restore is capped at 50,000 rows and 15 MB. Backups made by v2.1 still restore; usage and quota tables are not part of backups.
* Free tiers change without notice. The catalog was verified on 2026-11-11 (see PROVIDERS.md). A model that disappears is skipped automatically, but update the catalog when providers change terms.
* Gemini and Mistral publish no numeric free limits outside their consoles, so the bot has no local cap for them and relies on the provider's 429 responses.
* Remaining quota is shown only when a provider reports it (Groq does, via headers). Everything else is the bot's own request count, labelled "local".
* The bot cannot see your account's billing state (except an OpenRouter credit warning). Follow the account-level billing protections above.
* Cloudflare is called through its official `.../ai/run/{model}` REST endpoint. Gemini 2.5 Flash and Flash-Lite were added on 2026-11-17 after Google's official pricing page showed them free of charge on the free tier; Google can change that at any time.
* `nvidia/nemotron-3.5-super-vl-120b-a12b` is early access, is used for text only, and is available only to the admin's private testing. NVIDIA publishes no numeric rate limits, so the bot relies on 429 responses for it.
* Local Neuron usage for Cloudflare is an estimate from published rates (a conservative upper bound for models without a published rate).
* Web search answers are only as good as the pages found. The bot cites its sources so you can check them. Live scores or prices may lag the real world by minutes, and the answer states the time of the search.
* Every normal message now costs one extra small Groq call (the "should I search?" check). If you hit Groq's free-tier limits, set `SEARCH_ENABLED=false`.
* The previous-search context for follow-ups is kept in RAM for 15 minutes and is lost on restart. Normal conversation memory (the last 12 messages) still persists.
* The monthly credit counter is a local estimate of your Tavily usage. Your Tavily dashboard is the source of truth.
* Free-tier quotas (Groq, Turso, Render, Pollinations) can change; none are unlimited.
