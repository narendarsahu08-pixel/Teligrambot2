"""Handler logic tests using lightweight fakes (no Telegram connection needed).

Skipped automatically when python-telegram-bot is not installed.
"""
import asyncio
import gzip
import json
import unittest
from types import SimpleNamespace
from unittest import mock

try:
    from novamind.handlers import AppContext
    from novamind.handlers import admin as admin_handlers
    from novamind.handlers import user as user_handlers
    HAVE_TELEGRAM = True
except ImportError:  # python-telegram-bot not installed
    HAVE_TELEGRAM = False

from novamind.config import Config
from novamind.db.backup import export_backup
from novamind.db.client import TransientDatabaseError
from novamind.db.repo import Repository
from novamind.search.service import ANSWER, FAILED, NONE, SearchOutcome, SearchService
from novamind.search.tavily import SearchResult
from contextlib import contextmanager

from novamind.providers.types import AIResult, UserPref
from tests.helpers import FakeClock, FlakyBackend, make_db
from tests.helpers_ai import make_router as make_ai_kit

ADMIN = 4242
BOT_ID = 999


class FakeChat:
    def __init__(self, chat_type="private", chat_id=1):
        self.type = chat_type
        self.id = chat_id
        self.actions = []

    async def send_action(self, action):
        self.actions.append(action)


class FakeStatus:
    def __init__(self):
        self.text = None
        self.deleted = False

    async def edit_text(self, text, **kw):
        self.text = text

    async def delete(self):
        self.deleted = True


class FakeMessage:
    def __init__(self, text=None, chat=None, reply_to=None, document=None):
        self.text = text
        self.chat = chat or FakeChat()
        self.reply_to_message = reply_to
        self.document = document
        self.replies = []
        self.photos = []
        self.documents = []
        self.statuses = []

    async def reply_text(self, text, **kw):
        self.replies.append((text, kw))
        status = FakeStatus()
        self.statuses.append(status)
        return status

    async def reply_photo(self, photo, caption=None):
        self.photos.append((photo, caption))

    async def reply_document(self, document, filename=None, caption=None):
        self.documents.append((document, filename, caption))

    @property
    def texts(self):
        return [t for t, _ in self.replies]


def make_update(message, user_id=10, chat=None):
    chat = chat or message.chat
    user = SimpleNamespace(id=user_id, first_name="Asha")
    return SimpleNamespace(
        message=message, effective_message=message, effective_user=user, effective_chat=chat,
        callback_query=None,
    )


class _MockAI:
    """Stands in for the AIRouter in handler tests. ``mock(api_key, pref, messages) -> (text, error)``."""

    def __init__(self, mock_fn, notice=None):
        self.mock = mock_fn
        self.notice = notice
        self.calls = []

    async def complete(self, messages, *, user_id, pref=None, purpose="chat", max_tokens=None, timeout=None):
        self.calls.append({"user_id": user_id, "pref": pref, "purpose": purpose})
        text, error = self.mock(None, pref, messages)
        return AIResult(text=text, error=error, notice=self.notice if text else None)


@contextmanager
def ask_patch(ctx, return_value=("ok", None), notice=None):
    """Replacement for the old Groq-only patch: installs a fake AI router on the context."""
    mocker = mock.MagicMock(return_value=return_value)
    ctx.ai = _MockAI(mocker, notice)
    yield mocker


def make_ctx(db=None, **config_kwargs):
    config = Config(admin_id=ADMIN, groq_api_key="k", chat_cooldown=0.0, image_cooldown=0.0, **config_kwargs)
    ctx = AppContext(config)
    ctx.db = db or make_db()
    ctx.repo = Repository(ctx.db)
    ctx.ai = _MockAI(mock.MagicMock(return_value=("ok", None)))
    return ctx


def make_context(ctx, args=None, bot_username="NovaBot"):
    bot = SimpleNamespace(username=bot_username, id=BOT_ID)
    return SimpleNamespace(
        application=SimpleNamespace(bot_data={"ctx": ctx}), bot=bot, args=args or []
    )


async def settle(ctx):
    if ctx.tasks:
        await asyncio.gather(*list(ctx.tasks), return_exceptions=True)


@unittest.skipUnless(HAVE_TELEGRAM, "python-telegram-bot not installed")
class UserHandlerTests(unittest.IsolatedAsyncioTestCase):
    async def test_chat_replies_remembers_and_persists(self):
        ctx = make_ctx()
        msg = FakeMessage("hello bot")
        with ask_patch(ctx, ("Hi there!", None)) as ask:
            await user_handlers.chat(make_update(msg), make_context(ctx))
            await settle(ctx)
        self.assertEqual(msg.texts, ["Hi there!"])
        sent = ask.call_args.args[2]
        self.assertEqual(sent[0]["role"], "system")
        self.assertEqual(sent[-1], {"role": "user", "content": "hello bot"})
        self.assertEqual((await ctx.repo.table_counts())["messages"], 2)
        self.assertEqual((await ctx.repo.get_counters())["messages"], 1)

    async def test_second_message_includes_history(self):
        ctx = make_ctx()
        with ask_patch(ctx, ("ok", None)) as ask:
            for text in ("first", "second"):
                await user_handlers.chat(make_update(FakeMessage(text)), make_context(ctx))
                await settle(ctx)
        sent = ask.call_args.args[2]
        self.assertEqual([m["content"] for m in sent[1:]], ["first", "ok", "second"])

    async def test_cooldown_blocks_rapid_messages(self):
        ctx = make_ctx()
        ctx.config.chat_cooldown = 60.0
        with ask_patch(ctx, ("ok", None)) as ask:
            first, second = FakeMessage("one"), FakeMessage("two")
            await user_handlers.chat(make_update(first), make_context(ctx))
            await user_handlers.chat(make_update(second), make_context(ctx))
        self.assertEqual(ask.call_count, 1)
        self.assertIn("slow", second.texts[0])

    async def test_group_message_ignored_unless_mentioned_or_replied(self):
        ctx = make_ctx()
        group = FakeChat("group", -100)
        with ask_patch(ctx, ("ok", None)) as ask:
            await user_handlers.chat(make_update(FakeMessage("just talking", group)), make_context(ctx))
            self.assertEqual(ask.call_count, 0)

            mention = FakeMessage("@NovaBot what is 2+2?", group)
            await user_handlers.chat(make_update(mention), make_context(ctx))
            self.assertEqual(ask.call_count, 1)
            self.assertEqual(ask.call_args.args[2][-1]["content"], "what is 2+2?")

            bot_msg = SimpleNamespace(from_user=SimpleNamespace(id=BOT_ID))
            reply = FakeMessage("and 3+3?", group, reply_to=bot_msg)
            await user_handlers.chat(make_update(reply, user_id=11), make_context(ctx))
            self.assertEqual(ask.call_count, 2)

            other = SimpleNamespace(from_user=SimpleNamespace(id=1))
            await user_handlers.chat(make_update(FakeMessage("hi", group, reply_to=other)), make_context(ctx))
            self.assertEqual(ask.call_count, 2)

    async def test_ai_failure_shows_safe_message_and_counts_error(self):
        ctx = make_ctx()
        msg = FakeMessage("hello")
        with ask_patch(ctx, (None, "The AI service is temporarily unavailable.")):
            await user_handlers.chat(make_update(msg), make_context(ctx))
            await settle(ctx)
        self.assertEqual(msg.texts, ["The AI service is temporarily unavailable."])
        self.assertEqual((await ctx.repo.get_counters())["errors"], 1)
        self.assertEqual(await ctx.repo.get_history(1), [])  # failed exchanges are not remembered

    async def test_chat_keeps_working_when_database_is_down(self):
        backend = FlakyBackend([TransientDatabaseError("down")] * 50)
        ctx = make_ctx(make_db(backend, attempts=1))
        msg = FakeMessage("are you there?")
        with ask_patch(ctx, ("Yes!", None)):
            await user_handlers.chat(make_update(msg), make_context(ctx))
            await settle(ctx)
        self.assertEqual(msg.texts, ["Yes!"])  # reply still delivered
        history = await ctx.repo.get_history(1)  # RAM cache still remembers it
        self.assertEqual(history[-1]["content"], "Yes!")

    async def test_identity_fix_only_when_asked(self):
        ctx = make_ctx()
        with ask_patch(ctx, ("I am ChatGPT", None)):
            asked, unasked = FakeMessage("who are you?"), FakeMessage("tell me about ChatGPT")
            await user_handlers.chat(make_update(asked), make_context(ctx))
            await user_handlers.chat(make_update(unasked, user_id=11), make_context(ctx))
        self.assertEqual(asked.texts, ["I am NovaMind AI"])
        self.assertEqual(unasked.texts, ["I am ChatGPT"])

    async def test_latex_is_cleaned_and_long_replies_are_split(self):
        ctx = make_ctx()
        msg = FakeMessage("math")
        long_reply = r"\(\frac{1}{2}\) " + ("x" * 5000)
        with ask_patch(ctx, (long_reply, None)):
            await user_handlers.chat(make_update(msg), make_context(ctx))
        self.assertGreaterEqual(len(msg.texts), 2)
        self.assertTrue(msg.texts[0].startswith("1/2"))
        self.assertTrue(all(len(t) <= 4000 for t in msg.texts))

    async def test_edited_messages_are_ignored_safely(self):
        ctx = make_ctx()
        # Edited messages arrive with update.message == None: must be ignored, not crash.
        edited = SimpleNamespace(message=None, effective_message=None,
                                 effective_user=None, effective_chat=None)
        await user_handlers.chat(edited, make_context(ctx))

    async def test_start_and_help(self):
        ctx = make_ctx()
        msg = FakeMessage("/start")
        await user_handlers.start(make_update(msg), make_context(ctx))
        await settle(ctx)
        self.assertIn("Hello Asha", msg.texts[0])
        self.assertIn("/image", msg.texts[0])
        self.assertEqual(await ctx.repo.count_users(), 1)
        helper = FakeMessage("/help")
        await user_handlers.help_cmd(make_update(helper), make_context(ctx))
        self.assertIn("/reset", helper.texts[0])

    async def test_reset_clears_memory(self):
        ctx = make_ctx()
        await ctx.repo.persist_exchange(1, 10, "q", "a")
        ctx.repo.remember_exchange(1, "q", "a")
        msg = FakeMessage("/reset")
        await user_handlers.reset_cmd(make_update(msg), make_context(ctx))
        self.assertEqual(msg.texts, ["Memory cleared. Fresh start!"])
        self.assertEqual(await ctx.repo.get_history(1), [])

    async def test_reset_reports_when_saved_copy_cannot_be_deleted(self):
        backend = FlakyBackend()
        ctx = make_ctx(make_db(backend, attempts=1))
        await ctx.repo.persist_exchange(1, 10, "q", "a")
        backend.errors = [TransientDatabaseError("down")]
        msg = FakeMessage("/reset")
        await user_handlers.reset_cmd(make_update(msg), make_context(ctx))
        self.assertIn("couldn't delete the saved copy", msg.texts[0])

    async def test_image_success_and_failure(self):
        ctx = make_ctx()
        ok = FakeMessage("/image a cat")
        with mock.patch.object(user_handlers, "fetch_image", return_value=(b"PNGDATA", None)):
            await user_handlers.generate_image(make_update(ok), make_context(ctx, ["a", "cat"]))
            await settle(ctx)
        self.assertEqual(ok.photos, [(b"PNGDATA", "a cat")])
        self.assertTrue(ok.statuses[0].deleted)
        self.assertEqual((await ctx.repo.get_counters())["images"], 1)

        bad = FakeMessage("/image a dog")
        with mock.patch.object(user_handlers, "fetch_image", return_value=(None, "HTTP 500")):
            await user_handlers.generate_image(make_update(bad), make_context(ctx, ["a", "dog"]))
            await settle(ctx)
        self.assertEqual(bad.photos, [])
        self.assertIn("failed", bad.statuses[0].text)
        self.assertEqual((await ctx.repo.get_counters())["errors"], 1)

    async def test_image_needs_prompt_and_has_cooldown(self):
        ctx = make_ctx()
        empty = FakeMessage("/image")
        await user_handlers.generate_image(make_update(empty), make_context(ctx, []))
        self.assertIn("Please provide a description", empty.texts[0])

        ctx.config.image_cooldown = 60.0
        with mock.patch.object(user_handlers, "fetch_image", return_value=(b"x", None)) as fetch:
            await user_handlers.generate_image(make_update(FakeMessage("/image a")), make_context(ctx, ["a"]))
            second = FakeMessage("/image b")
            await user_handlers.generate_image(make_update(second), make_context(ctx, ["b"]))
        self.assertEqual(fetch.call_count, 1)
        self.assertIn("Ek image", second.texts[0])



class FakeSearchService:
    """Scripted stand-in for SearchService (handler tests only)."""

    def __init__(self, outcome, enabled=True):
        self.outcome = outcome
        self.enabled = enabled
        self.calls = []

    async def handle(self, text, history, **kwargs):
        self.calls.append((text, list(history), kwargs))
        return self.outcome


def answer_outcome(text="India are 250/4 [1]. Built by OpenAI? No."):
    return SearchOutcome(
        ANSWER, text=text, query="q", searched=True,
        sources_html='<b>Sources</b>:\n1. <a href="https://espn.com/m">Live</a> (espn.com)',
        sources_plain="Sources:\n1. Live (espn.com)\n   https://espn.com/m",
    )


class HtmlRejectingMessage(FakeMessage):
    async def reply_text(self, text, **kw):
        if kw.get("parse_mode") == "HTML":
            raise RuntimeError("can't parse entities")
        return await super().reply_text(text, **kw)


@unittest.skipUnless(HAVE_TELEGRAM, "python-telegram-bot not installed")
class SearchChatTests(unittest.IsolatedAsyncioTestCase):
    async def test_search_answer_is_sent_with_clickable_sources_and_remembered(self):
        ctx = make_ctx()
        ctx.search = FakeSearchService(answer_outcome())
        msg = FakeMessage("india vs australia score today")
        with ask_patch(ctx) as ask:
            await user_handlers.chat(make_update(msg), make_context(ctx))
            await settle(ctx)
        ask.assert_not_called()  # the search answer replaces the plain chat call
        self.assertEqual(msg.texts[0], "India are 250/4 [1]. Built by OpenAI? No.")  # no identity rewriting
        sources_text, sources_kw = msg.replies[1]
        self.assertIn('href="https://espn.com/m"', sources_text)
        self.assertEqual(sources_kw["parse_mode"], "HTML")
        history = await ctx.repo.get_history(1)
        self.assertEqual([m["role"] for m in history], ["user", "assistant"])
        self.assertNotIn("Sources", history[1]["content"])  # links are not stored as conversation
        self.assertEqual(ctx.search.calls[0][2]["force"], False)

    async def test_failed_search_is_reported_and_never_answered_from_memory(self):
        ctx = make_ctx()
        ctx.search = FakeSearchService(SearchOutcome(FAILED, text="I couldn't search the web: busy. I won't guess current information."))
        msg = FakeMessage("latest news")
        with ask_patch(ctx) as ask:
            await user_handlers.chat(make_update(msg), make_context(ctx))
            await settle(ctx)
        ask.assert_not_called()
        self.assertEqual(len(msg.replies), 1)
        self.assertIn("I won't guess", msg.texts[0])
        self.assertEqual(await ctx.repo.get_history(1), [])
        self.assertEqual((await ctx.repo.get_counters())["errors"], 1)

    async def test_failed_answer_still_shows_the_sources_found(self):
        ctx = make_ctx()
        outcome = answer_outcome("I found web sources but couldn't write the answer.")
        outcome.kind = FAILED
        ctx.search = FakeSearchService(outcome)
        msg = FakeMessage("latest news")
        await user_handlers.chat(make_update(msg), make_context(ctx))
        self.assertEqual(len(msg.replies), 2)
        self.assertIn("Sources", msg.texts[1])

    async def test_non_search_messages_continue_as_normal_chat(self):
        ctx = make_ctx()
        ctx.search = FakeSearchService(SearchOutcome(NONE))
        msg = FakeMessage("write a haiku")
        with ask_patch(ctx, ("an answer", None)) as ask:
            await user_handlers.chat(make_update(msg), make_context(ctx))
        ask.assert_called_once()
        self.assertEqual(msg.texts, ["an answer"])
        self.assertEqual(len(ctx.search.calls), 1)

    async def test_disabled_search_service_is_never_called(self):
        ctx = make_ctx()
        ctx.search = FakeSearchService(answer_outcome(), enabled=False)
        with ask_patch(ctx, ("plain", None)):
            msg = FakeMessage("latest news")
            await user_handlers.chat(make_update(msg), make_context(ctx))
        self.assertEqual(ctx.search.calls, [])
        self.assertEqual(msg.texts, ["plain"])

    async def test_sources_fall_back_to_plain_text_if_html_is_rejected(self):
        ctx = make_ctx()
        ctx.search = FakeSearchService(answer_outcome())
        msg = HtmlRejectingMessage("score")
        await user_handlers.chat(make_update(msg), make_context(ctx))
        self.assertEqual(len(msg.replies), 2)
        self.assertIn("https://espn.com/m", msg.texts[1])  # URL still present, clickable in Telegram

    async def test_link_previews_are_disabled_for_sources(self):
        ctx = make_ctx()
        ctx.search = FakeSearchService(answer_outcome())
        msg = FakeMessage("score")
        await user_handlers.chat(make_update(msg), make_context(ctx))
        kw = msg.replies[1][1]
        self.assertTrue("link_preview_options" in kw or kw.get("disable_web_page_preview") is True)

    async def test_search_command_forces_a_search(self):
        ctx = make_ctx()
        ctx.search = FakeSearchService(answer_outcome())
        msg = FakeMessage("/search capital of australia")
        await user_handlers.search_cmd(make_update(msg), make_context(ctx, ["capital", "of", "australia"]))
        text, _, kwargs = ctx.search.calls[0]
        self.assertEqual(text, "capital of australia")
        self.assertTrue(kwargs["force"])
        self.assertEqual(len(msg.replies), 2)

    async def test_search_command_usage_and_disabled_messages(self):
        ctx = make_ctx()
        empty = FakeMessage("/search")
        await user_handlers.search_cmd(make_update(empty), make_context(ctx, []))
        self.assertIn("Usage: /search", empty.texts[0])
        off = FakeMessage("/search x")
        await user_handlers.search_cmd(make_update(off), make_context(ctx, ["x"]))  # ctx.search is None
        self.assertIn("isn't enabled", off.texts[0])

    async def test_search_command_works_in_groups_without_a_mention(self):
        ctx = make_ctx()
        ctx.search = FakeSearchService(answer_outcome())
        msg = FakeMessage("/search weather", FakeChat("group", -100))
        await user_handlers.search_cmd(make_update(msg), make_context(ctx, ["weather"]))
        self.assertEqual(len(ctx.search.calls), 1)

    async def test_search_respects_the_chat_cooldown(self):
        ctx = make_ctx()
        ctx.config.chat_cooldown = 60.0
        ctx.search = FakeSearchService(answer_outcome())
        await user_handlers.search_cmd(make_update(FakeMessage("/search a")), make_context(ctx, ["a"]))
        second = FakeMessage("/search b")
        await user_handlers.search_cmd(make_update(second), make_context(ctx, ["b"]))
        self.assertEqual(len(ctx.search.calls), 1)
        self.assertIn("slow", second.texts[0])

    async def test_real_service_end_to_end_with_followup(self):
        results = [SearchResult("Live score", "https://www.espn.com/m/1", "India 250/4", None, 0.9)]
        router_outputs = [
            '{"action": "search", "query": "india score", "topic": "news", "time_range": "day"}',
            '{"action": "reuse", "query": "india score"}',
        ]
        answers = ["India are 250/4 [1] see https://fake.example/x", "The batter is Kohli [1]."]
        search_calls = []

        class FakeAI:
            async def complete(self, messages, *, user_id, pref=None, purpose="chat", max_tokens=None, timeout=None):
                if purpose == "router":
                    return AIResult(text=router_outputs.pop(0))
                return AIResult(text=answers.pop(0))

        def fake_search(api_key, query, **kwargs):
            search_calls.append(query)
            return results

        ctx = make_ctx(tavily_api_key="tvly-testkey123")
        ctx.search = SearchService(ctx.config, ctx.repo, ai=FakeAI(), search=fake_search, clock=FakeClock(1_800_000_000.0))

        first = FakeMessage("india score today?")
        await user_handlers.chat(make_update(first), make_context(ctx))
        self.assertEqual(first.texts[0], "India are 250/4 [1] see")  # invented link removed
        self.assertIn("https://www.espn.com/m/1", first.replies[1][0])

        ctx.chat_cooldown = 0
        second = FakeMessage("and who is batting?")
        await user_handlers.chat(make_update(second), make_context(ctx))
        await ctx.search.drain()
        await settle(ctx)
        self.assertEqual(second.texts[0], "The batter is Kohli [1].")
        self.assertIn("earlier search", second.replies[1][0])
        self.assertEqual(search_calls, ["india score"])  # follow-up used the stored results
        history = [m["content"] for m in await ctx.repo.get_history(1)]
        self.assertEqual(history[0], "india score today?")
        self.assertEqual((await ctx.repo.get_counters())["searches"], 1)


class FakeTelegramFile:
    def __init__(self, data):
        self.data = data

    async def download_as_bytearray(self):
        return bytearray(self.data)


class FakeQuery:
    def __init__(self, data, user_id):
        self.data = data
        self.from_user = SimpleNamespace(id=user_id)
        self.answers = []
        self.edits = []

    async def answer(self, text=None, show_alert=False):
        self.answers.append((text, show_alert))

    async def edit_message_text(self, text, **kw):
        self.edits.append(text)


@unittest.skipUnless(HAVE_TELEGRAM, "python-telegram-bot not installed")
class AdminHandlerTests(unittest.IsolatedAsyncioTestCase):
    async def test_non_admin_is_silently_ignored(self):
        ctx = make_ctx()
        for handler in (admin_handlers.stats_cmd, admin_handlers.health_cmd,
                        admin_handlers.backup_cmd, admin_handlers.restore_cmd):
            msg = FakeMessage("/x")
            await handler(make_update(msg, user_id=7), make_context(ctx))
            self.assertEqual(msg.replies, [], handler.__name__)
            self.assertEqual(msg.documents, [], handler.__name__)

    async def test_admin_commands_refused_in_groups(self):
        ctx = make_ctx()
        group_msg = FakeMessage("/backup", FakeChat("group", -5))
        await admin_handlers.backup_cmd(make_update(group_msg, user_id=ADMIN), make_context(ctx))
        self.assertEqual(group_msg.documents, [])
        self.assertEqual(group_msg.replies, [])

    async def test_no_admin_configured_means_nobody_is_admin(self):
        ctx = make_ctx()
        ctx.config.admin_id = None
        msg = FakeMessage("/stats")
        await admin_handlers.stats_cmd(make_update(msg, user_id=ADMIN), make_context(ctx))
        self.assertEqual(msg.replies, [])

    async def test_stats_and_health_for_admin(self):
        ctx = make_ctx()
        ctx.ai = make_ai_kit(("groq", "gemini")).router
        await ctx.repo.persist_exchange(1, 10, "q", "a")
        stats = FakeMessage("/stats")
        await admin_handlers.stats_cmd(make_update(stats, user_id=ADMIN), make_context(ctx))
        self.assertIn("Users: 1", stats.texts[0])
        self.assertIn("Messages: 1", stats.texts[0])
        health = FakeMessage("/health")
        await admin_handlers.health_cmd(make_update(health, user_id=ADMIN), make_context(ctx))
        text = health.texts[0]
        self.assertIn("Database reachable now: yes", text)
        self.assertIn("Groq key: configured", text)
        self.assertNotIn("k\n", text.replace("configured", ""))  # key value never shown

    async def test_health_and_stats_report_web_search_state(self):
        ctx = make_ctx()
        ctx.ai = make_ai_kit(("groq", "gemini")).router
        off = FakeMessage("/health")
        await admin_handlers.health_cmd(make_update(off, user_id=ADMIN), make_context(ctx))
        self.assertIn("Web search: off", off.texts[0])

        ctx.config.tavily_api_key = "tvly-testkey123"
        ctx.search = SearchService(ctx.config, ctx.repo, ai=ctx.ai, clock=FakeClock(1_800_000_000.0))
        await ctx.repo.record_search(ctx.search._month_key())
        on = FakeMessage("/health")
        await admin_handlers.health_cmd(make_update(on, user_id=ADMIN), make_context(ctx))
        self.assertIn("Web search: on (Tavily), credits this month 1/900", on.texts[0])
        self.assertNotIn("tvly-", on.texts[0])  # the key is never shown
        stats = FakeMessage("/stats")
        await admin_handlers.stats_cmd(make_update(stats, user_id=ADMIN), make_context(ctx))
        self.assertIn("Web searches: 1", stats.texts[0])

    async def test_health_flags_local_storage(self):
        ctx = make_ctx()
        ctx.ai = make_ai_kit(("groq", "gemini")).router
        msg = FakeMessage("/health")
        await admin_handlers.health_cmd(make_update(msg, user_id=ADMIN), make_context(ctx))
        self.assertIn("not persistent", msg.texts[0])

    async def test_providers_command_is_admin_only(self):
        ctx = make_ctx()
        ctx.ai = make_ai_kit(("groq",)).router
        stranger = FakeMessage("/providers")
        await admin_handlers.providers_cmd(make_update(stranger, user_id=7), make_context(ctx))
        self.assertEqual(stranger.replies, [])
        group = FakeMessage("/providers", FakeChat("group", -5))
        await admin_handlers.providers_cmd(make_update(group, user_id=ADMIN), make_context(ctx))
        self.assertEqual(group.replies, [])

    async def test_providers_command_reports_usage_limits_and_billing_advice_without_secrets(self):
        from novamind.providers.adapters import RateInfo
        from novamind.providers.catalog import find_static
        kit = make_ai_kit(("groq", "cloudflare"))
        ctx = make_ctx()
        ctx.ai = kit.router
        kit.tracker.record_success(find_static("groq:openai/gpt-oss-20b"), input_tokens=100, output_tokens=20,
                                   rate=RateInfo(requests_remaining=990, requests_limit=1000, requests_scope="day"))
        kit.tracker.record_success(find_static("cloudflare:@cf/zai-org/glm-4.7-flash"), est_neurons=1200)
        msg = FakeMessage("/providers")
        await admin_handlers.providers_cmd(make_update(msg, user_id=ADMIN), make_context(ctx))
        text = "\n".join(msg.texts)
        self.assertIn("Groq: ready", text)
        self.assertIn("today: 1 requests (1 ok", text)
        self.assertIn("reported remaining: requests 990/1000 (day)", text)
        self.assertIn("Neurons today (local estimate): ~1200", text)
        self.assertIn("Google Gemini [", text) if False else self.assertIn("Google Gemini: not configured (needs GEMINI_API_KEY)", text)
        self.assertIn("Cohere (trial key) [private testing only]: not configured", text)
        self.assertIn("billing protection:", text)
        self.assertIn("Do not upgrade to the Developer plan", text)
        self.assertIn("not exposed by this provider", text)        # Cloudflare sent no quota headers: nothing is invented
        self.assertNotIn("fake-key", text)
        self.assertIn("paid models are never used, even as fallback", text)

    async def test_providers_command_shows_blocks_and_nonproduction_state(self):
        from novamind.providers.catalog import find_static
        from novamind.providers.types import RateLimited
        kit = make_ai_kit(("groq", "cohere"), config_kw={"admin_id": ADMIN, "ai_allow_nonproduction": True})
        ctx = make_ctx()
        ctx.ai = kit.router
        kit.tracker.record_failure(find_static("groq:openai/gpt-oss-20b"), RateLimited("x", retry_after=300, scope="minute"))
        msg = FakeMessage("/providers")
        await admin_handlers.providers_cmd(make_update(msg, user_id=ADMIN), make_context(ctx))
        text = "\n".join(msg.texts)
        self.assertIn("blocked openai/gpt-oss-20b until", text)
        self.assertIn("Cohere (trial key) [private testing only]: ready", text)

    async def test_backup_sends_a_valid_file(self):
        ctx = make_ctx()
        await ctx.repo.persist_exchange(1, 10, "q", "a")
        msg = FakeMessage("/backup")
        await admin_handlers.backup_cmd(make_update(msg, user_id=ADMIN), make_context(ctx))
        data, filename, caption = msg.documents[0]
        self.assertTrue(filename.endswith(".json.gz"))
        self.assertEqual(json.loads(gzip.decompress(data))["format"], "novamind-backup")
        self.assertIsNotNone(await ctx.repo.get_meta("last_backup_at"))

    async def test_restore_requires_a_replied_file(self):
        ctx = make_ctx()
        msg = FakeMessage("/restore")
        await admin_handlers.restore_cmd(make_update(msg, user_id=ADMIN), make_context(ctx))
        self.assertIn("reply to the backup file", msg.texts[0])
        self.assertEqual(ctx.pending_restores, {})

    async def _start_restore(self, ctx, file_size=1000):
        doc = SimpleNamespace(file_id="FILE1", file_size=file_size)
        replied = SimpleNamespace(document=doc)
        msg = FakeMessage("/restore", reply_to=replied)
        await admin_handlers.restore_cmd(make_update(msg, user_id=ADMIN), make_context(ctx))
        return msg

    def _callback(self, ctx, data, user_id, file_bytes=b""):
        context = make_context(ctx)
        async def get_file(file_id):
            return FakeTelegramFile(file_bytes)
        context.bot.get_file = get_file
        update = SimpleNamespace(callback_query=FakeQuery(data, user_id))
        return update, context

    async def test_restore_needs_confirmation_then_replaces_data(self):
        source = make_ctx()
        await source.repo.persist_exchange(1, 10, "from backup", "restored")
        backup_bytes = await export_backup(source.db)

        ctx = make_ctx()
        await ctx.repo.persist_exchange(2, 20, "old data", "old data")
        prompt = await self._start_restore(ctx)
        self.assertIn("REPLACES", prompt.texts[0])
        buttons = prompt.replies[0][1]["reply_markup"].inline_keyboard[0]
        token = buttons[0].callback_data.split(":")[2]
        self.assertEqual(buttons[0].callback_data, f"restore:yes:{token}")
        # Nothing changed yet:
        self.assertEqual((await ctx.repo.table_counts())["messages"], 2)

        update, context = self._callback(ctx, f"restore:yes:{token}", ADMIN, backup_bytes)
        await admin_handlers.restore_callback(update, context)
        self.assertIn("Restore complete", update.callback_query.edits[-1])
        self.assertEqual([m["content"] for m in await ctx.repo.get_history(1)], ["from backup", "restored"])
        self.assertEqual(await ctx.repo.get_history(2), [])

    async def test_restore_button_is_single_use(self):
        ctx = make_ctx()
        source = make_ctx()
        data = await export_backup(source.db)
        prompt = await self._start_restore(ctx)
        token = prompt.replies[0][1]["reply_markup"].inline_keyboard[0][0].callback_data.split(":")[2]
        first, context = self._callback(ctx, f"restore:yes:{token}", ADMIN, data)
        await admin_handlers.restore_callback(first, context)
        second, context2 = self._callback(ctx, f"restore:yes:{token}", ADMIN, data)
        await admin_handlers.restore_callback(second, context2)
        self.assertIn("expired or was already used", second.callback_query.edits[-1])

    async def test_restore_callback_rejects_other_users(self):
        ctx = make_ctx()
        prompt = await self._start_restore(ctx)
        token = prompt.replies[0][1]["reply_markup"].inline_keyboard[0][0].callback_data.split(":")[2]
        update, context = self._callback(ctx, f"restore:yes:{token}", 7)
        await admin_handlers.restore_callback(update, context)
        self.assertEqual(update.callback_query.answers, [("Not allowed.", True)])
        self.assertEqual(update.callback_query.edits, [])
        self.assertIn(token, ctx.pending_restores)  # intruder did not consume the admin's token

    async def test_restore_cancel_changes_nothing(self):
        ctx = make_ctx()
        await ctx.repo.persist_exchange(2, 20, "keep", "keep")
        prompt = await self._start_restore(ctx)
        token = prompt.replies[0][1]["reply_markup"].inline_keyboard[0][1].callback_data.split(":")[2]
        update, context = self._callback(ctx, f"restore:no:{token}", ADMIN)
        await admin_handlers.restore_callback(update, context)
        self.assertIn("cancelled", update.callback_query.edits[-1])
        self.assertEqual((await ctx.repo.table_counts())["messages"], 2)

    async def test_restore_of_garbage_file_changes_nothing(self):
        ctx = make_ctx()
        await ctx.repo.persist_exchange(2, 20, "keep", "keep")
        prompt = await self._start_restore(ctx)
        token = prompt.replies[0][1]["reply_markup"].inline_keyboard[0][0].callback_data.split(":")[2]
        update, context = self._callback(ctx, f"restore:yes:{token}", ADMIN, b"this is not a backup")
        await admin_handlers.restore_callback(update, context)
        self.assertIn("Restore failed", update.callback_query.edits[-1])
        self.assertIn("Nothing was changed", update.callback_query.edits[-1])
        self.assertEqual((await ctx.repo.table_counts())["messages"], 2)

    async def test_expired_token_is_rejected(self):
        ctx = make_ctx()
        prompt = await self._start_restore(ctx)
        token = prompt.replies[0][1]["reply_markup"].inline_keyboard[0][0].callback_data.split(":")[2]
        ctx.pending_restores[token]["expires"] = 0
        update, context = self._callback(ctx, f"restore:yes:{token}", ADMIN)
        await admin_handlers.restore_callback(update, context)
        self.assertIn("expired", update.callback_query.edits[-1])

    async def test_oversized_file_is_refused_before_confirmation(self):
        ctx = make_ctx()
        prompt = await self._start_restore(ctx, file_size=ctx.config.max_backup_bytes + 1)
        self.assertIn("too large", prompt.texts[0])
        self.assertEqual(ctx.pending_restores, {})


if __name__ == "__main__":
    unittest.main()
