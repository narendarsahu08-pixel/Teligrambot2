"""/model and /models, per-user preferences, group behaviour and legacy migration (MOCKED providers)."""
import re
import unittest

from novamind.db import migrations
from novamind.db.client import TransientDatabaseError
from novamind.db.repo import Repository
from novamind.providers.catalog import find_static
from novamind.providers.types import ProviderDown, RateLimited, UserPref
from tests.helpers import FlakyBackend, make_db
from tests.helpers_ai import make_router as make_ai_kit
from tests.test_handlers import ADMIN, BOT_ID, FakeChat, FakeMessage, make_context, make_ctx, make_update, settle

try:
    from novamind.handlers import models as model_handlers
    from novamind.handlers import user as user_handlers
    HAVE_TELEGRAM = True
except ImportError:  # python-telegram-bot not installed
    HAVE_TELEGRAM = False

PROVIDERS3 = ("groq", "gemini", "sambanova")


def setup(providers=PROVIDERS3, db=None, kit_kw=None, **config_kw):
    ctx = make_ctx(db, **config_kw)
    kit = make_ai_kit(providers, **(kit_kw or {}))
    ctx.ai = kit.router
    return ctx, kit


async def run_model(ctx, args, user_id=10, chat=None):
    msg = FakeMessage("/model " + " ".join(args), chat or FakeChat("private", user_id))
    await model_handlers.model_cmd(make_update(msg, user_id=user_id), make_context(ctx, args))
    return msg


async def run_models(ctx, user_id=10, chat=None):
    msg = FakeMessage("/models", chat or FakeChat("private", user_id))
    await model_handlers.models_cmd(make_update(msg, user_id=user_id), make_context(ctx))
    return msg


async def chat(ctx, text, user_id=10, chat=None):
    msg = FakeMessage(text, chat or FakeChat("private", user_id))  # in a private chat, chat id == user id
    await user_handlers.chat(make_update(msg, user_id=user_id), make_context(ctx))
    await settle(ctx)
    return msg


@unittest.skipUnless(HAVE_TELEGRAM, "python-telegram-bot not installed")
class ModelCommandTests(unittest.IsolatedAsyncioTestCase):
    async def test_model_without_arguments_shows_the_current_setting_and_options(self):
        ctx, _ = setup()
        text = (await run_model(ctx, [])).texts[0]
        self.assertIn("Current setting: default (groq:openai/gpt-oss-120b)", text)
        self.assertIn("Fallback to other free models: on", text)
        for option in ("/model smart", "/model default", "/model fast", "/model fallback on|off", "/models"):
            self.assertIn(option, text)

    async def test_smart_enables_automatic_selection_and_announces_the_change(self):
        ctx, _ = setup()
        text = (await run_model(ctx, ["smart"])).texts[0]
        self.assertIn("Automatic selection is ON", text)
        self.assertIn("Before v2.3", text)  # the semantic change is explained, never silent
        pref = await ctx.repo.get_user_pref(10)
        self.assertEqual(pref.mode, "auto")
        self.assertIn("automatic (smart)", (await run_model(ctx, [])).texts[0])

    async def test_fast_is_unchanged_groq_gpt_oss_20b(self):
        ctx, _ = setup()
        text = (await run_model(ctx, ["fast"])).texts[0]
        self.assertIn("same as before", text)
        pref = await ctx.repo.get_user_pref(10)
        self.assertEqual((pref.mode, pref.model_key), ("model", "groq:openai/gpt-oss-20b"))

    async def test_fast_without_groq_is_refused_honestly(self):
        ctx, _ = setup(("gemini",))
        text = (await run_model(ctx, ["fast"])).texts[0]
        self.assertIn("Groq isn't available", text)
        self.assertIsNone(await ctx.repo.get_user_pref(10))

    async def test_provider_model_and_number_choices(self):
        ctx, kit = setup()
        await run_model(ctx, ["gemini"])
        self.assertEqual((await ctx.repo.get_user_pref(10)).provider, "gemini")
        await run_model(ctx, ["groq:openai/gpt-oss-20b"])
        self.assertEqual((await ctx.repo.get_user_pref(10)).model_key, "groq:openai/gpt-oss-20b")
        listing = kit.router.numbered_models(10)
        await run_model(ctx, ["3"])
        self.assertEqual((await ctx.repo.get_user_pref(10)).model_key, listing[2].key)
        await run_model(ctx, ["default"])
        self.assertEqual((await ctx.repo.get_user_pref(10)).mode, "default")

    async def test_unknown_choices_change_nothing(self):
        ctx, _ = setup()
        for bad in (["nonsense"], ["gemini-4-argon"], ["99"], ["mistral"]):  # gemini-2.5-flash is now a verified free model
            text = (await run_model(ctx, bad)).texts[0]
            self.assertTrue(text)
        self.assertIsNone(await ctx.repo.get_user_pref(10))

    async def test_fallback_switch_is_kept_when_the_model_changes(self):
        ctx, _ = setup()
        text = (await run_model(ctx, ["fallback", "off"])).texts[0]
        self.assertIn("Fallback is now off", text)
        await run_model(ctx, ["gemini"])
        self.assertFalse((await ctx.repo.get_user_pref(10)).fallback)
        self.assertIn("Use /model fallback on", (await run_model(ctx, ["fallback", "maybe"])).texts[0])
        await run_model(ctx, ["fallback", "on"])
        self.assertTrue((await ctx.repo.get_user_pref(10)).fallback)

    async def test_preferences_persist_across_a_restart(self):
        ctx, _ = setup()
        await run_model(ctx, ["smart"])
        await run_model(ctx, ["fallback", "off"])
        fresh = Repository(ctx.db)  # simulates a new process: empty caches
        pref = await fresh.get_user_pref(10)
        self.assertEqual((pref.mode, pref.fallback), ("auto", False))

    async def test_save_failure_is_reported_but_the_choice_works_for_now(self):
        backend = FlakyBackend()
        ctx, _ = setup(db=make_db(backend, attempts=1))
        await ctx.repo.ensure_ready()
        backend.errors = [TransientDatabaseError("down")] * 5
        msg = await run_model(ctx, ["smart"])
        self.assertIn("couldn't save it permanently", msg.texts[0])
        self.assertEqual((await ctx.repo.get_user_pref(10)).mode, "auto")  # RAM keeps it


@unittest.skipUnless(HAVE_TELEGRAM, "python-telegram-bot not installed")
class IsolationAndGroupTests(unittest.IsolatedAsyncioTestCase):
    async def test_preferences_are_per_user(self):
        ctx, _ = setup()
        await run_model(ctx, ["smart"], user_id=1)
        await run_model(ctx, ["gemini"], user_id=2)
        self.assertEqual((await ctx.repo.get_user_pref(1)).mode, "auto")
        self.assertEqual((await ctx.repo.get_user_pref(2)).provider, "gemini")
        self.assertIsNone(await ctx.repo.get_user_pref(3))
        self.assertIn("default (groq:openai/gpt-oss-120b)", (await run_model(ctx, [], user_id=3)).texts[0])

    async def test_in_a_group_each_member_keeps_their_own_model_and_the_history_stays_shared(self):
        ctx, kit = setup()
        group = FakeChat("group", -100)
        note = (await run_model(ctx, ["gemini"], user_id=1, chat=group)).texts[0]
        self.assertIn("applies to your own messages in this group", note)

        await chat(ctx, "@NovaBot who wrote this?", user_id=1, chat=group)
        await chat(ctx, "@NovaBot and this one?", user_id=2, chat=group)
        self.assertTrue(kit.log[0].startswith("gemini:"))          # member 1's choice
        self.assertEqual(kit.log[1], "groq:openai/gpt-oss-120b")    # member 2 still has the default
        history = await ctx.repo.get_history(-100)                  # group conversation unchanged: one shared history
        self.assertEqual([m["role"] for m in history], ["user", "assistant", "user", "assistant"])
        self.assertIsNone(await ctx.repo.get_user_pref(-100))       # never stored under the group id

    async def test_group_mention_rules_still_apply(self):
        ctx, kit = setup()
        group = FakeChat("group", -100)
        await chat(ctx, "just chatting", user_id=1, chat=group)
        self.assertEqual(kit.log, [])


@unittest.skipUnless(HAVE_TELEGRAM, "python-telegram-bot not installed")
class ChatWithRouterTests(unittest.IsolatedAsyncioTestCase):
    async def test_default_users_are_answered_exactly_as_before(self):
        ctx, kit = setup()
        msg = await chat(ctx, "hello there my friend")
        self.assertEqual(kit.log, ["groq:openai/gpt-oss-120b"])
        self.assertEqual(msg.texts, ["answer from groq:openai/gpt-oss-120b"])  # no note, no extra text

    async def test_fallback_is_announced_and_the_note_is_not_stored_in_history(self):
        ctx, kit = setup(kit_kw={"scripts": {"groq": {"*": [RateLimited("slow", retry_after=60, scope="minute")]}}})
        msg = await chat(ctx, "tell me about the moon please")
        self.assertEqual(kit.log[0], "groq:openai/gpt-oss-120b")
        self.assertTrue(kit.log[1].split(":")[0] in ("gemini", "sambanova"))
        text = msg.texts[0]
        self.assertIn("Note: answered by", text)
        self.assertIn("groq:openai/gpt-oss-120b was unavailable (rate limited)", text)
        stored = (await ctx.repo.get_history(10))[1]["content"]
        self.assertNotIn("Note:", stored)

    async def test_pinned_choice_is_used_and_fallback_off_reports_instead_of_switching(self):
        ctx, kit = setup(kit_kw={"scripts": {"gemini": {"*": [ProviderDown("x")]}}})
        await ctx.repo.set_user_pref(10, UserPref(mode="model", provider="gemini", model_key="gemini:gemini-2.5-pro", fallback=False))
        msg = await chat(ctx, "explain the tides in simple words")
        self.assertEqual(kit.log, ["gemini:gemini-2.5-pro"])
        self.assertIn("Your selected model", msg.texts[0])
        self.assertEqual(await ctx.repo.get_history(10), [])  # failures are not remembered

    async def test_every_user_is_served_from_their_own_preference(self):
        ctx, kit = setup()
        await ctx.repo.set_user_pref(1, UserPref(mode="provider", provider="sambanova"))
        await chat(ctx, "hello there my friend", user_id=1)
        await chat(ctx, "hello there my friend", user_id=2)
        self.assertTrue(kit.log[0].startswith("sambanova:"))
        self.assertTrue(kit.log[1].startswith("groq:"))

    async def test_all_providers_exhausted_tells_the_user(self):
        ctx, kit = setup(("sambanova",))
        for spec in [find_static(k) for k in ("sambanova:gpt-oss-120b", "sambanova:Meta-Llama-3.3-70B-Instruct", "sambanova:DeepSeek-V3.1",
                                              "sambanova:DeepSeek-V3.2", "sambanova:gemma-4-31B-it")]:
            for _ in range(20):
                kit.tracker.record_success(spec)
        msg = await chat(ctx, "tell me about the moon please")
        self.assertIn("All free AI providers are at their limits", msg.texts[0])
        self.assertEqual((await ctx.repo.get_counters())["errors"], 1)


@unittest.skipUnless(HAVE_TELEGRAM, "python-telegram-bot not installed")
class ModelsListTests(unittest.IsolatedAsyncioTestCase):
    async def test_lists_numbered_models_grouped_by_provider(self):
        ctx, kit = setup()
        text = "\n".join((await run_models(ctx)).texts)
        self.assertIn("Free AI models available now (", text)
        self.assertIn("Groq\n", text)
        self.assertIn("Google Gemini\n", text)
        self.assertIn("(openai/gpt-oss-120b)", text)
        numbers = [int(n) for n in re.findall(r"^(\d+)\. ", text, re.MULTILINE)]
        self.assertEqual(numbers, list(range(1, len(kit.router.numbered_models(10)) + 1)))
        self.assertIn("preview", text)

    async def test_numbers_match_what_model_accepts(self):
        ctx, kit = setup()
        text = "\n".join((await run_models(ctx)).texts)
        line = next(l for l in text.splitlines() if l.startswith("4. "))
        await run_model(ctx, ["4"])
        pref = await ctx.repo.get_user_pref(10)
        self.assertIn(pref.model_key.split(":", 1)[1], line)

    async def test_shows_cooldowns_and_the_users_choice(self):
        ctx, kit = setup()
        kit.tracker.record_failure(find_static("groq:openai/gpt-oss-20b"), RateLimited("x", retry_after=300, scope="minute"))
        await ctx.repo.set_user_pref(10, UserPref(mode="model", provider="groq", model_key="groq:openai/gpt-oss-120b"))
        text = "\n".join((await run_models(ctx)).texts)
        line20 = next(l for l in text.splitlines() if "openai/gpt-oss-20b" in l)
        self.assertIn("⏳", line20)
        self.assertIn("back after", line20)
        line120 = next(l for l in text.splitlines() if re.match(r"\d+\. ", l) and "(openai/gpt-oss-120b)" in l)
        self.assertIn("your choice", line120)

    async def test_nonproduction_providers_are_hidden_from_everyone_but_the_admin(self):
        ctx, kit = setup(("groq", "cohere", "nvidia"), kit_kw={"config_kw": {"admin_id": ADMIN, "ai_allow_nonproduction": True}})
        other = "\n".join((await run_models(ctx, user_id=99)).texts)
        admin = "\n".join((await run_models(ctx, user_id=ADMIN)).texts)
        self.assertNotIn("Cohere", other)
        self.assertNotIn("NVIDIA", other)
        self.assertIn("Cohere (trial key)  [private testing only]", admin)

    async def test_nothing_available(self):
        ctx, _ = setup(())
        self.assertIn("No free AI models", (await run_models(ctx)).texts[0])


class LegacyMigrationTests(unittest.IsolatedAsyncioTestCase):
    async def _v1_database(self):
        db = make_db()
        await db.execute("CREATE TABLE schema_version (version INTEGER PRIMARY KEY, name TEXT NOT NULL, applied_at INTEGER NOT NULL)")
        first = migrations.MIGRATIONS[0]
        await db.batch([(sql, ()) for sql in first.statements] + [("INSERT INTO schema_version VALUES (?, ?, 0)", (first.version, first.name))])
        return db

    async def test_existing_model_choices_survive_the_upgrade_exactly(self):
        db = await self._v1_database()
        for chat_id, model in ((10, "openai/gpt-oss-20b"), (11, "openai/gpt-oss-120b"), (-500, "openai/gpt-oss-20b"), (12, None), (13, "")):
            await db.execute("INSERT INTO chat_settings(chat_id, model, updated_at) VALUES(?, ?, 1)", (chat_id, model))
        self.assertEqual(await migrations.current_version(db), 1)
        await migrations.migrate(db)
        self.assertEqual(await migrations.current_version(db), migrations.LATEST_VERSION)
        repo = Repository(db)
        old_fast, old_smart = await repo.get_user_pref(10), await repo.get_user_pref(11)
        self.assertEqual((old_fast.mode, old_fast.model_key, old_fast.fallback), ("model", "groq:openai/gpt-oss-20b", True))
        self.assertEqual(old_smart.model_key, "groq:openai/gpt-oss-120b")
        for untouched in (-500, 12, 13, 99):
            self.assertIsNone(await repo.get_user_pref(untouched), untouched)  # groups and empty values are not migrated
        rows = await db.fetchall("SELECT COUNT(*) AS n FROM chat_settings")
        self.assertEqual(rows[0]["n"], 5)  # the old table is left intact

    @unittest.skipUnless(HAVE_TELEGRAM, "python-telegram-bot not installed")
    async def test_an_upgraded_user_keeps_getting_the_model_they_chose_before(self):
        db = await self._v1_database()
        await db.execute("INSERT INTO chat_settings(chat_id, model, updated_at) VALUES(10, 'openai/gpt-oss-20b', 1)")
        await migrations.migrate(db)
        ctx, kit = setup(db=db)
        await chat(ctx, "hello there my friend", user_id=10)   # had chosen /model fast
        await chat(ctx, "hello there my friend", user_id=11)   # never chose anything
        self.assertEqual(kit.log, ["groq:openai/gpt-oss-20b", "groq:openai/gpt-oss-120b"])

    async def test_migration_is_idempotent(self):
        db = await self._v1_database()
        await db.execute("INSERT INTO chat_settings(chat_id, model, updated_at) VALUES(10, 'openai/gpt-oss-20b', 1)")
        await migrations.migrate(db)
        await migrations.migrate(db)
        self.assertEqual((await db.fetchall("SELECT COUNT(*) AS n FROM user_ai_prefs"))[0]["n"], 1)


if __name__ == "__main__":
    unittest.main()
