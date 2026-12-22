"""/model fallback on|off|status, /help and /model output, persistence and isolation (MOCKED providers)."""
import unittest

from novamind.db.repo import Repository
from novamind.providers.types import ProviderDown, RateLimited, UserPref
from tests.helpers_ai import make_router as make_ai_kit
from tests.test_handlers import ADMIN, FakeChat, FakeMessage, make_context, make_ctx, make_update, settle

try:
    from novamind.handlers import models as model_handlers
    from novamind.handlers import user as user_handlers
    HAVE_TELEGRAM = True
except ImportError:  # python-telegram-bot not installed
    HAVE_TELEGRAM = False


def setup(providers=("groq", "gemini", "cloudflare"), db=None, kit_kw=None, **config_kw):
    ctx = make_ctx(db, **config_kw)
    kit = make_ai_kit(providers, **(kit_kw or {}))
    ctx.ai = kit.router
    return ctx, kit


async def model(ctx, args, user_id=10):
    msg = FakeMessage("/model " + " ".join(args), FakeChat("private", user_id))
    await model_handlers.model_cmd(make_update(msg, user_id=user_id), make_context(ctx, args))
    return "\n".join(msg.texts)


async def say(ctx, text, user_id=10):
    msg = FakeMessage(text, FakeChat("private", user_id))
    await user_handlers.chat(make_update(msg, user_id=user_id), make_context(ctx))
    await settle(ctx)
    return "\n".join(msg.texts)


@unittest.skipUnless(HAVE_TELEGRAM, "python-telegram-bot not installed")
class FallbackCommandTests(unittest.IsolatedAsyncioTestCase):
    async def test_status_by_default_shows_on_the_order_and_the_rules(self):
        ctx, _ = setup()
        text = await model(ctx, ["fallback", "status"])
        self.assertIn("Fallback to other free models: ON (saved for you)", text)
        self.assertIn("Your choice -> ✅ Groq -> ✅ Google Gemini -> ✅ Cloudflare Workers AI", text)   # preferred order, configured only
        self.assertIn("one at a time", text)
        self.assertIn("never fall back for invalid API credentials, invalid requests or blocked prompts", text)
        self.assertIn("never use paid models", text)
        self.assertIn("Last request: none yet", text)

    async def test_on_off_and_status_round_trip(self):
        ctx, _ = setup()
        self.assertIn("Fallback is now off", await model(ctx, ["fallback", "off"]))
        status = await model(ctx, ["fallback", "status"])
        self.assertIn("Fallback to other free models: OFF (saved for you)", status)
        self.assertIn("tell you instead of switching", status)
        self.assertNotIn("Your choice ->", status)
        self.assertIn("Fallback is now on", await model(ctx, ["fallback", "on"]))
        self.assertIn("Fallback to other free models: ON", await model(ctx, ["fallback", "status"]))

    async def test_fallback_without_an_argument_shows_the_status(self):
        ctx, _ = setup()
        self.assertIn("Fallback to other free models: ON", await model(ctx, ["fallback"]))

    async def test_invalid_argument_explains_the_three_options(self):
        ctx, _ = setup()
        text = await model(ctx, ["fallback", "maybe"])
        for option in ("/model fallback on", "/model fallback off", "/model fallback status"):
            self.assertIn(option, text)
        self.assertIsNone(await ctx.repo.get_user_pref(10))      # nothing was saved

    async def test_the_setting_is_saved_per_user_and_survives_a_restart(self):
        ctx, _ = setup()
        await model(ctx, ["fallback", "off"], user_id=1)
        await model(ctx, ["smart"], user_id=2)
        restarted = Repository(ctx.db)                              # a new process: empty caches, same database
        self.assertFalse((await restarted.get_user_pref(1)).fallback)
        self.assertTrue((await restarted.get_user_pref(2)).fallback)
        self.assertIsNone(await restarted.get_user_pref(3))
        ctx2, _ = setup(db=ctx.db)
        self.assertIn("OFF (saved for you)", await model(ctx2, ["fallback", "status"], user_id=1))
        self.assertIn("ON (saved for you)", await model(ctx2, ["fallback", "status"], user_id=2))

    async def test_fallback_off_really_stops_fallback_in_chat(self):
        ctx, kit = setup(kit_kw={"scripts": {"groq": {"*": [RateLimited("slow", retry_after=60, scope="minute")]}}})
        await model(ctx, ["fallback", "off"])
        reply = await say(ctx, "tell me about the moon please")
        self.assertIn("Your selected model", reply)
        self.assertEqual(kit.log, ["groq:openai/gpt-oss-120b"])
        await model(ctx, ["fallback", "on"])
        kit.log.clear()
        reply = await say(ctx, "tell me about the moon please")
        self.assertIn("Note: answered by", reply)
        self.assertTrue(kit.log[-1].startswith(("gemini:", "cloudflare:")))

    async def test_status_shows_the_last_request_chain_with_safe_outcome_words_only(self):
        ctx, kit = setup(kit_kw={"scripts": {"groq": {"*": [ProviderDown("upstream detail with token xyz")]}}})
        await say(ctx, "my private message about Zebulon")
        text = await model(ctx, ["fallback", "status"])
        self.assertIn("Last request: groq:openai/gpt-oss-120b (temporarily unavailable (timeout or server error)) -> gemini:", text)
        self.assertIn("(answered)", text)
        self.assertNotIn("Zebulon", text)                          # no message text
        self.assertNotIn("token xyz", text)                        # no provider error text
        self.assertIn("Last request:", await model(ctx, []))       # /model shows it too

    async def test_cooling_down_providers_are_marked_in_the_status(self):
        ctx, kit = setup(kit_kw={"scripts": {"groq": {"*": [RateLimited("quota", scope="daily")]}}})
        from novamind.providers.catalog import STATIC_MODELS
        for spec in [m for m in STATIC_MODELS if m.provider == "groq"]:
            kit.tracker.record_failure(spec, RateLimited("quota", scope="daily"))
            kit.tracker.block("groq", "*", 3600, "daily quota used up", "quota")
        text = await model(ctx, ["fallback", "status"])
        self.assertIn("⏳ Groq", text)
        self.assertIn("✅ Google Gemini", text)

    async def test_nonproduction_providers_appear_only_for_the_admin(self):
        ctx, _ = setup(("groq", "nvidia"), kit_kw={"config_kw": {"admin_id": ADMIN, "ai_allow_nonproduction": True}})
        self.assertIn("NVIDIA NIM", await model(ctx, ["fallback", "status"], user_id=ADMIN))
        self.assertNotIn("NVIDIA", await model(ctx, ["fallback", "status"], user_id=99))


@unittest.skipUnless(HAVE_TELEGRAM, "python-telegram-bot not installed")
class HelpAndModelOutputTests(unittest.IsolatedAsyncioTestCase):
    async def test_help_lists_the_fallback_commands(self):
        ctx, _ = setup()
        msg = FakeMessage("/help")
        await user_handlers.help_cmd(make_update(msg), make_context(ctx))
        text = msg.texts[0]
        self.assertIn("/model fallback on|off|status", text)
        for existing in ("/image", "/search", "/reset", "/model - see or change", "/models"):
            self.assertIn(existing, text)                          # nothing was removed from /help

    async def test_model_output_documents_fallback_and_the_existing_options(self):
        ctx, _ = setup()
        text = await model(ctx, [])
        self.assertIn("/model fallback on|off|status", text)
        self.assertIn("Fallback to other free models: on", text)
        for option in ("/model smart", "/model default", "/model fast", "/models"):
            self.assertIn(option, text)

    async def test_smart_and_fast_keep_working_and_keep_the_fallback_setting(self):
        ctx, _ = setup()
        await model(ctx, ["fallback", "off"])
        self.assertIn("Automatic selection is ON", await model(ctx, ["smart"]))
        fast = await model(ctx, ["fast"])
        self.assertIn("same as before", fast)
        pref = await ctx.repo.get_user_pref(10)
        self.assertEqual((pref.mode, pref.model_key, pref.fallback), ("model", "groq:openai/gpt-oss-20b", False))


if __name__ == "__main__":
    unittest.main()
