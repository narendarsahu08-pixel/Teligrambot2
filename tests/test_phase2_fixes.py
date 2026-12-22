"""Regression tests for Phase 2 & OpenRouter hardening fixes."""
import unittest

from novamind.ai.text import fix_identity
from novamind.config import load_config
from novamind.logging_setup import redact
from novamind.providers import adapters as A
from novamind.providers import discovery
from novamind.providers.catalog import PROVIDERS, find_static
from novamind.providers.types import ProviderDown, UserPref
from tests.helpers import make_repo
from tests.helpers_ai import FakeHttp, chat_messages, make_router, res


class Phase2FixTests(unittest.IsolatedAsyncioTestCase):
    async def test_clear_caches_clears_user_prefs_after_restore(self):
        repo = make_repo()
        await repo.set_user_pref(10, UserPref(mode="auto", fallback=False))
        await repo.db.execute("UPDATE user_ai_prefs SET mode = 'default', fallback = 1 WHERE user_id = 10") if hasattr(repo, "db") else await repo._db.execute(
            "UPDATE user_ai_prefs SET mode = 'default', fallback = 1 WHERE user_id = 10"
        )
        # Before clearing caches, RAM returns stale pref; after clear_caches(), DB truth is loaded.
        self.assertEqual((await repo.get_user_pref(10)).mode, "auto")
        repo.clear_caches()
        pref = await repo.get_user_pref(10)
        self.assertEqual((pref.mode, pref.fallback), ("default", True))

    async def test_per_model_empty_reply_does_not_block_whole_provider(self):
        kit = make_router(
            ("nvidia", "groq"),
            config_kw={"admin_id": 4242, "ai_allow_nonproduction": True, "ai_max_attempts": 10},
            scripts={
                "nvidia": {
                    "nvidia/nemotron-3.5-super-vl-120b-a12b": [ProviderDown("reasoning exhausted", per_model=True)] * 5,
                }
            },
        )
        # 3 failures on one reasoning model should NOT trip a provider-wide outage on NVIDIA
        for _ in range(3):
            res_out = await kit.router.complete(
                chat_messages(),
                user_id=4242,
                pref=UserPref(mode="model", provider="nvidia", model_key="nvidia:nvidia/nemotron-3.5-super-vl-120b-a12b"),
            )
            self.assertEqual(res_out.provider, "groq")
            kit.clock.advance(31)
        self.assertTrue(kit.tracker.provider_status("nvidia").ok)

    async def test_gemini_list_model_ids_follows_pagination(self):
        http = FakeHttp(
            res(200, {"models": [{"name": "models/gemini-2.5-flash"}], "nextPageToken": "tok2"}),
            res(200, {"models": [{"name": "models/gemini-2.5-pro"}]}),
        )
        adapter = A.GeminiAdapter(PROVIDERS["gemini"], "k", http)
        ids = await adapter.list_model_ids()
        self.assertEqual(ids, {"gemini-2.5-flash", "gemini-2.5-pro"})
        self.assertIn("pageToken=tok2", http.last.url)

    async def test_refresh_models_clears_stale_listed_cache_on_error(self):
        kit = make_router(())
        http = FakeHttp(
            res(200, {"data": [{"id": "openai/gpt-oss-20b"}]}),
            RuntimeError("boom"),
        )
        kit.adapters["groq"] = A.GroqAdapter(PROVIDERS["groq"], "k", http)
        await kit.router.refresh_models()
        self.assertFalse(kit.router.listed(find_static("groq:openai/gpt-oss-120b")))

        # Simulate list_model_ids raising on second refresh -> stale listing is cleared
        async def fail_list():
            raise RuntimeError("boom")

        kit.adapters["groq"].list_model_ids = fail_list
        await kit.router.refresh_models()
        self.assertTrue(kit.router.listed(find_static("groq:openai/gpt-oss-120b")))

    async def test_router_purpose_deprioritizes_reasoning_models(self):
        kit = make_router(("nvidia",), config_kw={"admin_id": 4242, "ai_allow_nonproduction": True})
        res_out = await kit.router.complete(chat_messages("live score?"), user_id=4242, purpose="router", max_tokens=200)
        self.assertNotEqual(res_out.model, "nvidia/nemotron-3.5-super-vl-120b-a12b")

    def test_openrouter_rejects_non_text_input_modalities(self):
        payload = {
            "data": [
                {
                    "id": "a/audio-only:free",
                    "name": "Audio",
                    "context_length": 8000,
                    "pricing": {"prompt": "0", "completion": "0"},
                    "architecture": {"input_modalities": ["audio"], "output_modalities": ["text"]},
                }
            ]
        }
        _, verified, rejected = discovery.parse_models(payload, "2026-12-22")
        self.assertEqual(verified, {})
        self.assertEqual(rejected["a/audio-only:free"], "does not accept text")

    def test_unknown_groq_model_emits_startup_warning(self):
        cfg = load_config({"TELEGRAM_BOT_TOKEN": "t", "GROQ_API_KEY": "k", "GROQ_MODEL": "retired-model"})
        self.assertTrue(any("GROQ_MODEL" in w for w in cfg.warnings))

    def test_fix_identity_handles_multiple_providers_without_corrupting_normal_words(self):
        self.assertEqual(fix_identity("I am Gemini, created by Google"), "I am NovaMind AI, built by Naren")
        self.assertEqual(fix_identity("I am Claude by Anthropic"), "I am NovaMind AI by Anthropic")
        self.assertEqual(fix_identity("I am DeepSeek, developed by DeepSeek"), "I am NovaMind AI, built by Naren")
        self.assertEqual(fix_identity("You can use Google Search for that"), "You can use Google Search for that")

    def test_logging_redacts_additional_provider_key_prefixes(self):
        samples = [
            "AIzaSyDummyGoogleKey1234567890abcd",
            "sk-or-v1-1234567890abcdef1234567890",
            "nvapi-1234567890abcdef123456",
            "fm_1234567890abcdef123456",
        ]
        for s in samples:
            self.assertNotIn(s, redact(f"error with key {s}"))

    def test_openrouter_rejects_empty_or_none_prompt_completion_price(self):
        payload = {
            "data": [
                {"id": "a/blank:free", "name": "Blank", "context_length": 8000, "pricing": {"prompt": "", "completion": "0"}},
                {"id": "b/null:free", "name": "Null", "context_length": 8000, "pricing": {"prompt": None, "completion": "0"}},
            ]
        }
        _, verified, rejected = discovery.parse_models(payload, "2026-12-22")
        self.assertEqual(verified, {})
        self.assertIn("a/blank:free", rejected)
        self.assertIn("b/null:free", rejected)

    async def test_resolve_choice_accepts_bare_openrouter_free_id(self):
        from tests.helpers_ai import add_openrouter

        kit = make_router(("groq",))
        spec = add_openrouter(kit, "vendor/free-model:free")
        pref, _ = kit.router.resolve_choice("vendor/free-model:free", 1)
        self.assertIsNotNone(pref)
        self.assertEqual(pref.model_key, spec.key)

    async def test_get_user_pref_returns_isolated_copy(self):
        repo = make_repo()
        await repo.set_user_pref(10, UserPref(mode="auto", fallback=True))
        pref = await repo.get_user_pref(10)
        pref.fallback = False
        self.assertTrue((await repo.get_user_pref(10)).fallback)


if __name__ == "__main__":
    unittest.main()
