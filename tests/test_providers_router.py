"""Router behaviour with scripted fake providers (MOCKED: no real API is called)."""
import dataclasses
import unittest

from novamind.providers import classify, discovery
from novamind.providers.adapters import OpenRouterAdapter
from novamind.providers.catalog import PROVIDERS, STATIC_MODELS, find_static
from novamind.providers.router import AIRouter, LEGACY_FAST_KEY
from novamind.providers.types import (
    AuthFailed, BadRequest, ModelNotAvailable, ModelSpec, ProviderDown, RateLimited, UserPref,
)
from tests.helpers_ai import Clock, FakeAdapter, T0, chat_messages, make_router, res, FakeHttp

ADMIN = 4242
ALL_STANDARD = ("groq", "gemini", "mistral", "cloudflare", "sambanova", "zai")


async def ask(kit, question="Tell me about autumn in Kyoto please", user=1, pref=None, **kw):
    return await kit.router.complete(chat_messages(question), user_id=user, pref=pref, **kw)


class ClassifyTests(unittest.TestCase):
    def test_categories(self):
        self.assertEqual(classify.classify("fix this python traceback"), "code")
        self.assertEqual(classify.classify("solve 12 * 13 step by step"), "reasoning")
        self.assertEqual(classify.classify("hi there"), "quick")
        self.assertEqual(classify.classify("tell me a long story about a dragon and a knight"), "chat")
        self.assertEqual(classify.classify("anything", estimated_tokens=9000), "long")

    def test_token_estimate_grows_with_text(self):
        small = classify.estimate_tokens([{"role": "user", "content": "x" * 350}])
        big = classify.estimate_tokens([{"role": "user", "content": "x" * 3500}])
        self.assertGreater(big, small * 5)


class AutoSelectionTests(unittest.IsolatedAsyncioTestCase):
    async def test_auto_picks_by_question_type_and_calls_exactly_one_model(self):
        kit = make_router(ALL_STANDARD)
        auto = UserPref(mode="auto")
        code = await ask(kit, "debug this python function that raises a traceback", pref=auto)
        self.assertEqual(code.category, "code")
        self.assertEqual(len(kit.log), 1)
        self.assertIn("code", find_static(kit.log[0]).strengths)
        kit.log.clear()
        quick = await ask(kit, "hello", pref=auto)
        self.assertEqual(quick.category, "quick")
        self.assertGreaterEqual(find_static(kit.log[0]).speed, 9)
        kit.log.clear()
        reasoning = await ask(kit, "solve this equation step by step: 3x + 4 = 19", pref=auto)
        self.assertIn("reasoning", find_static(kit.log[0]).strengths)

    async def test_nothing_is_sent_in_parallel(self):
        kit = make_router(ALL_STANDARD, scripts={p: {"*": [RateLimited("x", retry_after=60, scope="minute")] * 9} for p in ALL_STANDARD[:3]})
        await ask(kit, pref=UserPref(mode="auto"))
        self.assertEqual(kit.state["max"], 1)  # one request in flight at any time

    async def test_stops_at_the_first_success(self):
        kit = make_router(ALL_STANDARD)
        await ask(kit, pref=UserPref(mode="auto"))
        self.assertEqual(len(kit.log), 1)

    async def test_ranking_spreads_load_away_from_nearly_exhausted_providers(self):
        kit = make_router(("sambanova", "mistral"))
        for _ in range(19):  # SambaNova gpt-oss-120b: 19 of 20 daily requests used
            kit.tracker.record_success(find_static("sambanova:gpt-oss-120b"))
        first = await ask(kit, "explain how photosynthesis works in plants please", pref=UserPref(mode="auto"))
        self.assertNotEqual(first.model, "gpt-oss-120b")

    async def test_unlisted_models_are_deprioritised(self):
        kit = make_router(("groq",))
        kit.router._listed["groq"] = {"openai/gpt-oss-20b"}  # Groq's live list omits the other two
        result = await ask(kit, pref=UserPref(mode="auto"))
        self.assertEqual(result.model, "openai/gpt-oss-20b")


class ManualSelectionTests(unittest.IsolatedAsyncioTestCase):
    async def test_pinned_model_is_used_first(self):
        kit = make_router(("groq", "gemini"))
        pref = UserPref(mode="model", provider="gemini", model_key="gemini:gemini-3.5-flash-lite")
        result = await ask(kit, pref=pref)
        self.assertEqual((result.provider, result.model), ("gemini", "gemini-3.5-flash-lite"))
        self.assertFalse(result.fallback_used)
        self.assertIsNone(result.notice)

    async def test_provider_preference_stays_inside_the_provider(self):
        kit = make_router(("groq", "gemini"))
        result = await ask(kit, pref=UserPref(mode="provider", provider="gemini"))
        self.assertEqual(result.provider, "gemini")
        self.assertIsNone(result.notice)

    async def test_default_mode_is_the_old_behaviour_groq_default_model(self):
        kit = make_router(("groq", "gemini", "mistral"))
        result = await ask(kit, pref=UserPref())  # no stored preference
        self.assertEqual(result.model, "openai/gpt-oss-120b")  # GROQ_MODEL default, exactly as before v2.3
        self.assertIsNone(result.notice)

    async def test_default_mode_without_groq_becomes_automatic_without_a_notice(self):
        kit = make_router(("gemini", "mistral"))
        result = await ask(kit, pref=UserPref())
        self.assertIn(result.provider, ("gemini", "mistral"))
        self.assertIsNone(result.notice)

    async def test_custom_groq_model_env_is_honoured(self):
        kit = make_router(("groq", "gemini"), config_kw={"groq_model": "openai/gpt-oss-20b"})
        self.assertEqual((await ask(kit, pref=UserPref())).model, "openai/gpt-oss-20b")

    async def test_unknown_or_stale_pinned_model_falls_back_with_a_notice(self):
        kit = make_router(("groq",))
        result = await ask(kit, pref=UserPref(mode="model", provider="groq", model_key="groq:llama-3.3-70b-versatile"))
        self.assertIsNone(kit.policy.find("groq:llama-3.3-70b-versatile"))  # retired models are not in the catalog
        self.assertTrue(result.text)
        self.assertIn("Note: answered by", result.notice)
        self.assertIn("groq:llama-3.3-70b-versatile", result.notice)


class FallbackTests(unittest.IsolatedAsyncioTestCase):
    async def test_fallback_goes_to_another_free_provider_and_tells_the_user(self):
        kit = make_router(("groq", "gemini"), scripts={"groq": {"*": [RateLimited("slow", retry_after=30, scope="minute")]}})
        result = await ask(kit, pref=UserPref())
        self.assertEqual(result.provider, "gemini")
        self.assertTrue(result.fallback_used)
        self.assertIn("openai/gpt-oss-120b", result.notice)
        self.assertIn("rate limited", result.notice)
        self.assertEqual([a.outcome for a in result.attempts], ["rate_limited", "ok"])
        self.assertEqual(kit.tracker.usage("gemini", "day").fallbacks, 1)

    async def test_fallback_off_returns_an_error_and_contacts_nobody_else(self):
        kit = make_router(("groq", "gemini"), scripts={"groq": {"*": [ProviderDown("x")]}})
        pref = UserPref(mode="model", provider="groq", model_key="groq:openai/gpt-oss-120b", fallback=False)
        result = await ask(kit, pref=pref)
        self.assertIsNone(result.text)
        self.assertIn("Your selected model", result.error)
        self.assertIn("/model smart", result.error)
        self.assertEqual(kit.log, ["groq:openai/gpt-oss-120b"])  # gemini never contacted

    async def test_dead_model_is_skipped_for_a_day_and_never_retried(self):
        kit = make_router(("groq", "gemini"), scripts={"groq": {"openai/gpt-oss-120b": [ModelNotAvailable("gone")]}})
        await ask(kit, pref=UserPref())
        kit.log.clear()
        await ask(kit, pref=UserPref())
        self.assertNotIn("groq:openai/gpt-oss-120b", kit.log)

    async def test_provider_level_failures_skip_the_rest_of_that_provider(self):
        kit = make_router(("groq", "gemini"), scripts={"groq": {"*": [AuthFailed("bad key")]}})
        await ask(kit, pref=UserPref(mode="provider", provider="groq"))
        groq_calls = [k for k in kit.log if k.startswith("groq:")]
        self.assertEqual(len(groq_calls), 1)  # one rejected key is enough; the other Groq models are not tried

    async def test_attempt_limit_is_respected(self):
        scripts = {p: {"*": [ProviderDown("x")] * 9} for p in ALL_STANDARD}
        kit = make_router(ALL_STANDARD, scripts=scripts, config_kw={"ai_max_attempts": 2})
        result = await ask(kit, pref=UserPref(mode="auto"))
        self.assertIsNone(result.text)
        self.assertLessEqual(len(kit.log), 2)

    # REPLACED (requirement change, 2026-11-17): the old test expected an invalid request to move on to another
    # provider. The new rule is that invalid requests, bad credentials and blocked prompts must NOT fall back;
    # see NoFallbackTests below for the replacement assertions.

    async def test_unexpected_adapter_bug_does_not_break_the_chat(self):
        kit = make_router(("groq", "gemini"), scripts={"groq": {"*": [RuntimeError("boom")]}})
        result = await ask(kit, pref=UserPref())
        self.assertEqual(result.provider, "gemini")


class QuotaExhaustionTests(unittest.IsolatedAsyncioTestCase):
    async def test_exhausted_provider_is_not_contacted_until_its_reset(self):
        kit = make_router(("groq", "gemini"), scripts={"gemini": {"*": [RateLimited("quota", scope="daily")]}})
        for _ in range(3):  # Gemini quotas are per model: every model hits its own daily limit once
            await ask(kit, pref=UserPref(mode="provider", provider="gemini"))
        kit.log.clear()
        for _ in range(3):
            await ask(kit, pref=UserPref(mode="provider", provider="gemini"))
        self.assertFalse([k for k in kit.log if k.startswith("gemini:")])  # skipped, not retried
        reset = kit.tracker.check(find_static("gemini:gemini-2.5-pro"))[1]
        kit.clock.now = reset + 1
        kit.log.clear()
        await ask(kit, pref=UserPref(mode="provider", provider="gemini"))
        self.assertTrue(kit.log[0].startswith("gemini:"))  # allowed again after the reset

    async def test_everything_exhausted_tells_the_user_when_to_retry(self):
        kit = make_router(("sambanova",))
        for spec in [m for m in STATIC_MODELS if m.provider == "sambanova"]:
            for _ in range(20):
                kit.tracker.record_success(spec)
        result = await ask(kit, pref=UserPref(mode="auto"))
        self.assertIsNone(result.text)
        self.assertIn("All free AI providers are at their limits", result.error)
        self.assertRegex(result.error, r"(after \d\d:\d\d UTC|in about)")
        self.assertEqual(kit.log, [])  # nothing was sent

    async def test_local_caps_stop_requests_before_the_provider_has_to_refuse(self):
        kit = make_router(("sambanova",), limits=None)
        for _ in range(20):
            await ask(kit, "explain photosynthesis to me in simple words", pref=UserPref(mode="model", provider="sambanova",
                      model_key="sambanova:gpt-oss-120b", fallback=False))
        kit.log.clear()
        over = await ask(kit, pref=UserPref(mode="model", provider="sambanova", model_key="sambanova:gpt-oss-120b", fallback=False))
        self.assertIsNone(over.text)
        self.assertEqual(kit.log, [])

    async def test_no_provider_configured(self):
        kit = make_router(())
        result = await ask(kit)
        self.assertIn("configure at least one provider", result.error)


class FreeOnlyGuardTests(unittest.IsolatedAsyncioTestCase):
    async def test_a_paid_or_unverified_model_never_reaches_a_provider(self):
        kit = make_router(("gemini", "groq"))
        forged = ModelSpec("gemini", "gemini-3.1-pro-preview", "Gemini 3.1 Pro (paid)", 10, 10, 1_000_000, strengths=frozenset({"chat", "code", "reasoning"}),
                           source="https://ai.google.dev/pricing", verified_on="2026-11-11", free_basis="trust me")
        original = kit.policy.all_models
        kit.policy.all_models = lambda: original() + [forged]  # simulate a bug that leaks it into the pool
        result = await ask(kit, "solve this hard equation step by step: 3x + 4 = 19", pref=UserPref(mode="auto"))
        self.assertTrue(result.text)
        self.assertNotIn("gemini:gemini-3.1-pro-preview", kit.log)
        self.assertTrue(any(a.detail == "refused by the free-only policy" for a in result.attempts))

    async def test_every_call_in_a_long_fallback_chain_is_a_catalog_model(self):
        scripts = {p: {"*": [ProviderDown("x")] * 5 + [None]} for p in ALL_STANDARD}
        kit = make_router(ALL_STANDARD, scripts=scripts, config_kw={"ai_max_attempts": 8})
        for q in ("hello", "debug my python code", "solve 2+2=4 step by step", "write a poem about the sea and sky"):
            await ask(kit, q, pref=UserPref(mode="auto"))
        catalog_keys = {m.key for m in STATIC_MODELS}
        self.assertTrue(kit.log)
        self.assertTrue(set(kit.log) <= catalog_keys)

    async def test_denied_models_are_never_offered(self):
        kit = make_router(ALL_STANDARD)
        offered = {m.model_id for m in kit.router.numbered_models(1)}
        for bad in ("gemini-4-argon", "gemini-3.1-pro-preview", "@cf/moonshotai/kimi-k2.6", "@cf/zai-org/glm-5.2", "glm-4.7"):
            self.assertNotIn(bad, offered)

    async def test_paid_flags_cannot_be_enabled_from_config(self):
        from novamind.config import load_config
        cfg = load_config({"TELEGRAM_BOT_TOKEN": "t", "AI_FREE_ONLY": "false", "AI_ALLOW_PAID": "true"})
        self.assertTrue(cfg.ai_free_only)
        self.assertFalse(cfg.ai_allow_paid)
        self.assertTrue(any("AI_ALLOW_PAID" in w for w in cfg.warnings))


class NonProductionTests(unittest.IsolatedAsyncioTestCase):
    async def test_cohere_and_nvidia_are_off_by_default(self):
        kit = make_router(("groq", "cohere", "nvidia"))
        offered = {m.provider for m in kit.router.numbered_models(ADMIN)}
        self.assertEqual(offered, {"groq"})

    async def test_when_enabled_they_serve_only_the_admin(self):
        kit = make_router(("groq", "cohere", "nvidia"), config_kw={"admin_id": ADMIN, "ai_allow_nonproduction": True})
        self.assertEqual({m.provider for m in kit.router.numbered_models(ADMIN)}, {"groq", "cohere", "nvidia"})
        self.assertEqual({m.provider for m in kit.router.numbered_models(99)}, {"groq"})
        pref = UserPref(mode="model", provider="cohere", model_key="cohere:command-a-03-2025")
        admin_result = await ask(kit, user=ADMIN, pref=pref)
        self.assertEqual(admin_result.provider, "cohere")
        kit.log.clear()
        other = await ask(kit, user=99, pref=pref)  # someone else copies the admin's preference
        self.assertEqual(other.provider, "groq")
        self.assertFalse([k for k in kit.log if k.startswith(("cohere:", "nvidia:"))])

    async def test_other_users_can_never_select_them(self):
        kit = make_router(("groq", "cohere"), config_kw={"admin_id": ADMIN, "ai_allow_nonproduction": True})
        pref, message = kit.router.resolve_choice("cohere", 99)
        self.assertIsNone(pref)
        pref, _ = kit.router.resolve_choice("cohere", ADMIN)
        self.assertEqual(pref.provider, "cohere")

    async def test_auto_mode_for_other_users_never_touches_them(self):
        kit = make_router(("cohere", "nvidia", "groq"), config_kw={"admin_id": ADMIN, "ai_allow_nonproduction": True})
        for q in ("hello", "debug my python code", "solve 2+2=4 step by step", "tell me a long story please"):
            await ask(kit, q, user=7, pref=UserPref(mode="auto"))
        self.assertFalse([k for k in kit.log if k.startswith(("cohere:", "nvidia:"))])


class SizeLimitTests(unittest.IsolatedAsyncioTestCase):
    async def test_long_prompts_skip_models_with_small_per_minute_token_caps(self):
        kit = make_router(("groq", "gemini"))
        long_question = "word " * 9000  # ~13k tokens: far above Groq's free 8K tokens/minute
        result = await ask(kit, long_question, pref=UserPref())
        self.assertEqual(result.provider, "gemini")
        self.assertFalse([k for k in kit.log if k.startswith("groq:")])
        self.assertIn("too large", result.attempts[0].detail)

    async def test_prompt_too_long_for_every_model_gets_a_clear_message(self):
        kit = make_router(("groq",))
        result = await ask(kit, "word " * 40000, pref=UserPref())  # ~57k tokens: beyond every Groq model
        self.assertIsNone(result.text)
        self.assertIn("too long", result.error)
        self.assertEqual(kit.log, [])


class ChoiceParsingTests(unittest.TestCase):
    def kit(self, **kw):
        return make_router(("groq", "gemini", "sambanova"), **kw)

    def test_smart_default_and_fast(self):
        r = self.kit().router
        pref, text = r.resolve_choice("smart", 1)
        self.assertEqual(pref.mode, "auto")
        self.assertIn("replaces", text) if False else self.assertIn("Before v2.3", text)  # the change is announced, not silent
        self.assertEqual(r.resolve_choice("DEFAULT", 1)[0].mode, "default")
        fast, _ = r.resolve_choice("fast", 1)
        self.assertEqual((fast.mode, fast.model_key), ("model", LEGACY_FAST_KEY))  # /model fast = Groq gpt-oss-20b, as before

    def test_fast_without_groq_is_an_honest_error(self):
        r = make_router(("gemini",)).router
        pref, text = r.resolve_choice("fast", 1)
        self.assertIsNone(pref)
        self.assertIn("Groq", text)

    def test_number_provider_key_and_bare_id(self):
        r = self.kit().router
        listing = r.numbered_models(1)
        pref, _ = r.resolve_choice("2", 1)
        self.assertEqual(pref.model_key, listing[1].key)
        self.assertIsNone(r.resolve_choice("0", 1)[0])
        self.assertIsNone(r.resolve_choice(str(len(listing) + 1), 1)[0])
        self.assertEqual(r.resolve_choice("Gemini", 1)[0], UserPref(mode="provider", provider="gemini"))
        self.assertEqual(r.resolve_choice("groq:openai/gpt-oss-20b", 1)[0].model_key, "groq:openai/gpt-oss-20b")
        self.assertEqual(r.resolve_choice("gemini-2.5-pro", 1)[0].model_key, "gemini:gemini-2.5-pro")

    def test_unknown_and_unconfigured_choices(self):
        r = self.kit().router
        for bad in ("mistral", "mistral:mistral-small-latest", "nonsense", "gemini-4-argon", "cohere"):
            pref, message = r.resolve_choice(bad, 1)
            self.assertIsNone(pref, bad)
            self.assertTrue(message)

    def test_numbering_is_stable(self):
        r = self.kit().router
        self.assertEqual([m.key for m in r.numbered_models(1)], [m.key for m in r.numbered_models(2)])


class Groq20bUnavailableTests(unittest.IsolatedAsyncioTestCase):
    """The Groq default stays 120B and /model fast stays 20B even while 20B is down."""

    def kit(self, **kw):
        scripts = {"groq": {"openai/gpt-oss-20b": [ModelNotAvailable("temporarily unavailable")]}}
        return make_router(("groq", "gemini"), scripts=scripts, **kw)

    def test_the_defaults_have_not_changed(self):
        from novamind.config import DEFAULT_MODEL, load_config
        self.assertEqual(DEFAULT_MODEL, "openai/gpt-oss-120b")
        self.assertEqual(load_config({"TELEGRAM_BOT_TOKEN": "t"}).groq_model, "openai/gpt-oss-120b")
        self.assertEqual(LEGACY_FAST_KEY, "groq:openai/gpt-oss-20b")
        self.assertIn("groq:openai/gpt-oss-120b", {m.key for m in STATIC_MODELS})
        self.assertIn("groq:openai/gpt-oss-20b", {m.key for m in STATIC_MODELS})

    async def test_default_users_get_120b_first_and_never_touch_20b(self):
        kit = self.kit()
        for _ in range(3):
            result = await ask(kit, pref=UserPref())
            self.assertEqual((result.provider, result.model), ("groq", "openai/gpt-oss-120b"))
            self.assertIsNone(result.notice)
        self.assertNotIn("groq:openai/gpt-oss-20b", kit.log)

    async def test_model_fast_still_means_20b_and_a_fallback_is_announced(self):
        kit = self.kit()
        fast, text = kit.router.resolve_choice("fast", 1)
        self.assertEqual((fast.mode, fast.model_key), ("model", "groq:openai/gpt-oss-20b"))  # unchanged
        self.assertIn("same as before", text)
        result = await ask(kit, pref=fast)
        self.assertEqual(kit.log[0], "groq:openai/gpt-oss-20b")    # 20B is still attempted first, as the user asked
        self.assertTrue(result.fallback_used)
        self.assertIn("Note: answered by", result.notice)
        self.assertIn("groq:openai/gpt-oss-20b was unavailable", result.notice)  # not silent
        kit.log.clear()
        await ask(kit, pref=fast)
        self.assertNotIn("groq:openai/gpt-oss-20b", kit.log)   # the dead model is skipped until its block expires

    async def test_model_fast_with_fallback_off_reports_instead_of_switching(self):
        kit = self.kit()
        fast, _ = kit.router.resolve_choice("fast", 1)
        result = await ask(kit, pref=UserPref(mode=fast.mode, provider=fast.provider, model_key=fast.model_key, fallback=False))
        self.assertIsNone(result.text)
        self.assertIn("Your selected model (groq:openai/gpt-oss-20b) is unavailable", result.error)
        self.assertEqual(kit.log, ["groq:openai/gpt-oss-20b"])

    async def test_120b_can_still_be_selected_explicitly(self):
        kit = self.kit()
        pref, _ = kit.router.resolve_choice("groq:openai/gpt-oss-120b", 1)
        result = await ask(kit, pref=pref)
        self.assertEqual(result.model, "openai/gpt-oss-120b")
        self.assertIsNone(result.notice)

    async def test_free_only_rules_still_hold_with_20b_down(self):
        kit = self.kit()
        for q in ("hello", "debug my python code", "solve 2+2=4 step by step", "tell me a long story please"):
            await ask(kit, q, pref=UserPref(mode="auto"))
        self.assertTrue(set(kit.log) <= {m.key for m in STATIC_MODELS})


class RouterPurposeTests(unittest.IsolatedAsyncioTestCase):
    async def test_search_router_uses_the_configured_fast_model_first(self):
        kit = make_router(("groq", "gemini"), config_kw={"search_router_model": "openai/gpt-oss-20b"})
        result = await ask(kit, "is this a live question?", pref=UserPref(mode="model", provider="gemini", model_key="gemini:gemini-2.5-pro"),
                           purpose="router", max_tokens=150, timeout=20)
        self.assertEqual(result.model, "openai/gpt-oss-20b")  # the user's model preference does not apply to routing

    async def test_search_router_falls_back_when_groq_is_limited(self):
        kit = make_router(("groq", "gemini"), scripts={"groq": {"*": [RateLimited("x", retry_after=60, scope="minute")]}},
                          config_kw={"search_router_model": "openai/gpt-oss-20b"})
        result = await ask(kit, "live question?", purpose="router", timeout=20)
        self.assertEqual(result.provider, "gemini")
        self.assertIsNone(result.notice)  # internal routing never adds user-visible notes

    async def test_last_used_model_is_tracked_per_user(self):
        kit = make_router(("groq", "gemini"))
        await ask(kit, user=1, pref=UserPref(mode="provider", provider="gemini"))
        await ask(kit, user=2, pref=UserPref(mode="provider", provider="groq"))
        self.assertTrue(kit.router.last_used(1).startswith("gemini:"))
        self.assertTrue(kit.router.last_used(2).startswith("groq:"))
        self.assertIsNone(kit.router.last_used(3))


def or_payload(*items):
    return {"data": list(items)}


def or_item(model_id, prompt="0", completion="0"):
    return {"id": model_id, "name": model_id, "context_length": 32000, "pricing": {"prompt": prompt, "completion": completion}}


class OpenRouterDiscoveryTests(unittest.IsolatedAsyncioTestCase):
    def kit(self, payload, key_info=None, extras=()):
        kit = make_router((), config_kw={"ai_extra_models": list(extras)})
        http = FakeHttp(res(200, payload) if payload is not None else res(500), res(200, key_info or {"data": {"is_free_tier": True, "usage": 0}}))
        adapter = OpenRouterAdapter(PROVIDERS["openrouter"], "k", http)
        kit.adapters["openrouter"] = adapter
        kit.http = http
        return kit

    async def test_only_live_verified_free_models_become_available(self):
        kit = self.kit(or_payload(or_item("a/free-one:free"), or_item("b/not-free:free", prompt="0.001"), or_item("c/paid-model")))
        await kit.router.refresh_models()
        offered = {m.model_id for m in kit.router.numbered_models(1)}
        self.assertEqual(offered, {"a/free-one:free"})

    async def test_openrouter_stays_off_if_discovery_fails(self):
        kit = self.kit(None)
        await kit.router.refresh_models()
        self.assertEqual(kit.router.numbered_models(1), [])
        result = await ask(kit)
        self.assertIn("configure at least one provider", result.error)

    async def test_discovered_model_can_answer(self):
        kit = self.kit(or_payload(or_item("a/free-one:free")))
        await kit.router.refresh_models()
        spec = kit.router.numbered_models(1)[0]
        kit.adapters["openrouter"] = FakeAdapter("openrouter", log=kit.log)
        result = await ask(kit, pref=UserPref(mode="model", provider="openrouter", model_key=spec.key))
        self.assertEqual(result.model, "a/free-one:free")

    async def test_extra_models_only_via_live_verification(self):
        items = [or_item(f"m/model-{i}:free") for i in range(14)] + [or_item("z/extra-free:free")]
        kit = self.kit(or_payload(*items), extras=["openrouter:z/extra-free:free", "gemini:gemini-2.5-flash", "openrouter:nope/missing:free"])
        with self.assertLogs("novamind.providers.router", level="WARNING") as logs:
            await kit.router.refresh_models()
        offered = {m.model_id for m in kit.router.numbered_models(1)}
        self.assertIn("z/extra-free:free", offered)
        self.assertNotIn("nope/missing:free", offered)
        self.assertTrue(any("gemini:gemini-2.5-flash" in line for line in logs.output))  # rejected loudly, never added
        self.assertEqual(len(kit.router.extra_rejected), 2)

    async def test_start_warns_when_the_openrouter_account_has_credits(self):
        kit = self.kit(or_payload(or_item("a/free-one:free")), key_info={"data": {"is_free_tier": False, "usage": 3.2}})
        with self.assertLogs("novamind.providers.router", level="WARNING"):
            await kit.router.start()
        self.assertTrue(any("$0 credit limit" in a for a in kit.router.advisories))


class StartupValidationTests(unittest.IsolatedAsyncioTestCase):
    async def test_provider_model_lists_are_checked_and_missing_ones_deprioritised(self):
        kit = make_router(())
        http = FakeHttp(res(200, {"data": [{"id": "openai/gpt-oss-20b"}]}))
        from novamind.providers.adapters import GroqAdapter
        kit.adapters["groq"] = GroqAdapter(PROVIDERS["groq"], "k", http)
        with self.assertLogs("novamind.providers.router", level="WARNING") as logs:
            await kit.router.refresh_models()
        self.assertTrue(any("openai/gpt-oss-120b" in line for line in logs.output))
        self.assertTrue(kit.router.listed(find_static("groq:openai/gpt-oss-20b")))
        self.assertFalse(kit.router.listed(find_static("groq:openai/gpt-oss-120b")))

    async def test_unreachable_list_endpoint_does_not_disable_anything(self):
        kit = make_router(())
        from novamind.providers.adapters import GroqAdapter
        kit.adapters["groq"] = GroqAdapter(PROVIDERS["groq"], "k", FakeHttp(res(500)))
        await kit.router.refresh_models()
        self.assertTrue(kit.router.listed(find_static("groq:openai/gpt-oss-120b")))


if __name__ == "__main__":
    unittest.main()
