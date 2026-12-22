"""FreeModel.in provider integration: catalog, discovery, free-only policy, adapter, router & handlers (MOCKED)."""
import dataclasses
import time
import unittest

from novamind.config import load_config
from novamind.providers import adapters as A
from novamind.providers import discovery
from novamind.providers.catalog import FALLBACK_PRIORITY, PROVIDERS, STATIC_MODELS
from novamind.providers.http import HttpError, HttpTimeout
from novamind.providers.policy import FreePolicy
from novamind.providers.types import (
    AuthFailed,
    ModelNotAvailable,
    ModelSpec,
    PaidModelRefused,
    ProviderDown,
    RateLimited,
    UserPref,
)
from tests.helpers_ai import FakeAdapter, FakeHttp, add_freemodel, add_openrouter, chat_messages, make_router, openai_err, openai_ok, res

try:
    from novamind.handlers import admin as admin_handlers
    from novamind.handlers import models as model_handlers
    from tests.test_handlers import ADMIN, FakeChat, FakeMessage, make_context, make_ctx, make_update
    HAVE_TELEGRAM = True
except ImportError:  # pragma: no cover - python-telegram-bot not installed
    HAVE_TELEGRAM = False


def fm(http):
    return A.FreeModelAdapter(PROVIDERS["freemodel"], "fm_FAKE_TEST_KEY_123456", http)


def fm_item(model_id="deepseek-v4.1-flash-1017", **extra):
    item = {
        "id": model_id,
        "name": model_id,
        "type": "chat",
        "context_window": 128000,
        "capabilities": ["streaming", "tools"],
    }
    item.update(extra)
    return item


class CatalogAndConfigTests(unittest.TestCase):
    def test_provider_entry_and_priority(self):
        info = PROVIDERS["freemodel"]
        self.assertEqual(info.base_url, "https://freemodel.in/v1")
        self.assertEqual(info.env_keys, ("FREEMODEL_API_KEY",))
        self.assertEqual(info.kind, "standard")
        self.assertEqual(info.list_models_url, "https://freemodel.in/v1/models")
        self.assertEqual(info.docs_url, "https://freemodel.in/docs")
        self.assertEqual(info.limits.rpm, 30)
        self.assertEqual(info.limits.tpm, 400000)
        self.assertEqual(info.limits.scope, "provider")
        self.assertIn("freemodel", FALLBACK_PRIORITY)
        self.assertEqual([m for m in STATIC_MODELS if m.provider == "freemodel"], [])

    def test_config_loads_and_redacts_freemodel_key(self):
        cfg = load_config({"TELEGRAM_BOT_TOKEN": "t", "FREEMODEL_API_KEY": "fm_secret_value_999"})
        self.assertEqual(cfg.provider_credentials["freemodel"], {"FREEMODEL_API_KEY": "fm_secret_value_999"})
        self.assertIn("fm_secret_value_999", cfg.secrets())


class DiscoveryAndPolicyTests(unittest.TestCase):
    def test_accepts_only_verified_free_chat_models(self):
        payload = {
            "data": [
                fm_item("deepseek-v4.1-flash-1017", pricing={"input_per_1k": 0.0001, "output_per_1k": 0.0005}),
                fm_item("custom/zero-free", pricing={"input_per_1k": 0, "output_per_1k": 0}),
                fm_item("custom/tier-free", tier="free"),
                fm_item("custom/flag-free", free=True),
                fm_item("gpt-6-paid-only", pricing={"input_per_1k": 0.01, "output_per_1k": 0.02}),
                fm_item("deepseek-v4.1-flash-1017-paid", free=False),
                fm_item("gpt-6.2-astra", requires_paid=True),
                fm_item("custom/pro-model", tier="pro"),
                fm_item("text-embedding-3", type="embedding", free=True),
                fm_item("whisper-large", free=True),
                "garbage",
            ]
        }
        specs, verified, rejected = discovery.parse_freemodel_models(payload, "2026-12-22")
        self.assertEqual(
            set(verified),
            {
                "freemodel:deepseek-v4.1-flash-1017",
                "freemodel:custom/zero-free",
                "freemodel:custom/tier-free",
                "freemodel:custom/flag-free",
            },
        )
        self.assertEqual(len(specs), 4)
        self.assertIn("gpt-6-paid-only", rejected)
        self.assertIn("deepseek-v4.1-flash-1017-paid", rejected)
        self.assertIn("gpt-6.2-astra", rejected)
        self.assertIn("custom/pro-model", rejected)
        self.assertIn("text-embedding-3", rejected)
        self.assertIn("whisper-large", rejected)

    def test_free_filter_fails_closed(self):
        zero = {"input_per_1k": 0, "output_per_1k": 0}
        refused = [
            fm_item("x/blank-output", pricing={"prompt": "0", "completion": None}),
            fm_item("x/empty-output", pricing={"prompt": "0", "completion": ""}),
            fm_item("x/input-only", pricing={"input_per_1k": 0}),
            fm_item("x/flag-but-priced", free=True, pricing={"prompt": "1", "completion": "1"}),
            fm_item("x/tier-free-but-priced", tier="free", pricing={"input_per_1k": 0.1}),
            fm_item("x/suffix-but-priced:free", pricing={"prompt": "0", "completion": "0.1"}),
            fm_item("grok-4.7", tier="premium"),
            fm_item("gpt-6-luna", plan=["starter", "pro"]),
            fm_item("claude-haiku-5.5", access="paid", free=True),
            fm_item("x/mixed", tier="free", plan="plus", pricing=zero),
        ]
        for item in refused:
            with self.subTest(item=item["id"]):
                specs, verified, rejected = discovery.parse_freemodel_models({"data": [item]}, "2026-12-22")
                self.assertEqual((specs, verified), ([], {}))
                self.assertIn(item["id"], rejected)

    def test_free_filter_still_accepts_free_models(self):
        accepted = [
            fm_item("grok-4.7", pricing={"input_per_1k": 0.001, "output_per_1k": 0.002}),
            fm_item("gpt-6-luna", plan=["free", "starter"]),
            fm_item("x/zero", pricing={"prompt": "0", "completion": "0"}),
            fm_item("x/flag", free=True, pricing={"input_per_1k": 0, "output_per_1k": 0}),
        ]
        for item in accepted:
            with self.subTest(item=item["id"]):
                specs, _, _ = discovery.parse_freemodel_models({"data": [item]}, "2026-12-22")
                self.assertEqual([s.model_id for s in specs], [item["id"]])

    def test_bad_payloads(self):
        for bad in (None, [], {}, {"data": "oops"}):
            specs, verified, _ = discovery.parse_freemodel_models(bad, "2026-12-22")
            self.assertEqual((specs, verified), ([], {}))

    def test_policy_requires_live_registration_and_keeps_openrouter_isolated(self):
        pol = FreePolicy()
        static_like = ModelSpec(
            "freemodel", "deepseek-v4.1-flash-1017", "DeepSeek", 7, 8, 128000,
            source=discovery.FREEMODEL_DOCS_URL, verified_on="2026-12-22", free_basis="x",
        )
        with self.assertRaises(PaidModelRefused):
            pol.check(static_like)

        or_defaults, _, _ = discovery.parse_models(
            {"data": [{"id": "a/b:free", "name": "b", "context_length": 32000, "pricing": {"prompt": "0", "completion": "0"}}]},
            "2026-12-22",
        )
        fm_specs, _, _ = discovery.parse_freemodel_models({"data": [fm_item("deepseek-v4.1-flash-1017", free=True)]}, "2026-12-22")
        pol.register_dynamic(or_defaults, provider="openrouter")
        pol.register_dynamic(fm_specs, provider="freemodel")

        pol.check(or_defaults[0], 1)
        pol.check(fm_specs[0], 1)
        with self.assertRaises(PaidModelRefused):
            pol.check(dataclasses.replace(fm_specs[0], model_id="paid/model"), 1)
        with self.assertRaises(PaidModelRefused):
            pol.check(dataclasses.replace(fm_specs[0], zero_price_verified=False), 1)


class AdapterTests(unittest.IsolatedAsyncioTestCase):
    def _spec(self, model_id="deepseek-v4.1-flash-1017"):
        specs, _, _ = discovery.parse_freemodel_models({"data": [fm_item(model_id, free=True)]}, "2026-12-22")
        return specs[0]

    async def test_request_format_and_rate_headers(self):
        http = FakeHttp(
            openai_ok(
                "Hello from FreeModel",
                15,
                6,
                headers={"x-ratelimit-limit": "30", "x-ratelimit-remaining": "28", "x-ratelimit-reset": "45"},
            )
        )
        out = await fm(http).chat(self._spec(), [{"role": "user", "content": "hi"}], max_tokens=200, timeout=10)
        req = http.last
        self.assertEqual((req.method, req.url), ("POST", "https://freemodel.in/v1/chat/completions"))
        self.assertEqual(req.headers["Authorization"], "Bearer fm_FAKE_TEST_KEY_123456")
        self.assertEqual(set(req.json), {"model", "messages", "max_tokens"})
        self.assertEqual((out.text, out.input_tokens, out.output_tokens), ("Hello from FreeModel", 15, 6))
        self.assertIsNotNone(out.rate)
        self.assertEqual((out.rate.requests_limit, out.rate.requests_remaining, out.rate.requests_scope), (30, 28, "minute"))
        self.assertEqual(out.rate.reset_seconds, 45.0)

    async def test_error_mapping(self):
        spec = self._spec()
        cases = [
            (res(401, {"error": {"code": "invalid_api_key", "message": "Invalid key"}}), AuthFailed),
            (res(403, {"error": {"code": "telegram_verification_required", "message": "Verify Telegram"}}), AuthFailed),
            (res(403, {"error": {"code": "insufficient_scope", "message": "Missing scope"}}), AuthFailed),
            (res(403, {"error": {"code": "key_paused", "message": "Paused"}}), AuthFailed),
            (res(403, {"error": {"code": "upgrade_required", "message": "Paid tier required"}}), ModelNotAvailable),
            (res(402, {"error": {"code": "tokens_exhausted", "message": "Monthly tokens used up"}}), RateLimited),
            (res(402, {"error": {"code": "prompt_exceeds_quota", "message": "Too long for balance"}}), ModelNotAvailable),
            (res(429, {"error": {"code": "free_tpm_limit", "message": "TPM exceeded"}}, headers={"retry-after": "15"}), RateLimited),
            (res(503, {"error": {"message": "unavailable"}}), ProviderDown),
        ]
        for response, exc in cases:
            with self.assertRaises(exc, msg=str(response.data)):
                await fm(FakeHttp(response)).chat(spec, [{"role": "user", "content": "hi"}], max_tokens=50, timeout=5)

    async def test_402_monthly_and_429_epoch_reset(self):
        spec = self._spec()
        with self.assertRaises(RateLimited) as ctx_402:
            await fm(FakeHttp(res(402, {"error": {"code": "tokens_exhausted", "message": "out of tokens"}}))).chat(
                spec, [{"role": "user", "content": "hi"}], max_tokens=50, timeout=5
            )
        self.assertEqual(ctx_402.exception.scope, "monthly")

        future_reset = str(int(time.time()) + 25)
        with self.assertRaises(RateLimited) as ctx_429:
            await fm(
                FakeHttp(res(429, {"error": {"code": "free_tpm_limit", "message": "TPM exceeded"}}, headers={"x-ratelimit-reset": future_reset}))
            ).chat(spec, [{"role": "user", "content": "hi"}], max_tokens=50, timeout=5)
        self.assertEqual(ctx_429.exception.scope, "minute")
        self.assertGreater(ctx_429.exception.retry_after, 10)

    async def test_network_failures(self):
        spec = self._spec()
        for err in (HttpTimeout("timeout"), HttpError("ConnectError")):
            with self.assertRaises(ProviderDown):
                await fm(FakeHttp(err)).chat(spec, [{"role": "user", "content": "hi"}], max_tokens=50, timeout=5)


class RouterAndHandlerTests(unittest.IsolatedAsyncioTestCase):
    async def test_discovery_keeps_openrouter_and_freemodel_together(self):
        kit = make_router(())
        or_http = FakeHttp(
            res(200, {"data": [{"id": "a/free-one:free", "name": "Free One", "context_length": 32000, "pricing": {"prompt": "0", "completion": "0"}}]}),
            res(200, {"data": {"is_free_tier": True, "usage": 0}}),
        )
        fm_http = FakeHttp(res(200, {"data": [fm_item("deepseek-v4.1-flash-1017", free=True), fm_item("paid-model", pricing={"input_per_1k": 0.05})]}))
        kit.adapters["openrouter"] = A.OpenRouterAdapter(PROVIDERS["openrouter"], "k-or", or_http)
        kit.adapters["freemodel"] = A.FreeModelAdapter(PROVIDERS["freemodel"], "fm_k", fm_http)

        await kit.router.refresh_models()
        self.assertFalse(kit.router.discovery_pending())
        keys = {m.key for m in kit.router.numbered_models(1)}
        self.assertEqual(keys, {"openrouter:a/free-one:free", "freemodel:deepseek-v4.1-flash-1017"})

    async def test_failed_freemodel_discovery_leaves_provider_disabled_and_pending(self):
        kit = make_router(())
        kit.adapters["freemodel"] = A.FreeModelAdapter(PROVIDERS["freemodel"], "fm_k", FakeHttp(res(500)))
        await kit.router.refresh_models()
        self.assertTrue(kit.router.discovery_pending())
        self.assertEqual(kit.router.numbered_models(1), [])

    async def test_manual_auto_and_fallback_with_freemodel(self):
        kit = make_router(("groq", "gemini"), scripts={"groq": {"*": [RateLimited("slow", retry_after=60, scope="minute")]}})
        add_openrouter(kit)
        fm_spec = add_freemodel(kit)

        # Manual model choice
        pref, _ = kit.router.resolve_choice(fm_spec.key, 1)
        res_manual = await kit.router.complete(chat_messages(), user_id=1, pref=pref)
        self.assertEqual((res_manual.provider, res_manual.model), ("freemodel", "deepseek-v4.1-flash-1017"))
        self.assertIsNone(res_manual.notice)

        # Fallback from FreeModel on 402/monthly -> Groq was scripted rate-limited -> Gemini answers
        kit.adapters["freemodel"].script = {"*": [RateLimited("monthly tokens exhausted", scope="monthly")]}
        res_fb = await kit.router.complete(chat_messages(), user_id=1, pref=pref)
        self.assertEqual(res_fb.provider, "gemini")
        self.assertTrue(res_fb.fallback_used)
        self.assertIn("Note: answered by", res_fb.notice)

        # Subsequent auto request skips blocked FreeModel and blocked Groq without calling them
        kit.log.clear()
        res_auto = await kit.router.complete(chat_messages(), user_id=1, pref=UserPref(mode="auto"))
        self.assertIn(res_auto.provider, ("gemini", "openrouter"))
        self.assertFalse(any(k.startswith("freemodel:") for k in kit.log))

        # No fallback on AuthFailed
        kit2 = make_router(("groq",))
        fm_spec2 = add_freemodel(kit2)
        kit2.adapters["freemodel"].script = {"*": [AuthFailed("invalid key")]}
        res_auth = await kit2.router.complete(
            chat_messages(), user_id=1, pref=UserPref(mode="model", provider="freemodel", model_key=fm_spec2.key)
        )
        self.assertIsNone(res_auth.text)
        self.assertIn("rejected its API credentials", res_auth.error)
        self.assertNotIn("groq:openai/gpt-oss-120b", kit2.log)

    @unittest.skipUnless(HAVE_TELEGRAM, "python-telegram-bot not installed")
    async def test_telegram_commands_show_and_select_freemodel(self):
        ctx = make_ctx()
        kit = make_router(("groq",))
        add_freemodel(kit)
        ctx.ai = kit.router

        models_msg = FakeMessage("/models")
        await model_handlers.models_cmd(make_update(models_msg, user_id=10), make_context(ctx))
        self.assertIn("FreeModel.in (free models)", "\n".join(models_msg.texts))
        self.assertIn("deepseek-v4.1-flash-1017", "\n".join(models_msg.texts))

        sel_msg = FakeMessage("/model freemodel")
        await model_handlers.model_cmd(make_update(sel_msg, user_id=10), make_context(ctx, ["freemodel"]))
        self.assertIn("FreeModel.in", sel_msg.texts[0])

        prov_msg = FakeMessage("/providers")
        await admin_handlers.providers_cmd(make_update(prov_msg, user_id=ADMIN), make_context(ctx))
        prov_text = "\n".join(prov_msg.texts)
        self.assertIn("FreeModel.in (free models): ready", prov_text)
        self.assertIn("tokens/min 400000", prov_text)

    async def test_live_check_dry_run_skips_dynamic_providers_cleanly(self):
        from tools import live_check

        lines = []
        results = await live_check.run(
            load_config({"TELEGRAM_BOT_TOKEN": "t", "FREEMODEL_API_KEY": "fm_key_1234", "OPENROUTER_API_KEY": "or_key_1234"}),
            FakeHttp(),
            dry_run=True,
            out=lines.append,
        )
        self.assertEqual(results["freemodel"], "skipped")
        self.assertEqual(results["openrouter"], "skipped")
        self.assertTrue(any("would discover live free models" in line for line in lines))


if __name__ == "__main__":
    unittest.main()
