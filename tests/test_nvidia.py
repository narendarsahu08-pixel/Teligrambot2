"""NVIDIA NIM (API catalog): catalog entry, OpenAI-compatible adapter and router behaviour (MOCKED, no real call)."""
import dataclasses
import unittest

from novamind.config import load_config
from novamind.providers import adapters as A
from novamind.providers.catalog import PROVIDERS, STATIC_MODELS, find_static
from novamind.providers.http import HttpError, HttpTimeout
from novamind.providers.policy import FreePolicy
from novamind.providers.types import (
    AuthFailed, BadRequest, ModelNotAvailable, PaidModelRefused, ProviderDown, RateLimited, UserPref,
)
from tests.helpers_ai import FakeHttp, chat_messages, make_router, openai_err, openai_ok, res

ADMIN = 4242
KEY = "nvidia:nvidia/nemotron-3.5-super-vl-120b-a12b"
SPEC = find_static(KEY)
MSGS = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]


def nvidia(http):
    return A.NvidiaAdapter(PROVIDERS["nvidia"], "nvapi-FAKE-KEY-1234567890", http)


class CatalogEntryTests(unittest.TestCase):
    def test_the_model_and_provider_are_in_the_catalog_with_official_sources(self):
        self.assertEqual(SPEC.model_id, "nvidia/nemotron-3.5-super-vl-120b-a12b")
        self.assertEqual(SPEC.source, "https://build.nvidia.com/nvidia/nemotron-3.5-super-vl-120b-a12b")
        self.assertEqual(SPEC.verified_on, "2026-11-17")
        self.assertIn("Free Endpoint", SPEC.free_basis)
        self.assertEqual(SPEC.status, "preview")                    # NVIDIA calls it early access
        self.assertEqual(SPEC.min_max_tokens, 2048)
        info = PROVIDERS["nvidia"]
        self.assertEqual(info.base_url, "https://integrate.api.nvidia.com/v1")
        self.assertEqual(info.env_keys, ("NVIDIA_API_KEY",))
        self.assertEqual(info.kind, "nonproduction")
        self.assertIn("serving real end-users", info.terms_note)
        self.assertIn("publishes no numeric rate limits", info.limits_note)
        self.assertIn("no local cap", info.limits_note)             # no invented numbers: 429 responses decide
        self.assertEqual(info.limits.rpm, None)
        self.assertEqual(info.limits.rpd, None)

    def test_the_existing_nvidia_models_are_still_there(self):
        ids = {m.model_id for m in STATIC_MODELS if m.provider == "nvidia"}
        self.assertTrue({"meta/llama-3.3-70b-instruct", "nvidia/nemotron-3-super-120b-a12b", "nvidia/nemotron-3-nano-30b-a3b",
                         "nvidia/nemotron-3.5-super-vl-120b-a12b"} <= ids)

    def test_free_only_policy_for_the_new_model(self):
        for kwargs, user, allowed in (
            ({}, ADMIN, False),                                                          # off by default
            ({"allow_nonproduction": True}, ADMIN, False),                               # no admin configured
            ({"allow_nonproduction": True, "admin_id": ADMIN}, 7, False),                # NEVER for other users
            ({"allow_nonproduction": True, "admin_id": ADMIN}, None, False),
            ({"allow_nonproduction": True, "admin_id": ADMIN}, ADMIN, True),             # admin private testing
            ({"allow_nonproduction": True, "admin_id": ADMIN, "disabled": ["nvidia"]}, ADMIN, False),
        ):
            policy = FreePolicy(**kwargs)
            self.assertEqual(policy.usable(SPEC, user), allowed, (kwargs, user))
        forged = dataclasses.replace(SPEC, model_id="nvidia/some-paid-model")
        with self.assertRaises(PaidModelRefused):
            FreePolicy(allow_nonproduction=True, admin_id=ADMIN).check(forged, ADMIN)

    def test_credentials_come_only_from_nvidia_api_key(self):
        cfg = load_config({"TELEGRAM_BOT_TOKEN": "t", "NVIDIA_API_KEY": "nvapi-FAKE-KEY-1234567890", "ADMIN_ID": "42"})
        self.assertEqual(cfg.provider_credentials["nvidia"], {"NVIDIA_API_KEY": "nvapi-FAKE-KEY-1234567890"})
        self.assertIn("nvapi-FAKE-KEY-1234567890", cfg.secrets())            # redacted from logs
        self.assertFalse(cfg.ai_allow_nonproduction)                          # a key alone does not enable it


class AdapterTests(unittest.IsolatedAsyncioTestCase):
    async def chat(self, response, max_tokens=300):
        http = FakeHttp(response)
        return await nvidia(http).chat(SPEC, MSGS, max_tokens=max_tokens, timeout=9), http

    async def test_request_uses_the_openai_compatible_format_and_the_official_endpoint(self):
        out, http = await self.chat(openai_ok("Hello from NIM", 12, 4))
        req = http.last
        self.assertEqual((req.method, req.url), ("POST", "https://integrate.api.nvidia.com/v1/chat/completions"))
        self.assertEqual(req.headers["Authorization"], "Bearer nvapi-FAKE-KEY-1234567890")
        self.assertEqual(req.json, {"model": "nvidia/nemotron-3.5-super-vl-120b-a12b", "messages": MSGS, "max_tokens": 300})
        self.assertEqual((out.text, out.input_tokens, out.output_tokens), ("Hello from NIM", 12, 4))

    async def test_reasoning_text_is_never_shown(self):
        out, _ = await self.chat(openai_ok("<think>private plan</think>The answer"))
        self.assertEqual(out.text, "The answer")

    async def test_a_reasoning_only_reply_counts_as_unavailable_so_the_router_can_fall_back(self):
        body = res(200, {"choices": [{"message": {"content": None, "reasoning_content": "thinking..."}, "finish_reason": "length"}]})
        with self.assertRaises(ProviderDown) as ctx:
            await self.chat(body)
        self.assertIn("reasoning", str(ctx.exception))

    async def test_error_mapping(self):
        cases = [
            (res(429, {"status": 429, "title": "Too Many Requests"}, headers={"retry-after": "20"}), RateLimited),
            (openai_err(429, "rate limit exceeded"), RateLimited),
            (res(401, {"detail": "Authentication failed"}), AuthFailed),
            (res(403, {"detail": "Forbidden"}), AuthFailed),
            (res(404, {"detail": "Function 'x': Not found for account"}), ModelNotAvailable),
            (res(400, {"detail": "invalid request"}), BadRequest),
            (res(500, {"detail": "internal error"}), ProviderDown),
            (res(503, {"detail": "unavailable"}), ProviderDown),
            (res(502, None, text="Bad gateway"), ProviderDown),
        ]
        for response, exc in cases:
            with self.assertRaises(exc, msg=str(response.status)):
                await self.chat(response)

    async def test_rate_limit_details(self):
        with self.assertRaises(RateLimited) as ctx:
            await self.chat(res(429, {"status": 429, "title": "Too Many Requests"}, headers={"retry-after": "20"}))
        self.assertEqual((ctx.exception.scope, ctx.exception.retry_after), ("minute", 20.0))
        self.assertEqual(ctx.exception.message, "Too Many Requests")

    async def test_timeouts_and_network_failures_are_temporary_unavailability(self):
        for failure in (HttpTimeout("timeout"), HttpError("ConnectError")):
            with self.assertRaises(ProviderDown):
                await nvidia(FakeHttp(failure)).chat(SPEC, MSGS, max_tokens=10, timeout=5)

    async def test_the_key_never_appears_in_an_error(self):
        with self.assertRaises(AuthFailed) as ctx:
            await self.chat(res(401, {"detail": "bad key nvapi-FAKE-KEY-1234567890"}))
        from novamind.logging_setup import register_secrets, redact  # provider text is redacted before it is ever logged
        register_secrets(["nvapi-FAKE-KEY-1234567890"])
        self.assertNotIn("nvapi-FAKE-KEY-1234567890", redact(ctx.exception.message))


class RouterTests(unittest.IsolatedAsyncioTestCase):
    def kit(self, providers=("groq", "gemini", "nvidia"), scripts=None, enabled=True):
        cfg = {"admin_id": ADMIN, "ai_allow_nonproduction": True} if enabled else {"admin_id": ADMIN}
        return make_router(providers, scripts=scripts, config_kw=cfg)

    async def test_it_joins_the_fallback_router_for_the_admin_only(self):
        kit = self.kit()
        self.assertIn(KEY, {m.key for m in kit.router.numbered_models(ADMIN)})
        self.assertNotIn(KEY, {m.key for m in kit.router.numbered_models(7)})
        pref, text = kit.router.resolve_choice(KEY, ADMIN)
        self.assertEqual(pref.model_key, KEY)
        self.assertIsNone(kit.router.resolve_choice(KEY, 7)[0])

    async def test_a_key_without_the_private_testing_switch_does_nothing(self):
        kit = self.kit(enabled=False)
        self.assertNotIn("nvidia", {m.provider for m in kit.router.numbered_models(ADMIN)})
        result = await kit.router.complete(chat_messages(), user_id=ADMIN, pref=UserPref(mode="model", provider="nvidia", model_key=KEY))
        self.assertNotEqual(result.provider, "nvidia")
        self.assertFalse([k for k in kit.log if k.startswith("nvidia:")])

    async def test_pinned_model_is_used_and_asks_for_a_reasoning_sized_budget(self):
        kit = self.kit()
        result = await kit.router.complete(chat_messages(), user_id=ADMIN, pref=UserPref(mode="model", provider="nvidia", model_key=KEY))
        self.assertEqual((result.provider, result.model), ("nvidia", "nvidia/nemotron-3.5-super-vl-120b-a12b"))
        self.assertGreaterEqual(kit.adapters["nvidia"].max_tokens[-1], 2048)         # default 1024 is raised for reasoning
        plain = await kit.router.complete(chat_messages(), user_id=ADMIN, pref=UserPref(mode="model", provider="nvidia", model_key="nvidia:meta/llama-3.3-70b-instruct"))
        self.assertEqual(kit.adapters["nvidia"].max_tokens[-1], 1024)                # other models keep the normal budget

    async def test_rate_limit_timeout_and_unavailability_fall_back_to_the_next_free_provider(self):
        for error in (RateLimited("slow", retry_after=20, scope="minute"), ProviderDown("timeout"), ProviderDown("server error (HTTP 503)"),
                      ModelNotAvailable("not found for account")):
            kit = self.kit(scripts={"nvidia": {"*": [error]}})
            pref = UserPref(mode="model", provider="nvidia", model_key=KEY)
            result = await kit.router.complete(chat_messages(), user_id=ADMIN, pref=pref)
            self.assertEqual(kit.log[0], KEY)
            self.assertEqual(result.provider, "groq", error)                          # Groq is first in the preferred order
            self.assertTrue(result.fallback_used)
            self.assertIn("Note: answered by", result.notice)

    async def test_bad_credentials_do_not_fall_back(self):
        kit = self.kit(scripts={"nvidia": {"*": [AuthFailed("bad key")]}})
        pref = UserPref(mode="model", provider="nvidia", model_key=KEY)
        result = await kit.router.complete(chat_messages(), user_id=ADMIN, pref=pref)
        self.assertIn("NVIDIA NIM (API catalog) rejected its API credentials", result.error)
        self.assertEqual(kit.log, [KEY])

    async def test_nvidia_is_the_last_provider_in_the_fallback_order_for_the_admin(self):
        scripts = {p: {"*": [ProviderDown("x")] * 30} for p in ("groq", "gemini", "nvidia")}
        kit = make_router(("groq", "gemini", "nvidia"), scripts=scripts,
                          config_kw={"admin_id": ADMIN, "ai_allow_nonproduction": True, "ai_max_attempts": 12})
        await kit.router.complete(chat_messages(), user_id=ADMIN, pref=UserPref())
        self.assertEqual(list(dict.fromkeys(k.split(":")[0] for k in kit.log)), ["groq", "gemini", "nvidia"])

    async def test_other_users_are_never_served_by_nvidia_even_in_automatic_mode(self):
        scripts = {p: {"*": [ProviderDown("x")] * 30} for p in ("groq", "gemini", "nvidia")}
        kit = make_router(("groq", "gemini", "nvidia"), scripts=scripts,
                          config_kw={"admin_id": ADMIN, "ai_allow_nonproduction": True, "ai_max_attempts": 12})
        for pref in (UserPref(), UserPref(mode="auto"), UserPref(mode="model", provider="nvidia", model_key=KEY)):
            await kit.router.complete(chat_messages(), user_id=7, pref=pref)
        self.assertFalse([k for k in kit.log if k.startswith("nvidia:")])

    async def test_without_a_key_the_provider_is_simply_absent(self):
        kit = make_router(("groq", "gemini"), config_kw={"admin_id": ADMIN, "ai_allow_nonproduction": True})
        self.assertNotIn("nvidia", kit.router.provider_names())
        self.assertEqual([p for p, _ in kit.router.fallback_chain(ADMIN)], ["groq", "gemini"])


if __name__ == "__main__":
    unittest.main()
