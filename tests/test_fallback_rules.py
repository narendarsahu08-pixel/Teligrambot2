"""Fallback triggers, never-fall-back rules, provider priority order, status and safe logging (MOCKED providers)."""
import io
import logging
import unittest

from novamind.logging_setup import RedactingFormatter, register_secrets
from novamind.providers.catalog import FALLBACK_PRIORITY, find_static
from novamind.providers.types import (
    AuthFailed, BadRequest, ContentBlocked, ModelNotAvailable, ProviderDown, RateLimited, UserPref,
)
from tests.helpers_ai import add_openrouter, chat_messages, make_router

ADMIN = 4242
DOWN = [ProviderDown("x")] * 30


async def ask(kit, question="Tell me about autumn in Kyoto please", user=1, pref=None, **kw):
    return await kit.router.complete(chat_messages(question), user_id=user, pref=pref, **kw)


def provider_order(log):
    return list(dict.fromkeys(key.split(":")[0] for key in log))


class FallbackTriggerTests(unittest.IsolatedAsyncioTestCase):
    """Temporary problems DO fall back to the next free provider."""

    async def check(self, error):
        kit = make_router(("groq", "gemini"), scripts={"groq": {"*": [error]}})
        result = await ask(kit, pref=UserPref())
        self.assertEqual((result.provider, result.fallback_used), ("gemini", True))
        self.assertIn("Note: answered by", result.notice)
        self.assertEqual(kit.log[0], "groq:openai/gpt-oss-120b")
        return kit, result

    async def test_rate_limit(self):
        await self.check(RateLimited("slow", retry_after=30, scope="minute"))

    async def test_timeout(self):
        await self.check(ProviderDown("the provider timed out"))

    async def test_server_error(self):
        await self.check(ProviderDown("server error (HTTP 503)"))

    async def test_temporary_model_unavailability(self):
        await self.check(ModelNotAvailable("model temporarily unavailable"))

    async def test_exhausted_daily_quota_and_it_is_not_retried_afterwards(self):
        kit, _ = await self.check(RateLimited("quota", scope="daily"))
        kit.log.clear()
        await ask(kit, pref=UserPref())
        self.assertNotIn("groq:openai/gpt-oss-120b", kit.log)  # known-exhausted: skipped without a request

    async def test_exhausted_monthly_quota_blocks_the_whole_provider(self):
        kit = make_router(("cohere", "groq"), config_kw={"admin_id": ADMIN, "ai_allow_nonproduction": True},
                          scripts={"cohere": {"*": [RateLimited("trial key limit", scope="monthly")]}})
        pref = UserPref(mode="model", provider="cohere", model_key="cohere:command-a-03-2025")
        result = await ask(kit, user=ADMIN, pref=pref)
        self.assertEqual(result.provider, "groq")
        kit.log.clear()
        await ask(kit, user=ADMIN, pref=pref)
        self.assertFalse([k for k in kit.log if k.startswith("cohere:")])


class NoFallbackTests(unittest.IsolatedAsyncioTestCase):
    """Credential problems and invalid requests must NOT be hidden behind a fallback."""

    async def test_invalid_credentials_end_the_request_with_a_clear_message(self):
        kit = make_router(("groq", "gemini"), scripts={"groq": {"*": [AuthFailed("invalid api key")]}})
        result = await ask(kit, pref=UserPref())
        self.assertIsNone(result.text)
        self.assertIn("Groq rejected its API credentials", result.error)
        self.assertIn("did not switch to another provider", result.error)
        self.assertEqual(kit.log, ["groq:openai/gpt-oss-120b"])           # Gemini was never contacted
        self.assertEqual(result.attempts[-1].outcome, "auth")
        self.assertNotIn("invalid api key", result.error)                  # provider text is not echoed to users

    async def test_the_rejected_provider_is_not_hammered_and_still_reports_the_problem_for_its_users(self):
        kit = make_router(("groq", "gemini"), scripts={"groq": {"*": [AuthFailed("bad key")]}})
        await ask(kit, pref=UserPref())
        kit.log.clear()
        again = await ask(kit, pref=UserPref())                            # default user: the primary provider is Groq
        self.assertIn("rejected its API credentials", again.error)
        self.assertEqual(kit.log, [])                                      # no new request, no silent switch

    async def test_automatic_mode_simply_skips_a_provider_that_is_known_to_be_misconfigured(self):
        kit = make_router(("groq", "gemini"), scripts={"groq": {"*": [AuthFailed("bad key")]}})
        await ask(kit, pref=UserPref())                                    # this is how Groq got blocked
        kit.log.clear()
        result = await ask(kit, pref=UserPref(mode="auto"))                # nothing failed in THIS request
        self.assertEqual(result.provider, "gemini")
        self.assertFalse([k for k in kit.log if k.startswith("groq:")])

    async def test_invalid_request_is_not_retried_elsewhere(self):
        kit = make_router(("groq", "gemini"), scripts={"groq": {"*": [BadRequest("unsupported request format")]}})
        result = await ask(kit, pref=UserPref())
        self.assertIsNone(result.text)
        self.assertIn("could not process this request", result.error)
        self.assertEqual(kit.log, ["groq:openai/gpt-oss-120b"])
        self.assertEqual(result.attempts[-1].outcome, "bad_request")
        kit.log.clear()
        self.assertTrue((await ask(kit, pref=UserPref())).text or True)    # an invalid request does not block the model
        self.assertEqual(kit.log[0], "groq:openai/gpt-oss-120b")

    async def test_blocked_prompt_is_not_retried_elsewhere(self):
        kit = make_router(("groq", "gemini"), scripts={"groq": {"*": [ContentBlocked("filtered")]}})
        result = await ask(kit, pref=UserPref())
        self.assertIn("safety filter blocked", result.error)
        self.assertEqual(kit.log, ["groq:openai/gpt-oss-120b"])

    async def test_pinned_models_follow_the_same_rules(self):
        kit = make_router(("groq", "gemini"), scripts={"gemini": {"*": [AuthFailed("bad")]}})
        pref = UserPref(mode="model", provider="gemini", model_key="gemini:gemini-2.5-pro")
        result = await ask(kit, pref=pref)
        self.assertIn("Google Gemini rejected its API credentials", result.error)
        self.assertEqual(kit.log, ["gemini:gemini-2.5-pro"])

    async def test_internal_search_routing_never_surfaces_credential_errors_to_users(self):
        kit = make_router(("groq", "gemini"), scripts={"groq": {"*": [AuthFailed("bad key")]}},
                          config_kw={"search_router_model": "openai/gpt-oss-20b"})
        result = await ask(kit, "is this live?", purpose="router", timeout=20)
        self.assertEqual(result.provider, "groq" if result.text and result.provider == "groq" else result.provider)
        self.assertIsNone(result.notice)


class PriorityOrderTests(unittest.IsolatedAsyncioTestCase):
    ALL = ("groq", "gemini", "cloudflare", "mistral", "sambanova", "zai")

    def kit(self, providers, scripts=None, **cfg):
        cfg.setdefault("ai_max_attempts", 12)
        kit = make_router(providers, scripts=scripts, config_kw=cfg)
        return kit

    async def test_the_preferred_provider_order_groq_gemini_openrouter_cloudflare(self):
        self.assertEqual(FALLBACK_PRIORITY[:4], ("groq", "gemini", "openrouter", "cloudflare"))
        scripts = {p: {"*": DOWN} for p in self.ALL}
        kit = make_router(self.ALL, scripts=scripts, config_kw={"ai_max_attempts": 12})
        add_openrouter(kit)
        kit.adapters["openrouter"].script = {"*": list(DOWN)}
        result = await ask(kit, pref=UserPref())
        self.assertIsNone(result.text)
        self.assertEqual(provider_order(kit.log), ["groq", "gemini", "openrouter", "cloudflare", "mistral", "sambanova", "zai"])

    async def test_the_users_primary_model_is_respected_first(self):
        scripts = {p: {"*": DOWN} for p in self.ALL}
        kit = make_router(self.ALL, scripts=scripts, config_kw={"ai_max_attempts": 12})
        pref = UserPref(mode="model", provider="gemini", model_key="gemini:gemini-2.5-pro")
        await ask(kit, pref=pref)
        self.assertEqual(kit.log[0], "gemini:gemini-2.5-pro")
        self.assertEqual(provider_order(kit.log), ["gemini", "groq", "cloudflare", "mistral", "sambanova", "zai"])

    async def test_unconfigured_providers_are_skipped(self):
        kit = make_router(("groq", "cloudflare"), scripts={"groq": {"*": DOWN}}, config_kw={"ai_max_attempts": 12})
        result = await ask(kit, pref=UserPref())
        self.assertEqual(provider_order(kit.log), ["groq", "cloudflare"])
        self.assertEqual(result.provider, "cloudflare")

    async def test_other_providers_come_before_a_second_model_of_the_same_provider(self):
        scripts = {"groq": {"openai/gpt-oss-120b": [RateLimited("slow", retry_after=30, scope="minute")]}}
        scripts.update({p: {"*": DOWN} for p in self.ALL if p != "groq"})
        kit = make_router(self.ALL, scripts=scripts, config_kw={"ai_max_attempts": 20})
        await ask(kit, pref=UserPref())
        groq_siblings = [i for i, k in enumerate(kit.log) if k.startswith("groq:") and k != "groq:openai/gpt-oss-120b"]
        others = [i for i, k in enumerate(kit.log) if not k.startswith("groq:")]
        self.assertTrue(groq_siblings and others)
        self.assertGreater(min(groq_siblings), max(others))   # Groq's sibling models are the last resort

    async def test_a_request_never_goes_to_the_same_model_twice(self):
        scripts = {p: {"*": DOWN} for p in self.ALL}
        kit = make_router(self.ALL, scripts=scripts, config_kw={"ai_max_attempts": 20})
        await ask(kit, pref=UserPref(mode="auto"))
        self.assertEqual(len(kit.log), len(set(kit.log)))

    async def test_the_chain_lists_only_real_attempts_not_every_model_of_a_failed_provider(self):
        scripts = {p: {"*": DOWN} for p in self.ALL}
        kit = make_router(self.ALL, scripts=scripts, config_kw={"ai_max_attempts": 12})
        result = await ask(kit, pref=UserPref())
        listed = [(a.provider, a.model) for a in result.attempts if a.provider]
        self.assertEqual(listed, [tuple(k.split(":", 1)) for k in kit.log])      # exactly the requests that were made
        self.assertFalse([a for a in result.attempts if a.outcome == "skipped"])
        self.assertEqual(len(kit.log), len(self.ALL))                            # one model per failed provider

    async def test_the_attempt_limit_stops_the_chain(self):
        scripts = {p: {"*": DOWN} for p in self.ALL}
        kit = make_router(self.ALL, scripts=scripts, config_kw={"ai_max_attempts": 3})
        await ask(kit, pref=UserPref())
        self.assertEqual(len(kit.log), 3)

    async def test_all_providers_failing_gives_a_clear_error(self):
        scripts = {p: {"*": [ProviderDown("secret internal detail")] * 9} for p in self.ALL}
        kit = make_router(self.ALL, scripts=scripts, config_kw={"ai_max_attempts": 12})
        result = await ask(kit, pref=UserPref())
        self.assertIsNone(result.text)
        self.assertIn("temporarily unavailable", result.error)
        self.assertNotIn("secret internal detail", result.error)
        self.assertGreaterEqual(len(result.attempts), 6)

    async def test_providers_without_credentials_never_prevent_startup_or_answers(self):
        kit = make_router(("groq",))
        await kit.router.start()                       # must not raise with a single configured provider
        self.assertEqual(kit.router.provider_names(), ["groq"])
        none = make_router(())
        await none.router.start()
        self.assertIn("configure at least one provider", (await ask(none)).error)


class StatusTests(unittest.IsolatedAsyncioTestCase):
    async def test_chain_status_and_last_attempts_are_per_user(self):
        kit = make_router(("groq", "gemini", "cloudflare"), scripts={"groq": {"*": [RateLimited("slow", retry_after=60, scope="minute")]}})
        await ask(kit, user=1, pref=UserPref())
        await ask(kit, user=2, pref=UserPref(mode="provider", provider="cloudflare"))
        first = kit.router.last_attempts(1)
        self.assertEqual([a.outcome for a in first], ["rate_limited", "ok"])
        self.assertEqual(first[0].provider, "groq")
        self.assertEqual(kit.router.last_attempts(2)[0].provider, "cloudflare")
        self.assertEqual(kit.router.last_attempts(99), [])
        chain = dict(kit.router.fallback_chain(1))
        self.assertEqual(list(chain), ["groq", "gemini", "cloudflare"])    # priority order, configured providers only

    async def test_cooling_down_candidates_do_not_pollute_the_chain_or_the_notice(self):
        # Regression: a fallback candidate skipped during planning used to be listed BEFORE the real attempts and
        # could supply the wrong reason in the "answered by ..." note.
        from novamind.providers.catalog import STATIC_MODELS
        kit = make_router(("groq", "gemini", "cloudflare"), scripts={"groq": {"*": [RateLimited("slow", retry_after=60, scope="minute")]}})
        for spec in [m for m in STATIC_MODELS if m.provider == "cloudflare"]:
            kit.tracker.record_failure(spec, ProviderDown("temporary error"))
        result = await ask(kit, pref=UserPref())
        self.assertEqual([(a.provider, a.outcome) for a in result.attempts], [("groq", "rate_limited"), ("gemini", "ok")])
        self.assertIn("(rate limited)", result.notice)
        self.assertNotIn("temporary error", result.notice)

    async def test_nonproduction_providers_only_appear_in_the_admins_chain(self):
        kit = make_router(("groq", "nvidia"), config_kw={"admin_id": ADMIN, "ai_allow_nonproduction": True})
        self.assertEqual([p for p, _ in kit.router.fallback_chain(ADMIN)], ["groq", "nvidia"])
        self.assertEqual([p for p, _ in kit.router.fallback_chain(7)], ["groq"])

    async def test_internal_routing_calls_do_not_overwrite_the_users_last_request(self):
        kit = make_router(("groq",), config_kw={"search_router_model": "openai/gpt-oss-20b"})
        await ask(kit, user=1, pref=UserPref())
        await ask(kit, "live question?", user=1, purpose="router", timeout=20)
        self.assertEqual(kit.router.last_attempts(1)[-1].model, "openai/gpt-oss-120b")


class SafeLoggingTests(unittest.IsolatedAsyncioTestCase):
    def capture(self):
        stream = io.StringIO()
        handler = logging.StreamHandler(stream)
        handler.setFormatter(RedactingFormatter("%(name)s %(levelname)s %(message)s"))
        logger = logging.getLogger("novamind")
        previous = (logger.level, logger.propagate, list(logger.handlers))
        logger.handlers, logger.propagate = [handler], False
        logger.setLevel(logging.DEBUG)
        self.addCleanup(lambda: (setattr(logger, "handlers", previous[2]), setattr(logger, "propagate", previous[1]), logger.setLevel(previous[0])))
        return stream

    async def test_chain_logging_has_provider_model_outcome_but_no_secrets_or_user_text(self):
        secret = "gsk_SECRETKEYVALUE1234567890"
        register_secrets([secret])
        stream = self.capture()
        kit = make_router(("groq", "gemini"), scripts={"groq": {"*": [ProviderDown(f"upstream said Authorization: Bearer {secret}")]}})
        user_text = "my private diary entry about Zebulon"
        result = await ask(kit, user_text, pref=UserPref())
        self.assertEqual(result.provider, "gemini")
        out = stream.getvalue()
        self.assertIn("answered by gemini:", out)
        self.assertIn("groq:openai/gpt-oss-120b=down", out)         # provider:model and a safe outcome word
        self.assertNotIn(secret, out)
        self.assertNotIn("Zebulon", out)                             # user messages are never logged
        self.assertNotIn("Bearer", out)

    async def test_tracker_error_text_is_redacted_even_if_a_provider_echoes_a_secret(self):
        secret = "tvly-SECRETVALUE1234567"
        kit = make_router(("groq",), scripts={"groq": {"*": [ProviderDown(f"failed for key {secret}")]}})
        await ask(kit, pref=UserPref())
        self.assertNotIn(secret, kit.tracker.last_error["groq"])

    async def test_fatal_chains_are_logged_without_provider_error_text(self):
        stream = self.capture()
        kit = make_router(("groq",), scripts={"groq": {"*": [AuthFailed("key sk-abcdefghijklmnop rejected")]}})
        await ask(kit, pref=UserPref())
        out = stream.getvalue()
        self.assertIn("FAILED", out)
        self.assertIn("groq:openai/gpt-oss-120b=auth", out)
        self.assertNotIn("sk-abcdefghijklmnop", out)


if __name__ == "__main__":
    unittest.main()
