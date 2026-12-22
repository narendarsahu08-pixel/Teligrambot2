"""The real-API check script, exercised with FAKE HTTP (it never contacts a provider here)."""
import contextlib
import io
import os
import unittest
from unittest import mock

from novamind.config import load_config
from tests.helpers_ai import FakeHttp, openai_err, openai_ok, res
from tools import live_check


def config(**env):
    base = {"TELEGRAM_BOT_TOKEN": "t"}
    base.update(env)
    return load_config(base)


class LiveCheckTests(unittest.IsolatedAsyncioTestCase):
    async def test_dry_run_sends_nothing_and_lists_the_plan(self):
        http = FakeHttp()
        lines = []
        results = await live_check.run(config(GROQ_API_KEY="gk-secret-1234", GEMINI_API_KEY="gm-secret-1234"), http, dry_run=True, out=lines.append)
        self.assertEqual(http.requests, [])
        text = "\n".join(lines)
        self.assertIn("would test groq:openai/gpt-oss-20b", text)  # the fastest Groq model
        self.assertIn("Google Gemini: would test", text)
        self.assertIn("Mistral AI (Free mode): not configured (needs MISTRAL_API_KEY)", text)
        self.assertNotIn("secret", text)
        self.assertEqual(results["groq"], "skipped")

    async def test_each_provider_gets_exactly_one_tiny_request_to_one_verified_model(self):
        http = FakeHttp(openai_ok("pong"))
        lines = []
        results = await live_check.run(config(GROQ_API_KEY="gk-secret-1234"), http, providers=["groq"], out=lines.append)
        self.assertEqual(results, {"groq": "ok"})
        post = [r for r in http.requests if r.method == "POST"]
        self.assertLessEqual(len(http.requests) - len(post), 1)  # at most one GET (model-list check) besides the test request
        self.assertEqual(len(post), 1)
        self.assertEqual(post[0].json["max_tokens"], 20)
        self.assertEqual(post[0].json["model"], "openai/gpt-oss-20b")
        self.assertTrue(any("answered in" in l and "pong" in l for l in lines))

    async def test_failures_are_reported_without_secrets_and_never_fall_back(self):
        http = FakeHttp(openai_err(401, "Invalid API key gsk_abcdefghijklmnop12345"))
        lines = []
        results = await live_check.run(config(GROQ_API_KEY="gk-secret-1234", GEMINI_API_KEY="gm-secret-1234"), http, providers=["groq"], out=lines.append)
        self.assertEqual(results["groq"], "failed")
        text = "\n".join(lines)
        self.assertIn("FAILED", text)
        self.assertNotIn("gsk_abcdefghijklmnop12345", text)
        self.assertEqual([r.url for r in http.requests if r.method == "POST"], ["https://api.groq.com/openai/v1/chat/completions"])  # only Groq was contacted

    async def test_nonproduction_providers_need_the_explicit_private_testing_switch(self):
        lines = []
        results = await live_check.run(config(COHERE_API_KEY="co-key-1234", ADMIN_ID="42"), FakeHttp(), dry_run=True, out=lines.append)
        self.assertEqual(results["cohere"], "skipped")
        self.assertTrue(any("non-production provider (AI_ALLOW_NONPRODUCTION is false)" in l for l in lines))
        lines.clear()
        await live_check.run(config(COHERE_API_KEY="co-key-1234", ADMIN_ID="42", AI_ALLOW_NONPRODUCTION="true"), FakeHttp(), dry_run=True, out=lines.append)
        self.assertTrue(any("would test cohere:" in l for l in lines))

    async def test_unknown_provider_name(self):
        lines = []
        results = await live_check.run(config(GROQ_API_KEY="k1234567"), FakeHttp(), providers=["nope"], dry_run=True, out=lines.append)
        self.assertEqual(results, {"nope": "skipped"})


def by_model(mapping):
    """FakeHttp responder: the model named in the POST body decides the response; GETs fail quietly."""
    def respond(request):
        if request.method != "POST":
            return res(500)
        return mapping.get(request.json["model"], openai_err(404, "model not found"))
    return respond


GROQ = {"GROQ_API_KEY": "gk-secret-1234"}


class ModelSelectionTests(unittest.IsolatedAsyncioTestCase):
    async def run_check(self, mapping, models=None, providers=None, dry_run=False, **env):
        http = FakeHttp(by_model(mapping))
        lines = []
        results = await live_check.run(config(**{**GROQ, **env}), http, providers=providers, dry_run=dry_run, out=lines.append, models=models)
        return results, http, lines

    def posts(self, http):
        return [r.json["model"] for r in http.requests if r.method == "POST"]

    async def test_groq_120b_can_be_tested_on_its_own(self):
        results, http, lines = await self.run_check({"openai/gpt-oss-120b": openai_ok("pong")}, models=["openai/gpt-oss-120b"], providers=["groq"])
        self.assertEqual(results, {"groq:openai/gpt-oss-120b": "ok"})
        self.assertEqual(self.posts(http), ["openai/gpt-oss-120b"])   # the 20B model was never contacted
        self.assertTrue(any("groq:openai/gpt-oss-120b answered" in l for l in lines))

    async def test_a_failing_20b_does_not_affect_the_120b_result_and_is_reported_honestly(self):
        mapping = {"openai/gpt-oss-20b": openai_err(503, "model temporarily unavailable"), "openai/gpt-oss-120b": openai_ok("pong")}
        results, http, lines = await self.run_check(mapping, models=["groq:openai/gpt-oss-20b", "groq:openai/gpt-oss-120b"])
        self.assertEqual(results, {"groq:openai/gpt-oss-20b": "failed", "groq:openai/gpt-oss-120b": "ok"})
        text = "\n".join(lines)
        self.assertIn("groq:openai/gpt-oss-20b FAILED", text)           # the failure is shown, not hidden
        self.assertEqual(self.posts(http), ["openai/gpt-oss-20b", "openai/gpt-oss-120b"])  # each model pinned, no fallback between them

    async def test_default_run_is_unchanged_and_still_tests_the_fastest_groq_model(self):
        mapping = {"openai/gpt-oss-20b": openai_err(503, "unavailable"), "openai/gpt-oss-120b": openai_ok("pong")}
        results, http, _ = await self.run_check(mapping, providers=["groq"])   # no --model
        self.assertEqual(self.posts(http), ["openai/gpt-oss-20b"])
        self.assertEqual(results, {"groq": "failed"})

    async def test_nothing_is_reported_ok_without_a_real_answer(self):
        for response in (openai_ok(""), openai_err(500, "boom"), openai_err(429, "Too many requests"), res(200, {"choices": []}), openai_err(401, "bad key")):
            results, _, lines = await self.run_check({"openai/gpt-oss-120b": response}, models=["openai/gpt-oss-120b"])
            self.assertEqual(results, {"groq:openai/gpt-oss-120b": "failed"}, response.status)
            self.assertIn("FAILED", "\n".join(lines))
        results, http, _ = await self.run_check({}, models=["openai/gpt-oss-120b"], dry_run=True)
        self.assertEqual((results, http.requests), ({"groq:openai/gpt-oss-120b": "skipped"}, []))   # a dry run never says ok

    async def test_selectors_are_case_insensitive_and_accept_provider_prefix(self):
        for selector in ("OPENAI/GPT-OSS-120B", "groq:openai/gpt-oss-120b", "Groq:OpenAI/GPT-OSS-120b"):
            results, http, _ = await self.run_check({"openai/gpt-oss-120b": openai_ok("pong")}, models=[selector])
            self.assertEqual(results, {"groq:openai/gpt-oss-120b": "ok"}, selector)
            self.assertEqual(self.posts(http), ["openai/gpt-oss-120b"])

    async def test_duplicate_selectors_test_the_model_once(self):
        results, http, _ = await self.run_check({"openai/gpt-oss-120b": openai_ok("pong")}, models=["openai/gpt-oss-120b", "groq:openai/gpt-oss-120b"])
        self.assertEqual(self.posts(http), ["openai/gpt-oss-120b"])

    async def test_only_verified_free_models_can_be_selected(self):
        env = {"GEMINI_API_KEY": "gm-secret-1234"}
        refused_cases = {
            "gemini-4-argon": "denied by the free-only policy",                   # no free tier
            "gemini:gemini-3.1-pro-preview": "denied by the free-only policy",    # no free tier
            "llama-3.3-70b-versatile": "denied by the free-only policy",          # retired Groq model
            "some-new-paid-model": "not in the verified free catalog",
            "mistral-small-latest": "provider mistral is not configured",
            "groq:definitely-not-real": "not in the verified free catalog",
        }
        for selector, expected in refused_cases.items():
            results, http, lines = await self.run_check({}, models=[selector], **env)
            self.assertEqual(results, {selector: "refused"}, selector)
            self.assertIn(expected, "\n".join(lines), selector)
            self.assertEqual(self.posts(http), [], selector)  # refused models never get a chat request

    async def test_provider_filter_must_match_the_model(self):
        results, http, lines = await self.run_check({}, models=["openai/gpt-oss-120b"], providers=["gemini"], GEMINI_API_KEY="gm-secret-1234")
        self.assertEqual(results, {"openai/gpt-oss-120b": "refused"})
        self.assertIn("belongs to groq, which is not in --provider", "\n".join(lines))
        self.assertEqual(self.posts(http), [])

    async def test_nonproduction_models_need_the_private_testing_switch(self):
        results, http, lines = await self.run_check({}, models=["cohere:command-a-03-2025"], COHERE_API_KEY="co-key-1234", ADMIN_ID="42")
        self.assertEqual(results, {"cohere:command-a-03-2025": "refused"})
        self.assertEqual(self.posts(http), [])
        results, http, _ = await self.run_check({"command-a-03-2025": res(200, {"message": {"content": [{"type": "text", "text": "pong"}]}})},
                                                models=["cohere:command-a-03-2025"], COHERE_API_KEY="co-key-1234", ADMIN_ID="42", AI_ALLOW_NONPRODUCTION="true")
        self.assertEqual(results, {"cohere:command-a-03-2025": "ok"})

    async def test_secrets_never_appear_in_the_output(self):
        _, _, lines = await self.run_check({"openai/gpt-oss-120b": openai_err(401, "Invalid key gk-secret-1234 gsk_abcdefghijklmnop12345")}, models=["openai/gpt-oss-120b"])
        text = "\n".join(lines)
        self.assertNotIn("gk-secret-1234", text)
        self.assertNotIn("gsk_abcdefghijklmnop12345", text)


class FailureCategoryTests(unittest.IsolatedAsyncioTestCase):
    """Authentication errors, temporary unavailability and other failures are told apart."""

    async def check(self, response, **env):
        http = FakeHttp(by_model({"openai/gpt-oss-120b": response}))
        lines, categories = [], {}
        results = await live_check.run(config(**{**GROQ, **env}), http, models=["openai/gpt-oss-120b"], out=lines.append, categories=categories)
        return results, categories, "\n".join(lines)

    async def test_authentication_errors_are_not_reported_as_outages(self):
        for status in (401, 403):
            results, categories, text = await self.check(openai_err(status, "Invalid API key"))
            self.assertEqual(results, {"groq:openai/gpt-oss-120b": "failed"})
            self.assertEqual(categories["groq:openai/gpt-oss-120b"], "auth_error", status)
            self.assertIn("AUTHENTICATION ERROR", text)
            self.assertIn("a configuration problem, not an outage", text)
            self.assertNotIn("TEMPORARILY UNAVAILABLE", text)

    async def test_temporary_problems_are_not_reported_as_bad_credentials(self):
        cases = {
            "rate limit": openai_err(429, "Too many requests"),
            "server error": openai_err(503, "overloaded"),
            "bad gateway": res(502, None, text="Bad gateway"),
            "empty reply": openai_ok(""),
        }
        for name, response in cases.items():
            results, categories, text = await self.check(response)
            self.assertEqual(categories["groq:openai/gpt-oss-120b"], "temporary", name)
            self.assertIn("TEMPORARILY UNAVAILABLE", text, name)
            self.assertNotIn("AUTHENTICATION ERROR", text, name)
            self.assertEqual(results, {"groq:openai/gpt-oss-120b": "failed"})

    async def test_timeouts_are_temporary(self):
        from novamind.providers.http import HttpTimeout
        http = FakeHttp(HttpTimeout("timeout"))
        categories = {}
        await live_check.run(config(**GROQ), http, models=["openai/gpt-oss-120b"], out=lambda l: None, categories=categories)
        self.assertEqual(categories["groq:openai/gpt-oss-120b"], "temporary")

    async def test_other_failure_kinds(self):
        self.assertEqual((await self.check(openai_err(404, "The model does not exist")))[1]["groq:openai/gpt-oss-120b"], "model_unavailable")
        self.assertEqual((await self.check(openai_err(400, "context length exceeded")))[1]["groq:openai/gpt-oss-120b"], "request_rejected")
        blocked = res(200, {"choices": [{"message": {"content": ""}, "finish_reason": "content_filter"}]})
        self.assertEqual((await self.check(blocked))[1]["groq:openai/gpt-oss-120b"], "blocked")

    async def test_a_success_has_no_failure_category(self):
        results, categories, text = await self.check(openai_ok("pong"))
        self.assertEqual((results, categories), ({"groq:openai/gpt-oss-120b": "ok"}, {}))
        self.assertNotIn("FAILED", text)


class MissingCredentialTests(unittest.IsolatedAsyncioTestCase):
    async def test_an_explicitly_requested_provider_without_a_key_is_reported_by_variable_name_only(self):
        lines, categories = [], {}
        http = FakeHttp()
        results = await live_check.run(config(**GROQ), http, providers=["gemini"], out=lines.append, categories=categories)
        self.assertEqual(categories, {"gemini": "missing_credentials"})
        self.assertEqual(results, {"gemini": "skipped"})
        text = "\n".join(lines)
        self.assertIn("not configured (needs GEMINI_API_KEY)", text)
        self.assertNotIn("gk-secret-1234", text)                  # other keys are never echoed
        self.assertEqual([r for r in http.requests if r.method == "POST"], [])

    async def test_providers_that_were_not_requested_are_just_skipped_quietly(self):
        categories = {}
        await live_check.run(config(**GROQ), FakeHttp(), dry_run=True, out=lambda l: None, categories=categories)
        self.assertNotIn("gemini", categories)

    async def test_a_model_of_an_unconfigured_provider_is_reported_as_missing_credentials(self):
        categories = {}
        results = await live_check.run(config(**GROQ), FakeHttp(), models=["gemini:gemini-2.5-pro"], dry_run=True, out=lambda l: None, categories=categories)
        self.assertEqual(categories, {"gemini:gemini-2.5-pro": "missing_credentials"})
        self.assertEqual(results, {"gemini:gemini-2.5-pro": "refused"})

    async def test_nvidia_needs_both_a_key_and_the_private_testing_switch(self):
        lines = []
        results = await live_check.run(config(NVIDIA_API_KEY="nvapi-FAKE-KEY-1234567890", ADMIN_ID="42"), FakeHttp(), providers=["nvidia"],
                                       dry_run=True, out=lines.append)
        self.assertEqual(results, {"nvidia": "skipped"})
        self.assertTrue(any("non-production provider (AI_ALLOW_NONPRODUCTION is false)" in l for l in lines))
        lines.clear()
        await live_check.run(config(NVIDIA_API_KEY="nvapi-FAKE-KEY-1234567890", ADMIN_ID="42", AI_ALLOW_NONPRODUCTION="true"), FakeHttp(),
                             models=["nvidia/nemotron-3.5-super-vl-120b-a12b"], dry_run=True, out=lines.append)
        self.assertTrue(any("would test nvidia:nvidia/nemotron-3.5-super-vl-120b-a12b" in l for l in lines))
        self.assertNotIn("nvapi-FAKE-KEY", "\n".join(lines))


class SimulatedTransportTests(unittest.IsolatedAsyncioTestCase):
    """A mocked transport can never produce an unlabeled success."""

    async def test_fake_transports_are_labelled_simulated(self):
        lines = []
        await live_check.run(config(**GROQ), FakeHttp(openai_ok("pong")), models=["openai/gpt-oss-120b"], out=lines.append)
        self.assertTrue(lines[0].startswith("[SIMULATED TRANSPORT] this run does NOT contact a real provider"))
        for line in lines[1:]:
            if line.lstrip().startswith(("ok", "x ")) or "answered in" in line or "FAILED" in line:
                self.assertIn("[SIMULATED TRANSPORT]", line)

    async def test_only_the_real_httpx_transport_is_marked_real(self):
        from novamind.providers.http import HttpxClient
        self.assertIs(HttpxClient.is_real, True)
        self.assertFalse(getattr(FakeHttp(), "is_real", False))

    async def test_dry_runs_make_no_claims_so_they_are_not_labelled(self):
        lines = []
        await live_check.run(config(**GROQ), FakeHttp(), dry_run=True, out=lines.append)
        self.assertFalse(any("SIMULATED" in l for l in lines))

    async def test_a_real_looking_transport_is_labelled_real_only_when_it_says_so(self):
        class Real(FakeHttp):
            is_real = True
        lines = []
        await live_check.run(config(**GROQ), Real(openai_ok("pong")), models=["openai/gpt-oss-120b"], out=lines.append)
        self.assertFalse(any("SIMULATED" in l for l in lines))


class CommandLineTests(unittest.TestCase):
    def run_main(self, argv, env):
        buffer = io.StringIO()
        with mock.patch.dict(os.environ, {"TELEGRAM_BOT_TOKEN": "t", **env}, clear=True), contextlib.redirect_stdout(buffer):
            code = live_check.main(argv)
        return code, buffer.getvalue()

    def test_provider_and_model_flags_in_a_dry_run(self):
        code, output = self.run_main(["--provider", "groq", "--model", "openai/gpt-oss-120b", "--dry-run"], GROQ)
        self.assertEqual(code, 0)
        self.assertIn("would test groq:openai/gpt-oss-120b", output)
        self.assertNotIn("gpt-oss-20b", output)
        self.assertIn("0 ok, 0 failed, 0 refused, 1 skipped", output)

    def test_a_refused_model_gives_a_non_zero_exit_code(self):
        code, output = self.run_main(["--model", "gemini-4-argon", "--dry-run"], {**GROQ, "GEMINI_API_KEY": "gm-secret-1234"})
        self.assertEqual(code, 1)
        self.assertIn("REFUSED", output)
        self.assertIn("1 refused", output)

    def test_missing_credentials_for_a_requested_provider_give_exit_code_2(self):
        code, output = self.run_main(["--provider", "gemini", "--dry-run"], GROQ)
        self.assertEqual(code, 2)
        self.assertIn("not configured (needs GEMINI_API_KEY)", output)
        self.assertIn("missing_credentials 1", output)
        self.assertNotIn("gk-secret-1234", output)

    def test_no_keys_at_all_names_the_variables_but_never_values(self):
        code, output = self.run_main(["--provider", "cloudflare"], {})
        self.assertEqual(code, 2)
        self.assertIn("CLOUDFLARE_API_TOKEN, CLOUDFLARE_ACCOUNT_ID", output)

    def test_dry_runs_never_report_a_success(self):
        code, output = self.run_main(["--dry-run"], GROQ)
        self.assertEqual(code, 0)
        self.assertIn("0 ok", output)
        self.assertNotIn("answered in", output)

    def test_help_documents_the_new_option(self):
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer), self.assertRaises(SystemExit):
            live_check.main(["--help"])
        self.assertIn("--model", buffer.getvalue())


if __name__ == "__main__":
    unittest.main()
