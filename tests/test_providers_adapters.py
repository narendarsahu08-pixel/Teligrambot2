"""Every adapter against MOCKED HTTP responses (no real API is called)."""
import base64
import unittest

from novamind.providers import adapters as A
from novamind.providers.catalog import PROVIDERS, find_static
from novamind.providers.http import HttpError, HttpTimeout
from novamind.providers.types import (
    AuthFailed, BadRequest, ContentBlocked, ModelNotAvailable, ProviderDown, RateLimited,
)
from tests.helpers_ai import FakeHttp, openai_err, openai_ok, res

MSGS = [{"role": "system", "content": "be nice"}, {"role": "user", "content": "hi"}]


def make(cls, provider, http, key="KEY-123456", account=None):
    return cls(PROVIDERS[provider], key, http, account_id=account)


async def call(adapter, spec_key, http_error_expected=None, max_tokens=300):
    return await adapter.chat(find_static(spec_key), MSGS, max_tokens=max_tokens, timeout=12.0)


class HelperTests(unittest.TestCase):
    def test_parse_duration(self):
        cases = {"2m59.56s": 179.56, "34s": 34.0, "1h2m": 3720.0, "500ms": 0.5, "12": 12.0, "7.66s": 7.66, "1m": 60.0}
        for raw, expected in cases.items():
            self.assertAlmostEqual(A.parse_duration(raw), expected, places=2, msg=raw)
        for bad in (None, "", "soon", "abc1s"):
            self.assertIsNone(A.parse_duration(bad), bad)

    def test_rate_headers_report_only_what_is_sent(self):
        info = A.parse_rate_headers({"x-ratelimit-remaining-requests": "950", "x-ratelimit-limit-requests": "1000",
                                     "x-ratelimit-remaining-tokens": "7000", "x-ratelimit-reset-requests": "1m30s"},
                                    requests_scope="day", tokens_scope="minute")
        self.assertEqual((info.requests_remaining, info.requests_limit, info.requests_scope), (950, 1000, "day"))
        self.assertEqual((info.tokens_remaining, info.tokens_limit), (7000, None))  # limit not sent -> stays None
        self.assertEqual(info.reset_seconds, 90.0)
        self.assertIsNone(A.parse_rate_headers({"content-type": "json"}))
        daily = A.parse_rate_headers({"x-ratelimit-remaining-requests-day": "5"})
        self.assertEqual((daily.requests_remaining, daily.requests_scope), (5, "day"))

    def test_error_message_shapes(self):
        self.assertEqual(A.error_message({"error": {"message": "a"}}), "a")
        self.assertEqual(A.error_message({"error": "b"}), "b")
        self.assertEqual(A.error_message({"message": "c"}), "c")
        self.assertEqual(A.error_message({"errors": [{"message": "d"}]}), "d")
        self.assertEqual(A.error_message([{"error": {"message": "e"}}]), "e")
        self.assertEqual(A.error_message(None, "fallback"), "fallback")

    def test_strip_reasoning(self):
        self.assertEqual(A.strip_reasoning("<think>secret plan</think>\nAnswer"), "Answer")

    def test_retry_after(self):
        self.assertEqual(A.retry_after_seconds({"retry-after": "12"}), 12.0)
        self.assertIsNone(A.retry_after_seconds({"retry-after": "Wed, 21 Oct"}))
        self.assertIsNone(A.retry_after_seconds({}))

    def test_neuron_estimate(self):
        known = A.estimate_neurons("@cf/meta/llama-3.1-8b-instruct", 1000, 500)
        self.assertEqual(known, int((1000 * 25608 + 500 * 75147) / 1e6) + 1)
        unknown = A.estimate_neurons("@cf/zai-org/glm-4.7-flash", 1000, 500)
        self.assertGreater(unknown, known)  # unknown models use the conservative upper bound


class OpenAICompatTests(unittest.IsolatedAsyncioTestCase):
    async def test_groq_request_shape_and_parsing(self):
        http = FakeHttp(openai_ok("Hi there", 20, 5, headers={"x-ratelimit-remaining-requests": "990", "x-ratelimit-limit-requests": "1000",
                                                              "x-ratelimit-remaining-tokens": "7500"}))
        out = await call(make(A.GroqAdapter, "groq", http), "groq:openai/gpt-oss-120b")
        req = http.last
        self.assertEqual((req.method, req.url), ("POST", "https://api.groq.com/openai/v1/chat/completions"))
        self.assertEqual(req.headers["Authorization"], "Bearer KEY-123456")
        self.assertEqual(req.json, {"model": "openai/gpt-oss-120b", "messages": MSGS, "max_tokens": 300})
        self.assertEqual(req.timeout, 12.0)
        self.assertEqual((out.text, out.input_tokens, out.output_tokens), ("Hi there", 20, 5))
        self.assertEqual((out.rate.requests_remaining, out.rate.requests_scope, out.rate.tokens_scope), (990, "day", "minute"))

    async def test_no_tools_or_billing_options_are_ever_sent(self):
        for cls, provider, spec in ((A.GroqAdapter, "groq", "groq:openai/gpt-oss-20b"), (A.MistralAdapter, "mistral", "mistral:mistral-small-latest"),
                                    (A.SambaNovaAdapter, "sambanova", "sambanova:gpt-oss-120b"), (A.ZaiAdapter, "zai", "zai:glm-4.7-flash")):
            http = FakeHttp(openai_ok())
            await call(make(cls, provider, http), spec)
            body = http.last.json
            self.assertEqual(set(body), {"model", "messages", "max_tokens"}, provider)

    async def test_urls_per_provider(self):
        expected = {
            ("mistral", A.MistralAdapter, "mistral:mistral-small-latest"): "https://api.mistral.ai/v1/chat/completions",
            ("sambanova", A.SambaNovaAdapter, "sambanova:gpt-oss-120b"): "https://api.sambanova.ai/v1/chat/completions",
            ("zai", A.ZaiAdapter, "zai:glm-4.5-flash"): "https://api.z.ai/api/paas/v4/chat/completions",
            ("nvidia", A.NvidiaAdapter, "nvidia:meta/llama-3.3-70b-instruct"): "https://integrate.api.nvidia.com/v1/chat/completions",
        }
        for (provider, cls, spec), url in expected.items():
            http = FakeHttp(openai_ok())
            await call(make(cls, provider, http), spec)
            self.assertEqual(http.last.url, url)

    async def test_reasoning_is_stripped_and_list_content_joined(self):
        http = FakeHttp(openai_ok("<think>hmm</think>Final answer"))
        self.assertEqual((await call(make(A.GroqAdapter, "groq", http), "groq:openai/gpt-oss-20b")).text, "Final answer")
        http = FakeHttp(openai_ok(content=[{"type": "text", "text": "A"}, {"type": "text", "text": "B"}]))
        self.assertEqual((await call(make(A.MistralAdapter, "mistral", http), "mistral:mistral-small-latest")).text, "AB")

    async def test_bad_bodies(self):
        cases = [
            (res(200, {"choices": []}), ProviderDown),
            (res(200, {"nope": 1}), ProviderDown),
            (res(200, None), ProviderDown),
            (openai_ok(""), ProviderDown),
            (res(200, {"choices": [{"message": {"content": ""}, "finish_reason": "content_filter"}]}), ContentBlocked),
        ]
        for response, exc in cases:
            with self.assertRaises(exc, msg=str(response)):
                await call(make(A.GroqAdapter, "groq", FakeHttp(response)), "groq:openai/gpt-oss-20b")

    async def test_error_status_mapping(self):
        cases = [
            (openai_err(401, "Invalid API Key"), AuthFailed),
            (openai_err(403, "Forbidden"), AuthFailed),
            (openai_err(403, "This model requires a paid plan"), ModelNotAvailable),
            (openai_err(402, "Payment Required"), ModelNotAvailable),
            (openai_err(404, "The model does not exist"), ModelNotAvailable),
            (openai_err(400, "The model `x` has been decommissioned"), ModelNotAvailable),
            (openai_err(400, "context length exceeded"), BadRequest),
            (openai_err(413, "Request too large"), BadRequest),
            (openai_err(500, "oops"), ProviderDown),
            (openai_err(503, "overloaded"), ProviderDown),
            (res(502, None, text="Bad Gateway"), ProviderDown),
        ]
        for response, exc in cases:
            with self.assertRaises(exc, msg=str(response.status)):
                await call(make(A.GroqAdapter, "groq", FakeHttp(response)), "groq:openai/gpt-oss-20b")

    async def test_rate_limit_scopes_and_retry_after(self):
        cases = [
            ("Rate limit reached for model on requests per day (RPD): Limit 1000", "daily"),
            ("Rate limit reached ... on tokens per minute (TPM): Limit 8000", "minute"),
            ("Too many requests", "minute"),
            ("something odd", "unknown"),
        ]
        for message, scope in cases:
            with self.assertRaises(RateLimited) as ctx:
                await call(make(A.GroqAdapter, "groq", FakeHttp(openai_err(429, message, headers={"retry-after": "17"}))), "groq:openai/gpt-oss-20b")
            self.assertEqual((ctx.exception.scope, ctx.exception.retry_after), (scope, 17.0), message)

    async def test_network_failures_become_provider_down(self):
        for failure in (HttpTimeout("timeout"), HttpError("ConnectError")):
            with self.assertRaises(ProviderDown):
                await call(make(A.GroqAdapter, "groq", FakeHttp(failure)), "groq:openai/gpt-oss-20b")

    async def test_list_model_ids(self):
        http = FakeHttp(res(200, {"data": [{"id": "a"}, {"id": "b"}, {"nope": 1}]}))
        self.assertEqual(await make(A.GroqAdapter, "groq", http).list_model_ids(), {"a", "b"})
        self.assertEqual(http.last.url, "https://api.groq.com/openai/v1/models")
        for bad in (res(500), res(200, {"data": "x"}), HttpError("x")):
            self.assertIsNone(await make(A.GroqAdapter, "groq", FakeHttp(bad)).list_model_ids())
        self.assertIsNone(await make(A.ZaiAdapter, "zai", FakeHttp()).list_model_ids())  # no list endpoint

    async def test_zai_specific_codes(self):
        with self.assertRaises(ModelNotAvailable):
            await call(make(A.ZaiAdapter, "zai", FakeHttp(res(400, {"error": {"code": "1113", "message": "Insufficient balance"}}))), "zai:glm-4.7-flash")
        with self.assertRaises(RateLimited) as ctx:
            await call(make(A.ZaiAdapter, "zai", FakeHttp(res(429, {"error": {"code": "1308", "message": "Usage limit reached"}}))), "zai:glm-4.7-flash")
        self.assertEqual(ctx.exception.scope, "daily")

    async def test_openrouter_specifics(self):
        from novamind.providers.catalog import ModelSpec
        spec = ModelSpec("openrouter", "a/b:free", "x", 5, 5, 8000, source="https://x", verified_on="2026-11-11", free_basis="x", dynamic=True, zero_price_verified=True)
        http = FakeHttp(openai_ok())
        await make(A.OpenRouterAdapter, "openrouter", http).chat(spec, MSGS, max_tokens=50, timeout=5)
        self.assertEqual(http.last.headers["X-Title"], "NovaMind AI")
        self.assertEqual(http.last.json["model"], "a/b:free")
        with self.assertRaises(AuthFailed):  # negative balance blocks even free models; nothing is ever topped up
            await make(A.OpenRouterAdapter, "openrouter", FakeHttp(openai_err(402, "Insufficient credits"))).chat(spec, MSGS, max_tokens=50, timeout=5)
        with self.assertRaises(RateLimited) as ctx:
            await make(A.OpenRouterAdapter, "openrouter", FakeHttp(openai_err(429, "Rate limit exceeded: free-models-per-day", headers={"retry-after": "3600"}))).chat(spec, MSGS, max_tokens=50, timeout=5)
        self.assertEqual(ctx.exception.scope, "daily")
        http = FakeHttp(res(200, {"data": {"usage": 0, "is_free_tier": True}}))
        self.assertEqual((await make(A.OpenRouterAdapter, "openrouter", http).key_info())["is_free_tier"], True)
        self.assertTrue(http.last.url.endswith("/key"))
        self.assertIsNone(await make(A.OpenRouterAdapter, "openrouter", FakeHttp(res(401))).key_info())


class GeminiTests(unittest.IsolatedAsyncioTestCase):
    def gem(self, *items):
        http = FakeHttp(*items)
        return make(A.GeminiAdapter, "gemini", http), http

    def ok(self, text="Hello", parts=None):
        return res(200, {"candidates": [{"content": {"parts": parts or [{"text": text}]}, "finishReason": "STOP"}],
                         "usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 4}})

    async def test_native_request_shape(self):
        adapter, http = self.gem(self.ok("Hello"))
        messages = [{"role": "system", "content": "S1"}, {"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"},
                    {"role": "user", "content": "q2"}, {"role": "user", "content": "q3"}]
        out = await adapter.chat(find_static("gemini:gemini-2.5-pro"), messages, max_tokens=400, timeout=9)
        req = http.last
        self.assertEqual(req.url, "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:generateContent")
        self.assertEqual(req.headers["x-goog-api-key"], "KEY-123456")  # key in a header, never in the URL
        self.assertNotIn("KEY-123456", req.url)
        self.assertEqual(req.json["systemInstruction"], {"parts": [{"text": "S1"}]})
        self.assertEqual([c["role"] for c in req.json["contents"]], ["user", "model", "user"])
        self.assertEqual(req.json["contents"][2]["parts"][0]["text"], "q2\n\nq3")  # consecutive user turns merged
        self.assertEqual(req.json["generationConfig"], {"maxOutputTokens": 400})
        self.assertEqual(set(req.json), {"contents", "generationConfig", "systemInstruction"})  # no tools / grounding
        self.assertEqual((out.text, out.input_tokens, out.output_tokens), ("Hello", 9, 4))

    async def test_conversation_must_start_with_user(self):
        adapter, http = self.gem(self.ok())
        await adapter.chat(find_static("gemini:gemini-3.8-flash"), [{"role": "assistant", "content": "earlier"}, {"role": "user", "content": "q"}], max_tokens=10, timeout=5)
        self.assertEqual(http.last.json["contents"][0]["role"], "user")

    async def test_thought_parts_are_not_shown(self):
        adapter, _ = self.gem(self.ok(parts=[{"text": "private reasoning", "thought": True}, {"text": "Visible"}]))
        self.assertEqual((await adapter.chat(find_static("gemini:gemini-2.5-pro"), MSGS, max_tokens=10, timeout=5)).text, "Visible")

    async def test_blocked_and_empty_replies(self):
        for response, exc in (
            (res(200, {"promptFeedback": {"blockReason": "SAFETY"}}), ContentBlocked),
            (res(200, {"candidates": [{"content": {"parts": []}, "finishReason": "SAFETY"}]}), ContentBlocked),
            (res(200, {"candidates": [{"content": {"parts": []}, "finishReason": "STOP"}]}), ProviderDown),
            (res(200, {"candidates": []}), ProviderDown),
            (res(200, None), ProviderDown),
        ):
            adapter, _ = self.gem(response)
            with self.assertRaises(exc):
                await adapter.chat(find_static("gemini:gemini-2.5-pro"), MSGS, max_tokens=10, timeout=5)

    def quota_error(self, quota_id, retry="34s", message="Quota exceeded for metric"):
        return res(429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": message, "details": [
            {"@type": "type.googleapis.com/google.rpc.QuotaFailure", "violations": [{"quotaId": quota_id, "quotaMetric": "generate_content_free_tier_requests"}]},
            {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": retry}]}})

    async def test_rate_limit_scopes_from_quota_details(self):
        for quota_id, scope in (("GenerateRequestsPerDayPerProjectPerModel-FreeTier", "daily"), ("GenerateRequestsPerMinutePerProjectPerModel-FreeTier", "minute")):
            adapter, _ = self.gem(self.quota_error(quota_id))
            with self.assertRaises(RateLimited) as ctx:
                await adapter.chat(find_static("gemini:gemini-2.5-pro"), MSGS, max_tokens=10, timeout=5)
            self.assertEqual((ctx.exception.scope, ctx.exception.retry_after), (scope, 34.0))

    async def test_zero_limit_means_no_free_quota_so_model_is_skipped(self):
        adapter, _ = self.gem(self.quota_error("x", message="Quota exceeded ... limit: 0, model: gemini-x"))
        with self.assertRaises(ModelNotAvailable):
            await adapter.chat(find_static("gemini:gemini-2.5-pro"), MSGS, max_tokens=10, timeout=5)

    async def test_error_statuses(self):
        for response, exc in (
            (res(400, {"error": {"message": "API key not valid. Please pass a valid API key."}}), AuthFailed),
            (res(403, {"error": {"message": "Permission denied"}}), AuthFailed),
            (res(404, {"error": {"message": "models/x is not found"}}), ModelNotAvailable),
            (res(500, {"error": {"message": "Internal"}}), ProviderDown),
            (res(400, {"error": {"message": "Request contains an invalid argument"}}), BadRequest),
        ):
            adapter, _ = self.gem(response)
            with self.assertRaises(exc):
                await adapter.chat(find_static("gemini:gemini-2.5-pro"), MSGS, max_tokens=10, timeout=5)

    async def test_list_model_ids_strips_prefix(self):
        adapter, http = self.gem(res(200, {"models": [{"name": "models/gemini-2.5-pro"}, {"name": "models/gemini-3.8-flash"}]}))
        self.assertEqual(await adapter.list_model_ids(), {"gemini-2.5-pro", "gemini-3.8-flash"})
        self.assertIn("pageSize=200", http.last.url)


class CohereTests(unittest.IsolatedAsyncioTestCase):
    def ok(self, blocks=None):
        return res(200, {"message": {"role": "assistant", "content": blocks or [{"type": "text", "text": "Hi from Cohere"}]},
                         "usage": {"tokens": {"input_tokens": 12, "output_tokens": 6}}})

    async def test_native_v2_chat(self):
        http = FakeHttp(self.ok())
        out = await make(A.CohereAdapter, "cohere", http).chat(find_static("cohere:command-a-03-2025"), MSGS, max_tokens=100, timeout=8)
        self.assertEqual((http.last.method, http.last.url), ("POST", "https://api.cohere.com/v2/chat"))
        self.assertEqual(http.last.json, {"model": "command-a-03-2025", "messages": MSGS, "max_tokens": 100})
        self.assertEqual((out.text, out.input_tokens, out.output_tokens), ("Hi from Cohere", 12, 6))

    async def test_thinking_blocks_are_not_shown(self):
        http = FakeHttp(self.ok([{"type": "thinking", "thinking": "hidden"}, {"type": "text", "text": "Answer"}]))
        out = await make(A.CohereAdapter, "cohere", http).chat(find_static("cohere:command-a-03-2025"), MSGS, max_tokens=10, timeout=5)
        self.assertEqual(out.text, "Answer")

    async def test_trial_key_monthly_limit_vs_minute_limit(self):
        for message, scope in (("You are using a Trial key, which is limited to 1000 API calls / month.", "monthly"), ("Too many requests", "minute")):
            http = FakeHttp(res(429, {"message": message}, headers={"retry-after": "30"}))
            with self.assertRaises(RateLimited) as ctx:
                await make(A.CohereAdapter, "cohere", http).chat(find_static("cohere:command-a-03-2025"), MSGS, max_tokens=10, timeout=5)
            self.assertEqual(ctx.exception.scope, scope)

    async def test_errors(self):
        for response, exc in ((res(401, {"message": "invalid api token"}), AuthFailed), (res(404, {"message": "model not found"}), ModelNotAvailable),
                              (res(503, {"message": "down"}), ProviderDown), (res(200, {"message": {"content": []}}), ProviderDown)):
            with self.assertRaises(exc):
                await make(A.CohereAdapter, "cohere", FakeHttp(response)).chat(find_static("cohere:command-a-03-2025"), MSGS, max_tokens=10, timeout=5)


class CloudflareTests(unittest.IsolatedAsyncioTestCase):
    def cf(self, *items, account="ACC123"):
        http = FakeHttp(*items)
        return make(A.CloudflareAdapter, "cloudflare", http, key="CF-TOKEN-999", account=account), http

    def cf_err(self, status, code, message="err"):
        return res(status, {"success": False, "errors": [{"code": code, "message": message}], "result": None})

    async def test_official_run_endpoint_and_openai_shaped_response_with_neurons(self):
        adapter, http = self.cf(openai_ok("Hello CF", 1000, 500))
        out = await adapter.chat(find_static("cloudflare:@cf/meta/llama-3.1-8b-instruct"), MSGS, max_tokens=64, timeout=7)
        # Official Workers AI REST format: .../accounts/{ACCOUNT_ID}/ai/run/{MODEL_ID} (model ID in the path, slashes kept)
        self.assertEqual(http.last.url, "https://api.cloudflare.com/client/v4/accounts/ACC123/ai/run/@cf/meta/llama-3.1-8b-instruct")
        self.assertEqual(http.last.headers["Authorization"], "Bearer CF-TOKEN-999")
        self.assertEqual(http.last.json, {"messages": MSGS, "max_tokens": 64})   # no "model" key: it is in the URL
        self.assertEqual(out.text, "Hello CF")
        self.assertEqual(out.est_neurons, A.estimate_neurons("@cf/meta/llama-3.1-8b-instruct", 1000, 500))

    async def test_native_envelope_response_is_understood(self):
        adapter, _ = self.cf(res(200, {"success": True, "result": {"response": "native text", "usage": {"prompt_tokens": 5, "completion_tokens": 2}}}))
        out = await adapter.chat(find_static("cloudflare:@cf/zai-org/glm-4.7-flash"), MSGS, max_tokens=10, timeout=5)
        self.assertEqual((out.text, out.input_tokens), ("native text", 5))

    async def test_missing_account_id(self):
        adapter, http = self.cf(openai_ok(), account=None)
        with self.assertRaises(AuthFailed):
            await adapter.chat(find_static("cloudflare:@cf/zai-org/glm-4.7-flash"), MSGS, max_tokens=10, timeout=5)
        self.assertEqual(http.requests, [])  # nothing was sent

    async def test_cloudflare_error_codes(self):
        cases = [
            (self.cf_err(429, 3036, "you have used up your daily free allocation"), RateLimited),
            (self.cf_err(403, 5035, "model requires Workers Paid"), ModelNotAvailable),
            (self.cf_err(404, 5007, "No such model"), ModelNotAvailable),
            (self.cf_err(503, 3040, "out of capacity"), ProviderDown),
            (self.cf_err(401, 10000, "Authentication error"), AuthFailed),
            (res(403, {"errors": [{"code": 1234, "message": "upgrade to the paid plan"}]}), ModelNotAvailable),
        ]
        for response, exc in cases:
            adapter, _ = self.cf(response)
            with self.assertRaises(exc, msg=str(response.data)):
                await adapter.chat(find_static("cloudflare:@cf/zai-org/glm-4.7-flash"), MSGS, max_tokens=10, timeout=5)

    async def test_daily_allocation_error_is_scoped_daily(self):
        adapter, _ = self.cf(self.cf_err(429, 3036, "daily free allocation"))
        with self.assertRaises(RateLimited) as ctx:
            await adapter.chat(find_static("cloudflare:@cf/zai-org/glm-4.7-flash"), MSGS, max_tokens=10, timeout=5)
        self.assertEqual(ctx.exception.scope, "daily")


class FactoryTests(unittest.TestCase):
    def test_only_fully_configured_providers_are_built(self):
        creds = {
            "groq": {"GROQ_API_KEY": "k"},
            "gemini": {"GEMINI_API_KEY": ""},
            "cloudflare": {"CLOUDFLARE_API_TOKEN": "t"},           # account id missing
            "cohere": {"COHERE_API_KEY": "c"},
            "nvidia": {"NVIDIA_API_KEY": "n"},
        }
        built = A.build_adapters(creds, FakeHttp())
        self.assertEqual(sorted(built), ["cohere", "groq", "nvidia"])
        self.assertIsInstance(built["groq"], A.GroqAdapter)
        self.assertIsInstance(built["cohere"], A.CohereAdapter)
        creds["cloudflare"]["CLOUDFLARE_ACCOUNT_ID"] = "acc"
        self.assertIn("cloudflare", A.build_adapters(creds, FakeHttp()))

    def test_native_adapters_are_used_where_openai_shim_is_not_enough(self):
        creds = {n: {k: "x" for k in p.env_keys} for n, p in PROVIDERS.items()}
        built = A.build_adapters(creds, FakeHttp())
        self.assertEqual(set(built), set(PROVIDERS))
        self.assertIsInstance(built["gemini"], A.GeminiAdapter)
        self.assertIsInstance(built["cohere"], A.CohereAdapter)
        self.assertIsInstance(built["cloudflare"], A.CloudflareAdapter)
        for name in ("groq", "mistral", "sambanova", "nvidia", "zai", "openrouter"):
            self.assertIsInstance(built[name], A.OpenAICompatAdapter)


if __name__ == "__main__":
    unittest.main()
