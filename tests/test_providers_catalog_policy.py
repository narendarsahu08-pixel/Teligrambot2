"""Catalog audit, free-only policy and OpenRouter live discovery (all offline)."""
import dataclasses
import re
import unittest

from novamind.providers import catalog, discovery
from novamind.providers.catalog import DENIED, EXCLUDED_PROVIDERS, PROVIDERS, STATIC_MODELS
from novamind.providers.policy import FreePolicy
from novamind.providers.types import ModelSpec, PaidModelRefused

ADMIN = 4242


def spec(key):
    return catalog.find_static(key)


class CatalogAuditTests(unittest.TestCase):
    def test_every_model_has_a_verified_free_basis(self):
        for m in STATIC_MODELS:
            self.assertIn(m.provider, PROVIDERS, m.key)
            self.assertTrue(m.source.startswith("https://"), m.key)
            self.assertRegex(m.verified_on, r"^\d{4}-\d{2}-\d{2}$", m.key)
            self.assertTrue(m.free_basis.strip(), m.key)
            self.assertTrue(1 <= m.quality <= 10 and 1 <= m.speed <= 10, m.key)
            self.assertGreater(m.context, 0, m.key)
            self.assertFalse(m.dynamic, m.key)

    def test_keys_are_unique(self):
        keys = [m.key for m in STATIC_MODELS]
        self.assertEqual(len(keys), len(set(keys)))

    def test_no_static_model_is_denied(self):
        for m in STATIC_MODELS:
            self.assertEqual(catalog.denied_reason(m.provider, m.model_id), "", m.key)

    def test_no_openrouter_model_is_hardcoded(self):
        self.assertEqual([m for m in STATIC_MODELS if m.provider == "openrouter"], [])

    def test_provider_classes(self):
        self.assertEqual({n for n, p in PROVIDERS.items() if p.kind == "nonproduction"}, {"cohere", "nvidia"})
        for name in ("groq", "gemini", "mistral", "cloudflare", "sambanova", "zai", "openrouter"):
            self.assertEqual(PROVIDERS[name].kind, "standard")

    def test_required_environment_variables(self):
        self.assertEqual(PROVIDERS["cloudflare"].env_keys, ("CLOUDFLARE_API_TOKEN", "CLOUDFLARE_ACCOUNT_ID"))
        self.assertEqual(PROVIDERS["gemini"].env_keys, ("GEMINI_API_KEY",))
        for p in PROVIDERS.values():
            self.assertTrue(p.billing_advisory.strip(), p.name)

    def test_excluded_models_and_providers_are_really_excluded(self):
        ids = {m.model_id for m in STATIC_MODELS}
        # NOTE (2026-11-17): gemini-2.5-flash / -flash-lite were removed from this exclusion list because Google's official
        # pricing page now shows them as free of charge on the free tier (the condition set for including them).
        for excluded in ("gemini-3.1-pro-preview", "gemini-4-argon",
                         "@cf/moonshotai/kimi-k2.6", "@cf/moonshotai/kimi-k2.7-code", "@cf/zai-org/glm-5.2",
                         "llama-3.3-70b-versatile", "llama-3.1-8b-instant", "glm-5.1", "glm-4.7"):
            self.assertNotIn(excluded, ids)
        self.assertIn("gemini-3.1-pro-preview", DENIED["gemini"])
        self.assertIn("gemini-4-argon", DENIED["gemini"])
        ids = {m.key: m for m in STATIC_MODELS}
        for key in ("gemini:gemini-2.5-flash", "gemini:gemini-2.5-flash-lite"):
            self.assertIn(key, ids)
            self.assertEqual(ids[key].source, "https://ai.google.dev/gemini-api/docs/pricing")
            self.assertEqual(ids[key].verified_on, "2026-11-17")
        for name in ("cerebras", "github-models", "huggingface", "together"):
            self.assertIn(name, EXCLUDED_PROVIDERS)
            self.assertNotIn(name, PROVIDERS)

    def test_expected_free_models_are_present(self):
        wanted = {
            "groq:openai/gpt-oss-120b", "groq:openai/gpt-oss-20b", "groq:qwen/qwen3.8-27b",
            "gemini:gemini-2.5-pro", "gemini:gemini-3.8-flash", "mistral:mistral-small-latest",
            "cloudflare:@cf/zai-org/glm-4.7-flash", "sambanova:gpt-oss-120b", "zai:glm-4.7-flash",
            "cohere:command-a-plus-05-2026", "nvidia:meta/llama-3.3-70b-instruct",
        }
        self.assertTrue(wanted <= {m.key for m in STATIC_MODELS})


class PolicyTests(unittest.TestCase):
    def policy(self, **kw):
        return FreePolicy(**kw)

    def test_catalog_models_pass_for_everyone_except_nonproduction(self):
        pol = self.policy()
        for m in STATIC_MODELS:
            if PROVIDERS[m.provider].kind == "standard":
                pol.check(m, 1)
            else:
                with self.assertRaises(PaidModelRefused):
                    pol.check(m, 1)

    def test_forged_or_modified_specs_are_refused(self):
        pol = self.policy()
        real = spec("groq:openai/gpt-oss-120b")
        forged = dataclasses.replace(real, model_id="llama-3.3-70b-versatile")
        with self.assertRaises(PaidModelRefused):
            pol.check(forged)
        tweaked = dataclasses.replace(real, quality=10)
        with self.assertRaises(PaidModelRefused):
            pol.check(tweaked)
        invented = ModelSpec("groq", "some-new-model", "X", 5, 5, 8000, source="https://x.test", verified_on="2026-11-11", free_basis="trust me")
        with self.assertRaises(PaidModelRefused):
            pol.check(invented)

    def test_denied_models_are_refused_even_with_a_valid_looking_spec(self):
        pol = self.policy()
        for provider, model in (("gemini", "gemini-3.1-pro-preview"), ("cloudflare", "@cf/moonshotai/kimi-k2.6"), ("zai", "glm-4.7")):
            fake = ModelSpec(provider, model, "x", 5, 5, 8000, source="https://x.test", verified_on="2026-11-11", free_basis="x")
            with self.assertRaises(PaidModelRefused) as ctx:
                pol.check(fake)
            self.assertIn("denied", str(ctx.exception))

    def test_unknown_provider_refused(self):
        with self.assertRaises(PaidModelRefused):
            self.policy().check(ModelSpec("openai", "gpt-5", "x", 9, 9, 1, source="https://x", verified_on="2026-01-01", free_basis="x"))

    def test_disabled_provider_refused(self):
        pol = self.policy(disabled=["Gemini", " mistral "])
        for key in ("gemini:gemini-2.5-pro", "mistral:mistral-small-latest"):
            with self.assertRaises(PaidModelRefused):
                pol.check(spec(key))
        pol.check(spec("groq:openai/gpt-oss-20b"))

    def test_nonproduction_providers_are_admin_only_and_opt_in(self):
        cohere = spec("cohere:command-a-03-2025")
        nvidia = spec("nvidia:meta/llama-3.3-70b-instruct")
        for cfg in ({}, {"allow_nonproduction": False, "admin_id": ADMIN}):
            with self.assertRaises(PaidModelRefused):
                self.policy(**cfg).check(cohere, ADMIN)
        with self.assertRaises(PaidModelRefused):  # opted in, but no admin configured
            self.policy(allow_nonproduction=True).check(cohere, ADMIN)
        pol = self.policy(allow_nonproduction=True, admin_id=ADMIN)
        pol.check(cohere, ADMIN)
        pol.check(nvidia, ADMIN)
        for other in (1, 99, None):  # NEVER for other users
            with self.assertRaises(PaidModelRefused):
                pol.check(cohere, other)
            with self.assertRaises(PaidModelRefused):
                pol.check(nvidia, other)

    def test_openrouter_requires_live_verification(self):
        pol = self.policy()
        static_like = ModelSpec("openrouter", "foo/bar:free", "x", 5, 5, 8000, source="https://x", verified_on="2026-11-11", free_basis="x")
        with self.assertRaises(PaidModelRefused):
            pol.check(static_like)
        live = ModelSpec("openrouter", "foo/bar:free", "x", 5, 5, 8000, source=discovery.MODELS_URL, verified_on="2026-11-11",
                         free_basis="x", dynamic=True, zero_price_verified=True)
        with self.assertRaises(PaidModelRefused):  # not registered yet
            pol.check(live)
        self.assertEqual(pol.register_dynamic([live]), 1)
        pol.check(live, 5)
        # a different object with the same key but altered fields is not the verified one
        with self.assertRaises(PaidModelRefused):
            pol.check(dataclasses.replace(live, quality=9))

    def test_register_dynamic_drops_unverified_and_paid_looking_ids(self):
        pol = self.policy()
        base = dict(provider="openrouter", label="x", quality=5, speed=5, context=8000, source=discovery.MODELS_URL,
                    verified_on="2026-11-11", free_basis="x", dynamic=True)
        specs = [
            ModelSpec(model_id="a/b:free", zero_price_verified=True, **base),
            ModelSpec(model_id="a/c:free", zero_price_verified=False, **base),
            ModelSpec(model_id="a/paid", zero_price_verified=True, **base),
            ModelSpec(model_id="openrouter/free", zero_price_verified=True, **base),
        ]
        self.assertEqual(pol.register_dynamic(specs), 1)
        self.assertEqual([m.model_id for m in pol.all_models() if m.provider == "openrouter"], ["a/b:free"])

    def test_extra_models_can_never_bypass_verification(self):
        pol = self.policy()
        base = dict(provider="openrouter", label="x", quality=5, speed=5, context=8000, source=discovery.MODELS_URL,
                    verified_on="2026-11-11", free_basis="x", dynamic=True, zero_price_verified=True)
        verified = {"openrouter:ok/model:free": ModelSpec(model_id="ok/model:free", **base)}
        accepted, rejected = pol.resolve_extra(
            ["openrouter:ok/model:free", "openrouter:ok/model", "openrouter:not/listed:free",
             "gemini:gemini-4-argon", "groq:llama-3.3-70b-versatile", "cohere:command-a-03-2025", "random-id", ""],
            verified,
        )
        self.assertEqual(accepted, ["openrouter:ok/model:free"])
        self.assertEqual(len(rejected), 6)
        rejected_entries = {e for e, _ in rejected}
        self.assertIn("gemini:gemini-4-argon", rejected_entries)
        self.assertIn("openrouter:ok/model", rejected_entries)


def or_item(model_id, prompt="0", completion="0", pricing_extra=None, **extra):
    pricing = {"prompt": prompt, "completion": completion}
    pricing.update(pricing_extra or {})
    item = {"id": model_id, "name": model_id.split("/")[-1], "context_length": 32000, "pricing": pricing}
    item.update(extra)
    return item


class DiscoveryTests(unittest.TestCase):
    def test_accepts_only_zero_price_free_text_models(self):
        payload = {"data": [
            or_item("a/free-model:free"),
            or_item("b/paid-but-labelled:free", prompt="0.0000001"),
            or_item("c/paid-model", prompt="0"),                       # no :free suffix
            {"id": "d/no-pricing:free", "context_length": 8000},
            or_item("e/image-model:free", architecture={"output_modalities": ["image"]}),
            or_item("f/text-model:free", architecture={"output_modalities": ["text"]}),
            or_item("g/odd-price:free", pricing_extra={"request": "0.5"}),
            or_item("h/extra-zero:free", pricing_extra={"request": "0", "image": "0"}),
            "garbage",
        ]}
        defaults, verified, rejected = discovery.parse_models(payload, "2026-11-11")
        self.assertEqual(sorted(verified), ["openrouter:a/free-model:free", "openrouter:f/text-model:free", "openrouter:h/extra-zero:free"])
        self.assertEqual(rejected["b/paid-but-labelled:free"], "has a non-zero price")
        self.assertIn("d/no-pricing:free", rejected)
        self.assertIn("e/image-model:free", rejected)
        self.assertIn("g/odd-price:free", rejected)
        for s in defaults:
            self.assertTrue(s.dynamic and s.zero_price_verified and s.model_id.endswith(":free"))

    def test_cap_and_extras(self):
        payload = {"data": [or_item(f"m/model-{i}:free", context_length=1000 * (i + 1)) for i in range(5)]}
        defaults, verified, _ = discovery.parse_models(payload, "2026-11-11", max_models=2)
        self.assertEqual([s.model_id for s in defaults], ["m/model-4:free", "m/model-3:free"])
        defaults, _, _ = discovery.parse_models(payload, "2026-11-11", max_models=2, extra_ids=["openrouter:m/model-0:free", "openrouter:nope:free"])
        self.assertEqual([s.model_id for s in defaults][-1], "m/model-0:free")
        self.assertEqual(len(defaults), 3)

    def test_size_and_capability_hints(self):
        payload = {"data": [or_item("vendor/big-coder-120b:free"), or_item("vendor/tiny-3b:free")]}
        _, verified, _ = discovery.parse_models(payload, "2026-11-11")
        big, tiny = verified["openrouter:vendor/big-coder-120b:free"], verified["openrouter:vendor/tiny-3b:free"]
        self.assertGreater(big.quality, tiny.quality)
        self.assertIn("code", big.strengths)

    def test_bad_payloads(self):
        for bad in (None, [], {}, {"data": "x"}):
            defaults, verified, rejected = discovery.parse_models(bad, "2026-11-11")
            self.assertEqual((defaults, verified), ([], {}))


if __name__ == "__main__":
    unittest.main()
