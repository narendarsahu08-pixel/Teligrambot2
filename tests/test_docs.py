"""Documentation must agree with the code that enforces the policy."""
import pathlib
import unittest

from novamind.providers.catalog import DENIED, EXCLUDED_PROVIDERS, PROVIDERS, STATIC_MODELS

ROOT = pathlib.Path(__file__).resolve().parents[1]


class DocsMatchCodeTests(unittest.TestCase):
    def setUp(self):
        self.providers_md = (ROOT / "PROVIDERS.md").read_text()
        self.deploy_md = (ROOT / "DEPLOY.md").read_text()

    def test_every_catalog_model_is_documented_with_its_source(self):
        for m in STATIC_MODELS:
            self.assertIn(f"`{m.model_id}`", self.providers_md, m.key)
            self.assertIn(m.source, self.providers_md, m.key)

    def test_every_denied_model_and_excluded_provider_is_documented(self):
        for provider, items in DENIED.items():
            for model in items:
                self.assertIn(f"`{model}`", self.providers_md, model)
        for name in EXCLUDED_PROVIDERS:
            self.assertIn(name, self.providers_md, name)

    def test_every_environment_variable_is_in_the_deploy_guide(self):
        for info in PROVIDERS.values():
            for key in info.env_keys:
                self.assertIn(key, self.deploy_md, key)
        for name in ("AI_FREE_ONLY", "AI_ALLOW_PAID", "AI_ALLOW_NONPRODUCTION", "AI_DISABLED_PROVIDERS", "AI_EXTRA_MODELS", "TAVILY_API_KEY"):
            self.assertIn(name, self.deploy_md, name)

    def test_safety_statements_are_present(self):
        self.assertIn("never used, not even as a fallback", self.providers_md)
        self.assertIn("Account-level billing", self.deploy_md)
        self.assertIn("private testing only", self.providers_md.lower())
        self.assertIn("python tools/live_check.py", self.deploy_md)
        self.assertIn("Termux", self.deploy_md)


if __name__ == "__main__":
    unittest.main()
