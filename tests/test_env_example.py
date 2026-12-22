""".env.example must match what the code reads, contain no secrets and keep the safety flags locked on."""
import pathlib
import re
import unittest

from novamind.config import load_config
from novamind.providers.catalog import PROVIDERS

ROOT = pathlib.Path(__file__).resolve().parents[1]


def parse(text):
    values = {}
    for line in text.splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            values[key.strip()] = value.strip()
    return values


class EnvExampleTests(unittest.TestCase):
    def setUp(self):
        self.text = (ROOT / ".env.example").read_text()
        self.values = parse(self.text)

    def test_every_provider_variable_is_documented(self):
        for info in PROVIDERS.values():
            for key in info.env_keys:
                self.assertIn(key, self.values, key)
        for key in ("GROQ_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY", "CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN", "NVIDIA_API_KEY"):
            self.assertIn(key, self.values)

    def test_secrets_are_blank_and_safety_flags_are_safe(self):
        for key, value in self.values.items():
            if key.endswith(("_KEY", "_TOKEN", "_URL")) or key in ("ADMIN_ID", "CLOUDFLARE_ACCOUNT_ID"):
                self.assertEqual(value, "", key)                 # no real values in the template
        self.assertEqual(self.values["AI_FREE_ONLY"], "true")
        self.assertEqual(self.values["AI_ALLOW_PAID"], "false")
        self.assertEqual(self.values["AI_ALLOW_NONPRODUCTION"], "false")
        self.assertEqual(self.values["GROQ_MODEL"], "openai/gpt-oss-120b")

    def test_no_secret_shaped_strings(self):
        for pattern in (r"gsk_[A-Za-z0-9]{10,}", r"tvly-[A-Za-z0-9]{8,}", r"AIza[0-9A-Za-z_-]{20,}", r"nvapi-[A-Za-z0-9_-]{10,}", r"\d{8,}:[A-Za-z0-9_-]{30,}"):
            self.assertIsNone(re.search(pattern, self.text), pattern)

    def test_every_variable_is_one_the_code_actually_reads(self):
        source = "".join(p.read_text() for p in (ROOT / "novamind").rglob("*.py")) + (ROOT / "bot.py").read_text()
        for key in self.values:
            self.assertIn(key, source, f"{key} is documented in .env.example but nothing reads it")

    def test_the_template_loads_cleanly_without_provider_keys(self):
        env = {k: v for k, v in self.values.items() if v != ""}
        env["TELEGRAM_BOT_TOKEN"] = "t"
        config = load_config(env)
        self.assertEqual(config.errors, [])                       # missing provider keys never stop the bot
        self.assertEqual(config.provider_credentials, {})
        self.assertTrue(config.ai_free_only and not config.ai_allow_paid and not config.ai_allow_nonproduction)
        self.assertFalse([w for w in config.warnings if "must be" in w or "ignored" in w])   # every value in the template parses

    def test_comments_explain_the_private_testing_rule_and_secrecy(self):
        self.assertIn("NEVER commit a real .env", self.text)
        self.assertIn("ONLY the admin", self.text)
        self.assertIn("Groq -> Gemini -> OpenRouter -> Cloudflare", self.text)

    def test_gitignore_protects_real_env_files(self):
        gitignore = (ROOT / ".gitignore").read_text().splitlines()
        self.assertIn(".env", gitignore)
        self.assertIn("!.env.example", gitignore)


class MissingCredentialsTests(unittest.TestCase):
    def test_missing_or_partial_provider_credentials_do_not_prevent_startup(self):
        base = {"TELEGRAM_BOT_TOKEN": "t"}
        config = load_config(base)
        self.assertEqual(config.errors, [])
        self.assertTrue(any("No AI provider key" in w for w in config.warnings))
        partial = load_config({**base, "CLOUDFLARE_API_TOKEN": "x"})
        self.assertEqual(partial.errors, [])
        self.assertNotIn("cloudflare", partial.provider_credentials)
        self.assertTrue(any("CLOUDFLARE_ACCOUNT_ID is also required" in w for w in partial.warnings))
        both = load_config({**base, "CLOUDFLARE_API_TOKEN": "x", "CLOUDFLARE_ACCOUNT_ID": "y"})
        self.assertIn("cloudflare", both.provider_credentials)


if __name__ == "__main__":
    unittest.main()
