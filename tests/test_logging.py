import io
import logging
import unittest

from novamind import logging_setup
from novamind.logging_setup import RedactingFormatter, redact, register_secrets, setup_logging

TG_TOKEN = "123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi"  # fake, token-shaped
GROQ_KEY = "gsk_" + "a1B2c3D4" * 5  # fake
TAVILY_KEY = "tvly-dev-AbCdEf1234567890"  # fake
JWT = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.abcdefghijklmnop"  # fake


class RedactionTests(unittest.TestCase):
    def test_telegram_token_in_url(self):
        text = f"HTTP Request: POST https://api.telegram.org/bot{TG_TOKEN}/getUpdates"
        out = redact(text)
        self.assertNotIn(TG_TOKEN, out)
        self.assertNotIn("ABCDEFGHIJKLMNOPQRSTUVWXYZ", out)
        self.assertIn("api.telegram.org", out)

    def test_groq_key(self):
        self.assertNotIn(GROQ_KEY, redact(f"key is {GROQ_KEY}!"))

    def test_tavily_key(self):
        out = redact(f"calling search with {TAVILY_KEY} now")
        self.assertNotIn(TAVILY_KEY, out)
        self.assertNotIn("AbCdEf1234567890", out)

    def test_bearer_header_and_jwt(self):
        out = redact(f"Authorization: Bearer {JWT}")
        self.assertNotIn(JWT, out)
        self.assertNotIn("eyJ", out)
        self.assertNotIn("abcdefghijklmnop", redact(f"token was {JWT}"))

    def test_key_value_pairs(self):
        out = redact("api_key=supersecretvalue123 and password: hunter2hunter2")
        self.assertNotIn("supersecretvalue123", out)
        self.assertNotIn("hunter2hunter2", out)

    def test_registered_literal_secret(self):
        register_secrets(["my-very-private-value-42"])
        self.assertEqual(redact("x my-very-private-value-42 y"), "x [REDACTED] y")

    def test_short_values_are_not_registered(self):
        before = list(logging_setup._secrets)
        register_secrets(["abc"])
        self.assertEqual(before, logging_setup._secrets)

    def test_normal_text_unchanged(self):
        text = "Bot online as @Pinkuuh1_bot; 12 messages stored"
        self.assertEqual(redact(text), text)


class FormatterTests(unittest.TestCase):
    def _logger(self):
        stream = io.StringIO()
        handler = logging.StreamHandler(stream)
        handler.setFormatter(RedactingFormatter("%(levelname)s %(message)s"))
        log = logging.getLogger("redaction-test")
        log.handlers = [handler]
        log.propagate = False
        log.setLevel(logging.DEBUG)
        return log, stream

    def test_message_args_are_redacted(self):
        log, stream = self._logger()
        log.info("calling %s", f"https://api.telegram.org/bot{TG_TOKEN}/getMe")
        self.assertNotIn(TG_TOKEN, stream.getvalue())

    def test_traceback_is_redacted(self):
        log, stream = self._logger()
        try:
            raise RuntimeError(f"boom {GROQ_KEY}")
        except RuntimeError:
            log.exception("failed")
        output = stream.getvalue()
        self.assertIn("RuntimeError", output)
        self.assertNotIn(GROQ_KEY, output)

    def test_setup_logging_silences_http_libraries(self):
        setup_logging("INFO", [])
        self.assertEqual(logging.getLogger("httpx").level, logging.WARNING)
        self.assertEqual(logging.getLogger("httpcore").level, logging.WARNING)
        root = logging.getLogger()
        self.assertTrue(any(isinstance(h.formatter, RedactingFormatter) for h in root.handlers))


if __name__ == "__main__":
    unittest.main()
