"""AppContext behaviour that needs no Telegram library."""
import asyncio
import unittest
from unittest import mock

from novamind.config import Config
from novamind.handlers import AppContext


class CooldownTests(unittest.TestCase):
    def test_first_message_is_never_blocked_even_when_the_clock_is_small(self):
        # A freshly started container can report a monotonic clock below the cooldown length.
        ctx = AppContext(Config())
        with mock.patch("novamind.handlers.time.monotonic", return_value=5.0):
            self.assertFalse(ctx.too_fast(1, "chat", 60.0))   # first use: allowed
            self.assertTrue(ctx.too_fast(1, "chat", 60.0))    # immediate repeat: blocked

    def test_cooldown_expires(self):
        ctx = AppContext(Config())
        clock = {"now": 100.0}
        with mock.patch("novamind.handlers.time.monotonic", side_effect=lambda: clock["now"]):
            self.assertFalse(ctx.too_fast(1, "chat", 2.0))
            clock["now"] += 1.0
            self.assertTrue(ctx.too_fast(1, "chat", 2.0))
            clock["now"] += 1.5
            self.assertFalse(ctx.too_fast(1, "chat", 2.0))

    def test_cooldowns_are_per_user_and_per_action(self):
        ctx = AppContext(Config())
        with mock.patch("novamind.handlers.time.monotonic", return_value=1.0):
            self.assertFalse(ctx.too_fast(1, "chat", 60.0))
            self.assertFalse(ctx.too_fast(2, "chat", 60.0))    # other user
            self.assertFalse(ctx.too_fast(1, "image", 60.0))   # other action
            self.assertTrue(ctx.too_fast(1, "chat", 60.0))

    def test_zero_cooldown_never_blocks(self):
        ctx = AppContext(Config())
        for _ in range(3):
            self.assertFalse(ctx.too_fast(1, "chat", 0.0))


class SpawnTests(unittest.IsolatedAsyncioTestCase):
    async def test_spawned_failures_are_logged_not_raised(self):
        ctx = AppContext(Config())

        async def boom():
            raise RuntimeError("background failure")

        with self.assertLogs("novamind.handlers", level="WARNING") as logs:
            ctx.spawn(boom(), "boom")
            await asyncio.gather(*list(ctx.tasks), return_exceptions=True)
            await asyncio.sleep(0)
        self.assertIn("background failure", " ".join(logs.output))
        self.assertEqual(ctx.tasks, set())


if __name__ == "__main__":
    unittest.main()
