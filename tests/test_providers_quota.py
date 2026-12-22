"""Quota windows, local caps, blocks, reported quota and persistence (offline)."""
import dataclasses
import unittest
from datetime import datetime, timezone

from novamind.db.client import TransientDatabaseError
from novamind.providers import quota as Q
from novamind.providers.adapters import RateInfo
from novamind.providers.catalog import PROVIDERS, find_static
from novamind.providers.types import (
    AuthFailed, BadRequest, ContentBlocked, ModelNotAvailable, ProviderDown, RateLimited,
)
from tests.helpers import FlakyBackend, make_db, make_repo
from tests.helpers_ai import Clock, T0

GROQ120 = find_static("groq:openai/gpt-oss-120b")
GROQ20 = find_static("groq:openai/gpt-oss-20b")
GEM = find_static("gemini:gemini-2.5-pro")
SN120 = find_static("sambanova:gpt-oss-120b")
SN70 = find_static("sambanova:Meta-Llama-3.3-70B-Instruct")
CF = find_static("cloudflare:@cf/zai-org/glm-4.7-flash")
COH = find_static("cohere:command-a-03-2025")


def utc(y, m, d, h=0, mi=0):
    return datetime(y, m, d, h, mi, tzinfo=timezone.utc).timestamp()


def limits_with(**per_provider):
    result = {n: p.limits for n, p in PROVIDERS.items()}
    for provider, changes in per_provider.items():
        result[provider] = dataclasses.replace(result[provider], **changes)
    return result


class WindowTests(unittest.TestCase):
    def test_utc_and_pacific_daily_windows(self):
        now = utc(2026, 11, 12, 3, 0)  # 19:00 PST on Nov 11
        self.assertEqual(Q.day_key(PROVIDERS["groq"], now), "2026-11-12")
        self.assertEqual(Q.day_key(PROVIDERS["gemini"], now), "2026-11-11")
        self.assertEqual(Q.next_daily_reset(PROVIDERS["groq"], now), utc(2026, 11, 13))
        self.assertEqual(Q.next_daily_reset(PROVIDERS["gemini"], now), utc(2026, 11, 12, 8))  # midnight PST

    def test_pacific_reset_follows_daylight_saving(self):
        summer = utc(2026, 7, 10, 12)
        self.assertEqual(Q.next_daily_reset(PROVIDERS["gemini"], summer), utc(2026, 7, 11, 7))  # midnight PDT

    def test_monthly_window(self):
        self.assertEqual(Q.month_key(utc(2026, 12, 31, 23)), "2026-12")
        self.assertEqual(Q.next_monthly_reset(utc(2026, 12, 31, 23)), utc(2027, 1, 1))
        self.assertEqual(Q.next_monthly_reset(utc(2026, 11, 12)), utc(2026, 12, 1))

    def test_next_reset_by_scope(self):
        now = utc(2026, 11, 12, 12)
        self.assertEqual(Q.next_reset(PROVIDERS["groq"], "daily", now), utc(2026, 11, 13))
        self.assertEqual(Q.next_reset(PROVIDERS["cohere"], "daily", now), utc(2026, 12, 1))  # monthly-reset provider
        self.assertEqual(Q.next_reset(PROVIDERS["groq"], "monthly", now), utc(2026, 12, 1))

    def test_overrides(self):
        merged = Q.apply_overrides({n: p.limits for n, p in PROVIDERS.items()}, {"openrouter": {"rpd": 1000}, "nope": {"rpd": 1}})
        self.assertEqual(merged["openrouter"].rpd, 1000)
        self.assertEqual(merged["openrouter"].rpm, 20)


class LocalCapTests(unittest.IsolatedAsyncioTestCase):
    def tracker(self, clock=None, **limits):
        clock = clock or Clock()
        return Q.QuotaTracker(None, limits=limits_with(**limits) if limits else None, clock=clock), clock

    async def test_per_model_daily_cap_blocks_only_that_model(self):
        t, clock = self.tracker()
        for _ in range(20):
            t.record_success(SN120)
        reason, until = t.check(SN120)
        self.assertIn("daily request limit reached (20/20", reason)
        self.assertIn("local count", reason)
        self.assertEqual(until, Q.next_daily_reset(PROVIDERS["sambanova"], clock.now))
        self.assertIsNone(t.check(SN70))  # SambaNova limits are per model

    async def test_provider_scope_cap_blocks_every_model(self):
        t, _ = self.tracker(openrouter={"rpd": 2})
        or_spec = dataclasses.replace(GROQ20, provider="openrouter", model_id="x/y:free", dynamic=True, zero_price_verified=True)
        t.record_success(or_spec)
        t.record_success(or_spec)
        other = dataclasses.replace(or_spec, model_id="x/z:free")
        self.assertIsNotNone(t.check(other))

    async def test_rate_limited_requests_do_not_consume_quota(self):
        t, _ = self.tracker()
        for _ in range(30):
            t.record_failure(GROQ120, RateLimited("slow", retry_after=1, scope="minute"))
        self.assertEqual(t.usage("groq", "day").consumed, 0)
        self.assertEqual(t.usage("groq", "day").rate_limited, 30)

    async def test_daily_reset_clears_the_daily_cap_but_not_the_monthly_one(self):
        t, clock = self.tracker(cohere={"rpm": None, "rpmonth": 3})
        for _ in range(3):
            t.record_success(COH)
        reason, until = t.check(COH)
        self.assertIn("monthly", reason)
        self.assertEqual(until, Q.next_monthly_reset(clock.now))
        clock.advance(86400 + 5)  # next day, same month
        self.assertIsNotNone(t.check(COH))
        clock.now = Q.next_monthly_reset(T0) + 5  # new month
        self.assertIsNone(t.check(COH))

    async def test_daily_and_monthly_counters_are_separate(self):
        t, clock = self.tracker()
        t.record_success(GROQ20, input_tokens=100, output_tokens=50)
        clock.advance(86400)
        t.record_success(GROQ20, input_tokens=10, output_tokens=5)
        self.assertEqual((t.usage("groq", "day").requests, t.usage("groq", "month").requests), (1, 2))
        self.assertEqual(t.usage("groq", "month").tokens, 165)

    async def test_sliding_per_minute_window(self):
        t, clock = self.tracker(groq={"rpm": 3})
        for _ in range(3):
            t.record_success(GROQ20)
        reason, until = t.check(GROQ20)
        self.assertIn("per-minute limit", reason)
        self.assertAlmostEqual(until, clock.now + 60, delta=1)
        clock.advance(61)
        self.assertIsNone(t.check(GROQ20))

    async def test_token_cap(self):
        t, _ = self.tracker(groq={"tpd": 100})
        t.record_success(GROQ20, input_tokens=80, output_tokens=30)
        self.assertIn("token limit", t.check(GROQ20)[0])

    async def test_cloudflare_neuron_cap_is_provider_wide_and_labelled_an_estimate(self):
        t, _ = self.tracker()
        t.record_success(CF, est_neurons=6000)
        self.assertIsNone(t.check(CF))
        t.record_success(find_static("cloudflare:@cf/meta/llama-3.1-8b-instruct"), est_neurons=4000)
        reason, _ = t.check(CF)
        self.assertIn("local estimate", reason)
        self.assertIsNotNone(t.check(find_static("cloudflare:@cf/nvidia/nemotron-3-120b-a12b")))

    async def test_unpublished_limits_mean_no_local_cap(self):
        t, _ = self.tracker()
        for _ in range(500):
            t.record_success(GEM)
        self.assertIsNone(t.check(GEM))  # Gemini publishes no numbers: only provider 429s can block it


class BlockTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.clock = Clock()
        self.t = Q.QuotaTracker(None, clock=self.clock)

    def test_minute_rate_limit_uses_retry_after(self):
        self.t.record_failure(GROQ20, RateLimited("slow", retry_after=30, scope="minute"))
        reason, until = self.t.check(GROQ20)
        self.assertEqual((reason, until), ("rate limited", T0 + 30))
        self.assertIsNone(self.t.check(GROQ120))  # per-model scope: other Groq models unaffected

    def test_repeated_rate_limits_escalate(self):
        for _ in range(3):
            self.t.record_failure(GROQ20, RateLimited("slow", retry_after=5, scope="minute"))
            self.clock.advance(6)
        self.assertGreater(self.t.check(GROQ20)[1] - self.clock.now, 500)

    def test_daily_quota_blocks_until_the_provider_reset(self):
        self.t.record_failure(GEM, RateLimited("quota", retry_after=30, scope="daily"))
        reason, until = self.t.check(GEM)
        self.assertEqual(reason, "daily quota used up")
        self.assertEqual(until, Q.next_daily_reset(PROVIDERS["gemini"], T0))
        self.clock.now = until + 1
        self.assertIsNone(self.t.check(GEM))

    def test_monthly_quota_blocks_the_whole_provider(self):
        self.t.record_failure(COH, RateLimited("trial", scope="monthly"))
        other = find_static("cohere:command-r-08-2024")
        self.assertEqual(self.t.check(other)[1], Q.next_monthly_reset(T0))

    def test_dead_model_is_blocked_for_a_day_but_siblings_work(self):
        self.t.record_failure(GROQ120, ModelNotAvailable("gone"))
        self.assertEqual(self.t.check(GROQ120)[1], T0 + 24 * 3600)
        self.assertIsNone(self.t.check(GROQ20))

    def test_rejected_credentials_block_the_provider(self):
        self.t.record_failure(GROQ20, AuthFailed("bad key"))
        self.assertIsNotNone(self.t.check(GROQ120))
        self.assertFalse(self.t.provider_status("groq").ok)

    def test_outages_block_model_first_then_provider(self):
        self.t.record_failure(GROQ20, ProviderDown("x"))
        self.assertIsNotNone(self.t.check(GROQ20))
        self.assertIsNone(self.t.check(GROQ120))
        self.t.record_failure(GROQ120, ProviderDown("x"))
        self.t.record_failure(GROQ120, ProviderDown("x"))
        self.assertFalse(self.t.provider_status("groq").ok)

    def test_request_specific_errors_do_not_block(self):
        self.t.record_failure(GROQ20, BadRequest("too long"))
        self.t.record_failure(GROQ20, ContentBlocked("filtered"))
        self.assertIsNone(self.t.check(GROQ20))
        self.assertEqual(self.t.usage("groq", "day").failures, 2)

    def test_blocks_are_never_shortened(self):
        self.t.record_failure(GROQ20, ModelNotAvailable("gone"))
        self.t.record_failure(GROQ20, RateLimited("slow", retry_after=5, scope="minute"))
        self.assertEqual(self.t.check(GROQ20)[0], "model unavailable for this account")

    def test_success_resets_streaks_and_last_error(self):
        self.t.record_failure(GROQ20, ProviderDown("x"))
        self.clock.advance(31)
        self.t.record_success(GROQ20)
        self.assertNotIn("groq", self.t.last_error)
        self.assertEqual(self.t.last_ok["groq"], self.clock.now)

    def test_last_error_never_contains_secrets(self):
        self.t.record_failure(GROQ20, ProviderDown("failed for Bearer abcdefghijklmnop"))
        self.assertNotIn("abcdefghijklmnop", self.t.last_error["groq"])


class ReportedQuotaTests(unittest.TestCase):
    def test_reported_quota_only_when_the_provider_sent_it(self):
        clock = Clock()
        t = Q.QuotaTracker(None, clock=clock)
        self.assertIsNone(t.reported("groq"))
        t.record_success(GROQ20)  # no RateInfo
        self.assertIsNone(t.reported("groq"))
        t.record_success(GROQ20, rate=RateInfo(requests_remaining=900, requests_limit=1000, requests_scope="day"))
        stamp, info = t.reported("groq")
        self.assertEqual((stamp, info.requests_remaining), (clock.now, 900))

    def test_headroom(self):
        clock = Clock()
        t = Q.QuotaTracker(None, clock=clock)
        self.assertEqual(t.headroom(GEM, clock.now), 0.5)  # nothing known -> neutral, not invented
        for _ in range(10):
            t.record_success(SN120)
        self.assertAlmostEqual(t.headroom(SN120, clock.now), 0.5, places=2)  # 10 of 20 used
        t.record_success(GROQ20, rate=RateInfo(requests_remaining=100, requests_limit=1000))
        self.assertAlmostEqual(t.headroom(GROQ20, clock.now), 0.1, places=2)  # provider-reported beats guesses


class PersistenceTests(unittest.IsolatedAsyncioTestCase):
    async def test_usage_and_blocks_survive_a_restart(self):
        repo = make_repo()
        clock = Clock()
        t1 = Q.QuotaTracker(repo, clock=clock)
        t1.record_success(GROQ20, input_tokens=100, output_tokens=40, fallback=True)
        t1.record_failure(GROQ20, RateLimited("slow", retry_after=300, scope="minute"))
        t1.record_failure(GEM, RateLimited("quota", scope="daily"))
        t1.record_failure(GROQ120, ProviderDown("x"))
        clock.advance(40)  # the 30s outage block has expired by restart time
        await t1.drain()

        t2 = Q.QuotaTracker(repo, clock=clock)
        await t2.load()
        day = t2.usage("groq", "day")
        self.assertEqual((day.requests, day.successes, day.rate_limited, day.fallbacks, day.input_tokens), (3, 1, 1, 1, 100))  # 20b ok + 20b 429 + 120b outage
        self.assertEqual(t2.usage("groq", "month").requests, 3)
        self.assertEqual(t2.check(GROQ20)[0], "rate limited")           # persisted block restored
        self.assertEqual(t2.check(GEM)[0], "daily quota used up")
        self.assertIsNone(t2.check(GROQ120))                              # expired block is not restored

    async def test_old_periods_are_not_loaded_into_current_counters(self):
        repo = make_repo()
        clock = Clock()
        t1 = Q.QuotaTracker(repo, clock=clock)
        t1.record_success(SN120)
        await t1.drain()
        clock.advance(86400 * 2)
        t2 = Q.QuotaTracker(repo, clock=clock)
        await t2.load()
        self.assertEqual(t2.usage("sambanova", "day").requests, 0)
        self.assertEqual(t2.usage("sambanova", "month").requests, 1)

    async def test_database_trouble_never_breaks_tracking(self):
        backend = FlakyBackend([TransientDatabaseError("down")] * 60)
        repo = make_repo(make_db(backend, attempts=1))
        t = Q.QuotaTracker(repo, clock=Clock())
        await t.load()  # must not raise
        t.record_success(GROQ20)
        t.record_failure(GEM, RateLimited("q", scope="daily"))
        await t.drain()  # background writes fail quietly
        self.assertEqual(t.usage("groq", "day").requests, 1)
        self.assertIsNotNone(t.check(GEM))  # RAM state still correct


if __name__ == "__main__":
    unittest.main()
