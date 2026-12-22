"""End-to-end behaviour of the search pipeline with fake Groq and fake Tavily."""
import json
import unittest

from novamind.config import Config
from novamind.providers.types import AIResult, UserPref
from novamind.db.client import TransientDatabaseError
from novamind.search.service import ANSWER, FAILED, NONE, REUSE_TTL_SECONDS, CACHE_TTL_SECONDS, SearchService
from novamind.search.tavily import SearchError, SearchResult
from tests.helpers import FakeClock, FlakyBackend, make_db, make_repo


RESULTS = [
    SearchResult("Live score", "https://www.espn.com/match/1", "India 250/4 after 45 overs", "Tue, 11 Mar 2025 17:00:00 GMT", 0.9),
    SearchResult("Match report", "https://news.example.org/report", "India lead by 120 runs", None, 0.7),
]


def route(action="search", query="india australia score", topic="news", time_range="day"):
    return json.dumps({"action": action, "query": query, "topic": topic, "time_range": time_range})


class FakeAsk:
    """Stands in for the AIRouter: separate scripted queues for the search router and the answer model."""

    def __init__(self, router=None, answers=None):
        self.router = list(router if router is not None else [route()])
        self.answers = list(answers if answers is not None else ["India are 250/4 [1]. They lead by 120 [2]."])
        self.calls = []

    async def complete(self, messages, *, user_id, pref=None, purpose="chat", max_tokens=None, timeout=None):
        kwargs = {k: v for k, v in (("max_tokens", max_tokens), ("timeout", timeout)) if v is not None}
        self.calls.append((purpose, messages, kwargs))
        queue = self.router if purpose == "router" else self.answers
        item = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(item, Exception):
            raise item
        if isinstance(item, tuple):
            text, error = item
            return AIResult(text=text, error=error)
        return AIResult(text=item)

    def calls_for(self, purpose):
        return [c for c in self.calls if c[0] == purpose]


class FakeSearch:
    def __init__(self, results=None, error=None):
        self.results = RESULTS if results is None else results
        self.error = error
        self.calls = []

    def __call__(self, api_key, query, **kwargs):
        self.calls.append((api_key, query, kwargs))
        if self.error:
            raise self.error
        return list(self.results)


def make_service(ask=None, search=None, clock=None, repo=None, **config_kwargs):
    config = Config(groq_api_key="g", tavily_api_key="tvly-testkey123", **config_kwargs)
    clock = clock or FakeClock(1_800_000_000.0)
    repo = repo or make_repo()
    ask = ask or FakeAsk()
    search = search or FakeSearch()
    return SearchService(config, repo, ai=ask, search=search, clock=clock), ask, search, repo, clock


async def run(service, text="india vs australia score today", history=(), user_id=1, chat_id=1, force=False):
    return await service.handle(text, history, user_id=user_id, chat_id=chat_id, pref=UserPref(), force=force)


class DecisionTests(unittest.IsolatedAsyncioTestCase):
    async def test_trivial_and_overlong_messages_never_search(self):
        service, ask, search, _, _ = make_service()
        for text in ("hi", "thanks!", "x" * 600):
            self.assertEqual((await run(service, text)).kind, NONE)
        self.assertEqual(ask.calls, [])
        self.assertEqual(search.calls, [])

    async def test_router_none_means_normal_chat(self):
        service, ask, search, _, _ = make_service(ask=FakeAsk(router=[route("none", "")]))
        outcome = await run(service, "write a poem about autumn")
        self.assertEqual(outcome.kind, NONE)
        self.assertEqual(search.calls, [])
        self.assertEqual(len(ask.calls_for("router")), 1)
        self.assertEqual(ask.calls_for("router")[0][2], {"max_tokens": 200, "timeout": 20.0})

    async def test_router_failure_falls_back_to_keywords(self):
        for router_output in ("totally not json", (None, "AI down"), RuntimeError("boom")):
            service, ask, search, _, _ = make_service(ask=FakeAsk(router=[router_output]))
            self.assertEqual((await run(service, "weather in Pune today")).kind, ANSWER, router_output)
            self.assertEqual(search.calls[0][1], "weather in Pune today")
            service, ask, search, _, _ = make_service(ask=FakeAsk(router=[router_output]))
            self.assertEqual((await run(service, "write a poem about autumn")).kind, NONE, router_output)
            self.assertEqual(search.calls, [])

    async def test_strong_live_topics_override_a_router_none(self):
        service, ask, search, _, _ = make_service(ask=FakeAsk(router=[route("none", "")]))
        self.assertEqual((await run(service, "weather in Mumbai")).kind, ANSWER)
        self.assertEqual(len(search.calls), 1)

    async def test_force_skips_the_router(self):
        service, ask, search, _, _ = make_service()
        outcome = await run(service, "capital of australia", force=True)
        self.assertEqual(outcome.kind, ANSWER)
        self.assertEqual(ask.calls_for("router"), [])
        self.assertEqual(search.calls[0][1], "capital of australia")

    async def test_force_even_works_for_short_text(self):
        service, _, search, _, _ = make_service()
        await run(service, "nasa", force=True)
        self.assertEqual(len(search.calls), 1)


class SuccessTests(unittest.IsolatedAsyncioTestCase):
    async def test_full_answer_with_real_sources(self):
        service, ask, search, repo, _ = make_service()
        outcome = await run(service, history=[{"role": "user", "content": "earlier"}])
        self.assertEqual(outcome.kind, ANSWER)
        self.assertTrue(outcome.searched)
        self.assertEqual(outcome.text, "India are 250/4 [1]. They lead by 120 [2].")
        self.assertIn('href="https://www.espn.com/match/1"', outcome.sources_html)
        self.assertIn('href="https://news.example.org/report"', outcome.sources_html)

        _, query, kwargs = search.calls[0]
        self.assertEqual(query, "india australia score")
        self.assertEqual((kwargs["topic"], kwargs["time_range"], kwargs["max_results"]), ("news", "day", 5))
        purpose, messages, _ = ask.calls_for("search_answer")[0]
        self.assertEqual(purpose, "search_answer")
        self.assertIn("India 250/4 after 45 overs", messages[-1]["content"])
        self.assertEqual(messages[1]["content"], "earlier")  # conversation history is included

        await service.drain()
        self.assertEqual((await repo.get_counters())["searches"], 1)
        self.assertEqual(await service.credits_used(), 1)

    async def test_invented_urls_and_citations_never_reach_the_user(self):
        answer = "Score is 250/4 [1] [8]. Details: https://invented.example/score and https://www.espn.com/match/1."
        service, *_ = make_service(ask=FakeAsk(answers=[answer]))
        outcome = await run(service)
        self.assertNotIn("invented.example", outcome.text)
        self.assertNotIn("[8]", outcome.text)
        self.assertNotIn("invented.example", outcome.sources_html + outcome.sources_plain)
        self.assertIn("https://www.espn.com/match/1", outcome.text)

    async def test_search_results_are_shown_even_if_model_cites_nothing(self):
        service, *_ = make_service(ask=FakeAsk(answers=["I could not confirm the live score from these sources."]))
        outcome = await run(service)
        self.assertEqual(outcome.kind, ANSWER)
        self.assertIn("espn.com", outcome.sources_html)


class FollowUpTests(unittest.IsolatedAsyncioTestCase):
    async def test_followup_reuses_previous_results_without_a_new_search(self):
        ask = FakeAsk(router=[route(), route("reuse", "india australia score")])
        service, ask, search, _, clock = make_service(ask=ask)
        await run(service, "india vs australia score today")
        clock.advance(60)
        outcome = await run(service, "and who is batting?", history=[{"role": "user", "content": "score?"}])
        self.assertEqual(outcome.kind, ANSWER)
        self.assertFalse(outcome.searched)
        self.assertEqual(len(search.calls), 1)  # no extra credit used
        self.assertIn("earlier search", outcome.sources_html)
        # the router was told about the previous search
        router_prompt = ask.calls_for("router")[1][1][1]["content"]
        self.assertIn("Previous web search (1 min ago)", router_prompt)
        self.assertIn("Live score; Match report", router_prompt)

    async def test_stale_context_triggers_a_fresh_search(self):
        ask = FakeAsk(router=[route(), route("reuse", "india australia score")])
        service, _, search, _, clock = make_service(ask=ask)
        await run(service, "india vs australia score today")
        clock.advance(REUSE_TTL_SECONDS + 1)
        outcome = await run(service, "and who is batting?")
        self.assertTrue(outcome.searched)
        self.assertEqual(len(search.calls), 2)

    async def test_reuse_without_previous_search_searches(self):
        service, _, search, _, _ = make_service(ask=FakeAsk(router=[route("reuse", "x")]))
        self.assertEqual((await run(service)).kind, ANSWER)
        self.assertEqual(len(search.calls), 1)

    async def test_context_is_per_chat(self):
        ask = FakeAsk(router=[route(), route("reuse", "q")])
        service, _, search, _, _ = make_service(ask=ask)
        await run(service, chat_id=1)
        await run(service, "and now?", chat_id=2)  # other chat: nothing to reuse
        self.assertEqual(len(search.calls), 2)


class CacheTests(unittest.IsolatedAsyncioTestCase):
    async def test_identical_queries_share_results_until_the_ttl(self):
        service, _, search, _, clock = make_service()
        await run(service)
        await run(service, "same thing again")
        self.assertEqual(len(search.calls), 1)
        clock.advance(CACHE_TTL_SECONDS + 1)
        await run(service)
        self.assertEqual(len(search.calls), 2)


class FailureTests(unittest.IsolatedAsyncioTestCase):
    async def test_no_results_is_reported_not_invented(self):
        service, ask, *_ = make_service(search=FakeSearch(results=[]))
        outcome = await run(service)
        self.assertEqual(outcome.kind, FAILED)
        self.assertIn("found nothing relevant", outcome.text)
        self.assertEqual(ask.calls_for("search_answer"), [])  # the model is never asked to improvise

    async def test_provider_errors_are_explained_and_never_answered_from_memory(self):
        cases = [
            SearchError("quota", "The free web-search quota for this bot has been used up for now."),
            SearchError("unavailable", "The web search service is not responding right now."),
            SearchError("rate", "The web search service is busy right now."),
        ]
        for error in cases:
            service, ask, *_ = make_service(search=FakeSearch(error=error))
            outcome = await run(service)
            self.assertEqual(outcome.kind, FAILED)
            self.assertIn(error.user_message, outcome.text)
            self.assertIn("won't guess", outcome.text)
            self.assertEqual(ask.calls_for("search_answer"), [])
            self.assertEqual(service.last_error, error.kind)

    async def test_failed_search_does_not_consume_budget(self):
        service, _, _, repo, _ = make_service(search=FakeSearch(error=SearchError("unavailable", "x")))
        await run(service)
        await service.drain()
        self.assertEqual(await service.credits_used(), 0)
        self.assertEqual((await repo.get_counters())["searches"], 0)

    async def test_answer_model_failure_still_lists_real_sources(self):
        service, *_ = make_service(ask=FakeAsk(answers=[(None, "AI down")]))
        outcome = await run(service)
        self.assertEqual(outcome.kind, FAILED)
        self.assertIn("couldn't write the answer", outcome.text)
        self.assertIn("espn.com", outcome.sources_html)

    async def test_unexpected_crash_returns_a_failure_not_an_exception(self):
        service, *_ = make_service(ask=FakeAsk(answers=[RuntimeError("boom")]))
        outcome = await run(service)
        self.assertEqual(outcome.kind, FAILED)
        self.assertIn("Something went wrong", outcome.text)

    async def test_answer_that_is_only_invented_links_is_rejected(self):
        service, *_ = make_service(ask=FakeAsk(answers=["https://invented.example/x"]))
        outcome = await run(service)
        self.assertEqual(outcome.kind, FAILED)

    async def test_database_failure_does_not_break_search(self):
        backend = FlakyBackend([TransientDatabaseError("down")] * 40)
        repo = make_repo(make_db(backend, attempts=1))
        service, *_ = make_service(repo=repo)
        outcome = await run(service)
        await service.drain()
        self.assertEqual(outcome.kind, ANSWER)
        self.assertEqual(await service.credits_used(), 1)  # falls back to the RAM estimate


class LimitTests(unittest.IsolatedAsyncioTestCase):
    async def test_monthly_budget_blocks_searches(self):
        service, ask, search, repo, clock = make_service(search_monthly_budget=2)
        for query in ("q one", "q two"):
            ask.router[:] = [route(query=query)]
            self.assertEqual((await run(service)).kind, ANSWER)
        await service.drain()
        ask.router[:] = [route(query="q three")]
        outcome = await run(service)
        self.assertEqual(outcome.kind, FAILED)
        self.assertIn("quota is used up", outcome.text)
        self.assertEqual(len(search.calls), 2)

    async def test_budget_resets_in_a_new_month(self):
        service, ask, search, _, clock = make_service(search_monthly_budget=1)
        await run(service)
        await service.drain()
        clock.advance(40 * 86400)
        ask.router[:] = [route(query="new month query")]
        self.assertEqual((await run(service)).kind, ANSWER)

    async def test_zero_budget_means_no_local_cap(self):
        service, ask, search, repo, _ = make_service(search_monthly_budget=0)
        await repo.set_meta(service._month_key(), "999999")
        self.assertEqual((await run(service)).kind, ANSWER)

    async def test_per_user_daily_limit(self):
        service, ask, search, _, clock = make_service(search_user_daily_limit=2)
        for query in ("a", "b"):
            ask.router[:] = [route(query=query)]
            await run(service, user_id=7)
        ask.router[:] = [route(query="c")]
        blocked = await run(service, user_id=7)
        self.assertEqual(blocked.kind, FAILED)
        self.assertIn("today's limit", blocked.text)
        self.assertEqual((await run(service, user_id=8)).kind, ANSWER)  # other users unaffected
        clock.advance(86400)
        ask.router[:] = [route(query="d")]
        self.assertEqual((await run(service, user_id=7)).kind, ANSWER)  # next day

    async def test_cached_results_do_not_count_against_the_limit(self):
        service, _, search, _, _ = make_service(search_user_daily_limit=1)
        await run(service, user_id=7)
        self.assertEqual((await run(service, user_id=7)).kind, ANSWER)  # same query: cache hit
        self.assertEqual(len(search.calls), 1)


class StatusTests(unittest.IsolatedAsyncioTestCase):
    async def test_enabled_flag_follows_config(self):
        self.assertTrue(make_service()[0].enabled)
        service = make_service()[0]
        service._config.tavily_api_key = None
        self.assertFalse(service.enabled)
        service._config.tavily_api_key = "tvly-x"
        service._config.search_enabled = False
        self.assertFalse(service.enabled)


if __name__ == "__main__":
    unittest.main()
