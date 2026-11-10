import json
import unittest
from datetime import datetime, timezone

from novamind.search import router
from novamind.search.router import (
    Decision,
    build_router_messages,
    fallback_decision,
    is_trivial,
    looks_live,
    parse_router_output,
    strong_live,
)

NOW = datetime(2026, 11, 7, 9, 30, tzinfo=timezone.utc)


class HeuristicTests(unittest.TestCase):
    def test_trivial_messages(self):
        for text in ("hi", "Hello!", "thanks", "ok", "Good morning", "bye", "shukriya", "  ", "a"):
            self.assertTrue(is_trivial(text), text)
        for text in ("hi, what is the weather", "tell me a joke", "who won the match"):
            self.assertFalse(is_trivial(text), text)

    def test_live_topics_english_and_hinglish(self):
        live = [
            "What's the India vs Australia score today?",
            "latest iPhone price",
            "weather in Mumbai",
            "aaj ka match score kya hai",
            "mausam kaisa hai",
            "who won the IPL final",
            "bitcoin price now",
            "any breaking news?",
            "Sensex today",
        ]
        for text in live:
            self.assertTrue(looks_live(text), text)

    def test_timeless_questions_are_not_live(self):
        for text in ("explain photosynthesis", "write a python function to sort a list", "what is 12 * 13", "translate 'good night' to French"):
            self.assertFalse(looks_live(text), text)
            self.assertFalse(strong_live(text), text)

    def test_strong_live_is_narrower_than_live(self):
        self.assertTrue(strong_live("weather in Delhi"))
        self.assertTrue(strong_live("IPL score"))
        self.assertFalse(strong_live("how do I match patterns in regex"))
        self.assertFalse(strong_live("what is the schedule pattern in cron"))

    def test_fallback_decision_topic_and_time_range(self):
        d = fallback_decision("India vs Australia score today")
        self.assertEqual((d.action, d.topic, d.time_range), ("search", "news", "day"))
        d = fallback_decision("bitcoin price")
        self.assertEqual((d.topic, d.time_range), ("finance", None))
        d = fallback_decision("latest python release")
        self.assertEqual(d.topic, "general")
        self.assertEqual(d.query, "latest python release")


class ParseRouterTests(unittest.TestCase):
    def test_valid_json(self):
        raw = json.dumps({"action": "search", "query": "India vs Australia score", "topic": "news", "time_range": "day"})
        d = parse_router_output(raw, "score?")
        self.assertEqual(d, Decision("search", "India vs Australia score", "news", "day", "router"))

    def test_json_wrapped_in_text_or_fences(self):
        raw = 'Sure!\n```json\n{"action": "none", "query": "", "topic": "general", "time_range": null}\n```'
        self.assertEqual(parse_router_output(raw, "hi").action, "none")

    def test_invalid_values_are_normalised(self):
        raw = '{"action": "SEARCH", "query": "x", "topic": "sports", "time_range": "decade"}'
        d = parse_router_output(raw, "orig")
        self.assertEqual((d.action, d.topic, d.time_range), ("search", "general", None))

    def test_missing_query_falls_back_to_the_message(self):
        d = parse_router_output('{"action": "search"}', "weather in Pune")
        self.assertEqual(d.query, "weather in Pune")

    def test_none_action_drops_query(self):
        self.assertEqual(parse_router_output('{"action": "none", "query": "junk"}', "hi").query, "")

    def test_garbage_is_rejected(self):
        for raw in (None, "", "no json here", "{broken", '{"action": "dance"}', "[1, 2]", '{"query": "x"}'):
            self.assertIsNone(parse_router_output(raw, "text"), raw)

    def test_query_is_single_line_and_bounded(self):
        raw = json.dumps({"action": "search", "query": "a\nb  c" + "x" * 500})
        d = parse_router_output(raw, "t")
        self.assertNotIn("\n", d.query)
        self.assertLessEqual(len(d.query), 200)


class RouterMessageTests(unittest.TestCase):
    def test_contains_date_history_and_previous_search(self):
        history = [{"role": "user", "content": "India vs Australia score?"}, {"role": "assistant", "content": "India 250/4"}]
        last = {"query": "India vs Australia score", "titles": ["Scorecard", "Live blog"], "age_minutes": 3}
        msgs = build_router_messages("and who is batting?", history, last, NOW)
        self.assertEqual(msgs[0]["role"], "system")
        self.assertIn("2026-11-07 09:30", msgs[0]["content"])
        body = msgs[1]["content"]
        self.assertIn("India vs Australia score?", body)
        self.assertIn("Previous web search (3 min ago)", body)
        self.assertIn("Scorecard; Live blog", body)
        self.assertIn("New message: and who is batting?", body)

    def test_without_history(self):
        msgs = build_router_messages("weather today", [], None, NOW)
        self.assertNotIn("Recent conversation", msgs[1]["content"])
        self.assertNotIn("Previous web search", msgs[1]["content"])


if __name__ == "__main__":
    unittest.main()
