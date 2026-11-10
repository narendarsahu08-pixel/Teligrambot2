import unittest
from unittest import mock

import requests

from novamind.search import tavily
from novamind.search.tavily import SearchError, parse_results, search

KEY = "tvly-secret-key-1234567890"


class FakeResponse:
    def __init__(self, status=200, body=None, json_error=False):
        self.status_code = status
        self._body = body
        self._json_error = json_error

    def json(self):
        if self._json_error:
            raise ValueError("not json")
        return self._body


def ok_body(*items):
    return {"query": "q", "results": list(items), "response_time": 0.5}


def item(url="https://example.com/a", title="Title", content="Snippet text", **extra):
    return {"url": url, "title": title, "content": content, **extra}


class ParseTests(unittest.TestCase):
    def test_parses_fields(self):
        results = parse_results(ok_body(item(published_date="Tue, 11 Mar 2025 17:00:00 GMT", score=0.8)), 5)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].title, "Title")
        self.assertEqual(results[0].url, "https://example.com/a")
        self.assertEqual(results[0].snippet, "Snippet text")
        self.assertEqual(results[0].published, "Tue, 11 Mar 2025 17:00:00 GMT")
        self.assertAlmostEqual(results[0].score, 0.8)

    def test_drops_unsafe_or_malformed_rows(self):
        body = ok_body(
            item(url="javascript:alert(1)"),
            item(url="ftp://x.org/file"),
            item(url=""),
            {"title": "no url", "content": "x"},
            "not a dict",
            item(url="https://ok.com/page"),
            {"url": "https://empty.com", "title": "", "content": ""},
        )
        urls = [r.url for r in parse_results(body, 10)]
        self.assertEqual(urls, ["https://ok.com/page"])

    def test_dedupes_urls_and_respects_max_results(self):
        body = ok_body(item("https://a.com/x"), item("https://a.com/x/"), item("https://b.com"), item("https://c.com"))
        self.assertEqual([r.url for r in parse_results(body, 10)], ["https://a.com/x", "https://b.com", "https://c.com"])
        self.assertEqual(len(parse_results(body, 2)), 2)

    def test_cleans_control_characters_and_whitespace(self):
        results = parse_results(ok_body(item(content="line1\n\n  line2\x00\x07 end")), 5)
        self.assertEqual(results[0].snippet, "line1 line2 end")

    def test_title_falls_back_to_domain(self):
        results = parse_results(ok_body(item(title="", content="body")), 5)
        self.assertEqual(results[0].title, "example.com")

    def test_unexpected_body_is_an_error(self):
        for bad in (None, [], {"results": "nope"}, {}):
            with self.assertRaises(SearchError):
                parse_results(bad, 5)


class SearchCallTests(unittest.TestCase):
    def call(self, responses, **kwargs):
        sleeps = []
        with mock.patch.object(tavily.requests, "post", side_effect=responses) as post:
            try:
                result = search(KEY, "who won", sleep=sleeps.append, **kwargs)
            except SearchError as exc:
                return exc, post, sleeps
        return result, post, sleeps

    def test_request_shape(self):
        result, post, _ = self.call([FakeResponse(200, ok_body(item()))], topic="news", time_range="day", max_results=3)
        args, kwargs = post.call_args
        self.assertEqual(args[0], "https://api.tavily.com/search")
        self.assertEqual(kwargs["headers"]["Authorization"], f"Bearer {KEY}")
        payload = kwargs["json"]
        self.assertEqual(payload["query"], "who won")
        self.assertEqual(payload["topic"], "news")
        self.assertEqual(payload["time_range"], "day")
        self.assertEqual(payload["max_results"], 3)
        self.assertEqual(payload["search_depth"], "basic")  # 1 credit
        self.assertFalse(payload["include_answer"])
        self.assertNotIn(KEY, str(payload))
        self.assertEqual(len(result), 1)

    def test_invalid_topic_and_time_range_are_sanitised(self):
        _, post, _ = self.call([FakeResponse(200, ok_body(item()))], topic="bogus", time_range="decade")
        payload = post.call_args.kwargs["json"]
        self.assertEqual(payload["topic"], "general")
        self.assertNotIn("time_range", payload)

    def test_max_results_is_clamped(self):
        _, post, _ = self.call([FakeResponse(200, ok_body(item()))], max_results=999)
        self.assertEqual(post.call_args.kwargs["json"]["max_results"], 10)

    def test_missing_key(self):
        with self.assertRaises(SearchError) as ctx:
            search(None, "q")
        self.assertEqual(ctx.exception.kind, "auth")

    def test_error_status_mapping(self):
        cases = {401: "auth", 432: "quota", 433: "quota", 429: "rate", 400: "bad_request", 422: "bad_request"}
        for status, kind in cases.items():
            exc, post, sleeps = self.call([FakeResponse(status, {"detail": {"error": "x"}})])
            self.assertIsInstance(exc, SearchError, status)
            self.assertEqual(exc.kind, kind, status)
            self.assertEqual(post.call_count, 1, status)  # not retried
            self.assertEqual(sleeps, [])

    def test_server_errors_are_retried_then_reported(self):
        exc, post, sleeps = self.call([FakeResponse(503), FakeResponse(502)])
        self.assertEqual(exc.kind, "unavailable")
        self.assertEqual(post.call_count, 2)
        self.assertEqual(sleeps, [1.0])

    def test_recovers_after_a_transient_failure(self):
        result, post, _ = self.call([FakeResponse(500), FakeResponse(200, ok_body(item()))])
        self.assertEqual(len(result), 1)
        self.assertEqual(post.call_count, 2)

    def test_network_errors_are_retried_then_reported(self):
        exc, post, _ = self.call([requests.Timeout("slow"), requests.ConnectionError("down")])
        self.assertEqual(exc.kind, "unavailable")
        self.assertEqual(post.call_count, 2)

    def test_non_json_success_body(self):
        exc, _, _ = self.call([FakeResponse(200, json_error=True)])
        self.assertEqual(exc.kind, "unavailable")

    def test_api_key_never_appears_in_errors_or_logs(self):
        with self.assertLogs("novamind.search.tavily", level="DEBUG") as logs:
            with mock.patch.object(tavily.requests, "post", side_effect=[
                requests.ConnectionError(f"failed for header Bearer {KEY}"), requests.ConnectionError("again")]):
                with self.assertRaises(SearchError) as ctx:
                    search(KEY, "q", sleep=lambda s: None)
            with mock.patch.object(tavily.requests, "post", return_value=FakeResponse(401, {"detail": {"error": "bad"}})):
                with self.assertRaises(SearchError):
                    search(KEY, "q")
        self.assertNotIn(KEY, " ".join(logs.output))
        self.assertNotIn(KEY, str(ctx.exception))
        self.assertNotIn(KEY, ctx.exception.user_message)


if __name__ == "__main__":
    unittest.main()
