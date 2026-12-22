"""HttpxClient against a fake ``httpx`` module (the real httpx is not needed to run these)."""
import unittest
from types import SimpleNamespace

from novamind.providers.http import HttpError, HttpTimeout, HttpxClient


def make_fake_httpx(script):
    class HTTPError(Exception):
        pass

    class TimeoutException(HTTPError):
        pass

    class ConnectError(HTTPError):
        pass

    class Response:
        def __init__(self, status=200, body=None, headers=None, text="", json_error=False):
            self.status_code, self._body, self.headers, self.text, self._json_error = status, body, headers or {}, text, json_error

        def json(self):
            if self._json_error:
                raise ValueError("not json")
            return self._body

    class Timeout:
        def __init__(self, value):
            self.value = value

    class Limits:
        def __init__(self, **kw):
            self.kw = kw

    class AsyncClient:
        instances = []

        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.calls = []
            self.closed = False
            AsyncClient.instances.append(self)

        async def request(self, method, url, headers=None, json=None, timeout=None):
            self.calls.append(SimpleNamespace(method=method, url=url, headers=headers, json=json, timeout=timeout))
            outcome = script(self)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        async def aclose(self):
            self.closed = True

    return SimpleNamespace(HTTPError=HTTPError, TimeoutException=TimeoutException, ConnectError=ConnectError,
                           Response=Response, Timeout=Timeout, Limits=Limits, AsyncClient=AsyncClient)


class HttpxClientTests(unittest.IsolatedAsyncioTestCase):
    def build(self, outcome):
        fake = make_fake_httpx(lambda client: outcome(fake) if callable(outcome) else outcome)
        return HttpxClient(httpx_module=fake), fake

    async def test_success_parses_json_and_lowercases_headers(self):
        client, fake = self.build(lambda f: f.Response(200, {"ok": True}, {"Retry-After": "5", "X-RateLimit-Remaining-Requests": "9"}))
        result = await client.request("POST", "https://api.example/x", headers={"Authorization": "Bearer SECRET-KEY"}, json={"a": 1}, timeout=12)
        self.assertEqual((result.status, result.data, result.text), (200, {"ok": True}, ""))
        self.assertEqual(result.headers, {"retry-after": "5", "x-ratelimit-remaining-requests": "9"})
        call = fake.AsyncClient.instances[-1].calls[0]
        self.assertEqual((call.method, call.url, call.json), ("POST", "https://api.example/x", {"a": 1}))
        self.assertEqual(call.timeout.value, 12)

    async def test_redirects_are_never_followed(self):
        client, fake = self.build(lambda f: f.Response(200, {}))
        self.assertIs(fake.AsyncClient.instances[-1].kwargs["follow_redirects"], False)

    async def test_error_status_keeps_a_short_text_snippet(self):
        client, _ = self.build(lambda f: f.Response(500, None, text="x" * 1000))
        result = await client.request("GET", "https://api.example/x")
        self.assertEqual(result.status, 500)
        self.assertEqual(len(result.text), 300)

    async def test_non_json_body_gives_none(self):
        client, _ = self.build(lambda f: f.Response(200, json_error=True, text="<html>"))
        result = await client.request("GET", "https://api.example/x")
        self.assertIsNone(result.data)
        self.assertEqual(result.text, "")  # 2xx: no snippet

    async def test_timeout_and_network_errors_are_mapped_without_leaking_details(self):
        client, _ = self.build(lambda f: f.TimeoutException("read timed out for Bearer SECRET-KEY"))
        with self.assertRaises(HttpTimeout) as ctx:
            await client.request("POST", "https://api.example/x", headers={"Authorization": "Bearer SECRET-KEY"})
        self.assertNotIn("SECRET-KEY", str(ctx.exception))
        client, _ = self.build(lambda f: f.ConnectError("failed with Bearer SECRET-KEY"))
        with self.assertRaises(HttpError) as ctx:
            await client.request("POST", "https://api.example/x", headers={"Authorization": "Bearer SECRET-KEY"})
        self.assertEqual(str(ctx.exception), "ConnectError")  # only the class name

    async def test_aclose_closes_the_shared_client(self):
        client, fake = self.build(lambda f: f.Response(200, {}))
        await client.aclose()
        self.assertTrue(fake.AsyncClient.instances[-1].closed)


if __name__ == "__main__":
    unittest.main()
