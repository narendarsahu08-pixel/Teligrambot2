import base64
import unittest
from unittest import mock

from novamind.ai import images
from novamind.config import Config

CF = {"cloudflare": {"CLOUDFLARE_API_TOKEN": "t", "CLOUDFLARE_ACCOUNT_ID": "a"}}


def backup(prompt):
    return b"backup", None


class FakeTracker:
    def __init__(self, used=0):
        self.used, self.recorded = used, []

    def limits_for(self, provider):
        return mock.Mock(neurons_per_day=10000)

    def usage(self, provider, kind):
        return mock.Mock(est_neurons=self.used)

    def check(self, spec):
        return None

    def record_success(self, spec, **fields):
        self.recorded.append((spec.model_id, fields["est_neurons"]))


def response(status=200, body=None):
    return mock.Mock(status_code=status, json=mock.Mock(return_value=body))


class CreateImageTests(unittest.TestCase):
    def run_with(self, config, tracker, resp=None):
        with mock.patch.object(images.requests, "post", return_value=resp) as post:
            return images.create_image("cat", config, tracker, backup), post

    def test_cloudflare_success_is_recorded(self):
        tracker = FakeTracker()
        ok = response(body={"result": {"image": base64.b64encode(b"jpg").decode()}})
        result, _ = self.run_with(Config(provider_credentials=CF), tracker, ok)
        self.assertEqual(result, (b"jpg", None))
        self.assertEqual(tracker.recorded, [(images.CF_IMAGE_MODEL, images.CF_IMAGE_NEURONS[images.CF_IMAGE_MODEL])])

    def test_errors_fall_back(self):
        for resp in (response(429), response(body={"result": {}}), response(body=None)):
            tracker = FakeTracker()
            result, _ = self.run_with(Config(provider_credentials=CF), tracker, resp)
            self.assertEqual(result, (b"backup", None))
            self.assertEqual(tracker.recorded, [])

    def test_no_keys_or_no_quota_skips_cloudflare(self):
        for config, tracker in ((Config(), FakeTracker()), (Config(provider_credentials=CF), FakeTracker(used=9990))):
            result, post = self.run_with(config, tracker)
            self.assertEqual(result, (b"backup", None))
            post.assert_not_called()

    def test_klein_failure_uses_schnell(self):
        tracker = FakeTracker()
        ok = response(body={"result": {"image": base64.b64encode(b"jpg").decode()}})
        with mock.patch.object(images.requests, "post", side_effect=[response(400), ok]) as post:
            result = images.create_image("cat", Config(provider_credentials=CF), tracker, backup)
        self.assertEqual(result, (b"jpg", None))
        self.assertIn("files", post.call_args_list[0].kwargs)
        self.assertIn("json", post.call_args_list[1].kwargs)
        self.assertEqual(tracker.recorded, [(images.CF_BACKUP_MODEL, 60)])


class EnhanceTests(unittest.IsolatedAsyncioTestCase):
    async def test_uses_detail_or_keeps_original(self):
        long = "One red BMW M4 coupe, side view, realistic photograph"
        for text, error, expected in ((long, None, long), (None, "x", "bmw"), ("I cannot help with that", None, "bmw")):
            ai = mock.Mock(complete=mock.AsyncMock(return_value=mock.Mock(text=text, error=error)))
            self.assertEqual(await images.enhance_prompt(ai, "bmw", 1), expected)
        ai = mock.Mock(complete=mock.AsyncMock(side_effect=RuntimeError))
        self.assertEqual(await images.enhance_prompt(ai, "bmw", 1), "bmw")
