# Tests for fetch_models.py retry and token handling (no network).
"""Usage: python3 -I oracle/serverargs/test_fetch_models.py"""
import os
import sys
import unittest
import unittest.mock
import urllib.error

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fetch_models as fm  # noqa: E402


class FetchModels(unittest.TestCase):
    def test_range_retries_on_429_then_succeeds(self):
        url_repo = "Owner/Model-1"
        sleeps: list[float] = []
        calls = {"n": 0}

        class FakeResp:
            def __init__(self, data):
                self._data = data

            def read(self):
                return self._data

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        def fake_opener(req, timeout=None):
            calls["n"] += 1
            if calls["n"] == 1:
                raise urllib.error.HTTPError(
                    req.full_url, 429, "Too Many Requests", {"Retry-After": "1"}, None
                )  # type: ignore[arg-type]
            return FakeResp(b"hello")

        data = fm._range("Owner/Model-1", "a" * 40, "config.json", 0, 5, opener=fake_opener, sleep=lambda s: sleeps.append(s))
        self.assertEqual(data, b"hello")
        self.assertEqual(calls["n"], 2)
        self.assertEqual(sleeps, [1.0])

    def test_range_retries_on_5xx(self):
        sleeps: list[float] = []
        calls = {"n": 0}

        class FakeResp:
            def __init__(self, data):
                self._data = data

            def read(self):
                return self._data

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        def fake_opener(req, timeout=None):
            calls["n"] += 1
            if calls["n"] == 1:
                raise urllib.error.HTTPError(req.full_url, 503, "Service Unavailable", {}, None)  # type: ignore[arg-type]
            return FakeResp(b"ok2")

        data = fm._range("Owner/Model-1", "a" * 40, "config.json", 0, 5, opener=fake_opener, sleep=lambda s: sleeps.append(s))
        self.assertEqual(data, b"ok2")
        self.assertEqual(calls["n"], 2)
        self.assertEqual(len(sleeps), 1)

    def test_range_sends_token_when_set(self):
        seen: list[str | None] = []

        class FakeResp:
            def read(self):
                return b"ok"

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        def fake_opener(req, timeout=None):
            seen.append(req.get_header("Authorization"))
            return FakeResp()

        old = os.environ.get("HF_TOKEN")
        try:
            os.environ["HF_TOKEN"] = "secret123"
            fm._range("Owner/Model-1", "a" * 40, "config.json", 0, 5, opener=fake_opener, sleep=lambda _: None)
            # Token is in unredirected headers, not regular headers, so a redirect won't leak it.
            self.assertIsNotNone(seen[-1])
            os.environ.pop("HF_TOKEN", None)
            seen.clear()
            fm._range("Owner/Model-1", "a" * 40, "config.json", 0, 5, opener=fake_opener, sleep=lambda _: None)
            self.assertIsNone(seen[-1])
        finally:
            if old is None:
                os.environ.pop("HF_TOKEN", None)
            else:
                os.environ["HF_TOKEN"] = old

    def test_range_token_not_sent_on_redirect(self):
        # The token must reach huggingface.co but never a CDN/presigned redirect target.
        seen = []

        class FakeResp:
            def read(self):
                return b"ok"

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        def fake_opener(req, timeout=None):
            seen.append(req)
            return FakeResp()

        with unittest.mock.patch.dict(os.environ, {"HF_TOKEN": "secret123"}):
            fm._range("Owner/Model-1", "a" * 40, "config.json", 0, 5, opener=fake_opener, sleep=lambda _: None)
        req = seen[-1]
        self.assertNotIn("Authorization", req.headers)  # unredirected, so urllib never copies it
        new = fm.hf_fetch.HubRedirect().redirect_request(req, None, 302, "Found", {}, "https://cdn-lfs.hf.co/file")
        self.assertIsNone(new.get_header("Authorization"))
        # HubRedirect also strips a plain Authorization header off huggingface.co.
        req.add_header("Authorization", "Bearer secret123")
        new = fm.hf_fetch.HubRedirect().redirect_request(req, None, 302, "Found", {}, "https://cdn-lfs.hf.co/file")
        self.assertIsNone(new.get_header("Authorization"))

    def test_range_retries_on_transport_error(self):
        # ConnectionResetError / socket.timeout should be retried (G7).
        import socket

        calls = {"n": 0}
        sleeps: list[float] = []

        class FakeResp:
            def read(self):
                return b"ok"

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        def fake_opener(req, timeout=None):
            calls["n"] += 1
            if calls["n"] == 1:
                raise ConnectionResetError("connection reset")
            if calls["n"] == 2:
                raise socket.timeout("timed out")
            return FakeResp()

        data = fm._range("Owner/Model-1", "a" * 40, "config.json", 0, 5, opener=fake_opener, sleep=lambda s: sleeps.append(s))
        self.assertEqual(data, b"ok")
        self.assertEqual(calls["n"], 3)
        self.assertEqual(len(sleeps), 2)

    def test_range_honours_retry_after(self):
        sleeps: list[float] = []
        calls = {"n": 0}

        class FakeResp:
            def read(self):
                return b"ok"

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        def fake_opener(req, timeout=None):
            calls["n"] += 1
            if calls["n"] == 1:
                raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", {"Retry-After": "2"}, None)  # type: ignore[arg-type]
            return FakeResp()

        fm._range("Owner/Model-1", "a" * 40, "config.json", 0, 5, opener=fake_opener, sleep=lambda s: sleeps.append(s))
        self.assertEqual(sleeps, [2.0])



    def test_range_retry_after_capped(self):
        # Retry-After above cap should be capped at RETRY_AFTER_CAP_S (60s), not BACKOFF_CAP_S (10s).
        sleeps: list[float] = []
        calls = {"n": 0}

        class FakeResp:
            def read(self):
                return b"ok"

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        def fake_opener(req, timeout=None):
            calls["n"] += 1
            if calls["n"] == 1:
                raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", {"Retry-After": "3600"}, None)  # type: ignore[arg-type]
            return FakeResp()

        data = fm._range("Owner/Model-1", "a" * 40, "config.json", 0, 5, opener=fake_opener, sleep=lambda s: sleeps.append(s))
        self.assertEqual(data, b"ok")
        self.assertEqual(sleeps, [60.0])

if __name__ == "__main__":

    unittest.main()
