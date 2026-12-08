# Tests for fetch_models.py retry and token handling (no network).
"""Usage: python3 -I oracle/serverargs/test_fetch_models.py"""
import os
import sys
import unittest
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

        def fake_opener(req):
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

        def fake_opener(req):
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

        def fake_opener(req):
            seen.append(req.get_header("Authorization"))
            return FakeResp()

        old = os.environ.get("HF_TOKEN")
        try:
            os.environ["HF_TOKEN"] = "secret123"
            fm._range("Owner/Model-1", "a" * 40, "config.json", 0, 5, opener=fake_opener, sleep=lambda _: None)
            self.assertEqual(seen[-1], "Bearer secret123")
            os.environ.pop("HF_TOKEN", None)
            seen.clear()
            fm._range("Owner/Model-1", "a" * 40, "config.json", 0, 5, opener=fake_opener, sleep=lambda _: None)
            self.assertIsNone(seen[-1])
        finally:
            if old is None:
                os.environ.pop("HF_TOKEN", None)
            else:
                os.environ["HF_TOKEN"] = old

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

        def fake_opener(req):
            calls["n"] += 1
            if calls["n"] == 1:
                raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", {"Retry-After": "2"}, None)  # type: ignore[arg-type]
            return FakeResp()

        fm._range("Owner/Model-1", "a" * 40, "config.json", 0, 5, opener=fake_opener, sleep=lambda s: sleeps.append(s))
        self.assertEqual(sleeps, [2.0])


if __name__ == "__main__":
    unittest.main()
