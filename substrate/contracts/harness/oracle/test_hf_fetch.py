"""Tests for hf_fetch.py, the Hugging Face fetch policy every engine's oracle imports, with no
network: the opener and the sleep are injected.

Usage: python3 -I contracts/harness/oracle/test_hf_fetch.py   (stdlib only; exits non-zero on a failure)
"""
import email.utils
import http.client
import os
import socket
import sys
import time
import types
import unittest
import unittest.mock
import urllib.error

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hf_fetch  # noqa: E402

URL = "https://huggingface.co/Owner/Model-1/resolve/" + "a" * 40 + "/config.json"


class Resp:
    def __init__(self, data=b"ok"):
        self.data = data

    def read(self, n=-1):
        return self.data if n < 0 else self.data[:n]

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class Opener:
    """Raises each of errs in turn, then answers data; records every request and timeout."""

    def __init__(self, *errs, data=b"ok"):
        self.errs, self.data, self.reqs, self.timeouts = list(errs), data, [], []

    def __call__(self, req, timeout=None):
        self.reqs.append(req)
        self.timeouts.append(timeout)
        if self.errs:
            raise self.errs.pop(0)
        return Resp(self.data)


def http_error(code, headers=None):
    return urllib.error.HTTPError(URL, code, "x", headers or {}, None)


class HFFetch(unittest.TestCase):
    def get(self, op, **kw):
        sleeps = []
        data = hf_fetch.get(URL, opener=op, sleep=sleeps.append, **kw)
        return data, sleeps

    def test_other_hosts_and_schemes_refused_before_any_request(self):
        for url in ("http://huggingface.co/x", "https://example.com/x", "https://evilhuggingface.co/x",
                    "https://huggingface.co.example.com/x"):
            with self.subTest(url=url):
                op = Opener()
                with self.assertRaises(hf_fetch.Refused):
                    hf_fetch.get(url, opener=op, sleep=lambda _: None)
                self.assertEqual(op.reqs, [])

    def test_hub_and_cdn_hosts_allowed(self):
        for host in ("huggingface.co", "cdn-lfs.huggingface.co", "cas-bridge.xethub.hf.co", "HuggingFace.co"):
            with self.subTest(host=host):
                self.assertTrue(hf_fetch.host_allowed(host))
        for host in ("hf.co.evil.com", "evilhf.co", "", None):
            with self.subTest(host=host):
                self.assertFalse(hf_fetch.host_allowed(host))

    def test_headers_timeout_and_limit_reach_the_request(self):
        op = Opener(data=b"0123456789")
        data, _ = self.get(op, headers={"Range": "bytes=0-7"}, limit=4)
        self.assertEqual(data, b"0123")
        self.assertEqual(op.reqs[0].get_header("Range"), "bytes=0-7")
        self.assertEqual(op.timeouts, [hf_fetch.TIMEOUT_S])

    def test_token_is_unredirected_and_only_when_set(self):
        op = Opener(data=b"a")
        with unittest.mock.patch.dict(os.environ, {"HF_TOKEN": "secret123"}):
            self.get(op)
        req = op.reqs[-1]
        self.assertEqual(req.get_header("Authorization"), "Bearer secret123")
        self.assertNotIn("Authorization", req.headers)   # unredirected, so urllib never copies it
        env = {k: v for k, v in os.environ.items() if k != "HF_TOKEN"}
        with unittest.mock.patch.dict(os.environ, env, clear=True):
            self.get(op)
        self.assertIsNone(op.reqs[-1].get_header("Authorization"))

    def test_redirect_drops_token_off_huggingface_co_and_refuses_other_hosts(self):
        with unittest.mock.patch.dict(os.environ, {"HF_TOKEN": "secret123"}):
            req = hf_fetch.request(URL)
        req.add_header("Authorization", "Bearer secret123")   # a plain header too, which urllib copies
        new = hf_fetch.HubRedirect().redirect_request(req, None, 302, "Found", {}, "https://cdn-lfs.hf.co/file")
        self.assertIsNone(new.get_header("Authorization"))
        new = hf_fetch.HubRedirect().redirect_request(req, None, 302, "Found", {}, "https://huggingface.co/other/path")
        self.assertEqual(new.get_header("Authorization"), "Bearer secret123")   # still huggingface.co
        for target in ("https://example.com/file", "http://cdn-lfs.hf.co/file"):
            with self.subTest(target=target):
                with self.assertRaises(hf_fetch.Refused):
                    hf_fetch.HubRedirect().redirect_request(req, None, 302, "Found", {}, target)

    def test_unredirected_token_follows_a_redirect_on_huggingface_co_only(self):
        with unittest.mock.patch.dict(os.environ, {"HF_TOKEN": "secret123"}):
            req = hf_fetch.request(URL)
        cache = "https://huggingface.co/api/resolve-cache/models/Owner/Model-1/" + "a" * 40 + "/config.json"
        new = hf_fetch.HubRedirect().redirect_request(req, None, 307, "Temporary Redirect", {}, cache)
        self.assertEqual(new.get_header("Authorization"), "Bearer secret123")
        self.assertNotIn("Authorization", new.headers)   # still unredirected on the next hop
        cdn = hf_fetch.HubRedirect().redirect_request(new, None, 302, "Found", {}, "https://cas-bridge.xethub.hf.co/f")
        self.assertIsNone(cdn.get_header("Authorization"))

    def test_429_5xx_and_transport_errors_retried_with_backoff(self):
        op = Opener(http_error(429), http_error(503), ConnectionResetError("reset"), data=b"done")
        data, sleeps = self.get(op)
        self.assertEqual(data, b"done")
        self.assertEqual(sleeps, [1.0, 2.0, 4.0])
        op = Opener(socket.timeout("timed out"), http.client.IncompleteRead(b""))
        self.assertEqual(self.get(op)[0], b"ok")

    def test_other_4xx_not_retried(self):
        for code in (401, 403, 404):
            with self.subTest(code=code):
                op = Opener(http_error(code))
                sleeps = []
                with self.assertRaises(urllib.error.HTTPError):
                    hf_fetch.get(URL, opener=op, sleep=sleeps.append)
                self.assertEqual((len(op.reqs), sleeps), (1, []))

    def test_gives_up_after_max_attempts_with_capped_backoff(self):
        op = Opener(*[http_error(500) for _ in range(hf_fetch.MAX_ATTEMPTS)])
        sleeps = []
        with self.assertRaises(urllib.error.HTTPError):
            hf_fetch.get(URL, opener=op, sleep=sleeps.append)
        self.assertEqual(len(op.reqs), hf_fetch.MAX_ATTEMPTS)
        self.assertEqual(sleeps, [1.0, 2.0, 4.0])
        self.assertEqual([hf_fetch.backoff(http_error(500), d, lambda _: None) for d in (8.0, 16.0)], [16.0, 32.0])
        capped = []
        hf_fetch.backoff(http_error(500), 16.0, capped.append)
        self.assertEqual(capped, [hf_fetch.BACKOFF_CAP_S])

    def test_retry_after_honoured_and_capped(self):
        for header, want in (("2", 2.0), ("3600", hf_fetch.RETRY_AFTER_CAP_S)):
            with self.subTest(header=header):
                _, sleeps = self.get(Opener(http_error(429, {"Retry-After": header})))
                self.assertEqual(sleeps, [want])

    def test_retry_after_parses_seconds_dates_and_response_headers(self):
        self.assertEqual(hf_fetch.retry_after(http_error(429, {"Retry-After": " 5 "})), 5.0)
        soon = email.utils.formatdate(time.time() + 30, usegmt=True)
        self.assertTrue(25 <= hf_fetch.retry_after(http_error(429, {"Retry-After": soon})) <= 30)
        past = email.utils.formatdate(time.time() - 30, usegmt=True)
        self.assertEqual(hf_fetch.retry_after(http_error(429, {"Retry-After": past})), 0.0)
        self.assertIsNone(hf_fetch.retry_after(http_error(429, {"Retry-After": "soon"})))
        for bad in ("-5", "nan", "Wed, 21 Oct 2015 07:28:00 +99999999999999999999"):
            with self.subTest(header=bad):
                self.assertIsNone(hf_fetch.retry_after(http_error(429, {"Retry-After": bad})))
        self.assertIsNone(hf_fetch.retry_after(http_error(429)))
        self.assertIsNone(hf_fetch.retry_after(OSError("down")))

        class WithResponse(Exception):
            response = types.SimpleNamespace(headers={"Retry-After": "7"})

        self.assertEqual(hf_fetch.retry_after(WithResponse()), 7.0)


if __name__ == "__main__":
    unittest.main()
