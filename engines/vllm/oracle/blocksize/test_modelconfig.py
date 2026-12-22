# Original to blis-vllm.
"""Tests for the block-size oracle's config.json source (modelconfig.py) and its shape keys (oracle.py), with no network: the
fetcher is injected. Usage: python3 -I oracle/blocksize/test_modelconfig.py (stdlib only)."""
import hashlib
import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import modelconfig as mc  # noqa: E402

BODY = json.dumps({"num_attention_heads": 48, "head_dim": 128}).encode()
SHA = hashlib.sha256(BODY).hexdigest()
REV = "d" * 40
YAML = f"""name: m
source:
  provider: huggingface
  repo: Owner/Model-1
  revision: {REV}
  retrieved: 2026-10-03
licence:
  id: LicenseRef-x
config:
  sha256: {SHA}
"""
URL = f"https://huggingface.co/Owner/Model-1/resolve/{REV}/config.json"


class Fetch:
    def __init__(self, data=BODY, exc=None):
        self.data, self.exc, self.urls = data, exc, []

    def __call__(self, url):
        self.urls.append(url)
        if self.exc:
            raise self.exc
        return self.data


class ModelConfig(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = os.path.join(self.tmp.name, "model")
        os.makedirs(self.dir)
        self.cache = os.path.join(self.tmp.name, "cache")
        self.old = os.environ.get("BLIS_ORACLE_FETCH_CACHE")
        os.environ["BLIS_ORACLE_FETCH_CACHE"] = self.cache
        self.addCleanup(self.restore)

    def restore(self):
        if self.old is None:
            os.environ.pop("BLIS_ORACLE_FETCH_CACHE", None)
        else:
            os.environ["BLIS_ORACLE_FETCH_CACHE"] = self.old

    def write(self, name, data):
        with open(os.path.join(self.dir, name), "wb") as f:
            f.write(data if isinstance(data, bytes) else data.encode())

    def test_file_present_is_read_without_fetch(self):
        self.write("config.json", b'{"a": 1}')
        f = Fetch()
        self.assertEqual(mc.config_bytes("m", self.dir, f), b'{"a": 1}')
        self.assertEqual(f.urls, [])

    def test_absent_fetched_verified_and_cached(self):
        self.write("model.yaml", YAML)
        f = Fetch()
        self.assertEqual(mc.config_bytes("m", self.dir, f), BODY)
        self.assertEqual(f.urls, [URL])
        with open(os.path.join(self.cache, SHA), "rb") as c:
            self.assertEqual(c.read(), BODY)
        f2 = Fetch(exc=OSError("network down"))
        self.assertEqual(mc.config_bytes("m", self.dir, f2), BODY)   # served from the cache
        self.assertEqual(f2.urls, [])
        self.assertEqual(os.listdir(self.dir), ["model.yaml"])       # nothing written beside the model

    def test_hash_mismatch_refused_naming_both_digests(self):
        self.write("model.yaml", YAML)
        other = b'{"num_attention_heads": 1}'
        with self.assertRaises(mc.ConfigError) as cm:
            mc.config_bytes("m", self.dir, Fetch(other))
        msg = str(cm.exception)
        self.assertIn("m:", msg)
        self.assertIn(SHA, msg)
        self.assertIn(hashlib.sha256(other).hexdigest(), msg)
        self.assertFalse(os.path.exists(os.path.join(self.cache, SHA)))

    def test_model_yaml_lacking_keys_refused(self):
        for drop in ("repo", "revision", "sha256", "provider"):
            with self.subTest(drop=drop):
                text = "".join(l for l in YAML.splitlines(True) if f"  {drop}:" not in l)
                self.write("model.yaml", text)
                with self.assertRaises(mc.ConfigError) as cm:
                    mc.config_bytes("m", self.dir, Fetch())
                self.assertIn(drop, str(cm.exception))

    def test_model_yaml_malformed_values_refused(self):
        for old, new in ((REV, "main"), (SHA, "abc"), ("Owner/Model-1", "../x"), ("huggingface", "github"),
                         (f"revision: {REV}", f"revision: '{REV}'")):
            with self.subTest(new=new):
                self.write("model.yaml", YAML.replace(old, new, 1))
                with self.assertRaises(mc.ConfigError):
                    mc.config_bytes("m", self.dir, Fetch())

    def test_model_yaml_unreadable_refused(self):
        with self.assertRaises(mc.ConfigError):
            mc.config_bytes("m", self.dir, Fetch())

    def test_corrupted_cache_refused(self):
        self.write("model.yaml", YAML)
        mc.config_bytes("m", self.dir, Fetch())
        with open(os.path.join(self.cache, SHA), "wb") as c:
            c.write(b"tampered")
        f = Fetch()
        with self.assertRaises(mc.ConfigError) as cm:
            mc.config_bytes("m", self.dir, f)
        self.assertIn(SHA, str(cm.exception))
        self.assertIn(hashlib.sha256(b"tampered").hexdigest(), str(cm.exception))
        self.assertEqual(f.urls, [])   # no fallback to the network

    def test_fetch_failure_says_so_and_needs_network(self):
        self.write("model.yaml", YAML)
        with self.assertRaises(mc.ConfigError) as cm:
            mc.config_bytes("m", self.dir, Fetch(exc=OSError("network down")))
        self.assertIn("fetching", str(cm.exception))
        self.assertIn("network access", str(cm.exception))

    def test_http_fetcher_refuses_other_hosts(self):
        for url in ("http://huggingface.co/x", "https://example.com/x", "https://evilhuggingface.co/x"):
            with self.subTest(url=url):
                with self.assertRaises(mc.ConfigError):
                    mc.http_fetcher(url)

    def test_http_fetcher_refused_redirect_is_a_config_error(self):
        url = "https://huggingface.co/Owner/Model-1/resolve/abc/config.json"

        class RedirectingOpener:
            def open(self, req, timeout=None):
                return mc.hf_fetch.HubRedirect().redirect_request(req, None, 302, "Found", {}, "https://example.com/x")

        with self.assertRaises(mc.ConfigError) as cm:
            mc.http_fetcher(url, opener=RedirectingOpener(), sleep=lambda _: None)
        self.assertIn("example.com", str(cm.exception))

    def test_http_fetcher_retries_on_429_then_succeeds(self):
        url = "https://huggingface.co/Owner/Model-1/resolve/abc/config.json"
        sleeps: list[float] = []

        def fake_sleep(s):
            sleeps.append(s)

        calls = {"n": 0}

        class FakeResp:
            def __init__(self, data):
                self._data = data

            def read(self, n=-1):
                return self._data[:n] if n != -1 else self._data

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        class FakeOpener:
            def open(self, req, timeout=None):
                calls["n"] += 1
                if calls["n"] == 1:
                    raise urllib.error.HTTPError(url, 429, "Too Many Requests", {"Retry-After": "1"}, None)  # type: ignore[arg-type]
                return FakeResp(b"ok")

        import urllib.error

        data = mc.http_fetcher(url, opener=FakeOpener(), sleep=fake_sleep)
        self.assertEqual(data, b"ok")
        self.assertEqual(calls["n"], 2)
        self.assertEqual(sleeps, [1.0])

    def test_http_fetcher_retries_on_5xx_then_succeeds(self):
        url = "https://huggingface.co/Owner/Model-1/resolve/abc/config.json"
        sleeps: list[float] = []

        def fake_sleep(s):
            sleeps.append(s)

        calls = {"n": 0}

        class FakeResp:
            def __init__(self, data):
                self._data = data

            def read(self, n=-1):
                return self._data[:n] if n != -1 else self._data

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        class FakeOpener:
            def open(self, req, timeout=None):
                calls["n"] += 1
                if calls["n"] == 1:
                    raise urllib.error.HTTPError(url, 503, "Service Unavailable", {}, None)  # type: ignore[arg-type]
                return FakeResp(b"ok2")

        import urllib.error

        data = mc.http_fetcher(url, opener=FakeOpener(), sleep=fake_sleep)
        self.assertEqual(data, b"ok2")
        self.assertEqual(calls["n"], 2)
        self.assertEqual(len(sleeps), 1)

    def test_http_fetcher_sends_token_when_set(self):
        url = "https://huggingface.co/Owner/Model-1/resolve/abc/config.json"
        seen: list[str | None] = []
        reqs = []

        class FakeResp:
            def read(self, n=-1):
                return b"ok"

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        class FakeOpener:
            def open(self, req, timeout=None):
                seen.append(req.get_header("Authorization"))
                reqs.append(req)
                return FakeResp()

        old = os.environ.get("HF_TOKEN")
        try:
            os.environ["HF_TOKEN"] = "secret123"
            mc.http_fetcher(url, opener=FakeOpener(), sleep=lambda _: None)
            self.assertEqual(seen[-1], "Bearer secret123")
            # Unredirected, so urllib never copies the token onto a redirect (oracle/hf_fetch.py).
            self.assertNotIn("Authorization", reqs[-1].headers)
            os.environ.pop("HF_TOKEN", None)
            seen.clear()
            mc.http_fetcher(url, opener=FakeOpener(), sleep=lambda _: None)
            self.assertIsNone(seen[-1])
        finally:
            if old is None:
                os.environ.pop("HF_TOKEN", None)
            else:
                os.environ["HF_TOKEN"] = old

    def test_http_fetcher_retry_after_capped(self):
        url = "https://huggingface.co/Owner/Model-1/resolve/abc/config.json"
        sleeps: list[float] = []

        class FakeResp:
            def read(self, n=-1):
                return b"ok"

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        class FakeOpener:
            def open(self, req, timeout=None):
                raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", {"Retry-After": "3600"}, None)  # type: ignore[arg-type]

        import urllib.error

        try:
            mc.http_fetcher(url, opener=FakeOpener(), sleep=lambda s: sleeps.append(s))
        except urllib.error.HTTPError:
            pass
        # First retry should be capped at RETRY_AFTER_CAP_S=60, not BACKOFF_CAP_S=10
        self.assertEqual(sleeps[0], 60.0)

    def test_http_fetcher_honours_retry_after(self):
        url = "https://huggingface.co/Owner/Model-1/resolve/abc/config.json"
        sleeps: list[float] = []

        class FakeResp:
            def read(self, n=-1):
                return b"ok"

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        calls = {"n": 0}

        class FakeOpener:
            def open(self, req, timeout=None):
                calls["n"] += 1
                if calls["n"] == 1:
                    raise urllib.error.HTTPError(url, 429, "Too Many Requests", {"Retry-After": "2"}, None)  # type: ignore[arg-type]
                return FakeResp()

        import urllib.error

        mc.http_fetcher(url, opener=FakeOpener(), sleep=lambda s: sleeps.append(s))
        self.assertEqual(sleeps, [2.0])


class ParseDraftersTest(unittest.TestCase):
    def test_flow_list(self):
        self.assertEqual(mc.parse_drafters("name: m\ndrafters: [a-1, b.2]\n", "m"), ["a-1", "b.2"])

    def test_none(self):
        self.assertEqual(mc.parse_drafters("name: m\n", "m"), [])

    def test_refused(self):
        for text in ("drafters:\n  - a\n", "drafters: [a]\ndrafters: [b]\n", "drafters: [A]\n"):
            with self.assertRaises(mc.ConfigError, msg=text):
                mc.parse_drafters(text, "m")



class ShapesTest(unittest.TestCase):
    """The oracle's catalog-derived model list and shape keys (oracle.py models, model_shape)."""

    LLAMA = {"architectures": ["LlamaForCausalLM"], "hidden_size": 8192, "num_attention_heads": 64,
             "num_key_value_heads": 8, "num_hidden_layers": 4}

    def setUp(self):
        import oracle
        self.oracle = oracle
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.old, oracle.CATALOG, oracle._DERIVED = oracle.CATALOG, self.tmp.name, None
        self.addCleanup(self.restore)

    def restore(self):
        self.oracle.CATALOG, self.oracle._DERIVED = self.old, None

    def model(self, name, arch, config):
        d = os.path.join(self.tmp.name, name)
        os.makedirs(d)
        with open(os.path.join(d, "graph.yaml"), "w") as f:
            f.write(f"kind: ModelGraph\nname: {name}\nglobal:\n  hidden_size: 1\n  architecture: {arch}\n")
        with open(os.path.join(d, "config.json"), "w") as f:
            json.dump(config, f)

    def test_models_are_the_catalogs_of_an_architecture_with_a_rule(self):
        self.model("llama-a", "LlamaForCausalLM", self.LLAMA)
        self.model("some-drafter", "DFlashLagunaForCausalLM", {})
        self.model("other", "SomeNewForCausalLM", {})
        self.assertEqual(self.oracle.models(), ["llama-a"])

    def test_two_names_of_one_config_share_a_shape(self):
        self.model("llama-a", "LlamaForCausalLM", self.LLAMA)
        self.model("llama-b", "LlamaForCausalLM", dict(self.LLAMA, vocab_size=1))
        a, b = self.oracle.model_shape("llama-a"), self.oracle.model_shape("llama-b")
        self.assertEqual(a, {"layers": [dict(head_size=128, num_heads=64, num_kv_heads=8, has_sink=False,
                                             has_sliding_window=False, use_mla=False)]})
        self.assertEqual(self.oracle.canonical(a), self.oracle.canonical(b))

    def test_a_latent_shape_keys_on_the_fields_its_backends_read(self):
        c = {"architectures": ["DeepseekV3ForCausalLM"], "num_attention_heads": 128, "kv_lora_rank": 512,
             "qk_rope_head_dim": 64, "qk_nope_head_dim": 128, "v_head_dim": 128, "num_hidden_layers": 2}
        self.model("mla", "DeepseekV3ForCausalLM", c)
        shape = self.oracle.model_shape("mla")
        self.assertEqual(shape["mla"], {"kv_lora_rank": 512, "qk_nope_head_dim": 128, "qk_rope_head_dim": 64,
                                        "v_head_dim": 128})
        self.assertEqual(vars(self.oracle.shape_text_config(shape)), shape["mla"])
        self.assertEqual(vars(self.oracle.shape_text_config(self.oracle.model_shape("mla") | {"mla": None})), {})

    def test_refused(self):
        self.model("mismatch", "GraniteForCausalLM", self.LLAMA)
        self.model("softcap", "LlamaForCausalLM", dict(self.LLAMA, attn_logit_softcapping=50.0))
        for m in ("mismatch", "softcap"):
            with self.assertRaises(SystemExit, msg=m):
                self.oracle.model_shape(m)

    def test_a_layer_backends_model_is_keyed_by_its_architecture(self):
        self.model("v4", "DeepseekV4ForCausalLM", {"architectures": ["DeepseekV4ForCausalLM"]})
        self.assertEqual(self.oracle.model_shape("v4"), {"layer_backends": "DeepseekV4ForCausalLM"})


if __name__ == "__main__":
    unittest.main()
