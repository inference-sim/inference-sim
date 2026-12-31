# Original to blis-vllm.
"""A model's config.json for the block-size oracle: the catalog's file, or, for a model whose
licence does not let the catalog redistribute it, the same file fetched at the revision the
catalog's model.yaml pins and checked against the SHA-256 it records.

Standard library only. The fetch is injected (`fetcher`), so tests need no network. The HTTP
policy (hosts, redirects, token, retries) is oracle/hf_fetch.py's.
"""
import hashlib
import os
import re
import sys
import tempfile
import time
import urllib.error

ORACLE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ORACLE not in sys.path:
    sys.path.append(ORACLE)
import hf_fetch  # noqa: E402  (oracle/hf_fetch.py, a copy of substrate/contracts/harness)

MAX_BYTES = 8 << 20


class ConfigError(Exception):
    """The model's config.json cannot be had and verified; the oracle must not go on."""


def parse_pin(text, model):
    """(repo, revision, sha256) from a model.yaml, read strictly.

    Only the scalar lines of the top-level `source:` and `config:` blocks are read, each a plain
    `key: value` at two spaces of indent. A quoted value, a repeated key or block, a missing key,
    a provider other than huggingface or a malformed value is refused."""
    blocks, cur = {}, None
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if not line.startswith(" "):
            m = re.fullmatch(r"([A-Za-z_]+):\s*(.*)", line)
            if not m:
                raise ConfigError(f"{model}: model.yaml line {n} is not a top-level key: {line!r}")
            cur = None
            if m.group(1) in ("source", "config"):
                if m.group(1) in blocks or m.group(2):
                    raise ConfigError(f"{model}: model.yaml has a repeated or inline {m.group(1)!r}")
                blocks[m.group(1)] = {}
                cur = m.group(1)
            continue
        if cur is None:
            continue
        m = re.fullmatch(r"  ([A-Za-z_][A-Za-z0-9_]*): ([A-Za-z0-9][^'\"#\s]*)\s*", line)
        if not m:
            raise ConfigError(f"{model}: model.yaml line {n} under {cur!r} is not a plain 'key: value': {line!r}")
        if m.group(1) in blocks[cur]:
            raise ConfigError(f"{model}: model.yaml repeats {cur}.{m.group(1)}")
        blocks[cur][m.group(1)] = m.group(2)
    try:
        provider, repo = blocks["source"]["provider"], blocks["source"]["repo"]
        rev, sha = blocks["source"]["revision"], blocks["config"]["sha256"]
    except KeyError as e:
        raise ConfigError(f"{model}: no config.json in the catalog and model.yaml lacks {e.args[0]!r} "
                          f"(needs source.provider, source.repo, source.revision, config.sha256)") from None
    if provider != "huggingface":
        raise ConfigError(f"{model}: source.provider is {provider!r}; only huggingface is fetched")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*", repo):
        raise ConfigError(f"{model}: source.repo {repo!r} is not <owner>/<name>")
    if not re.fullmatch(r"[0-9a-f]{40}", rev):
        raise ConfigError(f"{model}: source.revision {rev!r} is not a 40-hex commit")
    if not re.fullmatch(r"[0-9a-f]{64}", sha):
        raise ConfigError(f"{model}: config.sha256 {sha!r} is not 64 hex digits")
    return repo, rev, sha


def parse_drafters(text, model):
    """The names in a model.yaml's top-level `drafters: [a, b]` (empty when it has none), read strictly: the
    flow list on one line is the only form; a repeated key, a block list or a malformed name is refused."""
    out = None
    for n, line in enumerate(text.splitlines(), 1):
        if not line.startswith("drafters:"):
            continue
        if out is not None:
            raise ConfigError(f"{model}: model.yaml repeats drafters (line {n})")
        m = re.fullmatch(r"drafters:\s*\[([^\]]*)\]\s*", line)
        if not m:
            raise ConfigError(f"{model}: model.yaml line {n} is not a one-line drafters: [...] list: {line!r}")
        out = [x.strip() for x in m.group(1).split(",") if x.strip()]
        for x in out:
            if not re.fullmatch(r"[a-z0-9][a-z0-9._-]*", x):
                raise ConfigError(f"{model}: model.yaml drafter {x!r} is not a catalog name")
    return out or []


def drafters(model, model_dir):
    """The drafters the catalog's model.yaml lists for the model (the design's section 12.1 makes it their home)."""
    ypath = os.path.join(model_dir, "model.yaml")
    try:
        with open(ypath, encoding="utf-8") as f:
            return parse_drafters(f.read(), model)
    except OSError as e:
        raise ConfigError(f"{model}: {ypath} cannot be read: {e}") from e


def http_fetcher(url, opener=None, sleep=time.sleep):
    """The bytes at url, fetched as oracle/hf_fetch.py fetches (https on huggingface.co only,
    HF_TOKEN as a bearer token there, retries on 429, 5xx and transport failures).

    `opener` (an object with urllib's open(req, timeout=...)) and `sleep` are injected for tests;
    callers in production pass only url.
    """
    try:
        data = hf_fetch.get(url, headers={"User-Agent": "blis-vllm-oracle"},
                            opener=opener.open if opener is not None else None, sleep=sleep, limit=MAX_BYTES + 1)
    except hf_fetch.Refused as e:
        raise ConfigError(str(e)) from None
    if len(data) > MAX_BYTES:
        raise ConfigError(f"{url} is larger than {MAX_BYTES} bytes")
    return data


def _cache_dir():
    d = os.environ.get("BLIS_ORACLE_FETCH_CACHE") or os.path.join(tempfile.gettempdir(), "blis-oracle-fetch-cache")
    os.makedirs(d, exist_ok=True)
    return d


def config_bytes(model, model_dir, fetcher=http_fetcher):
    """The bytes of the model's config.json: the catalog's file if present, else the file at the
    pinned revision, verified against the catalog's recorded SHA-256 (cache reads included)."""
    path = os.path.join(model_dir, "config.json")
    if os.path.exists(path):
        with open(path, "rb") as f:
            return f.read()
    ypath = os.path.join(model_dir, "model.yaml")
    try:
        with open(ypath, encoding="utf-8") as f:
            text = f.read()
    except OSError as e:
        raise ConfigError(f"{model}: there is no {path} and {ypath} cannot be read: {e}") from e
    repo, rev, want = parse_pin(text, model)
    cached = os.path.join(_cache_dir(), want)
    if os.path.exists(cached):
        with open(cached, "rb") as f:
            data = f.read()
        got = hashlib.sha256(data).hexdigest()
        if got != want:
            raise ConfigError(f"{model}: the cached config.json {cached} has SHA-256 {got}, expected {want}; "
                              f"remove that cache file and rerun")
        return data
    url = f"https://huggingface.co/{repo}/resolve/{rev}/config.json"
    try:
        data = fetcher(url)
    except ConfigError:
        raise
    except (OSError, urllib.error.URLError) as e:
        raise ConfigError(f"{model}: config.json is not in the catalog (a derived-only model) and fetching {url} "
                          f"failed: {e}. The oracle needs network access to huggingface.co (in CI too) "
                          f"to fetch it at the pinned revision; it uses no other source.") from e
    got = hashlib.sha256(data).hexdigest()
    if got != want:
        raise ConfigError(f"{model}: config.json fetched from {url} has SHA-256 {got}, "
                          f"but the catalog's model.yaml records {want}; refusing it")
    tmp = cached + f".{os.getpid()}.tmp"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, cached)
    return data
