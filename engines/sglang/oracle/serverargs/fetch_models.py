# Original to blis-sglang.
"""Fetch each model of cases.json as configuration only (config.json and the tokenizer and
generation configs, no weights) at the revision cases.json pins, into <dir>/<name>/.

A model whose entry states "checkpoint_files": true also gets what SGLang reads of a checkpoint beside
its configuration: hf_quant_config.json (configs/model_config.py _parse_quant_hf_config) and what
has_fp8_weights_in_checkpoint (utils/common.py@297e54fd) reads: model.safetensors.index.json and,
of the one shard that function opens, the 8-byte length and the JSON header, not the tensors. The
shard is chosen as that function chooses it, and the file is written as the first 8 + header-length
bytes of the shard; the function reads no further.

Both Hugging Face fetches (snapshot_download and _range) retry with oracle/hf_fetch.py's backoff
(429, 5xx and transport failures; Retry-After honoured). _range fetches through hf_fetch.get, which
also keeps hosts and redirects on huggingface.co and its CDN and sends HF_TOKEN to huggingface.co
only. oracle/hf_fetch.py is a copy of substrate/contracts/harness's.

Usage: python -I oracle/serverargs/fetch_models.py <cases.json> <dir>
"""
import json
import os
import struct
import sys
import time
import urllib.error

ORACLE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ORACLE not in sys.path:
    sys.path.append(ORACLE)
import hf_fetch  # noqa: E402  (oracle/hf_fetch.py; -I leaves the script directory off sys.path)


def _range(repo: str, revision: str, name: str, start: int, end: int, opener=None, sleep=time.sleep) -> bytes:
    url = "https://huggingface.co/%s/resolve/%s/%s" % (repo, revision, name)
    return hf_fetch.get(url, headers={"Range": "bytes=%d-%d" % (start, end - 1)}, opener=opener, sleep=sleep)


def fetch_header(repo: str, revision: str, dest: str) -> None:
    with open(os.path.join(dest, "model.safetensors.index.json")) as f:
        weight_map = json.load(f).get("weight_map", {})
    expert_files = sorted({v for k, v in weight_map.items() if "experts" in k and "weight" in k})
    shard = expert_files[0] if expert_files else next(iter(sorted(set(weight_map.values()))))
    (n,) = struct.unpack("<Q", _range(repo, revision, shard, 0, 8))
    header = _range(repo, revision, shard, 8, 8 + n)
    if len(header) != n:
        raise RuntimeError("short header read for %s/%s" % (repo, shard))
    with open(os.path.join(dest, shard), "wb") as f:
        f.write(struct.pack("<Q", n) + header)


def _is_snapshot_retryable(err: Exception) -> bool:
    # huggingface_hub raises HfHubHTTPError (with .response.status_code) or urllib errors.
    # 4xx other than 429 should fail fast (gated repo, bad revision).
    code = getattr(err, "code", None)
    if isinstance(code, int):
        if code == 429 or 500 <= code <= 599:
            return True
        if 400 <= code <= 499:
            return False
    resp = getattr(err, "response", None)
    if resp is not None:
        sc = getattr(resp, "status_code", None)
        if isinstance(sc, int):
            if sc == 429 or 500 <= sc <= 599:
                return True
            if 400 <= sc <= 499:
                return False
    # Transport errors without a 4xx are retryable. huggingface_hub 1.33 uses httpx, so
    # httpx.TransportError (ConnectError, ReadTimeout, etc.) must be included alongside
    # the stdlib transport types; otherwise a closed-port test raises httpx.ConnectError and is not retried.
    try:
        import httpx  # type: ignore
        if isinstance(err, httpx.TransportError):
            return True
    except Exception:
        pass
    return isinstance(err, hf_fetch.FETCH_ERRORS) and not isinstance(err, urllib.error.HTTPError)


def main(cases_path: str, out: str) -> int:
    from huggingface_hub import snapshot_download

    with open(cases_path) as f:
        models = json.load(f)["models"]
    for name, m in sorted(models.items()):
        patterns = ["config.json", "generation_config.json", "tokenizer_config.json"]
        if m.get("checkpoint_files"):
            patterns += ["model.safetensors.index.json", "hf_quant_config.json"]
        dest = "%s/%s" % (out, name)
        delay = hf_fetch.BACKOFF_S
        for attempt in range(1, hf_fetch.MAX_ATTEMPTS + 1):
            try:
                snapshot_download(m["repo"], revision=m["revision"], local_dir=dest, allow_patterns=patterns)
                break
            except Exception as e:  # noqa: BLE001
                if not _is_snapshot_retryable(e) or attempt == hf_fetch.MAX_ATTEMPTS:
                    raise
                delay = hf_fetch.backoff(e, delay)
        if m.get("checkpoint_files"):
            fetch_header(m["repo"], m["revision"], dest)
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
