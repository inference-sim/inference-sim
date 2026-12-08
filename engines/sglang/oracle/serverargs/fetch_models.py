# Original to blis-sglang.
"""Fetch each model of cases.json as configuration only (config.json and the tokenizer and
generation configs, no weights) at the revision cases.json pins, into <dir>/<name>/.

A model whose entry states "checkpoint_files": true also gets what SGLang reads of a checkpoint beside
its configuration: hf_quant_config.json (configs/model_config.py _parse_quant_hf_config) and what
has_fp8_weights_in_checkpoint (utils/common.py@297e54fd) reads: model.safetensors.index.json and,
of the one shard that function opens, the 8-byte length and the JSON header, not the tensors. The
shard is chosen as that function chooses it, and the file is written as the first 8 + header-length
bytes of the shard; the function reads no further.

Hugging Face fetches (snapshot_download and _range) retry on 429 and 5xx with exponential
backoff (1s \u2192 cap 10s, 4 attempts), honouring Retry-After (seconds or HTTP-date, capped at 60s for
practical CI limits). When HF_TOKEN is set, it is sent as "Authorization: Bearer $HF_TOKEN"
on huggingface.co only (via unredirected header + _HubRedirect that strips it on CDN redirects).

Usage: python -I oracle/serverargs/fetch_models.py <cases.json> <dir>
"""
import http.client
import json
import os
import struct
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

HOSTS_OK = ("huggingface.co", ".huggingface.co", ".hf.co")
TIMEOUT_S = 60
MAX_ATTEMPTS = 4
BACKOFF_S = 1.0
BACKOFF_CAP_S = 10.0
RETRY_AFTER_CAP_S = 60.0


def _host_allowed(host):
    host = (host or "").lower()
    return any(host == h or (h.startswith(".") and host.endswith(h)) for h in HOSTS_OK)


class _HubRedirect(urllib.request.HTTPRedirectHandler):
    """Follows a redirect only to https on huggingface.co or its CDN; the token goes to
    huggingface.co itself and nowhere else."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        u = urllib.parse.urlsplit(urllib.parse.urljoin(req.full_url, newurl))
        if u.scheme != "https" or not _host_allowed(u.hostname):
            raise RuntimeError(f"redirect to {newurl!r} refused: only https on huggingface.co or its CDN is allowed")
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and u.hostname.lower() != "huggingface.co":
            new.remove_header("Authorization")
        return new


def _is_retryable(err: Exception) -> bool:
    if isinstance(err, urllib.error.HTTPError):
        return err.code == 429 or 500 <= err.code <= 599
    return isinstance(err, (urllib.error.URLError, OSError, http.client.HTTPException))


def _retry_after(err: Exception):
    headers = None
    if isinstance(err, urllib.error.HTTPError):
        headers = err.headers
    else:
        resp = getattr(err, "response", None)
        if resp is not None:
            headers = getattr(resp, "headers", None)
    if headers is None:
        return None
    try:
        val = headers.get("Retry-After")  # type: ignore[union-attr]
    except Exception:
        return None
    if not val:
        return None
    val = str(val).strip()
    try:
        return float(val)
    except ValueError:
        pass
    try:
        from email.utils import parsedate_to_datetime
        import datetime

        dt = parsedate_to_datetime(val)
        if dt is not None:
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=datetime.timezone.utc)
            now = datetime.datetime.now(datetime.timezone.utc)
            delta = (dt - now).total_seconds()
            return max(0.0, delta)
    except Exception:
        pass
    return None


def _range(repo: str, revision: str, name: str, start: int, end: int, opener=None, sleep=time.sleep) -> bytes:
    url = "https://huggingface.co/%s/resolve/%s/%s" % (repo, revision, name)
    delay = BACKOFF_S
    last: Exception | None = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            req = urllib.request.Request(url, headers={"Range": "bytes=%d-%d" % (start, end - 1)})
            if os.environ.get("HF_TOKEN"):
                # Unredirected so a 302 to a CDN/presigned URL does not leak the token (see namasl review).
                req.add_unredirected_header("Authorization", "Bearer " + os.environ["HF_TOKEN"])
            op = opener if opener is not None else urllib.request.build_opener(_HubRedirect).open
            # Pass timeout explicitly so a stalled fetch does not hang the job.
            with (op(req, timeout=TIMEOUT_S) if opener is None else op(req)) as r:  # type: ignore[operator]
                return r.read()
        except (OSError, urllib.error.URLError, http.client.HTTPException) as e:
            if not _is_retryable(e):
                raise
            last = e
            if attempt == MAX_ATTEMPTS:
                raise
            wait = _retry_after(e)
            if wait is not None:
                # Honour server Retry-After up to practical cap; larger would stall job.
                sleep(min(wait, RETRY_AFTER_CAP_S))
            else:
                sleep(min(delay, BACKOFF_CAP_S))
                delay *= 2
    if last is not None:
        raise last  # type: ignore[misc]
    raise RuntimeError("unreachable")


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
    return isinstance(err, (urllib.error.URLError, OSError, http.client.HTTPException)) and not isinstance(err, urllib.error.HTTPError)


def _snapshot_retry_after(err: Exception):
    # Reuse the same parsing as _retry_after (seconds or HTTP-date).
    return _retry_after(err)


def main(cases_path: str, out: str) -> int:
    from huggingface_hub import snapshot_download

    with open(cases_path) as f:
        models = json.load(f)["models"]
    for name, m in sorted(models.items()):
        patterns = ["config.json", "generation_config.json", "tokenizer_config.json"]
        if m.get("checkpoint_files"):
            patterns += ["model.safetensors.index.json", "hf_quant_config.json"]
        dest = "%s/%s" % (out, name)
        delay = BACKOFF_S
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                snapshot_download(m["repo"], revision=m["revision"], local_dir=dest, allow_patterns=patterns)
                break
            except Exception as e:  # noqa: BLE001
                if not _is_snapshot_retryable(e) or attempt == MAX_ATTEMPTS:
                    raise
                wait = _snapshot_retry_after(e)
                if wait is not None:
                    time.sleep(min(wait, RETRY_AFTER_CAP_S))
                else:
                    time.sleep(min(delay, BACKOFF_CAP_S))
                    delay *= 2
        if m.get("checkpoint_files"):
            fetch_header(m["repo"], m["revision"], dest)
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
