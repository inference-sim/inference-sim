#!/usr/bin/env python3
"""Fetch InferenceX's golden acceptance curves at the pinned commit, and check each file's hash.

    fetch_inferencex_curves.py [DEST]

The repository commits no InferenceX file (X12). It commits validator/testdata/inferencex/
curves.json: the InferenceX commit, the directory, and the SHA-256 of every file the emitter
reads (the curve files and identities.yaml). This script downloads each of them from
raw.githubusercontent.com at that commit into DEST (default: the emitter's cache directory,
validator/testdata/inferencex/cache/<commit>/), and fails, naming the file, when a download's
hash is not the pinned one. A file already present with the pinned hash is not downloaded again.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REGISTRY = Path(__file__).resolve().parent.parent
LOCK = REGISTRY / "validator" / "testdata" / "inferencex" / "curves.json"
CACHE = REGISTRY / "validator" / "testdata" / "inferencex" / "cache"
RAW = "https://raw.githubusercontent.com/{repo}/{commit}/{path}/{name}"

# The fetch of a pinned file is retried on a transient transport error or a retryable HTTP status
# (429, or any 5xx: the backend returned "Backend.max_conn reached" as a 503 in one release run),
# with a capped exponential backoff. The pinned content is still verified by hash after every
# fetch, so a retry can only accept the one payload curves.json pins, never a different one.
MAX_ATTEMPTS = 4
BACKOFF_CAP_S = 10.0


def _is_retryable(err: Exception) -> bool:
    if isinstance(err, urllib.error.HTTPError):
        return err.code == 429 or 500 <= err.code <= 599
    # Any other transport-level failure is transient: a dropped connection arrives as
    # http.client.RemoteDisconnected/ConnectionResetError (h.getresponse() is outside urllib's
    # URLError wrapper), a stall as TimeoutError, a partial body as http.client.IncompleteRead.
    return True


def read_url(url: str, opener=urllib.request.urlopen, sleep=time.sleep) -> bytes:
    """Fetch url, retrying retryable transport/HTTP errors up to MAX_ATTEMPTS with capped backoff.
    Raises SystemExit naming the URL and the attempts when they are exhausted."""
    delay = 1.0
    last: Exception | None = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            with opener(url, timeout=60) as r:
                return r.read()
        except (OSError, http.client.HTTPException) as e:
            # HTTPError and URLError are OSError subclasses, so a non-retryable status (a 404)
            # still re-raises via _is_retryable; a bare RemoteDisconnected/ConnectionResetError
            # from getresponse()/read() is caught here where urllib.error.URLError alone missed it.
            if not _is_retryable(e):
                raise
            last = e
            if attempt < MAX_ATTEMPTS:
                sleep(min(delay, BACKOFF_CAP_S))
                delay *= 2
    raise SystemExit(f"{url}: {MAX_ATTEMPTS} attempts failed, last error: {last}")


def load_lock(path: Path = LOCK) -> dict:
    lock = json.loads(path.read_text())
    for key in ("repository", "commit", "path", "files"):
        if key not in lock:
            raise SystemExit(f"{path}: no {key!r}")
    return lock


def default_dest(lock: dict) -> Path:
    return CACHE / lock["commit"] / "golden_al_distribution"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(dest: Path, lock: dict, opener=urllib.request.urlopen, sleep=time.sleep) -> int:
    dest.mkdir(parents=True, exist_ok=True)
    repo = lock["repository"].removeprefix("https://github.com/")
    fetched = 0
    for name, want in sorted(lock["files"].items()):
        target = dest / name
        if target.is_file() and sha256(target) == want:
            continue
        url = RAW.format(repo=repo, commit=lock["commit"], path=lock["path"], name=name)
        body = read_url(url, opener=opener, sleep=sleep)
        got = hashlib.sha256(body).hexdigest()
        if got != want:
            raise SystemExit(f"{url}: SHA-256 {got}, but curves.json pins {want}")
        target.write_bytes(body)
        fetched += 1
    return fetched


def addition_lock(lock: dict, a: dict) -> dict:
    """The lock of one pinned addition: its curve file and that commit's identities.yaml, fetched
    into the cache directory of its own commit (curves.json "additions")."""
    return {"repository": lock["repository"], "commit": a["commit"], "path": lock["path"],
            "files": {a["name"]: a["sha256"], "identities.yaml": a["identities_sha256"]}}


def main(argv: list[str]) -> int:
    lock = load_lock()
    dest = Path(argv[1]) if len(argv) > 1 else default_dest(lock)
    n = fetch(dest, lock)
    for a in lock.get("additions", []):
        al = addition_lock(lock, a)
        k = fetch(default_dest(al) if len(argv) <= 1 else dest.parent.parent / a["commit"] / dest.name, al)
        print(f"addition {a['name']} at {a['commit'][:12]}, {k} downloaded")
    print(f"{dest}: {len(lock['files'])} file(s) at {lock['commit'][:12]}, {n} downloaded")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
