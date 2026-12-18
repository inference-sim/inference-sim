"""Store one regenerated oracle table as its committed .gz, for the oracle-regen workflow (#3144).

    python3 -I scripts/oracle_regen_store.py <plain file> <committed .gz> <changed list>

A table whose content equals the committed one leaves the committed file untouched, so the artifact
carries only what changed and a re-run moves no bytes. A changed table is compressed as the committed
file was: the oracle tables written by Python's gzip (OS byte 255, mtime 0) keep that form, and the
ones written by `gzip -n -9` (OS byte 3) keep theirs, so the diff a reviewer sees is the content's. A
table new to the repository is written with `gzip -n -9`, as the oracle READMEs state. A changed
path is appended to <changed list>, one repository-relative path per line. Standard library only.
"""
from __future__ import annotations

import gzip
import io
import os
import subprocess
import sys

PYTHON_GZIP_OS = 0xFF


def compress(raw: bytes, like: bytes | None) -> bytes:
    if like is not None and len(like) > 9 and like[9] == PYTHON_GZIP_OS:
        # GzipFile writes its own header, OS byte 255 on every platform; gzip.compress with mtime 0
        # hands the header to zlib, which stamps the host's OS code (3 on Linux, so not this form).
        buf = io.BytesIO()
        with gzip.GzipFile(fileobj=buf, mode="wb", compresslevel=9, mtime=0) as f:
            f.write(raw)
        return buf.getvalue()
    return subprocess.run(["gzip", "-n", "-9"], input=raw, capture_output=True, check=True).stdout


def main(argv: list[str]) -> int:
    if len(argv) != 4 or not argv[2].endswith(".gz"):
        print(__doc__, file=sys.stderr)
        return 2
    plain, target, changed = argv[1:]
    raw = open(plain, "rb").read()
    old = open(target, "rb").read() if os.path.exists(target) else None
    if old is not None and gzip.decompress(old) == raw:
        print(f"{target}: unchanged")
        return 0
    out = compress(raw, old)
    if gzip.decompress(out) != raw:
        raise SystemExit(f"{target}: the compressed table does not round-trip")
    with open(target, "wb") as f:
        f.write(out)
    root = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True,
                          check=True).stdout.strip()
    rel = os.path.relpath(os.path.realpath(target), os.path.realpath(root))
    with open(changed, "a") as f:
        f.write(rel + "\n")
    print(f"{target}: {len(old) if old is not None else 0} -> {len(out)} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
