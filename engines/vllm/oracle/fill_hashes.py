# Original to blis-vllm.
"""Give every pin of a hashed requirements file that has no --hash the sha256 of each archive PyPI
lists for that release, and fail if a pin is still unhashed.

uv pip compile --generate-hashes with --index-strategy unsafe-best-match can take a package from the
PyTorch CPU index, which serves some archives (jinja2 3.1.6) without a hash, and then writes the pin
with none; pip --require-hashes refuses it. PyPI's JSON API states each archive's sha256.

Usage: python3 -I oracle/fill_hashes.py <requirements-hashed.txt>   (rewrites the file)
"""
import json
import re
import sys
import urllib.request


def pypi_hashes(name, version):
    with urllib.request.urlopen(f"https://pypi.org/pypi/{name}/{version}/json", timeout=60) as r:
        doc = json.load(r)
    return sorted({u["digests"]["sha256"] for u in doc["urls"]})


def main(path):
    lines = open(path).read().split("\n")
    out = []
    for i, l in enumerate(lines):
        m = re.match(r"^([A-Za-z0-9_.\-]+)==([^\s\\]+)$", l)
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        if m and not nxt.lstrip().startswith("--hash"):
            hs = pypi_hashes(m.group(1), m.group(2))
            if not hs:
                sys.exit(f"fill_hashes: PyPI lists no archive for {l}")
            out.append(l + " \\")
            out.extend(f"    --hash=sha256:{h}" + (" \\" if j < len(hs) - 1 else "") for j, h in enumerate(hs))
            continue
        out.append(l)
    open(path, "w").write("\n".join(out))
    text = "\n".join(out)
    bare = [l for k, l in enumerate(out) if re.match(r"^[A-Za-z0-9_.\-]+(==| @ )", l)
            and not (l.endswith("\\") and k + 1 < len(out) and out[k + 1].lstrip().startswith("--hash"))]
    if bare:
        sys.exit("fill_hashes: still unhashed: " + ", ".join(bare))
    return text


if __name__ == "__main__":
    main(sys.argv[1])
