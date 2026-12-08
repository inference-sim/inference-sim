"""Overlay a vLLM pull request's changed Python files on the installed vLLM, and record it.

An overlay is opt-in (the `overlay` input of .github/actions/oracle-env-vllm and of
oracle-traces-vllm.yml). The oracle environment stays the pin's CI wheel, installed and checked
exactly as without one; then the .py files under vllm/ that the PR changes are copied over the
installed `vllm` package. Those files are the tree "pin + git diff <merge_base> <head>": the
directory overlay/<PR> holds vllm.patch, `git diff --full-index <merge_base> <head> -- 'vllm/*.py'`
of vLLM, and manifest.json, which names the PR, its head, the merge base, the pin, the patch's
sha256 and the sha256 of every file the patch makes when applied to the pin's files.

Every step fails closed: a patch or manifest that do not agree, a vLLM checkout that is not the pin,
a patch that does not apply, a built file whose sha256 differs from the manifest, an installed vllm
that is not the vllm distribution's own directory, a missing target directory, or a modified file
with no installed original. A refused overlay copies nothing.

Usage (every script runs -I):
  python -I overlay.py verify <PR>
  python -I overlay.py apply  <PR> --pin <commit> --source <vLLM checkout at the pin> --record <out.json>
  python -I overlay.py stamp  <record.json> <dir>

`stamp` adds the record as `provenance.overlay` to every JSON recording under <dir> that has a
top-level `provenance` object (.json and .json.gz), so a recording made with an overlay names it.
A run without an overlay never calls it, so its recordings are unchanged.
"""

import argparse
import gzip
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))


class OverlayError(Exception):
    pass


def sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _commit(v) -> bool:
    return isinstance(v, str) and re.fullmatch(r"[0-9a-f]{40}", v) is not None


def patch_files(patch: str) -> dict:
    """The files a git patch touches: path -> "added" or "modified" (a deletion or rename is refused)."""
    out, cur = {}, None
    with open(patch, encoding="utf-8") as f:
        for line in f:
            g = re.match(r"diff --git a/(\S+) b/(\S+)$", line.rstrip("\n"))
            if g:
                if g.group(1) != g.group(2):
                    raise OverlayError(f"{patch}: {g.group(1)} is renamed")
                cur = g.group(1)
                out[cur] = "modified"
            elif cur and line.startswith("new file mode"):
                out[cur] = "added"
            elif cur and (line.startswith("deleted file mode") or line.startswith("rename ")):
                raise OverlayError(f"{patch}: {cur} is deleted or renamed")
    return out


def load(pr: str, root: str = None) -> dict:
    """Return the manifest of overlay/<pr> after checking the committed patch against it."""
    root = HERE if root is None else root
    if not pr.isdigit():
        raise OverlayError(f"overlay {pr!r}: not a PR number")
    base = os.path.join(root, pr)
    path = os.path.join(base, "manifest.json")
    if not os.path.isfile(path):
        raise OverlayError(f"overlay {pr}: no {path}")
    with open(path, encoding="utf-8") as f:
        m = json.load(f)
    if str(m.get("pr")) != pr:
        raise OverlayError(f"overlay {pr}: manifest names PR {m.get('pr')}")
    for k in ("head", "merge_base", "pin"):
        if not _commit(m.get(k)):
            raise OverlayError(f"overlay {pr}: manifest {k} {m.get(k)!r} is not a full commit")
    patch = os.path.join(base, m.get("patch", ""))
    if not m.get("patch") or not os.path.isfile(patch):
        raise OverlayError(f"overlay {pr}: no patch {patch}")
    got = sha256(patch)
    if got != m.get("patch_sha256"):
        raise OverlayError(f"overlay {pr}: patch sha256 {got}, manifest {m.get('patch_sha256')}")
    files = m.get("files") or []
    if not files:
        raise OverlayError(f"overlay {pr}: manifest lists no file")
    for e in files:
        p = e.get("path", "")
        if not (p.startswith("vllm/") and p.endswith(".py")) or ".." in p.split("/") or os.path.isabs(p):
            raise OverlayError(f"overlay {pr}: {p}: not a .py file under vllm/")
        if e.get("status") not in ("modified", "added"):
            raise OverlayError(f"overlay {pr}: {p}: status {e.get('status')!r}")
        if not re.fullmatch(r"[0-9a-f]{64}", e.get("sha256", "")):
            raise OverlayError(f"overlay {pr}: {p}: no sha256")
    touched = patch_files(patch)
    listed = {e["path"]: e["status"] for e in files}
    if touched != listed:
        raise OverlayError(f"overlay {pr}: the patch touches {sorted(touched.items())}, the manifest lists {sorted(listed.items())}")
    return m


def record(m: dict) -> dict:
    """The provenance block of an overlay: what was overlaid, never where it was installed."""
    return {
        "pr": m["pr"],
        "head": m["head"],
        "merge_base": m["merge_base"],
        "pin": m["pin"],
        "patch_sha256": m["patch_sha256"],
        "files": [{"path": e["path"], "sha256": e["sha256"]} for e in sorted(m["files"], key=lambda e: e["path"])],
    }


def build(m: dict, source: str, work: str, root: str = None) -> None:
    """Write the overlay's files into work/vllm/...: the pin's files from source with the patch
    applied, each checked against the manifest's sha256."""
    root = HERE if root is None else root
    patch = os.path.join(root, str(m["pr"]), m["patch"])
    os.makedirs(work, exist_ok=True)
    if os.listdir(work):
        raise OverlayError(f"{work}: not empty")
    for e in m["files"]:
        src = os.path.join(source, *e["path"].split("/"))
        if e["status"] == "modified":
            if not os.path.isfile(src):
                raise OverlayError(f"{e['path']}: not in the pin's checkout {source}")
            dst = os.path.join(work, *e["path"].split("/"))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copyfile(src, dst)
        elif os.path.exists(src):
            raise OverlayError(f"{e['path']}: added by the PR but already in the pin's checkout")
    # work is its own repository, so git apply resolves the patch's paths from work and never from
    # an enclosing checkout; --whitespace=nowarn keeps the PR's bytes as they are.
    for cmd in (["git", "init", "-q"], ["git", "apply", "--whitespace=nowarn", os.path.abspath(patch)]):
        r = subprocess.run(cmd, cwd=work, capture_output=True, text=True)
        if r.returncode != 0:
            raise OverlayError(f"{' '.join(cmd[:2])}: {r.stderr.strip()}")
    shutil.rmtree(os.path.join(work, ".git"))
    for e in m["files"]:
        got = sha256(os.path.join(work, *e["path"].split("/")))
        if got != e["sha256"]:
            raise OverlayError(f"{e['path']}: built sha256 {got}, manifest {e['sha256']}")


def installed_vllm() -> str:
    """The installed vllm package directory, found without importing vllm, and checked to be the
    directory the vllm distribution installed (not a source tree on sys.path)."""
    spec = importlib.util.find_spec("vllm")
    if spec is None or not spec.submodule_search_locations:
        raise OverlayError("no vllm package is installed")
    locs = list(spec.submodule_search_locations)
    if len(locs) != 1:
        raise OverlayError(f"vllm is a namespace package over {locs}")
    pkg = os.path.realpath(locs[0])
    try:
        dist = importlib.metadata.distribution("vllm")
    except importlib.metadata.PackageNotFoundError:
        raise OverlayError("vllm is importable but no vllm distribution is installed") from None
    init = os.path.realpath(str(dist.locate_file("vllm/__init__.py")))
    if os.path.dirname(init) != pkg:
        raise OverlayError(f"vllm imports from {pkg}, the distribution installed {os.path.dirname(init)}")
    return pkg


def apply(m: dict, built: str, pkg: str) -> None:
    """Copy the built files (build) over the installed package pkg."""
    # Every target and every built file is checked before any file is copied, so a refused overlay
    # changes nothing.
    for e in m["files"]:
        if sha256(os.path.join(built, *e["path"].split("/"))) != e["sha256"]:
            raise OverlayError(f"{e['path']}: built copy does not match the manifest")
        dst = os.path.join(pkg, *e["path"].split("/")[1:])
        if not os.path.isdir(os.path.dirname(dst)):
            raise OverlayError(f"{e['path']}: no installed directory {os.path.dirname(dst)}")
        if e["status"] == "modified" and not os.path.isfile(dst):
            raise OverlayError(f"{e['path']}: modified by the PR but not installed at {dst}")
    for e in m["files"]:
        rel = e["path"].split("/")[1:]
        dst = os.path.join(pkg, *rel)
        shutil.copyfile(os.path.join(built, *e["path"].split("/")), dst)
        # A stale bytecode file is removed so Python compiles the overlaid source.
        cache = os.path.join(os.path.dirname(dst), "__pycache__")
        stem = os.path.splitext(rel[-1])[0] + "."
        if os.path.isdir(cache):
            for n in os.listdir(cache):
                if n.startswith(stem) and n.endswith(".pyc"):
                    os.remove(os.path.join(cache, n))
        if sha256(dst) != e["sha256"]:
            raise OverlayError(f"{e['path']}: installed copy does not match the manifest")


def stamp(rec: dict, root: str) -> tuple:
    stamped, skipped = [], []
    for d, _, names in os.walk(root):
        for n in sorted(names):
            if not (n.endswith(".json") or n.endswith(".json.gz")):
                continue
            path = os.path.join(d, n)
            gz = n.endswith(".gz")
            with (gzip.open(path, "rb") if gz else open(path, "rb")) as f:
                raw = f.read()
            try:
                doc = json.loads(raw)
            except ValueError:
                skipped.append(path)
                continue
            prov = doc.get("provenance") if isinstance(doc, dict) else None
            if not isinstance(prov, dict):
                skipped.append(path)
                continue
            if "overlay" in prov and prov["overlay"] != rec:
                raise OverlayError(f"{path}: records another overlay")
            prov["overlay"] = rec
            text = json.dumps(doc, indent=1, sort_keys=True)
            if raw.endswith(b"\n"):
                text += "\n"
            if gz:
                with gzip.GzipFile(path, "wb", mtime=0) as f:
                    f.write(text.encode())
            else:
                with open(path, "w", encoding="utf-8") as f:
                    f.write(text)
            stamped.append(path)
    if not stamped:
        raise OverlayError(f"{root}: no recording with a provenance block")
    return stamped, skipped


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("verify")
    v.add_argument("pr")
    a = sub.add_parser("apply")
    a.add_argument("pr")
    a.add_argument("--pin", required=True)
    a.add_argument("--source", required=True)
    a.add_argument("--record", required=True)
    s = sub.add_parser("stamp")
    s.add_argument("record")
    s.add_argument("dir")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "verify":
            m = load(args.pr)
            print(f"overlay {args.pr}: the patch and the manifest agree on {len(m['files'])} files")
        elif args.cmd == "apply":
            m = load(args.pr)
            if m["pin"] != args.pin:
                raise OverlayError(f"overlay {args.pr} is for pin {m['pin']}, the oracle pin is {args.pin}")
            r = subprocess.run(["git", "-C", args.source, "rev-parse", "HEAD"], capture_output=True, text=True)
            if r.returncode != 0 or r.stdout.strip() != args.pin:
                raise OverlayError(f"{args.source} is at {r.stdout.strip() or r.stderr.strip()!r}, not the pin {args.pin}")
            pkg = installed_vllm()
            with tempfile.TemporaryDirectory() as work:
                build(m, args.source, work)
                apply(m, work, pkg)
            with open(args.record, "w", encoding="utf-8") as f:
                json.dump(record(m), f, indent=1, sort_keys=True)
                f.write("\n")
            print(f"overlay {args.pr} (head {m['head']}): {len(m['files'])} files copied into {pkg}")
        else:
            with open(args.record, encoding="utf-8") as f:
                rec = json.load(f)
            stamped, skipped = stamp(rec, args.dir)
            print(f"{args.dir}: overlay {rec['pr']} recorded in {len(stamped)} files")
            for p in skipped:
                print(f"no provenance block, not stamped: {p}", file=sys.stderr)
    except OverlayError as e:
        print(f"overlay: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
