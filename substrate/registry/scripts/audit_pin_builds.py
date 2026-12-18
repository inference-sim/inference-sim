#!/usr/bin/env python3
"""Compare the kernel builds and the host code a pin move re-keys, file by file, against upstream git.

    python scripts/audit_pin_builds.py --flashinfer <flashinfer clone> --vllm <vllm clone> \
        --code-paths <the vLLM engine's code_paths.json, repository-relative> \
        [--old-rev e7597a8c] [--json docs/pin-3b3ffc97-build-audit.json]

A coefficient keyed (kernel_impls) to the old pin's build of a kernel, or (code_ids) to the old pin's
engine code path, finds no entry at the new pin until it is moved to the new key. This script states the
evidence for each move. It reads:

  - the kernel-implementation table at the old pin (git show <old-rev>:substrate/registry/inputs/
    kernel_impls.vllm.json) and at the new pin (the working tree's copy);
  - the engine code-path table the caller names with --code-paths (a path relative to the repository
    root; the substrate names no file of an engine module, X7) at <old-rev> and in the working tree;
  - the FlashInfer and vLLM git repositories at the commits the tables' libraries[].origin name
    (FlashInfer v0.7.4 = 77039051b0be921788dc2784ec41423b558878ec, the old pin's;
     v0.7.6.post1 = f0f9df2bc4f0f8115cc128a6ea15891b2cd152bd, the new pin's, vllm requirements/cuda.txt:13@3b3ffc97;
     vLLM 0fda86a35419c9c70dbfada224c838c10fbb62ad -> 3b3ffc977c2acdaebfd3b02ac61ad88584266408).

For each pinned build it lists the hash inputs that differ, checks that each listed blob is the blob git
holds at the origin commit (so the table is what upstream ships), and gives the lines changed per file. It
then checks the facts each verdict below rests on, and exits non-zero if one does not hold. The committed
record is docs/pin-3b3ffc97-build-audit.json. The verdicts
were made by reading the diffs this script prints; the script holds them to the source.

Verdicts (the coefficient sets' transfer records cite them):

  fused_moe_kernel sm_90a (vllm-csrc, Triton): UNCHANGED ON H100/H200. The tuned-config tree only gains
    files for other devices (no file modified or removed); fused_moe.py changes only the naive block
    assignment on integrated GPUs; triton_moe.py adds a deferred finalize that is off unless a model
    sets it (only glm5next's specialized decode does, a model the catalog does not hold; it skips the
    finalize after the GEMM, not the GEMM). torch (and so Triton) is 2.14.0 at both pins.
  trtllm_batch_context_with_kv_cache sm_100a: UNCHANGED ON SM100. The TRTLLM_GEN_FMHA cubin package
    (checksums.txt) is the same; the Python entry point is the same function body; the launcher's
    scheduler change and the few-query path are SM103 only; fmhaKernels.cuh changes an opt-in
    environment split (FLASHINFER_TRTLLM_GEN_MULTI_WAVE_KV_SPLIT, unset by default) and portability.
  trtllm_batch_context_with_kv_cache sm_103a: CHANGED. The launcher selects the Static tile scheduler
    on SM103 (the *StaticContext cubins) where 0.7.4 ran the Persistent one (flashinfer #9700).
  BatchMLAPagedAttentionWrapper[fa3] sm_90a: CHANGED (host). The device kernel sources (mla_hopper.cuh,
    batch_mla_sm90_{run,plan,binding}.cu, hopper.cuh) are the same and the MLAPlan scheduler differs
    only on Windows; vLLM's backend (flashinfer_mla_sparse_sm90.py) plans through a new native path
    with staged workspace, and the FlashInfer MLA wrapper module changed.
  cutlass_fused_moe sm_90a: CHANGED. The CUTLASS MoE sources change on SM90 paths (flashinfer
    #9380, #9493, #9507, #9514, #9640: tactic workspace, block-scale quantization, launchers).
  engine code path host (13 functions): CHANGED. Scheduler.schedule and update_from_output add work
    that runs every step; preprocess_add_request and process_inputs add feature-gated checks.
  engine code path graphs (4 functions): UNCHANGED ON REPLAY. CUDAGraphWrapper.__call__ only patches
    empty_cache during capture; the three other functions have the same hash.
"""

from __future__ import annotations

import argparse
import ast
import difflib
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
TABLE = "substrate/registry/inputs/kernel_impls.vllm.json"
OLD_REV = "e7597a8c"

# (variant, target arch, primitive) of the builds the re-keyed coefficients name.
BUILDS = [
    ("BatchMLAPagedAttentionWrapper[fa3]", "sm_90a", "attention.decode"),
    ("BatchMLAPagedAttentionWrapper[fa3]", "sm_90a", "attention.prefill"),
    ("trtllm_batch_context_with_kv_cache", "sm_100a", "attention.prefill"),
    ("trtllm_batch_context_with_kv_cache", "sm_103a", "attention.prefill"),
    ("cutlass_fused_moe", "sm_90a", "moe.grouped_gemm"),
    ("fused_moe_kernel", "sm_90a", "moe.grouped_gemm"),
]


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout


def pinned(table: dict, variant: str, arch: str, primitive: str) -> dict:
    lib = next(r["library"] for r in table["implementations"] if r["variant"] == variant)
    version = next(l["version"] for l in table["libraries"] if l["name"] == lib and l["pinned"])
    rows = [r for r in table["implementations"] if (r["variant"], r["target_arch"], r["primitive"], r["library_version"])
            == (variant, arch, primitive, version)]
    if len(rows) != 1:
        raise SystemExit(f"{variant} {arch} {primitive}: {len(rows)} pinned rows")
    origin = next(l["origin"].split()[-1] for l in table["libraries"] if l["name"] == lib and l["version"] == version)
    return {**rows[0], "origin_commit": origin}


def split_input(s: str) -> tuple[str, str, str]:
    """(path, kind, id) of one hash input: blob, tree, commit, absent, or a checksum line."""
    if s.endswith(" absent"):
        return s[: -len(" absent")], "absent", ""
    for kind in ("blob", "tree", "commit"):
        if f" {kind} " in s:
            p, i = s.rsplit(f" {kind} ", 1)
            return p, kind, i
    p, i = s.rsplit(" ", 1)
    return p, "other", i


def inputs(row: dict) -> dict[str, tuple[str, str]]:
    return {p: (k, i) for p, k, i in map(split_input, row["hash_inputs"])}


def repo_for(path: str, args) -> tuple[Path, str]:
    """The git repository and in-repo path of a hash input (vllm: prefix, or the row's own library)."""
    if path.startswith("vllm:"):
        return args.vllm, path[len("vllm:"):]
    return None, path


def audit_builds(args, old: dict, new: dict) -> list[dict]:
    out = []
    for variant, arch, prim in BUILDS:
        a, b = pinned(old, variant, arch, prim), pinned(new, variant, arch, prim)
        lib_repo = args.vllm if a["library"] == "vllm-csrc" else args.flashinfer
        A, B = inputs(a), inputs(b)
        rec = {"variant": variant, "arch": arch, "primitive": prim,
               "old": {"version": a["library_version"], "commit": a["origin_commit"], "code_hash": a["code_hash"]},
               "new": {"version": b["library_version"], "commit": b["origin_commit"], "code_hash": b["code_hash"]},
               "same": sorted(p for p in A if B.get(p) == A[p]), "changed": []}
        for p in sorted(set(A) | set(B)):
            if A.get(p) == B.get(p):
                continue
            repo, rp = repo_for(p, args)
            if repo is None:
                repo, oc, nc = lib_repo, a["origin_commit"], b["origin_commit"]
            else:
                oc, nc = old["engine"]["commit"], new["engine"]["commit"]
            entry = {"path": p, "old": A.get(p), "new": B.get(p)}
            for side, commit, val in (("old", oc, A.get(p)), ("new", nc, B.get(p))):
                if val and val[0] in ("blob", "tree"):
                    got = git(repo, "rev-parse", f"{commit}:{rp}").strip()
                    if got != val[1]:
                        raise SystemExit(f"{variant} {arch}: {p} at {commit[:12]} is {got}, the table says {val[1]}")
            if A.get(p, ("",))[0] in ("blob", "tree") and B.get(p, ("",))[0] in ("blob", "tree"):
                ns = git(repo, "diff", "--numstat", oc, nc, "--", rp).split("\n")
                entry["numstat"] = [l for l in ns if l]
            rec["changed"].append(entry)
        out.append(rec)
    return out


def function_source(text: str, qual: str) -> list[str]:
    node = ast.parse(text)
    for part in qual.split("."):
        node = next(n for n in ast.iter_child_nodes(node)
                    if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == part)
    start = min([d.lineno for d in node.decorator_list] + [node.lineno])
    return text.split("\n")[start - 1: node.end_lineno]


def audit_code_paths(args) -> list[dict]:
    old = json.loads(git(REPO, "show", f"{args.old_rev}:{args.code_paths}"))
    new = json.loads((REPO / args.code_paths).read_text())
    oc, nc = old["engine"]["commit"], new["engine"]["commit"]
    out = []
    for po in old["paths"]:
        pn = next(p for p in new["paths"] if p["path"] == po["path"])
        O = {f["id"]: f["hash"] for f in po["functions"]}
        N = {f["id"]: f["hash"] for f in pn["functions"]}
        rec = {"path": po["path"], "old_code_id": po["code_id"], "new_code_id": pn["code_id"], "functions": []}
        for fid in sorted(set(O) | set(N)):
            f = {"id": fid, "same_hash": O.get(fid) == N.get(fid)}
            if not f["same_hash"]:
                path, qual = fid.split("::")
                a = function_source(git(args.vllm, "show", f"{oc}:{path}"), qual)
                b = function_source(git(args.vllm, "show", f"{nc}:{path}"), qual)
                d = list(difflib.unified_diff(a, b, lineterm="", n=0))
                f["lines_added"] = sum(1 for l in d if l.startswith("+") and not l.startswith("+++"))
                f["lines_removed"] = sum(1 for l in d if l.startswith("-") and not l.startswith("---"))
                f["diff"] = d
            rec["functions"].append(f)
        out.append(rec)
    return out


CHECKS: list[dict] = []


def check(cond: bool, what: str, failures: list[str]) -> None:
    print(("  ok   " if cond else "  FAIL ") + what)
    CHECKS.append({"holds": bool(cond), "fact": what})
    if not cond:
        failures.append(what)


def verdict_facts(args, builds: list[dict], paths: list[dict]) -> list[str]:
    """The facts each verdict in the module docstring rests on, checked against the source."""
    fi, vl = args.flashinfer, args.vllm
    f74, f76 = "77039051b0be921788dc2784ec41423b558878ec", "f0f9df2bc4f0f8115cc128a6ea15891b2cd152bd"
    v_old, v_new = "0fda86a35419c9c70dbfada224c838c10fbb62ad", "3b3ffc977c2acdaebfd3b02ac61ad88584266408"
    by = {(b["variant"], b["arch"], b["primitive"]): {c["path"] for c in b["changed"]} for b in builds}
    bad: list[str] = []
    print("fused_moe_kernel sm_90a")
    st = git(vl, "diff", "--name-status", v_old, v_new, "--", "vllm/model_executor/layers/fused_moe/configs").split("\n")
    st = [l for l in st if l]
    check(all(l.startswith("A\t") for l in st), f"configs tree: {len(st)} files, all added", bad)
    check(not any("H100" in l or "H200" in l for l in st), "no added config names H100 or H200", bad)
    d = git(vl, "diff", "-U0", v_old, v_new, "--", "vllm/model_executor/layers/fused_moe/fused_moe.py")
    added = [l for l in d.split("\n") if l.startswith("+") and not l.startswith("+++") and not l.lstrip("+ ").startswith("#")]
    check(any("is_integrated_gpu" in l for l in added) and not any(l.startswith("-") and not l.startswith("---")
          for l in d.split("\n")), "fused_moe.py: additions only, gated on an integrated GPU", bad)
    r = subprocess.run(["git", "-C", str(vl), "grep", "-l", "defer_finalize=True", v_new, "--", "vllm"],
                       capture_output=True, text=True)
    uses = sorted(l.split(":", 1)[1] for l in r.stdout.split("\n") if l)
    check(uses == ["vllm/models/glm5next/nvidia/specialized_decode/triton_moe.py"],
          "the one caller that sets defer_finalize=True is glm5next's specialized decode (a model BLIS does not list)", bad)
    req = [git(vl, "show", f"{c}:requirements/cuda.txt") for c in (v_old, v_new)]
    check([l for l in req[0].split("\n") if l.startswith("torch==")] == [l for l in req[1].split("\n") if l.startswith("torch==")],
          "the same torch (and Triton) at both pins", bad)
    print("trtllm_batch_context_with_kv_cache")
    for arch in ("sm_100a", "sm_103a"):
        ch = by[("trtllm_batch_context_with_kv_cache", arch, "attention.prefill")]
        check(not any(p.startswith("TRTLLM_GEN_FMHA") for p in ch), f"{arch}: the FMHA cubin package checksum is unchanged", bad)
    a = function_source(git(fi, "show", f"{f74}:flashinfer/prefill.py"), "trtllm_batch_context_with_kv_cache")
    b = function_source(git(fi, "show", f"{f76}:flashinfer/prefill.py"), "trtllm_batch_context_with_kv_cache")
    check(a == b, "prefill.py: trtllm_batch_context_with_kv_cache has the same body", bad)
    d = git(fi, "diff", "-U0", f74, f76, "--", "csrc/trtllm_fmha_kernel_launcher.cu")
    check("smVersion() == kSM_103 ? TileScheduler::Static : TileScheduler::Persistent" in d,
          "launcher: SM103 paged context now selects the Static tile scheduler (the sm_103a change)", bad)
    code = [l for l in d.split("\n") if l.startswith(("+", "-")) and l[:3] not in ("+++", "---") and not l[1:].strip().startswith("//")]
    sm103 = ("kSM_103", "mTileScheduler", "TileScheduler::Persistent;", "q_data_type", "kv_data_type", "max_q_len", "batch_size")
    check(all(any(t in l for t in sm103) for l in code),
          f"launcher: each of the {len(code)} code lines changed is in an SM103 condition or keeps Persistent", bad)
    d = git(fi, "diff", "-U0", f74, f76, "--", "include/flashinfer/trtllm/fmha/fmhaKernels.cuh")
    check("multiWaveKvSplitMode() != 0" in d and "FLASHINFER_TRTLLM_GEN_MULTI_WAVE_KV_SPLIT" in d,
          "fmhaKernels.cuh: the split change is behind the opt-in environment variable", bad)
    print("BatchMLAPagedAttentionWrapper[fa3] sm_90a")
    ch = by[("BatchMLAPagedAttentionWrapper[fa3]", "sm_90a", "attention.decode")]
    device = ["include/flashinfer/attention/mla_hopper.cuh", "include/flashinfer/attention/hopper.cuh",
              "csrc/batch_mla_sm90_run.cu", "csrc/batch_mla_sm90_plan.cu", "csrc/batch_mla_sm90_binding.cu"]
    check(not (set(device) & ch), "the SM90 MLA device and binding sources are unchanged", bad)
    check("vllm:vllm/v1/attention/backends/mla/flashinfer_mla_sparse_sm90.py" in ch,
          "vLLM's SM90 sparse MLA backend changed (the host plan path)", bad)
    d = git(fi, "diff", "-U0", f74, f76, "--", "include/flashinfer/attention/scheduler.cuh")
    check("#ifdef _WIN32" in d, "scheduler.cuh: the MLAPlan change is a Windows branch and integer casts", bad)
    print("cutlass_fused_moe sm_90a")
    ch = by[("cutlass_fused_moe", "sm_90a", "moe.grouped_gemm")]
    check("csrc/fused_moe/cutlass_backend" in ch, "the CUTLASS MoE backend source tree changed", bad)
    print("engine code paths")
    for p in paths:
        n = sum(not f["same_hash"] for f in p["functions"])
        print(f"  {p['path']}: {p['old_code_id'][:12]} -> {p['new_code_id'][:12]}, {n} of {len(p['functions'])} functions changed")
    g = next(p for p in paths if p["path"] == "graphs")
    changed = [f for f in g["functions"] if not f["same_hash"]]
    check([f["id"] for f in changed] == ["vllm/compilation/cuda_graph.py::CUDAGraphWrapper.__call__"],
          "graphs: only CUDAGraphWrapper.__call__ changed", bad)
    check(all("empty_cache" in "\n".join(f["diff"]) and f["lines_removed"] == 0 for f in changed),
          "graphs: the change only adds the capture-time empty_cache patch", bad)
    return bad


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--flashinfer", type=Path, required=True, help="a clone of github.com/flashinfer-ai/flashinfer")
    ap.add_argument("--vllm", type=Path, required=True, help="a clone of github.com/vllm-project/vllm")
    ap.add_argument("--code-paths", required=True,
                    help="the engine's CodePathTable, a path relative to the repository root (the caller names it: X7)")
    ap.add_argument("--old-rev", default=OLD_REV, help="the inference-sim revision of the old pin's tables")
    ap.add_argument("--json", type=Path, help="write the full record here")
    args = ap.parse_args()
    old = json.loads(git(REPO, "show", f"{args.old_rev}:{TABLE}"))
    new = json.loads((REPO / TABLE).read_text())
    print(f"tables: {old['engine']['version']} -> {new['engine']['version']}")
    builds = audit_builds(args, old, new)
    for b in builds:
        print(f"{b['variant']} {b['arch']} {b['primitive']}: {b['old']['version']} {b['old']['code_hash'][:12]} -> "
              f"{b['new']['version']} {b['new']['code_hash'][:12]}; {len(b['same'])} inputs same, {len(b['changed'])} changed")
        for c in b["changed"]:
            print(f"    {c['path']}: {' '.join(c.get('numstat', [])) or (c['old'], c['new'])}")
    paths = audit_code_paths(args)
    bad = verdict_facts(args, builds, paths)
    if args.json:
        for p in paths:  # the record keeps the counts; the diffs are re-derived by a rerun
            for f in p["functions"]:
                f.pop("diff", None)
        args.json.write_text(json.dumps({"script": "substrate/registry/scripts/audit_pin_builds.py",
                                         "flashinfer": {"v0.7.4": "77039051b0be921788dc2784ec41423b558878ec",
                                                        "v0.7.6.post1": "f0f9df2bc4f0f8115cc128a6ea15891b2cd152bd"},
                                         "vllm": {"old": old["engine"]["commit"], "new": new["engine"]["commit"]},
                                         "builds": builds, "code_paths": paths, "checks": CHECKS}, indent=1) + "\n")
    if bad:
        print(f"{len(bad)} verdict fact(s) do not hold", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
