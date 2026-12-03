#!/usr/bin/env python3
"""Fit the dense MXFP8 GEMM ramp of vLLM's FlashInfer CuteDSL linear kernel on Blackwell.

    python scripts/fit_cutedsl_mxfp8_linear_ramp.py --data <dir> [--check]
    (or set OPERATORX_DATA; <dir> holds operatorx_gemm__<model>__default.json)

WHY THIS FAMILY EXISTS. A dense GEMM whose weights are MXFP8 (E4M3 with one E8M0 scale per 32 values) on a
data-center Blackwell part was priced on the dense FP8 ramp (gemm_*_fp8, fitted on vLLM's CUTLASS per-tensor
FP8 kernel): 0.767 of the FP8 peak on B200 and 0.806 on B300. vLLM 0fda86a24 serves it with the first of
_POSSIBLE_MXFP8_KERNELS that the part supports, FlashInferCutedslMxfp8LinearKernel
(model_executor/kernels/linear/__init__.py:594-604, mxfp8/flashinfer.py), a different kernel. The sweeps of
it reach about half the FP8 peak.

THE QUANTITY. Per part, a ramp eff(M) = eps_max * M / (M + M_half) as a fraction of the catalog's dense FP8
peak (TFlopsFP8), on the ENVELOPE of the sweep: the highest achieved fraction of peak at each M over the
shapes measured, because a cost model predicts what a well-shaped GEMM achieves (the form
relane_gemm_envelope.py fits for every other dense dtype: least squares on the envelope, eps_max
0.300-1.000, M_half 20-499).

THE DATA. InferenceX OperatorX, op gemm, kernel FlashInferCutedslMxfp8LinearKernel on b200 and b300
(https://inferencex.semianalysis.com/api/v1/operatorx/compare?op=gemm&workload=gemm:<model>), the
workloads DeepSeek-V4.1-Flash and MiniMax-M3 (the only two whose layers store MXFP8 weights): 16 (N, K)
shapes, 1 to 65,536 tokens, 878 rows a part. `latencyUs` is the kernel's device time (CUDA-graph replays at
small M, eager launches above). Rows sha256 in SOURCE_SHA, the digest of the rows this fit reads.

SPLIT, declared before the fit. The distinct (N, K) shapes sorted; every second one (odd index) is held out and
the rest are fitted. Also reported, not fitted: each model's shapes predicted by a fit on the other model's.
LANDING RULE. A part's entries are written only if, on the held-out shapes' envelope, the fit's rms residual is
below the dense FP8 ramp's (the price today) and the fit is interior to the grid.

GRADED ASSUMED, STATED. kernel_impls.json of the engine release lists no linear-layer kernels at all, so these
entries cannot name a code hash (VAL-8) and are `assumed`, with the fit's interval. INTERVALS (VAL-10): `ci95`
is the 2.5 and 97.5 percentiles of 200 refits that resample WHOLE SWEEPS (one (model, N, K) shape, all token
counts), widened by half a grid step either side. The envelope is a maximum over shapes, so a resample that
drops the best shape can only lower it: the interval sits below the fitted value's neighbourhood and is
one-sided by construction (a refit that is not interior to the grid is kept at its edge, not discarded).
LANE. vLLM. The kernel reads the pair for MXFP8 weights on a compute-capability-10 part, and falls back to the
fp8 ramp, recorded, where the registry lacks it (gb200 and gb300 have no OperatorX rows).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import coefficient_blocks as cb  # noqa: E402

SET_PATH = HERE.parent / "coefficients" / "cost-model-primitives.yaml"
CATALOG = Path(os.environ.get("BLIS_CATALOG") or HERE.parents[1] / "catalog")
URL = "https://inferencex.semianalysis.com/api/v1/operatorx/compare?op=gemm&workload=gemm:<model>"
KERNEL = "FlashInferCutedslMxfp8LinearKernel"
MODELS = ("DeepSeek-V4.1-Flash", "MiniMax-M3")
CHIPS = ("b200", "b300")
SUFFIX = "mxfp8_cutedsl"
NAMES = (f"gemm_eps_max_{SUFFIX}", f"gemm_m_half_{SUFFIX}")
EPS = np.arange(300, 1001) / 1000
MH = np.arange(20, 500)
SOURCE_SHA = "09fc7cf46e18e6590387a6402cb231e533179c9ce43d97526482f89f5e04a931"


def rows(opx: Path, chip: str) -> list[tuple[str, int, int, int, float]]:
    """(model, m, n, k, latency in seconds) of every ok row of the kernel on `chip`."""
    out = []
    for model in MODELS:
        d = json.loads((opx / f"operatorx_gemm__{model}__default.json").read_text())
        m = d["measurements"][chip]
        for i, c in enumerate(d["cases"]):
            if m["status"][i] != "ok" or d["kernels"][m["kernel"][i]] != KERNEL:
                continue
            k = json.loads(c["key"])
            if (k["a"]["dtype"], k["b"]["dtype"], k["b"]["scale"]["dtype"]) != ("e4m3", "e4m3", "ue8m0"):
                raise SystemExit(f"{chip} {model}: the kernel's operands moved: {k['a']} {k['b']}")
            out.append((model, int(k["m"]), int(k["n"]), int(k["k"]), m["latencyUs"][i] * 1e-6))
    return sorted(out)


def digest(opx: Path) -> str:
    rs = [[chip, *r] for chip in CHIPS for r in rows(opx, chip)]
    return hashlib.sha256(json.dumps(rs, separators=(",", ":")).encode()).hexdigest()


def envelope(rs, peak: float) -> dict[int, float]:
    best: dict[int, float] = {}
    for _, m, n, k, t in rs:
        best[m] = max(best.get(m, 0.0), 2 * m * n * k / t / peak)
    return best


def fit(env: dict[int, float], strict: bool = True) -> tuple[float, int, float]:
    m = np.array(sorted(env), float)
    y = np.array([env[int(v)] for v in m])
    ss = ((EPS[:, None, None] * m[None, None, :] / (m[None, None, :] + MH[None, :, None]) - y[None, None, :]) ** 2).sum(-1)
    i, j = np.unravel_index(int(np.argmin(ss)), ss.shape)
    if strict and (i in (0, len(EPS) - 1) or j in (0, len(MH) - 1)):
        raise SystemExit(f"fit not interior: eps {EPS[i]} m_half {MH[j]}")
    return float(EPS[i]), int(MH[j]), math.sqrt(float(ss[i, j]) / len(m))


def rms(env: dict[int, float], eps: float, mh: float) -> float:
    m = np.array(sorted(env), float)
    y = np.array([env[int(v)] for v in m])
    return math.sqrt(float(np.mean((eps * m / (m + mh) - y) ** 2)))


def committed(name: str, chip: str) -> float:
    doc = yaml.safe_load(SET_PATH.read_text())
    hits = [b["value"] for e in doc["coefficients"] for n, b in e.items()
            if n == name and b["scope"] == {"hardware": [chip]}]
    if len(hits) != 1:
        raise SystemExit(f"{chip}: expected one part-wide {name}, found {len(hits)}")
    return float(hits[0])


def bootstrap(rs, peak: float, n: int = 200, seed: int = 152) -> dict[str, tuple[float, float]]:
    rng = np.random.default_rng(seed)
    sweeps: dict[tuple, list] = {}
    for r in rs:
        sweeps.setdefault((r[0], r[2], r[3]), []).append(r)
    keys = sorted(sweeps)
    eps_l, mh_l = [], []
    for _ in range(n):
        pick = rng.integers(0, len(keys), len(keys))
        eps, mh, _ = fit(envelope([r for p in pick for r in sweeps[keys[p]]], peak), strict=False)
        eps_l.append(eps); mh_l.append(mh)
    q = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
    (el, eh), (ml, mhh) = q(eps_l), q(mh_l)
    return {"eps": (round(el - 0.0005, 4), round(eh + 0.0005, 4)), "mh": (math.floor(ml) - 0, math.ceil(mhh))}


def fit_part(opx: Path, chip: str) -> dict:
    import yaml as _y
    hw = _y.safe_load((CATALOG / "hardware" / f"{chip}.yaml").read_text())
    peak = float(hw["TFlopsFP8"]) * 1e12
    rs = rows(opx, chip)
    shapes = sorted({(r[2], r[3]) for r in rs})
    held = {s for j, s in enumerate(shapes) if j % 2 == 1}
    tr = [r for r in rs if (r[2], r[3]) not in held]
    ho = [r for r in rs if (r[2], r[3]) in held]
    eps, mh, res = fit(envelope(tr, peak))
    ci = bootstrap(tr, peak)
    de, dm = committed("gemm_eps_max_fp8", chip), committed("gemm_m_half_fp8", chip)
    env_h = envelope(ho, peak)
    cross = {}
    for a, b in ((MODELS[0], MODELS[1]), (MODELS[1], MODELS[0])):
        eb = envelope([r for r in rs if r[0] == b], peak)
        pa = fit(envelope([r for r in rs if r[0] == a], peak))
        cross[f"fit on {a}, scored on {b}"] = (rms(eb, pa[0], pa[1]), rms(eb, de, dm))
    return {"chip": chip, "eps": eps, "mh": mh, "res": res, "ci": ci, "peak_tf": peak / 1e12, "n": len(tr),
            "shapes": len(shapes) - len(held), "held_shapes": len(held),
            "held": (rms(env_h, eps, mh), rms(env_h, de, dm)), "fp8": (de, dm), "cross": cross,
            "ok": rms(env_h, eps, mh) < rms(env_h, de, dm)}


def entry_lines(name: str, f: dict) -> list[str]:
    cite = (f"InferenceX OperatorX {URL} (rows sha256 {SOURCE_SHA}), {KERNEL} on {f['chip']}, "
            f"MXFP8 (e4m3 with ue8m0 scale per 32), DeepSeek-V4.1-Flash and MiniMax-M3 layers, {f['n']} rows over "
            f"the even half of the {f['shapes'] + f['held_shapes']} (N, K) shapes, 1-65536 tokens")
    common = (f"vLLM's FlashInfer CuteDSL MXFP8 linear kernel, the first of vLLM 0fda86a24's MXFP8 linear kernels a "
              f"compute-capability-10 part supports. Fitted jointly (gemm_eps_max_{SUFFIX}, gemm_m_half_{SUFFIX}) by "
              f"least squares on the envelope (highest achieved fraction of the dense FP8 peak, {f['peak_tf']:g} TFLOPS, "
              f"at each token count), residual {f['res']:.4f}. On the held-out shapes (every second one) the "
              f"envelope's rms residual is {f['held'][0]:.4f} against {f['held'][1]:.4f} for the dense FP8 ramp "
              f"({f['fp8'][0]} / {f['fp8'][1]}) that priced it before. "
              + " ".join(f"{k}: rms {v[0]:.4f} against the FP8 ramp's {v[1]:.4f}." for k, v in f["cross"].items())
              + " GRADED ASSUMED, NOT MEASURED: the engine release's kernel_impls.json lists no linear-layer kernel, "
                "so the entry cannot name a code hash (VAL-8). Reproduce with scripts/fit_cutedsl_mxfp8_linear_ramp.py.")
    if name.startswith("gemm_eps_max"):
        value, units, rat = f"{f['eps']:.3f}", "dimensionless", f"Asymptotic fraction of the part's dense FP8 peak that {common}"
        lo, hi = f["ci"]["eps"]; ci = f"[{lo:.3f}, {hi:.3f}]"
    else:
        value, units, rat = str(f["mh"]), "tokens", f"The token count at which the ramp reaches half its asymptote. {common}"
        lo, hi = f["ci"]["mh"]; ci = f"[{lo:g}, {hi:g}]"
    return [
        f"  - {name}:", f"      value: {value}", f"      units: {units}", "      method: assumed",
        "      fitted: false", f"      scope: {{hardware: [{f['chip']}]}}", f"      ci95: {ci}", "      sources:",
        f'        - {{kind: model, cite: "{cite}", role: primary}}', "      rationale: >", f"        {rat}",
    ]


def render(text: str, fits: list[dict]) -> str:
    blocks = cb.split(text)
    owned = {(n, cb.scope_key(f"{{hardware: [{f['chip']}]}}")) for f in fits for n in NAMES}
    for blk in blocks:
        n = cb.name_of(blk)
        if n in NAMES and (n, cb.scope_key(cb.scope_of(blk) or "{}")) not in owned:
            raise SystemExit(f"{n} {cb.scope_of(blk)} is not an entry this writer maintains")
    for f in fits:
        scope = f"{{hardware: [{f['chip']}]}}"
        for n in NAMES:
            cb.upsert(blocks, entry_lines(n, f),
                      after=lambda b: (cb.name_of(b) or "").startswith("gemm_")
                      and cb.scope_key(cb.scope_of(b) or "{}") == cb.scope_key(scope))
    return cb.join(blocks)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.environ.get("OPERATORX_DATA"))
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--digest", action="store_true", help="print the digest of the rows read and exit")
    args = ap.parse_args(argv[1:])
    if not args.data:
        print("no OperatorX data: pass --data or set OPERATORX_DATA", file=sys.stderr)
        return 2
    opx = Path(args.data)
    if args.digest:
        print(digest(opx))
        return 0
    if digest(opx) != SOURCE_SHA:
        print(f"refusing: {opx} does not hold the cited rows (sha256 {SOURCE_SHA[:12]})", file=sys.stderr)
        return 3
    fits = []
    for chip in CHIPS:
        f = fit_part(opx, chip)
        print(f"{chip}: eps_max {f['eps']:.3f} m_half {f['mh']} ci95 eps {f['ci']['eps']} mh {f['ci']['mh']}; "
              f"held-out rms {f['held'][0]:.4f} vs fp8 ramp {f['held'][1]:.4f}; "
              + "; ".join(f"{k}: {v[0]:.4f} vs {v[1]:.4f}" for k, v in f["cross"].items())
              + ("" if f["ok"] else "  REFUSED: the landing rule is not met"))
        if not f["ok"]:
            return 1
        fits.append(f)
    old = SET_PATH.read_text()
    new = render(old, fits)
    if args.check:
        if new != old:
            print(f"{SET_PATH.name} is out of date; run without --check")
            return 1
        return 0
    SET_PATH.write_text(new)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
