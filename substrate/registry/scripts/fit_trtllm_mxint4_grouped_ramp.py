#!/usr/bin/env python3
"""Fit the grouped-GEMM ramp and floor of FlashInfer's TRT-LLM MxInt4 routed MoE on Blackwell.

    python scripts/fit_trtllm_mxint4_grouped_ramp.py            # print the fits, rewrite the file
    python scripts/fit_trtllm_mxint4_grouped_ramp.py --check    # exit 1 if the file would change

WHY THIS FAMILY EXISTS. Kimi-K2.5 (compressed-tensors int4, symmetric, group 32, no activation quantization) on a data-center Blackwell part runs
FlashInfer's TRT-LLM routed MoE on MxInt4 weights with bfloat16 activations under SGLang c4af57ff: the DeepSeek-family override
(srt/arg_groups/overrides.py, _deepseek_moe_quant_resolution, is_kimi_k2_k25_thinking_int4 at :959-967 and the resolution at :993-1010) sets
moe_runner_backend to flashinfer_trtllm on SM100/SM103 when the checkpoint is that recipe and nothing set the runner, and the compressed-tensors
loader then returns CompressedTensorsMxInt4MoE (compressed_tensors.py:1041-1047: _is_mxint4a16 and the flashinfer_trtllm runner). The lowering priced it
as Triton's WNA16 kernel on vLLM's Marlin ramp (a transfer to another kernel), which is 2.1 times the time the SGLang CI trace shows for the
step's routed experts (175 ms against 83 ms at 8,192 tokens on a B200). This family is the kernel's own ramp and floor, in the form
fit_trtllm_mxfp4_grouped_ramp.py fits for MXFP4:

    t = F + T*top_k*6*h*(i/tp) / (BF16_peak * eps_max * T / (T + M_half))
          + touched(T) * 3*h*(i/tp)*B / (BwPeak * hbm_derate)
    touched(T) = E * (1 - ((E - top_k)/E)^T)           # price.ExpertsTouched, expert-parallel width 1

THE PEAK. MxInt4 weights times bfloat16 activations run the bfloat16 MMA after the weights are dequantized in the kernel (the trace's kernel name
is bmm_Bfloat16_MxInt4Bfloat16...), so the ramp is a fraction of the catalog's dense BF16 peak (TFlopsPeak). B is the stored bytes per weight,
0.5 + 1/32 (one E8M0 scale per 32 values).

THE DATA. AISimulate (ai-dynamo/aisim 6fdf6fb6b2e1c15b8f5cd1ba35fd2d50cdb2eb18) systems/data/<part>/moe/sglang/0.5.21/moe_perf.parquet,
kernel_source sglang_flashinfer_trtllm_moe, moe_dtype int4_wo, balanced routing, moe_ep 1, moe_tp 1 to 8, one geometry (Kimi-K2.5's 7168 / 2048 /
top-8 of 384). Balanced rows, because the kernel applies the routing imbalance on top of the ramp.

PROTOCOL AS IT HAPPENED. One geometry exists, so the split is by tensor-parallel width: the fit reads moe_tp 1, 2 and 4, and moe_tp 8 (the width Kimi
runs at) is left out and scored; the same kernel in SGLang's 0.5.14 collection is the second check. Every source named here was read while the fit was
developed, so these are FIT-QUALITY CHECKS, not held-out validation (design X8). The end-to-end check is a different measurement: SGLang CI nightly
TTFT of Kimi-K2.5 on a B200 and the CI trace of its 8,192-token extend step (SGLang dc0b3eb6, 2026-07-17; the engine pin is c4af57ff, 2026-11-25).

LANDING RULE. A part's entries are written only if the fit's geometric error on moe_tp 8 and on the 0.5.14 rows is below the Marlin ramp's under the same
composition (today's price), and the fit is interior to the grid.

GRADED ASSUMED, STATED. No release's kernel_impls.json lists an sm_100a build of this kernel and no SGLang table is keyed to it, so the entries cannot name
a code hash (VAL-8): they are `assumed`, with the fit's interval recorded, and the kernel reads them only where the plan states the experts kernel
(plan.ExpertsFlashInferTRTLLMMxInt4).

INTERVALS (VAL-10). `ci95` is the 2.5 and 97.5 percentiles of 200 bootstrap refits that resample WHOLE SWEEPS (one tensor-parallel width, all token counts).
LANE. SGLang. Units: `latency` is MILLISECONDS in every AISimulate parquet.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import coefficient_blocks as cb  # noqa: E402

_spec = importlib.util.spec_from_file_location("hopper_fp8", HERE / "fit_hopper_fp8_grouped_ramp.py")
h = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(h)

SET_PATH = h.SET_PATH
DEFAULT_DATA = h.DEFAULT_DATA
DEFAULT_CATALOG = h.DEFAULT_CATALOG
SUFFIX = "mxint4_grouped_trtllm"
DTYPE = "int4_wo"
BYTES_PER_WEIGHT = 0.5 + 1 / 32
h.BYTES_PER_WEIGHT = BYTES_PER_WEIGHT
FIT = ("sglang", "0.5.21", "sglang_flashinfer_trtllm_moe")
EARLIER = ("sglang", "0.5.14", "sglang_flashinfer_trtllm_moe")
FIT_TP = (1, 2, 4)   # tensor-parallel widths the fit reads; the others are scored
MAX_TP = 8
PARTS = [("b200_sxm", "b200"), ("b300_sxm", "b300")]   # the GB parts carry no Marlin ramp to score against, and no collected rows
NAMES = tuple(f"gemm_{p}_{SUFFIX}" for p in ("eps_max", "m_half", "floor", "hbm_eff"))
MU_GRID = np.round(np.arange(0.30, 1.0001, 0.05), 2)
h.FLOOR_GRID = np.arange(0.0, 150e-6, 2e-6)   # this kernel's floor reaches past the Hopper grid's 80 us


def load(data: Path, sku: str, source: tuple[str, str, str], tps: tuple | None = None, ep1: bool = True) -> dict[str, np.ndarray]:
    engine, version, kernel = source
    path = data / sku / "moe" / engine / version / "moe_perf.parquet"
    if not path.is_file():
        raise SystemExit(f"{sku}: {path} is absent; the pinned collection is required")
    t = pq.read_table(path).to_pydict()
    idx = [i for i in range(len(t["latency"]))
           if t["kernel_source"][i] == kernel and t["moe_dtype"][i] == DTYPE
           and t["distribution"][i] == "balanced"
           and ((t["moe_ep_size"][i] == 1) if ep1 else (t["moe_ep_size"][i] > 1 and t["moe_tp_size"][i] == 1))
           and (tps is None or t["moe_tp_size"][i] in tps) and t["moe_tp_size"][i] <= MAX_TP]
    for i in idx:
        if not (math.isfinite(t["latency"][i]) and t["latency"][i] > 0):
            raise SystemExit(f"{sku}: {kernel} row {i} has latency {t['latency'][i]}")
    cols = ("num_tokens", "hidden_size", "inter_size", "topk", "num_experts", "moe_tp_size", "moe_ep_size")
    out = {c: np.asarray([t[c][i] for i in idx], dtype=float) for c in cols}
    out["s"] = np.asarray([t["latency"][i] * 1e-3 for i in idx], dtype=float)
    return out


def terms(r: dict, bw: float, mu: float):
    """h.terms with the kernel's weight stream at mu of the derated bandwidth."""
    T, F, H, S = h.terms(r, bw)
    return T, F, H / mu, S


def fit4(T, F, H1, S, peak):
    """Grid over (mu, floor, eps_max, M_half), where H1 is the memory half at mu = 1."""
    best = None
    for mu in MU_GRID:
        eps, mh, floor, err = h.fit(T, F, H1 / mu, S, peak)
        if best is None or err < best[4]:
            best = (eps, mh, floor, mu, err)
    if best[3] in (MU_GRID[0], MU_GRID[-1]):
        raise SystemExit(f"fit is not interior: hbm_eff={best[3]}")
    return best


def sweep_ids(r: dict) -> np.ndarray:
    """One id per sweep: a geometry at one tensor and expert-parallel width, all its token counts."""
    keys = list(zip(r["hidden_size"], r["inter_size"], r["topk"], r["num_experts"], r["moe_tp_size"], r["moe_ep_size"]))
    order = {k: j for j, k in enumerate(sorted(set(keys)))}
    return np.array([order[k] for k in keys])


def bootstrap(T, F, H1, S, sweeps, peak, eps, mh, floor, mu, n=200, seed=151):
    """2.5 and 97.5 percentiles of refits on resampled whole sweeps, on a local grid around the fit."""
    rng = np.random.default_rng(seed)
    ids = np.unique(sweeps)
    members = {i: np.flatnonzero(sweeps == i) for i in ids}
    eg = np.round(np.arange(max(0.01, eps - 0.08), eps + 0.0801, 0.01), 2)
    mg = h.MHALF_GRID[(h.MHALF_GRID >= mh / 4) & (h.MHALF_GRID <= mh * 4)]
    fg = np.arange(max(0.0, floor - 8e-6), floor + 8.01e-6, 1e-6)
    mug = MU_GRID[(MU_GRID >= mu - 0.1001) & (MU_GRID <= mu + 0.1001)]
    out = {"eps": [], "mh": [], "floor": [], "mu": []}
    for _ in range(n):
        pick = rng.choice(ids, size=len(ids), replace=True)
        i = np.concatenate([members[p] for p in pick])
        t, f, hh, y = T[i], F[i], H1[i], S[i]
        best = (math.inf, 0, 0, 0, 0)
        for m_ in mug:
            for fl in fg:
                for e in eg:
                    pred = fl + f[None, :] / (peak * e * t[None, :] / (t[None, :] + mg[:, None])) + hh[None, :] / m_
                    err = np.mean(np.abs(np.log(pred / y[None, :])), axis=1)
                    j = int(np.argmin(err))
                    if err[j] < best[0]:
                        best = (err[j], e, mg[j], fl, m_)
        out["eps"].append(best[1]); out["mh"].append(best[2]); out["floor"].append(best[3]); out["mu"].append(best[4])
    q = {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in out.items()}
    return {"eps": (round(q["eps"][0] - 0.005, 3), round(q["eps"][1] + 0.005, 3)),
            "mh": (max(1.0, math.floor(q["mh"][0])), math.ceil(q["mh"][1])),
            "floor": (round(q["floor"][0] * 1e6 - 0.5, 1), round(q["floor"][1] * 1e6 + 0.5, 1)),
            "mu": (round(q["mu"][0] - 0.025, 3), round(min(1.0, q["mu"][1] + 0.025), 3))}


def committed_pair(chip: str, suffix: str) -> tuple[float, float]:
    return h.committed(f"gemm_eps_max_{suffix}", chip), h.committed(f"gemm_m_half_{suffix}", chip)


def catalog_peak(catalog: Path, chip: str, key: str) -> float:
    import yaml
    return float(yaml.safe_load((catalog / "hardware" / f"{chip}.yaml").read_text())[key]) * 1e12


def score(r: dict, bw: float, peak: float, fit: tuple, marlin: tuple) -> dict:
    """Geometric error and signed ratio of the fit and of today's price (the Marlin W4A16 grouped ramp, no floor)."""
    T, F, H, S = h.terms(r, bw)
    new = h.predict(T, F, H / fit[3], peak, fit[0], fit[1], fit[2])
    old = h.predict(T, F, H, peak, marlin[0], marlin[1], 0.0)
    return {"n": len(S), "new": h.errors(new, S), "old": h.errors(old, S)}


def fit_part(data: Path, catalog: Path, sku: str, chip: str) -> dict:
    _, bw_peak = h.chip_facts(catalog, chip)
    peak = catalog_peak(catalog, chip, "TFlopsPeak")
    bw = bw_peak * h.committed("hbm_derate", chip)
    marlin = committed_pair(chip, "w4a16_mxfp4_grouped")
    train = load(data, sku, FIT, FIT_TP)
    held = load(data, sku, FIT, tuple(t for t in range(1, MAX_TP + 1) if t not in FIT_TP))
    T, F, H, S = h.terms(train, bw)
    eps, mh, floor, mu, err = fit4(T, F, H, S, peak)
    ci = bootstrap(T, F, H, S, sweep_ids(train), peak, eps, mh, floor, mu)
    fit = (eps, mh, floor, mu)
    out = {"sku": sku, "chip": chip, "eps": eps, "mh": int(mh), "floor_us": round(floor * 1e6, 1), "mu": float(mu), "err": err, "n": len(S),
           "tps": sorted({int(x) for x in train["moe_tp_size"]}), "ci": ci, "peak_tf": peak / 1e12,
           "geom": sorted({(int(a), int(b), int(c), int(d)) for a, b, c, d in zip(train["hidden_size"], train["inter_size"], train["topk"], train["num_experts"])}),
           "train": score(train, bw, peak, fit, marlin), "held": score(held, bw, peak, fit, marlin),
           "held_tps": sorted({int(x) for x in held["moe_tp_size"]})}
    extra = {}
    try:
        r = load(data, sku, EARLIER)
        if len(r["s"]) >= 20:
            extra["sglang 0.5.14"] = score(r, bw, peak, fit, marlin)
    except SystemExit:
        pass
    ep = load(data, sku, FIT, None, ep1=False)
    if len(ep["s"]):
        extra["sglang 0.5.21 moe_ep 2-16 (tp 1)"] = score(ep, bw, peak, fit, marlin)
    out["extra"] = extra
    out["ok"] = (out["held"]["new"][0] < out["held"]["old"][0]
                 and all(v["new"][0] < v["old"][0] for k, v in extra.items() if "moe_ep" not in k)
                 and eps not in (h.EPS_GRID[0], h.EPS_GRID[-1]) and floor != h.FLOOR_GRID[-1])
    return out


def entry_lines(name: str, f: dict) -> list[str]:
    g = "/".join(map(str, f["geom"][0]))
    cite = (f"NVIDIA AISimulate (ai-dynamo/aisim 6fdf6fb6b2e1c15b8f5cd1ba35fd2d50cdb2eb18) systems/data/{f['sku']}/moe/{FIT[0]}/{FIT[1]}/moe_perf.parquet, {FIT[2]}, moe_dtype {DTYPE}, balanced, "
            f"moe_ep 1, moe_tp {','.join(map(str, f['tps']))} (moe_tp {','.join(map(str, f['held_tps']))} scored apart), 1-16384 tokens, "
            f"{f['n']} training rows of one expert geometry ({g})")
    held = f["held"]
    ep = next(v for k, v in f["extra"].items() if "moe_ep" in k)
    ep_err, ep_old, ep_sig = ep["new"][0], ep["old"][0], ep["new"][1]
    common = (f"FlashInfer's TRT-LLM routed MoE on MxInt4 experts with bfloat16 activations (CompressedTensorsMxInt4MoE under SGLang's flashinfer_trtllm "
              f"runner, which SGLang c4af57ff selects for Kimi-K2.5's compressed-tensors int4 recipe on SM100/SM103: overrides.py:959-1010, "
              f"compressed_tensors.py:1041-1047). Fitted jointly (gemm_eps_max_{SUFFIX}, gemm_m_half_{SUFFIX}, gemm_floor_{SUFFIX}, gemm_hbm_eff_{SUFFIX}) under the kernel's "
              f"routed-expert composition: the floor plus the rank's OWN routed FLOPs (tokens x top_k x 6 x hidden x inter / tp) at the dense BF16 peak "
              f"({f['peak_tf']:g} TFLOPS) times the ramp, summed with the distinct experts' stored bytes (0.53125 B/weight) at BwPeak x hbm_derate x hbm_eff (an EFFECTIVE weight-stream rate, fitted: the balanced-routing plateau at 48-320 tokens, where every expert is read, takes 1.7-2x the bytes' time at the derated rate on every tensor-parallel width; it is not a measured streaming rate, and the interval's upper edge sits near the point). "
              f"Fit-quality check on moe_tp {','.join(map(str, f['held_tps']))} (left out of the fit, but read during development: not held-out validation): "
              f"geometric error {held['new'][0]:.3f}x (signed {held['new'][1]:.3f}) against the Marlin W4A16 ramp's {held['old'][0]:.3f}x "
              f"(signed {held['old'][1]:.3f}) under the same composition. "
              + "".join(f"{lab} (not fitted, check, n={v['n']}): {v['new'][0]:.3f}x against {v['old'][0]:.3f}x. " for lab, v in f["extra"].items() if "moe_ep" not in lab)
              + "One expert geometry only (Kimi-K2.5's), so nothing here says how the kernel scales to another. Outside the fit, and not gated by the kernel: "
              f"moe_tp above 8 and moe_ep above 1 (the collected moe_ep 2-16 rows, tp 1, score {ep_err:.2f}x against {ep_old:.2f}x for the Marlin ramp, signed ratio "
              f"{ep_sig:.2f}, so the price there is better than before and still low by about {100 * (1 - ep_sig):.0f} percent; the tp 8 check's signed ratio is {held['new'][1]:.2f}). "
              "GRADED ASSUMED, NOT MEASURED: no release's kernel_impls.json lists an sm_100a build of this kernel, so the entry cannot "
                "name a code hash (VAL-8); it applies to every implementation without having been shown to match, and the kernel reads it only where "
                "the plan states the TRT-LLM MxInt4 experts kernel. The table is AISimulate's SGLang 0.5.21 collection, a build later than the one the CI "
                "trace shows (SGLang dc0b3eb6, 2026-07-17) and earlier than the engine pin (c4af57ff, 2026-11-25); the pin's own kernel build has not been "
                "measured. A change to the composition (the floor's place, sum versus max, the ramp's argument, the tensor-parallel division) needs a refit. "
                "Reproduce with scripts/fit_trtllm_mxint4_grouped_ramp.py.")
    key = {"gemm_eps_max": "eps", "gemm_m_half": "mh", "gemm_floor": "floor", "gemm_hbm_eff": "mu"}[name.rsplit("_" + SUFFIX, 1)[0]]
    if key == "eps":
        value, units, rat = f"{f['eps']:.2f}", "dimensionless", f"Asymptotic fraction of the part's dense BF16 peak that {common}"
    elif key == "mh":
        value, units = str(f["mh"]), "tokens"
        lim = (" It sits at the grid's lower edge: the rows identify no knee above one token, and the floor carries the low-token time." if f["mh"] <= 1 else "")
        rat = f"The step token count at which the ramp reaches half its asymptote.{lim} {common}"
    elif key == "mu":
        value, units = f"{f['mu']:.2f}", "dimensionless"
        rat = ("The kernel's effective weight-stream rate (fitted), as a fraction of the derated HBM bandwidth (BwPeak x hbm_derate), "
               f"applied to the experts' stored weights where the routed term's memory half is priced for this kernel. {common}")
    else:
        value, units = f"{f['floor_us']:g}", "us_per_transfer"
        rat = f"The per-layer device time of the grouped experts however few tokens reach them, which the ramp's work term alone cannot carry. {common}"
    lo, hi = f["ci"][key]
    fmt = (lambda v: f"{v:.3f}") if key in ("eps", "mu") else (lambda v: f"{v:g}")
    return [
        f"  - {name}:",
        f"      value: {value}",
        f"      units: {units}",
        "      method: assumed",
        "      fitted: false",
        f"      scope: {{hardware: [{f['chip']}]}}",
        f"      ci95: [{fmt(lo)}, {fmt(hi)}]",
        "      sources:",
        f'        - {{kind: model, cite: "{cite}", role: primary}}',
        "      rationale: >",
        f"        {rat}",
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
                      after=lambda b: (cb.name_of(b) or "").startswith("gemm_") and cb.scope_key(cb.scope_of(b) or "{}") == cb.scope_key(scope))
    return cb.join(blocks)


def report(f: dict) -> None:
    print(f"{f['chip']:12} eps_max={f['eps']:.2f} m_half={f['mh']:3d} floor={f['floor_us']:5.1f}us "
          f"hbm_eff={f['mu']:.2f} ci95 eps {f['ci']['eps']} mh {f['ci']['mh']} floor {f['ci']['floor']}us; train {f['err']:.3f}x (n={f['n']}, tp {f['tps']})")
    for lab, v in [("train (fit rows)", f["train"]), (f"moe_tp {f['held_tps']} (check)", f["held"])] + list(f["extra"].items()):
        print(f"    {lab:46} n={v['n']:5d} new {v['new'][0]:.3f}x (signed {v['new'][1]:.3f})  today {v['old'][0]:.3f}x (signed {v['old'][1]:.3f})")
    if not f["ok"]:
        print("    REFUSED: the landing rule is not met")


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--catalog", default=DEFAULT_CATALOG)
    ap.add_argument("--check", action="store_true", help="exit 1 if the file would change; write nothing")
    args = ap.parse_args(argv[1:])
    fits = []
    for sku, chip in PARTS:
        f = fit_part(Path(args.data), Path(args.catalog), sku, chip)
        report(f)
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
