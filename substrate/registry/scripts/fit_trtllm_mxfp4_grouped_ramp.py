#!/usr/bin/env python3
"""Fit the grouped-GEMM ramp and floor of FlashInfer's TRT-LLM MXFP4 routed MoE on Blackwell.

    python scripts/fit_trtllm_mxfp4_grouped_ramp.py            # print the fits, rewrite the file
    python scripts/fit_trtllm_mxfp4_grouped_ramp.py --check    # exit 1 if the file would change

WHY THIS FAMILY EXISTS. DeepSeek-V4 and every other MXFP4-expert model on a data-center Blackwell part
(compute capability 10.0 and 10.3) runs FlashInfer's `trtllm_fp4_block_scale_routed_moe` on MXFP4 weights
with MXFP8 activations: SGLang c4af57ff selects it for moe_runner_backend flashinfer_mxfp4
(srt/layers/quantization/fp8.py:461-481, mxfp4_flashinfer_trtllm_moe.py:418) and vLLM 0fda86a24 selects it
for a non-gpt-oss MXFP4 checkpoint (select_deepseek_v4_mxfp4_moe_backend, oracle/mxfp4.py:795-865, whose
priority list on SM100 starts with FLASHINFER_TRTLLM_MXFP4_MXFP8 = TrtLlmMxfp4ExpertsModular,
experts/trtllm_mxfp4_moe.py:287-488). The registry had no ramp for it, so the kernel priced the routed
experts on the dense NVFP4 linear ramp (gemm_*_nvfp4, fitted on FlashInferCuteDslNvFp4LinearKernel) at the
NVFP4 peak and with no floor, which prices its kernel rows 1.3 to 1.8x fast and SGLang's DeepSeek-V4 on B300
1.4x optimistic in interactivity (inference-sim#2344). This family is the
kernel's own ramp and floor, in the form fit_blackwell_fp8_grouped_ramp.py fits for block-FP8:

    t = F + T*top_k*6*h*(i/tp) / (FP8_peak * eps_max * T / (T + M_half))
          + touched(T) * 3*h*(i/tp)*B / (BwPeak * hbm_derate)
    touched(T) = E * (1 - ((E - top_k)/E)^T)           # price.ExpertsTouched, expert-parallel width 1

THE PEAK. MXFP4 weights times MXFP8 activations run Blackwell's mixed-precision MMA (kind::mxf8f6f4), which
issues at the FP8 rate; the four-bit rate needs both operands in FP4. The ramp is therefore a fraction of
the catalog's dense FP8 peak (TFlopsFP8), not of TFlopsNVFP4. B is the stored bytes per weight of an MXFP4
expert, 0.5 + 1/32 (one E8M0 scale per 32 values).

THE DATA. AISimulate (ai-dynamo/aisim 6fdf6fb6b2e1c15b8f5cd1ba35fd2d50cdb2eb18)
systems/data/<part>/moe/sglang/0.5.21/moe_perf.parquet, kernel_source sglang_mxfp4_flashinfer_trtllm_moe,
moe_dtype w4a8_mxfp4_mxfp8, balanced routing, moe_ep 1, moe_tp 1 to 8, 1 to 16,384 tokens, five expert
geometries (DeepSeek-V4-Pro's 7168 / 3072 / top-6 of 384 among them). Balanced rows, because the kernel
applies the routing imbalance (moe_routing_imbalance_median) on top of the ramp. The collector times the
MoE module's forward by CUDA events over CUDA-graph replays on the autotuned tactic (device time).

SPLIT, declared before the fit. Geometries sorted by (hidden, inter, top_k, experts); every second one (odd
index) is held out and the rest are fitted. Also held out, never fitted: (a) the same kernel in SGLang's
0.5.14 collection (an earlier build); (b) vLLM's TrtLlmMxfp4ExpertsModular (the same FlashInfer function
through vLLM's wrapper) in its 0.30.0 collection; (c) InferenceX OperatorX rows of vLLM's
TrtLlmMxfp4ExpertsModular on DeepSeek-V4-Pro (7168 / 3072 / 384 / 6, tp 1, 4 and 8) and DeepSeek-V4.1-Flash
(5120 / 2304 / 384 / 6, tp 1 and 4), a different harness (the whole MoE block with the router and the shared
expert, priced here by the dense FP8 GEMM ramp) when --operatorx is given; (d) expert-parallel rows
(moe_ep 2 to 16), which the composition prices by dividing the rank's tokens, not fitted.

LANDING RULE, declared before the fit. A part's entries are written only if (1) on the held-out geometries
the fit's geometric error is below the dense NVFP4 ramp's under the same composition (the price today), (2)
the same holds on collections (a) and (b), and (3) the fit is interior to the grid (the knee M_half sits at
the grid's lower edge, as Blackwell's block-FP8 one does: the rows identify no knee above one token and the
floor carries the low-token time). tp above 8 is outside the fit (the engines do not run it on one
node): not fitted, reported.

GRADED ASSUMED, STATED. kernel_impls.json of the engine release (vLLM 0fda86a24) lists no sm_100a or sm_103a
build for the MoE grouped GEMM, and no SGLang table exists, so these entries cannot name a code hash
(VAL-8) and a fit to a table that is not keyed to the kernel is not `measured`: they are `assumed`, with
the fit's interval recorded, and are regraded `measured` and keyed when a release lists the build. The
kernel reads them only where the plan states the experts kernel (plan.ExpertsFlashInferTRTLLMMXFP4).

THE TILE STEPS. The kernel's time is not one smooth ramp: on every geometry it steps up (x1.2-1.5) once each expert
receives more than about 8 tokens (tokens x top_k / experts; V4-Pro tp 8 on B200: 512 -> 768 tokens, 311 -> 452 us), and
again (x1.6-2.0) between 192 and 219-288 tokens an expert, where the kernel changes tile configuration. The registry holds
scalars only, so the steps are two breaks (tokens per expert) and two factors that multiply the whole routed time (floor,
compute and weight read); the ramp is refitted on measured / factor and the factors on the ramp, alternately, four rounds.
The breaks are read off the training geometries before the fit (TILE_BREAKS, BREAK_CI), the factors are fitted. What stays:
the fit is within 1.05-1.1 of the rows at 257-1024 tokens, and tp 1 above 4096 tokens is over-predicted (a smooth
saturating ramp against a kernel that autotunes a new tile each octave).

INTERVALS (VAL-10). `ci95` is the 2.5 and 97.5 percentiles of 200 bootstrap refits that resample WHOLE
SWEEPS (one geometry at one tp, all token counts), each refit searched on a local grid around the full
fit, widened by half a step either side.
LANE. SGLang and vLLM (one FlashInfer function). Units: `latency` is MILLISECONDS in every AISimulate
parquet.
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
SUFFIX = "mxfp4_grouped_trtllm"
DTYPE = "w4a8_mxfp4_mxfp8"
BYTES_PER_WEIGHT = 0.5 + 1 / 32
h.BYTES_PER_WEIGHT = BYTES_PER_WEIGHT
FIT = ("sglang", "0.5.21", "sglang_mxfp4_flashinfer_trtllm_moe")
EARLIER = ("sglang", "0.5.14", "sglang_mxfp4_flashinfer_trtllm_moe")
OTHER_ENGINE = ("vllm", "0.30.0",
                "vllm_mxfp4moe_flashinfer_trtllm_mxfp4_mxfp8_trtllmmxfp4expertsmodular")
MAX_TP = 8
PARTS = [("b200_sxm", "b200"), ("b300_sxm", "b300"), ("gb200", "gb200-nvl72"), ("gb300", "gb300")]
OPX_PART = {"b200": "b200", "b300": "b300"}
NAMES = tuple(f"gemm_{p}_{SUFFIX}" for p in ("eps_max", "m_half", "floor", "tile_break_1", "tile_break_2",
                                              "tile_factor_1", "tile_factor_2"))
# The kernel's tile steps, in tokens per expert (tokens x top_k / experts), read off the TRAINING geometries' rows
# before the fit: every geometry's time steps up (x1.2-1.5) between 8 and 9-12 tokens an expert (V4-Pro: 512 -> 768
# tokens, 311 -> 452 us at tp 8 on B200) and again (x1.6-2.0) between 192 and 219-288. Each break sits between the
# last token count measured below the step and the first above it on every training geometry; BREAK_CI is that bracket.
TILE_BREAKS = (8.5, 200.0)
BREAK_CI = ((8.0, 9.0), (192.0, 219.0))
HARNESS = ("AISimulate collector/{engine}/collect_moe.py at ai-dynamo/aisim 6fdf6fb6: the MoE module's "
           "forward, timed by CUDA events over CUDA-graph replays on the autotuned tactic")


def load(data: Path, sku: str, source: tuple[str, str, str], ep1: bool = True,
         max_tp: int | None = MAX_TP) -> dict[str, np.ndarray]:
    engine, version, kernel = source
    path = data / sku / "moe" / engine / version / "moe_perf.parquet"
    if not path.is_file():
        raise SystemExit(f"{sku}: {path} is absent; the pinned collection is required")
    t = pq.read_table(path).to_pydict()
    idx = [i for i in range(len(t["latency"]))
           if t["kernel_source"][i] == kernel and t["moe_dtype"][i] == DTYPE
           and t["distribution"][i] == "balanced"
           and ((t["moe_ep_size"][i] == 1) if ep1 else (t["moe_ep_size"][i] > 1 and t["moe_tp_size"][i] == 1))
           and (max_tp is None or t["moe_tp_size"][i] <= max_tp)]
    for i in idx:
        if not (math.isfinite(t["latency"][i]) and t["latency"][i] > 0):
            raise SystemExit(f"{sku}: {kernel} row {i} has latency {t['latency'][i]}")
    cols = ("num_tokens", "hidden_size", "inter_size", "topk", "num_experts", "moe_tp_size", "moe_ep_size")
    out = {c: np.asarray([t[c][i] for i in idx], dtype=float) for c in cols}
    out["s"] = np.asarray([t["latency"][i] * 1e-3 for i in idx], dtype=float)
    return out


def per_expert(r: dict) -> np.ndarray:
    """Tokens each expert receives, on average: tokens x top_k / experts."""
    return r["num_tokens"] * r["topk"] / r["num_experts"]


def tile_scale(x, gs) -> np.ndarray:
    """The multiplier of the kernel's tile steps at x tokens per expert: 1, then gs[0], then gs[1]."""
    x = np.asarray(x, float)
    return np.where(x > TILE_BREAKS[1], gs[1], np.where(x > TILE_BREAKS[0], gs[0], 1.0))


def segment_factors(x, S, base) -> tuple[float, float]:
    """Geometric mean of measured / base over each tile segment above the first (the first is the ramp's own)."""
    out = []
    for lo, hi in ((TILE_BREAKS[0], TILE_BREAKS[1]), (TILE_BREAKS[1], math.inf)):
        m = (x > lo) & (x <= hi)
        out.append(float(np.exp(np.mean(np.log(S[m] / base[m])))) if m.any() else 1.0)
    return out[0], out[1]


def fit_tiled(r: dict, bw: float, peak: float, rounds: int = 4):
    """Floor, ramp and tile factors jointly: alternately the ramp on measured / factors and the factors on the ramp."""
    T, F, H, S = h.terms(r, bw)
    x = per_expert(r)
    gs = (1.0, 1.0)
    for _ in range(rounds):
        eps, mh, floor, err = h.fit(T, F, H, S / tile_scale(x, gs), peak)
        gs = segment_factors(x, S, h.predict(T, F, H, peak, eps, mh, floor))
    return eps, mh, floor, gs


def sub(r: dict, m: np.ndarray) -> dict:
    return {k: v[m] for k, v in r.items()}


def geometry_split(r: dict) -> np.ndarray:
    """True for rows of a held-out geometry: every second one in sorted order."""
    key = list(zip(r["hidden_size"], r["inter_size"], r["topk"], r["num_experts"]))
    held = {g for j, g in enumerate(sorted(set(key))) if j % 2 == 1}
    return np.array([g in held for g in key])


def sweep_ids(r: dict) -> np.ndarray:
    """One id per sweep: a geometry at one tensor and expert-parallel width, all its token counts."""
    keys = list(zip(r["hidden_size"], r["inter_size"], r["topk"], r["num_experts"], r["moe_tp_size"],
                    r["moe_ep_size"]))
    order = {k: j for j, k in enumerate(sorted(set(keys)))}
    return np.array([order[k] for k in keys])


def bootstrap(T, F, H, S, X, sweeps, peak, eps, mh, floor, gs, n=200, seed=151):
    """2.5 and 97.5 percentiles of refits on resampled whole sweeps, on a local grid around the fit."""
    rng = np.random.default_rng(seed)
    ids = np.unique(sweeps)
    members = {i: np.flatnonzero(sweeps == i) for i in ids}
    eg = np.round(np.arange(max(0.01, eps - 0.08), eps + 0.0801, 0.01), 2)
    mg = h.MHALF_GRID[(h.MHALF_GRID >= mh / 4) & (h.MHALF_GRID <= mh * 4)]
    fg = np.arange(max(0.0, floor - 8e-6), floor + 8.01e-6, 1e-6)
    out = {"eps": [], "mh": [], "floor": [], "g1": [], "g2": []}
    for _ in range(n):
        pick = rng.choice(ids, size=len(ids), replace=True)
        i = np.concatenate([members[p] for p in pick])
        t, f, hh, x = T[i], F[i], H[i], X[i]
        y = S[i] / tile_scale(x, gs)
        best = (math.inf, 0, 0, 0)
        for fl in fg:
            for e in eg:
                pred = fl + f[None, :] / (peak * e * t[None, :] / (t[None, :] + mg[:, None])) + hh[None, :]
                err = np.mean(np.abs(np.log(pred / y[None, :])), axis=1)
                j = int(np.argmin(err))
                if err[j] < best[0]:
                    best = (err[j], e, mg[j], fl)
        out["eps"].append(best[1]); out["mh"].append(best[2]); out["floor"].append(best[3])
        g1, g2 = segment_factors(x, S[i], h.predict(t, f, hh, peak, best[1], best[2], best[3]))
        out["g1"].append(g1); out["g2"].append(g2)
    q = {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in out.items()}
    return {"eps": (round(q["eps"][0] - 0.005, 3), round(q["eps"][1] + 0.005, 3)),
            "mh": (max(1.0, math.floor(q["mh"][0])), math.ceil(q["mh"][1])),
            "floor": (round(q["floor"][0] * 1e6 - 0.5, 1), round(q["floor"][1] * 1e6 + 0.5, 1)),
            "g1": (round(q["g1"][0] - 0.005, 3), round(q["g1"][1] + 0.005, 3)),
            "g2": (round(q["g2"][0] - 0.005, 3), round(q["g2"][1] + 0.005, 3))}


def committed_pair(chip: str, suffix: str) -> tuple[float, float]:
    return h.committed(f"gemm_eps_max_{suffix}", chip), h.committed(f"gemm_m_half_{suffix}", chip)


def catalog_peak(catalog: Path, chip: str, key: str) -> float:
    import yaml
    return float(yaml.safe_load((catalog / "hardware" / f"{chip}.yaml").read_text())[key]) * 1e12


def score(r: dict, bw: float, fp8_peak: float, fit: tuple, nv_peak: float, nv: tuple) -> dict:
    """Geometric error and signed ratio of the fit and of today's price (dense NVFP4 ramp, no floor)."""
    T, F, H, S = h.terms(r, bw)
    new = tile_scale(per_expert(r), fit[3]) * h.predict(T, F, H, fp8_peak, *fit[:3])
    old = h.predict(T, F, H, nv_peak, nv[0], nv[1], 0.0)
    return {"n": len(S), "new": h.errors(new, S), "old": h.errors(old, S)}


def fit_part(data: Path, catalog: Path, sku: str, chip: str, opx_dir: Path | None) -> dict:
    fp8_peak, bw_peak = h.chip_facts(catalog, chip)
    nv_peak = catalog_peak(catalog, chip, "TFlopsNVFP4")
    bw = bw_peak * h.committed("hbm_derate", chip)
    nv = committed_pair(chip, "nvfp4")
    rows = load(data, sku, FIT)
    isheld = geometry_split(rows)
    train, held = sub(rows, ~isheld), sub(rows, isheld)
    T, F, H, S = h.terms(train, bw)
    eps, mh, floor, gs = fit_tiled(train, bw, fp8_peak)
    err = score(train, bw, fp8_peak, (eps, mh, floor, gs), nv_peak, nv)["new"][0]
    ci = bootstrap(T, F, H, S, per_expert(train), sweep_ids(train), fp8_peak, eps, mh, floor, gs)
    fit = (eps, mh, floor, gs)
    out = {"sku": sku, "chip": chip, "eps": eps, "mh": int(mh), "floor_us": round(floor * 1e6, 1), "err": err, "g1": round(gs[0], 3), "g2": round(gs[1], 3),
           "n": len(S), "geoms": len(set(zip(train["hidden_size"], train["inter_size"], train["topk"],
                                             train["num_experts"]))),
           "ci": ci, "peak_tf": fp8_peak / 1e12,
           "train": score(train, bw, fp8_peak, fit, nv_peak, nv),
           "held": score(held, bw, fp8_peak, fit, nv_peak, nv),
           "held_geoms": sorted({(int(a), int(b), int(c), int(d)) for a, b, c, d in zip(
               held["hidden_size"], held["inter_size"], held["topk"], held["num_experts"])})}
    extra = {}
    for label, src in (("sglang 0.5.14", EARLIER), ("vllm 0.30.0", OTHER_ENGINE)):
        try:
            r = load(data, sku, src)
        except SystemExit:
            continue
        if len(r["s"]) >= 50:
            extra[label] = score(r, bw, fp8_peak, fit, nv_peak, nv)
            # The V4-Pro and V4.1-class geometries of the collection, apart: the rows the kernel runs.
            v4 = r["hidden_size"] == 7168
            if v4.any():
                extra[label + " (V4-Pro geometry)"] = score(sub(r, v4), bw, fp8_peak, fit, nv_peak, nv)
    ep = load(data, sku, FIT, ep1=False)
    if len(ep["s"]):
        extra["sglang 0.5.21 moe_ep 2-16 (tp 1)"] = score(ep, bw, fp8_peak, fit, nv_peak, nv)
    out["extra"] = extra
    out["ok"] = (out["held"]["new"][0] < out["held"]["old"][0]
                 and all(v["new"][0] < v["old"][0] for k, v in extra.items() if "moe_ep" not in k)
                 and eps not in (h.EPS_GRID[0], h.EPS_GRID[-1]) and floor != h.FLOOR_GRID[-1])
    if opx_dir is not None and OPX_PART.get(chip):
        out["operatorx"] = operatorx(opx_dir, OPX_PART[chip], chip, catalog, bw, fp8_peak, fit, nv_peak, nv)
    return out


def operatorx(opx_dir: Path, part: str, chip: str, catalog: Path, bw: float, fp8_peak: float, fit: tuple,
              nv_peak: float, nv: tuple) -> dict:
    """InferenceX OperatorX rows of vLLM's TrtLlmMxfp4ExpertsModular: block = routed + shared expert."""
    fp8 = committed_pair(chip, "fp8")
    res = {}
    for model, files in (("DeepSeek-V4-Pro", ["default", "tp4", "tp8"]),
                         ("DeepSeek-V4.1-Flash", ["default", "tp4"])):
        for name in files:
            d = json.loads((opx_dir / f"operatorx_moe__{model}__{name}.json").read_text())
            m = d["measurements"][part]
            T, F, H, S, X, SH = [], [], [], [], [], []
            for i, c in enumerate(d["cases"]):
                if m["status"][i] != "ok" or d["kernels"][m["kernel"][i]] != "TrtLlmMxfp4ExpertsModular":
                    continue
                k = json.loads(c["key"])
                par = k.get("parallel") or {}
                if set(par) - {"tp"}:
                    continue
                tp = par.get("tp", 1)
                e = k["experts"]
                t, hid, inter, top, ne = k["tokens"], k["hidden"], e["inter"] / tp, e["top_k"], e["num"]
                touched = ne * (1 - ((ne - top) / ne) ** t)
                routed_f = t * top * 6 * hid * inter
                routed_h = touched * 3 * hid * inter * BYTES_PER_WEIGHT / bw
                sh = k["shared"]
                si = sh["inter"] / tp
                sh_sm = t * 6 * hid * si / (fp8_peak * fp8[0] * t / (t + fp8[1]))
                sh_hbm = 3 * hid * si * (1 + 1 / 32) / (bw)
                T.append(t); F.append(routed_f); H.append(routed_h); SH.append(max(sh_sm, sh_hbm))
                X.append(t * top / ne); S.append(m["latencyUs"][i] * 1e-6)
            if not S:
                continue
            T, F, H, S, X, SH = map(np.asarray, (T, F, H, S, X, SH))
            new = tile_scale(X, fit[3]) * h.predict(T, F, H, fp8_peak, *fit[:3]) + SH
            old = h.predict(T, F, H, nv_peak, nv[0], nv[1], 0.0) + SH
            res[f"{model} {name}"] = {"n": len(S), "new": h.errors(new, S), "old": h.errors(old, S)}
    return res


def entry_lines(name: str, f: dict) -> list[str]:
    cite = (f"NVIDIA AISimulate systems/data/{f['sku']}/moe/{FIT[0]}/{FIT[1]}/moe_perf.parquet, {FIT[2]}, "
            f"moe_dtype {DTYPE}, balanced, moe_ep 1, moe_tp 1-{MAX_TP}, 1-16384 tokens, {f['n']} training rows "
            f"over the even half of the sweep's expert geometries ({f['geoms']} fitted)")
    held = f["held"]
    common = (f"FlashInfer's TRT-LLM routed MoE (trtllm_fp4_block_scale_routed_moe) on MXFP4 experts with MXFP8 "
              f"activations on SM100/SM103, which SGLang's flashinfer_mxfp4 runner and vLLM's "
              f"TrtLlmMxfp4ExpertsModular both call. Fitted jointly (gemm_eps_max_{SUFFIX}, gemm_m_half_{SUFFIX}, "
              f"gemm_floor_{SUFFIX}, and the tile steps gemm_tile_break_N_{SUFFIX} and gemm_tile_factor_N_{SUFFIX}) under the kernel's routed-expert composition: the floor plus the rank's OWN "
              f"routed FLOPs (tokens x top_k x 6 x hidden x inter / tp) at the dense FP8 peak ({f['peak_tf']:g} "
              f"TFLOPS; MXFP4 x MXFP8 issues at the FP8 rate) times the ramp, summed with the distinct experts' "
              f"stored bytes (0.53125 B/weight) at BwPeak x hbm_derate, the whole multiplied by the tile step the tokens each expert "
              f"receives have reached (x1 up to {TILE_BREAKS[0]:g}, x{f['g1']:.2f} to {TILE_BREAKS[1]:g}, x{f['g2']:.2f} above: the kernel changes "
              f"tile configuration there, on every training geometry). Held-out geometries (every second one, "
              f"{', '.join('/'.join(map(str, g)) for g in f['held_geoms'])}): geometric error "
              f"{held['new'][0]:.3f}x (signed {held['new'][1]:.3f}) against the dense NVFP4 ramp's "
              f"{held['old'][0]:.3f}x (signed {held['old'][1]:.3f}) under the same composition. "
              + "".join(f"{lab} (not fitted, n={v['n']}): {v['new'][0]:.3f}x against {v['old'][0]:.3f}x. "
                        for lab, v in f["extra"].items() if "moe_ep" not in lab)
              + "Outside the fit: moe_tp above 8, moe_ep above 1 (priced by the composition's division of the "
                "rank's tokens, not fitted; reported in the fit script), and geometries far from "
                "hidden 2880-7168, inter 2048-3072. GRADED ASSUMED, NOT MEASURED: the engine release's "
                "kernel_impls.json lists no sm_100a or sm_103a build for the MoE grouped GEMM, so the entry "
                "cannot name a code hash (VAL-8); it is regraded measured and keyed when the build is listed. "
                "It applies to every implementation without having been shown to match; the kernel reads it "
                "only where the plan states the TRT-LLM MXFP4 experts kernel. A change to the composition "
                "(the floor's place, sum versus max, the ramp's argument, the tensor-parallel division) needs a "
                "refit. Reproduce with scripts/fit_trtllm_mxfp4_grouped_ramp.py.")
    key = {"gemm_eps_max": "eps", "gemm_m_half": "mh", "gemm_floor": "floor", "gemm_tile_break_1": "b1",
           "gemm_tile_break_2": "b2", "gemm_tile_factor_1": "g1", "gemm_tile_factor_2": "g2"}[name.rsplit("_" + SUFFIX, 1)[0]]
    if key in ("b1", "b2"):
        i = int(key[1]) - 1
        value, units = f"{TILE_BREAKS[i]:g}", "tokens"
        rat = (f"Tokens each expert receives (tokens x top_k / experts) above which the kernel's time steps up to its next tile "
               f"configuration. Read off the training geometries' rows: between the last token count measured below the step and "
               f"the first above it, {BREAK_CI[i][0]:g} to {BREAK_CI[i][1]:g}. {common}")
    elif key in ("g1", "g2"):
        value, units = f"{f[key]:.2f}", "dimensionless"
        rat = (f"The multiplier on the kernel's whole routed time once the tokens each expert receives pass gemm_tile_break_"
               f"{key[1]}_{SUFFIX}: the geometric mean of measured over the ramp-and-floor price in that segment of the training rows. {common}")
    elif key == "eps":
        value, units, rat = f"{f['eps']:.2f}", "dimensionless", f"Asymptotic fraction of the part's dense FP8 peak that {common}"
    elif key == "mh":
        value, units = str(f["mh"]), "tokens"
        lim = (" It sits at the grid's lower edge: the rows identify no knee above one token, and the floor "
               "carries the low-token time." if f["mh"] <= 1 else "")
        rat = f"The step token count at which the ramp reaches half its asymptote.{lim} {common}"
    else:
        value, units = f"{f['floor_us']:g}", "us_per_transfer"
        rat = (f"The per-layer device time of the grouped experts however few tokens reach them, which the ramp's "
               f"work term alone cannot carry. {common}")
    if key in ("b1", "b2"):
        lo, hi = BREAK_CI[int(key[1]) - 1]
    else:
        lo, hi = f["ci"][key]
        v = float(value)
        lo, hi = min(lo, v), max(hi, v)
    fmt = (lambda v: f"{v:.3f}") if key in ("eps", "g1", "g2") else (lambda v: f"{v:g}")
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
                      after=lambda b: (cb.name_of(b) or "").startswith("gemm_")
                      and cb.scope_key(cb.scope_of(b) or "{}") == cb.scope_key(scope))
    return cb.join(blocks)


def report(f: dict) -> None:
    print(f"{f['chip']:12} eps_max={f['eps']:.2f} m_half={f['mh']:3d} floor={f['floor_us']:5.1f}us "
          f"tile x{f['g1']:.2f}/x{f['g2']:.2f} at {TILE_BREAKS[0]:g}/{TILE_BREAKS[1]:g} tok/expert; "
          f"ci95 eps {f['ci']['eps']} mh {f['ci']['mh']} floor {f['ci']['floor']}us g1 {f['ci']['g1']} g2 {f['ci']['g2']}; train {f['err']:.3f}x "
          f"(n={f['n']}, {f['geoms']} geometries)")
    for lab, v in [("train (fit rows)", f["train"]), ("held-out geometries", f["held"])] + list(f["extra"].items()) \
            + [("operatorx " + k, v) for k, v in f.get("operatorx", {}).items()]:
        print(f"    {lab:46} n={v['n']:5d} new {v['new'][0]:.3f}x (signed {v['new'][1]:.3f})  "
              f"today {v['old'][0]:.3f}x (signed {v['old'][1]:.3f})")
    if not f["ok"]:
        print("    REFUSED: the landing rule is not met")


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--catalog", default=DEFAULT_CATALOG)
    ap.add_argument("--operatorx", default=os.environ.get("OPERATORX_DATA"),
                    help="directory of operatorx_moe__<model>__<parallel>.json (validation only)")
    ap.add_argument("--check", action="store_true", help="exit 1 if the file would change; write nothing")
    args = ap.parse_args(argv[1:])
    opx = Path(args.operatorx) if args.operatorx else None
    fits = []
    for sku, chip in PARTS:
        f = fit_part(Path(args.data), Path(args.catalog), sku, chip, opx)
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
