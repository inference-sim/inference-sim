#!/usr/bin/env python3
"""Fit the grouped-GEMM ramp and floor of vLLM's monolithic OpenAI Triton MXFP4 experts on Hopper.

    python scripts/fit_oai_triton_mxfp4_grouped_ramp.py            # print the fits, rewrite the file
    python scripts/fit_oai_triton_mxfp4_grouped_ramp.py --check    # exit 1 if the file would change

WHY THIS FAMILY EXISTS. A gpt-oss checkpoint takes vLLM's GptOssMxfp4Config, whose MoE method orders the MXFP4
backends for it (_get_priority_backends_for_gpt_oss, model_executor/layers/fused_moe/oracle/mxfp4.py:402-436@4ba787ec):
the TRT-LLM experts need SM100 and the AITER ones a ROCm part, so on SM90 the Triton backend, OAITritonMxfp4ExpertsMonolithic
(experts/gpt_oss_triton_kernels_moe.py:1505), comes ahead of Marlin. Every other MXFP4 model orders its backends by
_get_priority_backends, which has no Triton entry, so only gpt-oss runs this kernel. Before this family the cost model priced
gpt-oss's experts on the Marlin W4A16 ramp (gemm_*_w4a16_mxfp4_grouped), fitted on Kimi-K3's geometry with no floor. Scored on
this kernel's own rows that ramp prices a decode-sized step (16 tokens or fewer) at about one quarter of the measured time.

THE QUANTITY. A ramp eff(M) = eps_max * M / (M + M_half) as a fraction of the catalog's dense BF16 peak (TFlopsPeak: the weights
are dequantized and multiplied against BF16 activations), and a per-layer device floor F, CONDITIONED ON THE COMPOSITION the
kernel applies to a routed-expert term (kernel/step.go, the routed SM and HBM halves SUMMED, the floor added to the SM half):

    t = F + T*top_k/ep*6*h*(i/tp) / (BF16_peak * eff(T))  +  touched(T) * 3*h*(i/tp)*B / (BwPeak * hbm_derate)
    touched(T) = (E/ep) * (1 - ((E - top_k)/E)^T)        # price.ExpertsTouched

with M = T, the step's token count. B is the stored bytes per weight, 0.5 for the e2m1 values plus one E8M0 scale per 32.

THE DATA. AISimulate `moe/vllm/0.25.0/moe_perf.parquet`, kernel_source `vllm_gptossmxfp4moe_triton_oaitritonmxfp4expertsmonolithic`,
moe_dtype w4a16_mxfp4, balanced routing, gpt-oss's own geometry (hidden 2880, inter 2880, top-4) at 32 and 128 experts, moe_ep 1,
moe_tp 1 to 32, 1 to 16,384 tokens. Held out: the 0.30.0 collection of the same kernel. A kernel-level device measurement: the
MoE module's forward, timed by CUDA events over CUDA-graph replays. It reads no serving unit, so no role applies to it.

KEY. The engine's kernel table (kernel_impls.json) does not list the triton_kernels build, so the entries are unkeyed: the lookup
selects them by the kernel the plan states (plan.ExpertsOAITritonMxfp4), not by a code hash (VAL-8 asks for the hash; the table
needs the build first).

LANE. vLLM. Units: `latency` is MILLISECONDS in every AISimulate parquet.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import coefficient_blocks as cb  # noqa: E402

SET_PATH = HERE.parent / "coefficients" / "cost-model-primitives.yaml"
DEFAULT_DATA = os.environ.get("AISIMULATE_DATA", "/tmp/aisim/python/aisimulate/src/aisimulate_core/systems/data")
DEFAULT_CATALOG = os.environ.get("BLIS_CATALOG") or str(HERE.parents[1] / "catalog")

COLLECTION = "vllm/0.25.0"
HOLDOUT = "vllm/0.30.0"
KERNEL = "vllm_gptossmxfp4moe_triton_oaitritonmxfp4expertsmonolithic"
DTYPE = "w4a16_mxfp4"
BYTES_PER_WEIGHT = 0.5 + 1 / 32
HARNESS = ("AISimulate collector/vllm/collect_moe.py at ai-dynamo/aisim 6fdf6fb6b2e1c15b8f5cd1ba35fd2d50cdb2eb18: the MoE module's "
           "forward, timed by CUDA events over CUDA-graph replays on the autotuned tactic (collector/helper.py benchmark_with_power)")
PARTS = [("h200_sxm", "h200"), ("h100_sxm", "h100")]
NAMES = tuple(f"gemm_{p}_w4a16_mxfp4_grouped_oai_triton" for p in ("eps_max", "m_half", "floor"))

EPS_GRID = np.round(np.arange(0.01, 1.0001, 0.01), 2)
MHALF_GRID = np.unique(np.round(np.geomspace(1, 4096, 160))).astype(float)
FLOOR_GRID = np.arange(0.0, 120e-6, 1e-6)


def chip_facts(catalog: Path, chip: str) -> tuple[float, float]:
    """(dense BF16 peak in FLOP/s, datasheet HBM bandwidth in B/s), from the catalog."""
    facts = yaml.safe_load((catalog / "hardware" / f"{chip}.yaml").read_text())
    return float(facts["TFlopsPeak"]) * 1e12, float(facts["BwPeakTBs"]) * 1e12


def committed(name: str, chip: str) -> float:
    """A part-wide committed value (no model or host scope) of the primitives set."""
    doc = yaml.safe_load(SET_PATH.read_text())
    hits = [body["value"] for e in doc["coefficients"] for n, body in e.items()
            if n == name and body["scope"] == {"hardware": [chip]}]
    if len(hits) != 1:
        hits = [body["value"] for e in doc["coefficients"] for n, body in e.items()
                if n == name and chip in body["scope"].get("hardware", []) and len(body["scope"]) == 1]
    if len(hits) != 1:
        raise SystemExit(f"{chip}: expected one part-wide {name}, found {len(hits)}")
    return float(hits[0])


def load(data: Path, sku: str, collection: str) -> dict[str, np.ndarray]:
    path = data / sku / "moe" / collection / "moe_perf.parquet"
    if not path.is_file():
        raise SystemExit(f"{sku}: {path} is absent; the pinned collection is required")
    t = pq.read_table(path).to_pydict()
    idx = [i for i in range(len(t["latency"]))
           if t["kernel_source"][i] == KERNEL and t["moe_dtype"][i] == DTYPE
           and t["distribution"][i] == "balanced" and t["moe_ep_size"][i] == 1]
    for i in idx:
        if not (math.isfinite(t["latency"][i]) and t["latency"][i] > 0):
            raise SystemExit(f"{sku}: row {i} has latency {t['latency'][i]}")
    cols = ("num_tokens", "hidden_size", "inter_size", "topk", "num_experts", "moe_tp_size", "moe_ep_size")
    out = {c: np.asarray([t[c][i] for i in idx], dtype=float) for c in cols}
    out["s"] = np.asarray([t["latency"][i] * 1e-3 for i in idx], dtype=float)
    return out


def terms(r: dict[str, np.ndarray], bw: float) -> tuple[np.ndarray, ...]:
    """Per row: tokens, the rank's routed FLOPs, the kernel's memory-half seconds, measured seconds."""
    T, h, i = r["num_tokens"], r["hidden_size"], r["inter_size"] / r["moe_tp_size"]
    k, e, ep = r["topk"], r["num_experts"], r["moe_ep_size"]
    F = T * k / ep * 6 * h * i
    touched = (e / ep) * (1 - ((e - k) / e) ** T)
    return T, F, touched * 3 * h * i * BYTES_PER_WEIGHT / bw, r["s"]


def predict(T, F, H, peak, eps, mh, floor):
    return floor + F / (peak * eps * T / (T + mh)) + H


def errors(pred, S) -> tuple[float, float]:
    r = np.log(pred) - np.log(S)
    return math.exp(float(np.mean(np.abs(r)))), math.exp(float(np.mean(r)))


def fit(T, F, H, S, peak) -> tuple[float, float, float, float]:
    """Exhaustive grid over (floor, eps_max, M_half), minimising the geometric error."""
    best = (math.inf, 0.0, 0.0, 0.0)
    for floor in FLOOR_GRID:
        for eps in EPS_GRID:
            pred = floor + F[None, :] / (peak * eps * T[None, :] / (T[None, :] + MHALF_GRID[:, None])) + H[None, :]
            err = np.mean(np.abs(np.log(pred / S[None, :])), axis=1)
            j = int(np.argmin(err))
            if err[j] < best[0]:
                best = (float(err[j]), float(eps), float(MHALF_GRID[j]), float(floor))
    err, eps, mh, floor = best
    if eps in (EPS_GRID[0], EPS_GRID[-1]) or floor == FLOOR_GRID[-1] or mh == MHALF_GRID[-1]:
        raise SystemExit(f"fit is not interior: eps_max={eps}, m_half={mh}, floor={floor}")
    return eps, mh, floor, math.exp(err)


def bootstrap(T, F, H, S, peak, eps, mh, floor, n=200, seed=150) -> dict[str, tuple[float, float]]:
    """2.5 and 97.5 percentiles of refits on resampled rows, on a local grid around the fit."""
    rng = np.random.default_rng(seed)
    eg = np.round(np.arange(max(0.01, eps - 0.08), eps + 0.0801, 0.01), 2)
    mg = MHALF_GRID[(MHALF_GRID >= mh / 4) & (MHALF_GRID <= mh * 4)]
    fg = np.arange(max(0.0, floor - 8e-6), floor + 8.01e-6, 1e-6)
    out = {"eps": [], "mh": [], "floor": []}
    for _ in range(n):
        i = rng.integers(0, len(S), len(S))
        t, f, h, y = T[i], F[i], H[i], S[i]
        best = (math.inf, 0, 0, 0)
        for fl in fg:
            for e in eg:
                pred = fl + f[None, :] / (peak * e * t[None, :] / (t[None, :] + mg[:, None])) + h[None, :]
                err = np.mean(np.abs(np.log(pred / y[None, :])), axis=1)
                j = int(np.argmin(err))
                if err[j] < best[0]:
                    best = (err[j], e, mg[j], fl)
        out["eps"].append(best[1]); out["mh"].append(best[2]); out["floor"].append(best[3])
    q = {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in out.items()}
    return {"eps": (round(max(0.01, q["eps"][0] - 0.005), 3), round(q["eps"][1] + 0.005, 3)),
            "mh": (max(1.0, math.floor(q["mh"][0])), math.ceil(q["mh"][1])),
            "floor": (round(q["floor"][0] * 1e6 - 0.5, 1), round(q["floor"][1] * 1e6 + 0.5, 1))}


def fit_part(data: Path, catalog: Path, sku: str, chip: str) -> dict:
    peak, bw_peak = chip_facts(catalog, chip)
    bw = bw_peak * committed("hbm_derate", chip)
    train = load(data, sku, COLLECTION)
    n = len(train["s"])
    if n < 300:
        raise SystemExit(f"{chip}: only {n} training rows")
    T, F, H, S = terms(train, bw)
    eps, mh, floor, err = fit(T, F, H, S, peak)
    _, signed = errors(predict(T, F, H, peak, eps, mh, floor), S)
    ci = bootstrap(T, F, H, S, peak, eps, mh, floor)
    hold = load(data, sku, HOLDOUT)
    ht = terms(hold, bw)
    ho = errors(predict(ht[0], ht[1], ht[2], peak, eps, mh, floor), ht[3])
    # What the kernel priced these rows at before: Marlin's ramp, no floor, on the rank's own FLOPs.
    before = errors(predict(T, F, H, peak, committed("gemm_eps_max_w4a16_mxfp4_grouped", chip),
                            committed("gemm_m_half_w4a16_mxfp4_grouped", chip), 0.0), S)
    decode = T <= 16
    before_decode = errors(predict(T, F, H, peak, committed("gemm_eps_max_w4a16_mxfp4_grouped", chip),
                                   committed("gemm_m_half_w4a16_mxfp4_grouped", chip), 0.0)[decode], S[decode])
    return {"sku": sku, "chip": chip, "eps": eps, "mh": int(mh), "floor_us": round(floor * 1e6, 1), "err": err, "signed": signed,
            "n": n, "before": before, "before_decode": before_decode, "peak_tf": peak / 1e12, "ci": ci,
            "span": {"tokens": (float(T.min()), float(T.max()))}, "holdout": ho, "holdout_n": len(hold["s"])}


def entry_lines(name: str, f: dict) -> list[str]:
    cite = (f"NVIDIA AISimulate systems/data/{f['sku']}/moe/{COLLECTION}/moe_perf.parquet, {KERNEL}, moe_dtype {DTYPE}, balanced, "
            f"moe_tp 1-32 at moe_ep 1, {f['n']} rows over gpt-oss-120b's geometry at 32 and 128 experts")
    common = (f"vLLM's monolithic OpenAI Triton MXFP4 experts (OAITritonMxfp4ExpertsMonolithic), which gpt-oss runs on SM90 "
              f"(fused_moe/oracle/mxfp4.py:402-436@4ba787ec). Fitted jointly (gemm_eps_max_w4a16_mxfp4_grouped_oai_triton, "
              f"gemm_m_half_w4a16_mxfp4_grouped_oai_triton, gemm_floor_w4a16_mxfp4_grouped_oai_triton) under the kernel's "
              f"routed-expert composition: the floor plus the rank's OWN routed FLOPs (tokens x top_k / ep x 6 x hidden x inter / tp) "
              f"at the dense BF16 peak ({f['peak_tf']:g} TFLOPS) times the ramp, summed with the distinct experts' stored bytes "
              f"(0.5 + 1/32 B/weight) at BwPeak x hbm_derate. Geometric error {f['err']:.3f}x (signed {f['signed']:.3f}); the Marlin "
              f"ramp the kernel priced these rows on before scores {f['before'][0]:.3f}x (signed {f['before'][1]:.3f}), and "
              f"{f['before_decode'][1]:.3f} signed at 16 tokens or fewer. Held out on the {HOLDOUT} collection ({f['holdout_n']} rows) at "
              f"{f['holdout'][0]:.3f}x, signed {f['holdout'][1]:.3f}. UNKEYED: the engine's kernel table does not list this build, so "
              f"the lookup selects the entry by the kernel the plan states, not by a code hash. A change to the composition -- the "
              f"floor's place, sum versus max, the ramp's argument, the tensor-parallel division -- needs a refit. Reproduce with "
              f"scripts/fit_oai_triton_mxfp4_grouped_ramp.py.")
    if name.startswith("gemm_eps_max"):
        value, units, key = f"{f['eps']:.2f}", "dimensionless", "eps"
        rat = f"Asymptotic fraction of the part's dense BF16 peak that {common}"
    elif name.startswith("gemm_m_half"):
        value, units, key = str(f["mh"]), "tokens", "mh"
        rat = f"The step token count at which the ramp reaches half its asymptote. {common}"
    else:
        value, units, key = f"{f['floor_us']:g}", "us_per_transfer", "floor"
        rat = f"The per-layer device time of the grouped experts however few tokens reach them, which the ramp's work term alone cannot carry. {common}"
    lo, hi = f["ci"][key]
    fmt = (lambda v: f"{v:.3f}") if key == "eps" else (lambda v: f"{v:g}")
    return [
        f"  - {name}:",
        f"      value: {value}",
        f"      units: {units}",
        "      method: measured",
        "      fitted: true",
        f"      scope: {{hardware: [{f['chip']}]}}",
        "      measures:",
        "        time: device",
        "        execution: captured",
        f'        harness: "{HARNESS}"',
        f"      ci95: [{fmt(lo)}, {fmt(hi)}]",
        "      fit_range:",
        *[f"        - {{dim: {d}, low: {a:.1f}, high: {b:.1f}}}" for d, (a, b) in f["span"].items()],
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


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--catalog", default=DEFAULT_CATALOG)
    ap.add_argument("--check", action="store_true", help="exit 1 if the file would change; write nothing")
    args = ap.parse_args(argv[1:])
    fits = []
    for sku, chip in PARTS:
        f = fit_part(Path(args.data), Path(args.catalog), sku, chip)
        fits.append(f)
        print(f"{chip:5} eps_max={f['eps']:.2f} m_half={f['mh']:4d} floor={f['floor_us']:5.1f}us train {f['err']:.3f}x signed "
              f"{f['signed']:.3f} (n={f['n']})  before {f['before'][0]:.3f}x signed {f['before'][1]:.3f} (T<=16 signed "
              f"{f['before_decode'][1]:.3f})  hold-out {f['holdout'][0]:.3f}x signed {f['holdout'][1]:.3f} (n={f['holdout_n']})")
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
