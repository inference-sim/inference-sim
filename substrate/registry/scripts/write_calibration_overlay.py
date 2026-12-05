#!/usr/bin/env python3
"""Write a calibration overlay: the engine-path device overhead of one engine image, fitted on that image's own serving runs.

    python scripts/write_calibration_overlay.py --runs RUNS.csv --out DIR [--engine vllm] [--min-runs 5] [--screen 3.0]

WHAT IT IS. BLIS prices its pinned engine. A run served by another engine image is a release difference: its steps can carry
work the pinned code does not (an older build's slower host path, extra checks), which no shipped coefficient may model (one
upstream per release). Design section 3.3 gives such per-run knowledge its place: a registry OVERLAY the frame document lists,
recorded by hash in the Result, and section 11 labels every result that uses one as calibrated, never as BLIS's accuracy. This
writer makes one overlay directory per (image, chip): a single entry, engine_step_device_overhead (design 9.4: device time
added once to every step, keyed by code identity and chip), whose value is what that image's runs say a step costs beyond
BLIS's own price. run, replay and estimate read it alike, through --registry-overlay or the frame document's overlay list.

THE ROWS. One row per serving run of the image, with the run's own measured decode step and BLIS's predicted step for the same
scenario:

    measured step = TPOT x mean acceptance length        (each step emits AL tokens per running request; AL = 1 without drafts)
    BLIS step     = the Result's step_interval_mean_ms

(Little's law on decode gives the running count as X (L - 1) TPOT; the step is the time between a request's tokens times its
tokens per step, read from the run's own record, no outcome of BLIS's.) Columns of RUNS.csv: run_id, image, hardware,
measured_step_ms, blis_step_ms, role (fit | heldout). Only fit rows are read for the value; heldout rows are reported.

THE FIT. The value is the median over fit rows of measured_step - blis_step, floored at 0 (an overhead adds time; a negative
median means BLIS's step is already slower and the image gets no entry). A run whose measured step exceeds the image's median
ratio to BLIS by more than --screen times is screened out as stalled (its steps are slow for a reason of that run, not of the
image). The interval is the 2.5 and 97.5 percentiles of 2,000 bootstrap resamples of fit runs. An image with fewer than
--min-runs fit runs gets no entry.

OUTPUT. <DIR>/<image slug>__<hardware>/coefficients/cost-model-host-overheads.yaml (one entry of that set; the set is named by its file), and a provenance.json beside it (input sha256,
rows used and screened, the value, its interval, the held-out median error before and after). Method `calibrated`, fitted true,
code_ids of the engine's host code path (inputs/engine_code_ids.json), host_cpu from the catalog.
"""
import argparse
import csv
import hashlib
import json
import random
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import code_keys  # noqa: E402

NAME = "engine_step_device_overhead"


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", s).strip("-")[:120]


def fit(rows, screen, boots=2000, seed=1):
    ratios = [r["measured"] / r["blis"] for r in rows]
    med = statistics.median(ratios)
    kept = [r for r, q in zip(rows, ratios) if q <= med * screen]
    diffs = [r["measured"] - r["blis"] for r in kept]
    value = max(0.0, statistics.median(diffs))
    rng = random.Random(seed)
    draws = sorted(max(0.0, statistics.median([diffs[rng.randrange(len(diffs))] for _ in diffs])) for _ in range(boots))
    return value, (draws[int(0.025 * boots)], draws[int(0.975 * boots) - 1]), kept, len(rows) - len(kept)


def mdape(rows, add):
    return statistics.median(abs((r["blis"] + add) / r["measured"] - 1) * 100 for r in rows) if rows else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--engine", default="vllm")
    ap.add_argument("--min-runs", type=int, default=5)
    ap.add_argument("--screen", type=float, default=3.0)
    a = ap.parse_args()
    raw = Path(a.runs).read_bytes()
    groups = {}
    for r in csv.DictReader(raw.decode().splitlines()):
        m, b = float(r["measured_step_ms"]), float(r["blis_step_ms"])
        if m > 0 and b > 0:
            groups.setdefault((r["image"], r["hardware"]), {"fit": [], "heldout": []})[r["role"]].append(
                dict(id=r["run_id"], measured=m, blis=b))
    ids = code_keys.engine_code_ids()
    code_ids = code_keys.code_ids_of(NAME, ids, [a.engine])
    cpus = code_keys.chip_host_cpus()
    written = []
    for (image, hw), g in sorted(groups.items()):
        if len(g["fit"]) < a.min_runs:
            print(f"{image} {hw}: {len(g['fit'])} fit runs, fewer than {a.min_runs}: no entry")
            continue
        value, (lo, hi), kept, screened = fit(g["fit"], a.screen)
        if value <= 0:
            print(f"{image} {hw}: BLIS's step is already at or above the measured one (median difference <= 0): no entry")
            continue
        d = Path(a.out) / f"{slug(image)}__{hw}" / "coefficients"
        d.mkdir(parents=True, exist_ok=True)
        cpu = code_keys.host_cpu_of([hw], cpus)
        hb, ha = mdape(g["heldout"], 0.0), mdape(g["heldout"], value)
        val = (f"held out: {len(g['heldout'])} runs of the image, step MdAPE {hb:.1f} percent before, {ha:.1f} after" if g["heldout"]
               else "NOT HELD OUT: every run of the image was used to fit")
        doc = f"""# GENERATED by substrate/registry/scripts/write_calibration_overlay.py -- a calibration overlay, not part of the shipped registry.
# Engine image: {image}. Results that read it are calibrated (design section 11), never BLIS's accuracy.
# An entry of the cost-model-host-overheads set (an overlay entry is identified by its set, name, scope and method).
kind: CoefficientSet
name: cost-model-host-overheads

coefficients:
  - {NAME}:
      value: {value * 1000:.1f}
      units: us_per_step
      method: calibrated
      fitted: true
      scope: {{hardware: [{hw}], host_cpu: [{', '.join(cpu)}]}}
      code_ids: [{', '.join(code_ids)}]
      measures:
        time: device_and_host
        execution: captured
        harness: "each run's measured decode step (TPOT x mean acceptance length, the run's own record) against BLIS's mean step for the same scenario"
      validated:
        - "{val}"
      ci95: [{lo * 1000:.1f}, {hi * 1000:.1f}]
      sources:
        - {{kind: measured_case, cite: "serving runs of engine image {image} on {hw}: {len(kept)} fit runs (input sha256 {hashlib.sha256(raw).hexdigest()[:16]}); scripts/write_calibration_overlay.py", role: primary}}
      rationale: >
        The step a run of engine image {image} on {hw} takes beyond BLIS's price for the same scenario: the median of measured
        decode step (TPOT x mean acceptance length, from the run's own record) minus BLIS's mean step, over {len(kept)} fit runs
        ({screened} screened as stalled). A release difference stated as calibration: the pinned engine's shipped prices are
        unchanged, and a Result that reads this overlay records it by hash.
"""
        (d / "cost-model-host-overheads.yaml").write_text(doc)
        prov = dict(image=image, hardware=hw, value_ms=value, ci95_ms=[lo, hi], fit_runs=len(kept), screened=screened,
                    heldout_runs=len(g["heldout"]), heldout_step_mdape_before=mdape(g["heldout"], 0.0),
                    heldout_step_mdape_after=mdape(g["heldout"], value), input_sha256=hashlib.sha256(raw).hexdigest(),
                    code_ids=code_ids, writer="substrate/registry/scripts/write_calibration_overlay.py")
        (d.parent / "provenance.json").write_text(json.dumps(prov, indent=1) + "\n")
        written.append(str(d.parent))
        print(f"{image} {hw}: {value * 1000:.0f} us per step [{lo * 1000:.0f}, {hi * 1000:.0f}], {len(kept)} fit runs; held-out step MdAPE "
              f"{prov['heldout_step_mdape_before']} -> {prov['heldout_step_mdape_after']}")
    print(len(written), "overlay directories under", a.out)


if __name__ == "__main__":
    main()
