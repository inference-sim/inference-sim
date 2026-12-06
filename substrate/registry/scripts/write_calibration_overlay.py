#!/usr/bin/env python3
"""Write a calibration overlay: a model's engine-path step factor and host terms on one chip, fitted on that model's own
serving runs there.

    python scripts/write_calibration_overlay.py --runs RUNS.csv --out DIR --engine KIND [--min-runs 5] [--screen 3.0]
                                                [--shrink 5]

WHAT IT IS. BLIS prices its pinned engine. A run can still differ from BLIS's price for the same scenario by an amount that is a
property of the model on the chip (kernels the pinned code does not choose, an older build's host path), which no shipped
coefficient may model (one upstream per release). Design section 3.3 gives such per-run knowledge its place: a registry OVERLAY
the frame document lists, recorded by hash in the Result, and section 11 labels every result that uses one as calibrated, never
as BLIS's accuracy. This writer makes one overlay directory per (model, chip), and optionally one per (model, chip, deviation
key) such as an engine image or a month, with the entries of design 9.4:

    engine_step_factor            f, a decode-only step's time, device and host, is f times BLIS's price (dimensionless, in
                                  [0.5, 3]); a step carrying a prompt token keeps its price, since f is fitted on decode steps
    engine_step_device_overhead   h, device time added once to every step (us per step, at least 0)
    host_admission_per_request    H, the host time a request costs before its first step (us per request, at least 0),
                                  written only when the rows carry first-token times

so that a decode step is f x BLIS step + h, and a lone request's first token is H + (BLIS TTFT - BLIS admission host time). run,
replay and estimate read it alike, through --registry-overlay or the frame document's overlay list.

THE ROWS. One row per serving run, with the run's own measured decode step and BLIS's decode-only step for the same scenario
(the Result's decode_step_mean_ms; TPOT x mean acceptance length on the measured side). Columns of RUNS.csv: run_id, model,
hardware, measured_step_ms, blis_step_ms, role (fit | heldout; any other value is refused by name), and optionally deviation
(a key, such as the engine image or the run's month, that the model's runs on the chip may differ by), and measured_ttft_ms,
blis_ttft_ms, blis_host_ms (BLIS's admission host time per request; filled on runs at concurrency 2 or less, for H). Only fit rows are read for a value; heldout rows
are reported. The BLIS columns must come from runs WITHOUT a calibration overlay (a factor already applied would compound):
a row whose optional registry_overlay column (the Result's data.registry.overlays hashes) is not empty is refused by name.

THE FIT. Runs whose measured step exceeds the group's median ratio to BLIS by more than --screen times are screened out as
stalled. f and h are the least-squares line of measured on BLIS steps over the kept fit runs, with f clipped to [0.5, 3] and h
floored at 0 (then f is refitted through the origin); with steps of one size only, h is 0 and f the median ratio. H is the
median over fit runs with first-token times of measured TTFT - (BLIS TTFT - BLIS host), floored at 0 (f does not touch
the prefill steps a first token waits on). A deviation key with
n fit runs gets f_k = w g + (1 - w) f, w = n / (n + --shrink), where g is the median of (measured - h) / BLIS over its runs: a key
with few runs takes the model's value and one with many keeps its own. A (model, chip) with fewer than --min-runs fit runs gets
no entry. A deviation directory carries the same entries and scope as its model's, with its own values: a run passes the
model's directory and then the deviation's, and since overlays compose in order (design 3.3) the deviation's values
replace the model's. The interval of f is the 2.5 and 97.5 percentiles of 2,000 bootstrap resamples of fit runs.

OUTPUT. <DIR>/<model>__<hardware>[__<deviation>]/coefficients/cost-model-host-overheads.yaml (the entries of that set, scope
{model, hardware, host_cpu}) and a provenance.json beside it (input sha256, rows used and screened, the values, the interval,
the held-out step MdAPE before and after). Method `calibrated`, fitted true, code_ids of the engine's host code path
(inputs/engine_code_ids.json), host_cpu from the catalog.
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

SET = "cost-model-host-overheads"
FACTOR, STEP, HOST = "engine_step_factor", "engine_step_device_overhead", "host_admission_per_request"
F_LO, F_HI = 0.5, 3.0
ROLES = ("fit", "heldout")


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", s).strip("-")[:120]


def line(rows):
    """f, h of measured = f x blis + h by least squares, f in [F_LO, F_HI], h >= 0."""
    xs, ys = [r["blis"] for r in rows], [r["measured"] for r in rows]
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 1e-12 * max(1.0, mx * mx) * len(xs):
        return min(F_HI, max(F_LO, statistics.median(y / x for x, y in zip(xs, ys)))), 0.0
    f = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    f = min(F_HI, max(F_LO, f))
    h = my - f * mx
    if h < 0:
        f = min(F_HI, max(F_LO, sum(x * y for x, y in zip(xs, ys)) / sum(x * x for x in xs)))
        h = 0.0
    return f, h


def fit(rows, screen, boots=2000, seed=1):
    med = statistics.median(r["measured"] / r["blis"] for r in rows)
    kept = [r for r in rows if r["measured"] / r["blis"] <= med * screen]
    f, h = line(kept)
    rng = random.Random(seed)
    draws = sorted(line([kept[rng.randrange(len(kept))] for _ in kept])[0] for _ in range(boots))
    return f, h, (draws[int(0.025 * boots)], draws[int(0.975 * boots) - 1]), kept, len(rows) - len(kept)


def host_term(rows):
    xs = [r["ttft"] - (r["blis_ttft"] - r["blis_host"]) for r in rows if r.get("ttft") is not None]
    return max(0.0, statistics.median(xs)) if xs else None


def mdape(rows, f=1.0, h=0.0):
    return statistics.median(abs((f * r["blis"] + h) / r["measured"] - 1) * 100 for r in rows) if rows else None


def num(r, k):
    v = (r.get(k) or "").strip()
    return float(v) if v else None


def read(raw):
    groups = {}
    for r in csv.DictReader(raw.decode().splitlines()):
        role = r["role"].strip()
        if role not in ROLES:
            raise SystemExit(f"run {r['run_id']}: role {role!r} is not one of {', '.join(ROLES)}")
        if (r.get("registry_overlay") or "").strip():
            raise SystemExit(f"run {r['run_id']}: its BLIS figures were made with the registry overlay {r['registry_overlay'].strip()}; "
                             "fit on runs without one, or the overlay's factor compounds")
        m, b = float(r["measured_step_ms"]), float(r["blis_step_ms"])
        if not (m > 0 and b > 0):
            continue
        row = dict(id=r["run_id"], measured=m, blis=b, dev=(r.get("deviation") or "").strip())
        t, bt, bh = num(r, "measured_ttft_ms"), num(r, "blis_ttft_ms"), num(r, "blis_host_ms")
        if t is not None and bt is not None and bh is not None:
            row.update(ttft=t, blis_ttft=bt, blis_host=bh)
        groups.setdefault((r["model"].strip(), r["hardware"].strip()), {"fit": [], "heldout": []})[role].append(row)
    return groups


def entry(name, value, units, lo_hi, scope, code_ids, what, n, image_note, sha):
    ci = f"\n      ci95: [{lo_hi[0]:.4g}, {lo_hi[1]:.4g}]" if lo_hi else ""
    return f"""  - {name}:
      value: {value:.6g}
      units: {units}
      method: calibrated
      fitted: true
      scope: {scope}
      code_ids: [{', '.join(code_ids)}]
      measures:
        time: device_and_host
        execution: captured
        harness: "{what}"
      validated:
        - "{image_note}"{ci}
      sources:
        - {{kind: measured_case, cite: "{n} fit serving runs (input sha256 {sha[:16]}); scripts/write_calibration_overlay.py", role: primary}}
      rationale: >
        {what}, fitted on {n} serving runs. A difference from BLIS's price stated as calibration: the pinned engine's shipped
        prices are unchanged, and a Result that reads this overlay records it by hash.
"""


def emit(out, key, model, hw, f, h, H, ci, n, val, sha, code_ids, cpu, prov):
    d = Path(out) / "__".join(slug(k) for k in key) / "coefficients"
    d.mkdir(parents=True, exist_ok=True)
    scope = f"{{model: [{model}], hardware: [{hw}], host_cpu: [{', '.join(cpu)}]}}"
    body = entry(FACTOR, f, "dimensionless", ci, scope, code_ids[FACTOR],
                 "the step factor f of measured decode step = f x BLIS decode-only step + h", n, val, sha)
    if h > 0:
        body += entry(STEP, h * 1000, "us_per_step", None, scope, code_ids[STEP],
                      "the per-step term h of measured decode step = f x BLIS decode-only step + h", n, val, sha)
    if H is not None:
        body += entry(HOST, H * 1000, "us_per_request", None, scope, code_ids[HOST],
                      "the host term H of measured TTFT = H + (BLIS TTFT - BLIS admission host time) at concurrency 2 or less", n, val, sha)
    doc = f"""# GENERATED by substrate/registry/scripts/write_calibration_overlay.py -- a calibration overlay, not part of the shipped registry.
# Model {model} on {hw}{' (' + key[2] + ')' if len(key) > 2 else ''}. Results that read it are calibrated (design section 11), never BLIS's accuracy.
# Entries of the {SET} set (an overlay entry is identified by its set, name, scope and method).
kind: CoefficientSet
name: {SET}

coefficients:
{body}"""
    (d / f"{SET}.yaml").write_text(doc)
    (d.parent / "provenance.json").write_text(json.dumps(prov, indent=1) + "\n")
    return str(d.parent)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--engine", required=True,
                    help="the runs' engine kind, whose host code path code_ids the entries carry (no default: X19)")
    ap.add_argument("--min-runs", type=int, default=5)
    ap.add_argument("--screen", type=float, default=3.0)
    ap.add_argument("--shrink", type=float, default=5.0)
    a = ap.parse_args()
    raw = Path(a.runs).read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    groups = read(raw)
    ids = code_keys.engine_code_ids()
    code_ids = {n: code_keys.code_ids_of(n, ids, [a.engine]) for n in (FACTOR, STEP, HOST)}
    cpus = code_keys.chip_host_cpus()
    written = []
    for (model, hw), g in sorted(groups.items()):
        if len(g["fit"]) < a.min_runs:
            print(f"{model} {hw}: {len(g['fit'])} fit runs, fewer than {a.min_runs}: no entry")
            continue
        f, h, ci, kept, screened = fit(g["fit"], a.screen)
        H = host_term(kept)
        cpu = code_keys.host_cpu_of([hw], cpus)
        hb, ha = mdape(g["heldout"]), mdape(g["heldout"], f, h)
        val = (f"held out: {len(g['heldout'])} runs, decode step MdAPE {hb:.1f} percent before, {ha:.1f} after" if g["heldout"]
               else "NOT HELD OUT: every run of the model on the chip was used to fit")
        prov = dict(model=model, hardware=hw, f=f, h_ms=h, H_ms=H, f_ci95=list(ci), fit_runs=len(kept), screened=screened,
                    heldout_runs=len(g["heldout"]), heldout_step_mdape_before=hb, heldout_step_mdape_after=ha,
                    input_sha256=sha, writer="substrate/registry/scripts/write_calibration_overlay.py")
        written.append(emit(a.out, (model, hw), model, hw, f, h, H, ci, len(kept), val, sha, code_ids, cpu, prov))
        print(f"{model} {hw}: f {f:.3f} [{ci[0]:.3f}, {ci[1]:.3f}], h {h * 1000:.0f} us per step"
              f"{'' if H is None else f', H {H * 1000:.0f} us per request'}, {len(kept)} fit runs; held-out step MdAPE {hb} -> {ha}")
        devs = sorted({r["dev"] for r in kept if r["dev"]})
        for k in devs:
            rows = [r for r in kept if r["dev"] == k]
            w = len(rows) / (len(rows) + a.shrink)
            fk = min(F_HI, max(F_LO, w * statistics.median((r["measured"] - h) / r["blis"] for r in rows) + (1 - w) * f))
            held = [r for r in g["heldout"] if r["dev"] == k]
            kb, ka = mdape(held), mdape(held, fk, h)
            kval = (f"held out: {len(held)} runs of {k}, decode step MdAPE {kb:.1f} percent before, {ka:.1f} after" if held
                    else f"NOT HELD OUT: no held-out run of {k}")
            kprov = dict(prov, deviation=k, f=fk, weight=w, deviation_fit_runs=len(rows), heldout_runs=len(held),
                         heldout_step_mdape_before=kb, heldout_step_mdape_after=ka)
            written.append(emit(a.out, (model, hw, k), model, hw, fk, h, H, None, len(rows), kval, sha, code_ids, cpu, kprov))
    print(len(written), "overlay directories under", a.out)


if __name__ == "__main__":
    main()
