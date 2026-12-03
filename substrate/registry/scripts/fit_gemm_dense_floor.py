#!/usr/bin/env python3
"""The per-kernel floor of a dense FP8 GEMM: gemm_floor_fp8_dense, per part, in cost-model-primitives.yaml.

    python scripts/fit_gemm_dense_floor.py --data <aisim systems/data> [--check]

AISimulate's vLLM GEMM sweep (the same gemm_perf.parquet the efficiency envelope gemm_eps_max_fp8 / gemm_m_half_fp8 is fitted on) times each FP8 GEMM at
or above the roofline max(compute ramp, weight stream at hbm_derate x datasheet) by a roughly constant amount at 1 to 128 tokens: the scale and
quantise work and the launch of a small kernel. The floor is the median of latency - max(...) over the rows of at most 128 tokens whose weight is at
least 4 MB (k x n >= 4e6 bytes at FP8), fitted on the even-indexed (n, k) shapes of the table and checked on the odd ones; ci95 is 200 bootstrap
resamples of the fitted rows. The kernel charges it once per dense FP8 GEMM, where the max composition applies (kernel/step.go priceLayers). It reads the
ramp and the derate from the registry itself, so a refit of the envelope moves the floor with it: re-run this writer after any change to either.
"""
import argparse, math, os, random, re, statistics as st, sys
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
YAML = os.path.join(HERE, "..", "coefficients", "cost-model-primitives.yaml")
CAT = os.path.join(HERE, "..", "..", "catalog", "hardware")
# registry hardware name, catalog file, AISimulate system directory and the vLLM version of its table
PARTS = [("h100", "h100", "h100_sxm", "0.31.0"), ("h200", "h200", "h200_sxm", "0.31.0")]
# Only the parts whose launch term was NOT calibrated on the part's own fit units under the summed edge carry the entry (see the rationale and the kernel comment): B200 and B300 have
# per-part host_launch_per_kernel entries fitted on their own units with the sum, so the floor-and-max form is not enabled there until those are refitted. The floors the table gives for
# them, for the record: b200 7.99 us, b300 7.72, gb200-nvl72 7.51, gb300 7.68, l40s 12.20 (held-out |ln| 1.09, 1.08, 1.08, 1.05, 0.22 down to 0.17, 0.16, 0.16, 0.16, 0.15).


def chip(cat, key):
    d = {}
    for l in open(os.path.join(CAT, cat + ".yaml")):
        m = re.match(r"(TFlopsFP8|BwPeakTBs):\s*([\d.]+)", l)
        if m:
            d[m.group(1)] = float(m.group(2))
    return d


def entry_value(text, name, hw):
    for e in text.split("\n  - ")[1:]:
        if e.startswith(name + ":") and re.search(r"scope: \{hardware: \[" + re.escape(hw) + r"\]\}", e):
            return float(re.search(r"value: ([\d.]+)", e).group(1))
    raise SystemExit(f"no {name} for {hw}")


def fit(path, peak, eps, mh, bw):
    t = pq.read_table(path).to_pydict()
    rows = []
    for i in range(len(t["m"])):
        if t["gemm_dtype"][i] != "fp8" or t["m"][i] > 128:
            continue
        m, n, k, lat = t["m"][i], t["n"][i], t["k"][i], t["latency"][i] * 1e3
        if n * k < 4e6:
            continue
        c = 2 * m * n * k / (peak * eps * m / (m + mh)) * 1e6
        h = n * k / bw * 1e6
        rows.append((n, k, lat - max(c, h), lat, max(c, h)))
    shapes = sorted({(r[0], r[1]) for r in rows})
    fs = {s for j, s in enumerate(shapes) if j % 2 == 0}
    tr = [r for r in rows if (r[0], r[1]) in fs]
    ho = [r for r in rows if (r[0], r[1]) not in fs]
    fl = st.median(r[2] for r in tr)
    rnd = random.Random(1)
    bs = sorted(st.median(rnd.choices([r[2] for r in tr], k=len(tr))) for _ in range(200))
    err = lambda rs, f: st.median(abs(math.log((r[4] + f) / r[3])) for r in rs)
    return fl, bs[5], bs[194], err(ho, 0), err(ho, fl), len(rows), len(shapes)


def render(hw, fl, lo, hi, e0, e1, nrows, nshapes, ver, sysdir):
    return f"""  - gemm_floor_fp8_dense:
      value: {fl:.2f}
      units: us_per_transfer
      method: measured
      fitted: true
      scope: {{hardware: [{hw}]}}
      ci95: [{lo:.2f}, {hi:.2f}]
      sources:
        - {{kind: model, cite: "NVIDIA AISimulate systems/data/{sysdir}/gemm/vllm/{ver}/gemm_perf.parquet, {nrows} fp8 rows of at most 128 tokens over {nshapes} (n, k) shapes with a weight of at least 4 MB", role: primary}}
      rationale: >
        The device time of one dense FP8 GEMM beyond max(compute ramp, weight stream at hbm_derate x datasheet): the scale and quantise work and the launch of a small kernel, which the
        roofline does not carry. Median of latency - max(...) over the fitted shapes (the even-indexed half); on the held-out odd shapes the median |ln(model / table)| falls from {e0:.3f}
        (max only) to {e1:.3f} (max + floor). Charged once per dense FP8 GEMM by the kernel, only where its max composition applies (a model with no routed experts); it is the term whose
        absence made the sum the nearer composition on FP8 tables. Reproduce with scripts/fit_gemm_dense_floor.py.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    text = open(YAML).read()
    # drop earlier entries of this writer
    pieces = text.split("\n  - ")
    head, ents = pieces[0], pieces[1:]
    ents = [e for e in ents if not e.startswith("gemm_floor_fp8_dense:")]
    out = []
    for e in ents:
        out.append(e)
    new = {}
    for hw, cat, sysdir, ver in PARTS:
        c = chip(cat, hw)
        peak, bw = c["TFlopsFP8"] * 1e12, c["BwPeakTBs"] * 1e12 * entry_value(text, "hbm_derate", hw)
        eps, mh = entry_value(text, "gemm_eps_max_fp8", hw), entry_value(text, "gemm_m_half_fp8", hw)
        fl, lo, hi, e0, e1, nr, ns = fit(os.path.join(a.data, sysdir, "gemm", "vllm", ver, "gemm_perf.parquet"), peak, eps, mh, bw)
        print(f"{hw}: floor {fl:.2f} us [{lo:.2f}, {hi:.2f}] held-out |ln| {e0:.3f} -> {e1:.3f} ({nr} rows, {ns} shapes)")
        new[hw] = render(hw, fl, lo, hi, e0, e1, nr, ns, ver, sysdir)
    res = []
    for e in out:
        res.append(e)
        m = re.match(r"gemm_m_half_fp8:", e)
        if m:
            sc = re.search(r"scope: \{hardware: \[([^\]]+)\]\}", e)
            if sc and sc.group(1) in new:
                # the entry text ends at the next "\n  - "; the new one follows it
                res.append(new[sc.group(1)].split("  - ", 1)[1].rstrip("\n") + "\n")
    body = head + "".join("\n  - " + e if not e.endswith("\n") else "\n  - " + e for e in res)
    body = re.sub(r"\n\n  - ", "\n  - ", body)
    if a.check:
        sys.exit(0 if body.rstrip() == text.rstrip() else 1)
    open(YAML, "w").write(body.rstrip("\n") + "\n")


main()
