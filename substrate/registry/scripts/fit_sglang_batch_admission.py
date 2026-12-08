#!/usr/bin/env python3
"""Fit SGLang's host admission delay for a client that posts a batch of token ids in one call (scenario client path "batch").

    python scripts/fit_sglang_batch_admission.py rows.csv [--model-prefix qwen3.5]

rows.csv has one row per batch-1 run: id, model, hardware, batch, measured_ttft_s (the CI artifact's ttft_ms, the last request's first token), predicted_ttft_s
(the BLIS prediction of that statistic from the run's Result) and admission_in_run_s (the host_admission_per_request the prediction carried). The residual is
measured - (predicted - admission_in_run): what the client saw beyond the priced prefill and first decode step. The fit is its median per hardware over the rows of
the models whose prefill step is checked against traces (default Qwen3.5), with a bootstrap 95 percent interval of the median (4,000 resamples, seed 7). Prints the
registry value in microseconds. Rows of another model are listed apart, not fitted: their residual carries that model's own prefill price.
The rows of the entries in cost-model-host-overheads.yaml are experiments/results/a23/acc/batch_admission_rows.csv of the paper repository (SGLang CI nightly runs).
"""
import csv, random, statistics, sys

def main(argv):
    path = argv[1]
    prefix = argv[argv.index("--model-prefix") + 1] if "--model-prefix" in argv else "qwen3.5"
    fit, other = {}, {}
    for r in csv.DictReader(open(path)):
        if int(r["batch"]) != 1:
            continue
        resid = float(r["measured_ttft_s"]) - (float(r["predicted_ttft_s"]) - float(r["admission_in_run_s"]))
        (fit if r["model"].startswith(prefix) else other).setdefault(r["hardware"], []).append(resid)
    rnd = random.Random(7)
    for hw, v in sorted(fit.items()):
        bs = sorted(statistics.median(rnd.choices(v, k=len(v))) for _ in range(4000))
        print(f"{hw}: n={len(v)} value={1e6 * statistics.median(v):.0f} us  ci95=[{1e6 * bs[100]:.0f}, {1e6 * bs[3900]:.0f}]")
    for hw, v in sorted(other.items()):
        print(f"{hw}: not fitted, other model, n={len(v)} median residual {1e6 * statistics.median(v):.0f} us")

if __name__ == "__main__":
    main(sys.argv)
