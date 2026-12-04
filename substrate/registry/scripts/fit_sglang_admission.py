#!/usr/bin/env python3
"""The SGLang admission delay on B200: the median, over concurrency-1 fit-role points, of the client's
median TTFT less BLIS's priced TTFT with host_admission_per_request taken as ~0 for SGLang's host code.

    python scripts/fit_sglang_admission.py            # prints the median and its bootstrap interval

At concurrency 1 nothing queues, so what the client sees beyond the priced prefill step and first decode step
is the request's admission cost itself. The residuals are recorded here, one per InferenceX fit-role point
(DeepSeek-R1, SGLang, B200, concurrency 1; ids are InferenceX record ids), each from one `blis replay` of the
point with this registry's SGLang B200 entry set to 1 us: median measured TTFT minus the run's median TTFT.
The same measurement on B300 (fit-role points 415362 and 415392) gives 33.7 and 42.4 ms, which is the part-wide
40 ms, so no B300 entry is written. Nothing is fitted on an anchor or held unit (D1, D5).
"""
import random
import statistics

# id: (prompt tokens, speculative decoding, residual ms)
RESIDUALS = {
    427928: (1024, "none", 123.7),
    427929: (1024, "none", 109.4),
    431498: (1024, "mtp", 106.5),
    431561: (1024, "none", 117.7),
    415393: (8192, "mtp", 80.9),
    415394: (8192, "none", 85.2),
    438718: (8192, "mtp", -129.4),  # BLIS prices this 8k FP4 prefill 130 ms above the measurement
}


def main() -> None:
    v = [r for _, _, r in RESIDUALS.values()]
    random.seed(1)
    boots = sorted(statistics.median(random.choices(v, k=len(v))) for _ in range(5000))
    print(f"median {statistics.median(v):.1f} ms, ci95 [{boots[125]:.1f}, {boots[4875]:.1f}] ms, n={len(v)}")


if __name__ == "__main__":
    main()
