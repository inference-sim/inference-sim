#!/usr/bin/env python3
"""The admission delay of one engine-path code identity: the median, over concurrency-1 fit-role points with 1,024-token prompts, of the client's mean TTFT less
BLIS's priced TTFT with host_admission_per_request taken as ~0 for that identity.

    python scripts/fit_host_admission.py             # prints the median and its bootstrap interval

At concurrency 1 nothing queues, so what the client sees beyond the priced prefill step and first decode step is the request's admission cost
(and the client's own HTTP and streaming time). The residuals are recorded here, one per InferenceX fit-role point (FIT and LEGACY-FIT-SIDE of
lane F's ledger; ids are InferenceX record ids), each as measured mean TTFT less the predicted TTFT of the same point from BLIS head fec84aa84
with this entry's former 40 ms removed (the delay is additive at concurrency 1). No anchor, held or graded unit is used (D1, D5).
"""
import random
import statistics

# id: (model, chip, speculation, residual ms)
RESIDUALS = {
    420183: ("kimik2.5", "b200", "none", 18.0),
    420187: ("kimik2.5", "b200", "none", 14.8),
    422473: ("minimaxm3", "h200", "mtp", 14.4),
    423717: ("minimaxm3", "h100", "none", 48.6),
    423724: ("minimaxm3", "h200", "none", 47.3),
    423759: ("minimaxm3", "h200", "none", 16.3),
    427172: ("minimaxm3", "b300", "none", 12.5),
    427218: ("minimaxm3", "b300", "none", 11.2),
    427225: ("minimaxm3", "b300", "none", 13.8),
    427384: ("minimaxm3", "b200", "none", 18.6),
    427429: ("minimaxm3", "b200", "none", 15.7),
    427614: ("minimaxm3", "b200", "mtp", 18.2),
    429037: ("minimaxm3", "b300", "mtp", 12.4),
    429391: ("minimaxm3", "b300", "none", 11.6),
    429760: ("minimaxm3", "b200", "none", 19.2),
    433113: ("minimaxm3", "b200", "mtp", 17.0),
    433310: ("minimaxm3", "b300", "mtp", 29.1),
    433314: ("minimaxm3", "b300", "mtp", 13.0),
    433464: ("minimaxm3", "b300", "none", 10.0),
    434497: ("dsv4", "b300", "mtp", 21.6),
    435182: ("dsv4", "h200", "mtp", 105.2),
    435219: ("dsv4", "h200", "none", -75.5),
}


def main() -> None:
    v = [r for *_, r in RESIDUALS.values()]
    random.seed(1)
    boots = sorted(statistics.median(random.choices(v, k=len(v))) for _ in range(5000))
    print(f"median {statistics.median(v):.1f} ms, ci95 [{boots[125]:.1f}, {boots[4875]:.1f}] ms, n={len(v)}")


if __name__ == "__main__":
    main()
