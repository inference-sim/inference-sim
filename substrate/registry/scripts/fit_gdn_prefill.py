#!/usr/bin/env python3
"""Fit the gated-delta-rule chunk kernels' prefill time from AISimulate's measured context rows, per chip.

    python scripts/fit_gdn_prefill.py <data>/<sku>/linear_attention/sglang/0.5.14/gdn_perf.parquet      # prints floor, scan rate, head rate

THE FORM, from the kernels' structure (FLA chunk_gated_delta_rule: vLLM 0fda86a vllm/third_party/flash_linear_attention/ops/chunk.py:23-90, SGLang's
copy of the same kernels): a prefill layer launches chunk_local_cumsum, kkt/solve_tril, recompute_w_u_fwd, chunk_gated_delta_rule_fwd_h and
chunk_fwd_o over chunks of FLA_CHUNK_SIZE = 64 tokens (ops/utils.py:32). The h kernel is one program per (value block, head) that LOOPS over the
chunks in sequence (chunk_delta_h.py:155, `for i_t in range(NT)`): a scan whose time grows with the tokens and not with the heads while the
programs fit on the machine. The other kernels run one program per (chunk, head): their time grows with tokens x heads. So

    time = floor + tokens / scan_rate + tokens x heads / head_rate

with heads the value heads a rank runs. The kernel's own time is the table row's: latency of `chunk_gated_delta_rule` in the sweep's context phase at batch 1.

THE FIT AND ITS HOLD-OUT, declared before the numbers were read: geometry key heads = value heads / 4 (Qwen3.5-397B's ratio at every tp: (2, 8), (4, 16),
(16, 64)); the median over repeats of each (value heads, sequence length). FITTED rows: value heads 8 and 64 at sequence lengths 1024, 2048, 8192, 16384 and
32768 (weighted least squares on the relative error). HELD-OUT rows: value heads 16 at every length (a head count never fitted) and value heads 8 and 64 at
512 and 4096 (sizes never fitted). The CI traces of Qwen3.5 on h200 and gb300 are the check afterwards and are never fitted.
"""
import sys
import numpy as np
import pandas as pd

FIT_HEADS, FIT_LENS = (8, 64), (1024, 2048, 8192, 16384, 32768)


def main(path):
    d = pd.read_parquet(path)
    c = d[(d.phase == "context") & (d.batch_size == 1) & (d.kernel_source == "chunk_gated_delta_rule")]
    c = c[((c.num_k_heads == 2) & (c.num_v_heads == 8)) | ((c.num_k_heads == 4) & (c.num_v_heads == 16)) | ((c.num_k_heads == 16) & (c.num_v_heads == 64))]
    m = c.groupby(["num_v_heads", "seq_len"]).latency.median() * 1e3  # ms -> us
    rows = [(v, t, us) for (v, t), us in m.items() if t >= 512]
    fit = [r for r in rows if r[0] in FIT_HEADS and r[1] in FIT_LENS]
    held = [r for r in rows if r not in fit and r[1] <= 32768]
    A = np.array([[1.0 / r[2], r[1] / r[2], r[1] * r[0] / r[2]] for r in fit])
    sol, *_ = np.linalg.lstsq(A, np.ones(len(fit)), rcond=None)
    floor, a, b = sol  # us, us per token, us per token-head

    def pred(v, t): return floor + t * a + t * v * b

    def mape(rs): return 100 * np.mean([abs(pred(v, t) / us - 1) for v, t, us in rs])
    print(f"floor {floor:.1f} us, scan {1 / a:.2f} tokens/us ({a * 1e3:.1f} ns a token), head {1 / b:.2f} head-tokens/us ({b * 1e3:.2f} ns a token-head)")
    print(f"fitted rows n={len(fit)} MAPE {mape(fit):.1f}%; held-out rows n={len(held)} MAPE {mape(held):.1f}%, worst {max(abs(pred(v, t) / us - 1) for v, t, us in held) * 100:.0f}%")
    for v, t, us in sorted(held)[:40]:
        if t in (512, 2048, 4096, 8192, 16384):
            print(f"  held v={v:3d} T={t:6d}: table {us:8.1f} us, form {pred(v, t):8.1f} us ({100 * (pred(v, t) / us - 1):+.0f}%)")


if __name__ == "__main__":
    main(sys.argv[1])
