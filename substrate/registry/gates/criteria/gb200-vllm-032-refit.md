# The GB200 vLLM 0.32.0 kernel-table refit and its success gates

<p class="lede">The AISimulate sweeps now come from the Hugging Face dataset ai-dynamo/aisim-data at f3a67509, which
adds GB200 vLLM 0.32.0 tables for every op family below. The GB200 kernel-keyed entries were fitted on vLLM
0.24-0.31 tables. This refit fits each of them on the newest table that has its op for vLLM on GB200: the 0.32.0
table where it has the op and the shapes the fit needs, otherwise the table the fit reads today. It uses the same
writer and the same method. The gates below were written and committed before any fit under them, under the
family's pre-registration, refit-kernel-keyed (re-registered against the new source revision in the same commit).</p>

## What the refit covers

Each group is one writer. Every entry is scoped to gb200-nvl72 and cites a gb200 vLLM collection older than 0.32.0
whose op the dataset has at gb200/&lt;op&gt;/vllm/0.32.0.

- R1, prefill attention, `relane_attention_prefill.py`: `attention_prefill_floor`, `attention_prefill_work_scale`
  (attention/vllm/0.25.0 context_attention_perf).
- R2, full-attention decode, `relane_attention_decode.py`: `attention_decode_floor`, `attention_decode_rate`
  (attention/vllm/0.25.0 generation_attention_perf).
- R3, sliding-window decode, `relane_attention_swa.py`: `attention_decode_floor_swa`, `attention_decode_rate_swa`
  (the same table).
- R4, MLA decode rate, `relane_attention_mla.py`: `attention_decode_rate_mla` (mla/vllm/0.30.0). The floor stays with
  `correct_mla_floor.py`.
- R5, dense GEMM ramp, `relane_gemm_envelope.py`: `gemm_{eps_max,m_half}_{bf16,fp8,fp8_block,nvfp4}`
  (gemm/vllm/0.31.0).
- R6, MoE routing imbalance, `relane_moe_imbalance.py`: `moe_routing_imbalance_median` (moe/vllm/0.31.0).
- R7, GDN decode, `relane_recurrent_family.py --family gdn`: `recurrent_decode_{floor,rate}_gdn`
  (linear_attention/vllm/0.25.0).
- R8, KDA decode, `relane_recurrent_kda.py`: the gb200-nvl72 KDA pair (kda/vllm/0.1.dev19262).
- R9, the 2- and 4-rank fp16 all-reduce, `relane_allreduce_vllm.py`: the six
  `collective_{floor,peak_rate,transition_rate}_all_reduce_fp16_{2,4}rank_gb200_nvl72` entries (comm/vllm/0.31.0).

Not covered, each with the reason:

- `moe_a2a_{floor,rate}_deepep_low_latency_4rank_gb200_nvl72` (comm/vllm/0.24.0 moe_a2a_perf): the dataset has no
  gb200 vLLM 0.32.0 all-to-all table.
- `gemm_{eps_max,m_half,floor}_fp8_grouped_trtllm` on gb200-nvl72 (moe/vllm/0.24.0): `assumed`, not fitted; no
  writer fits them.
- The trtllm-gen prefill lane, `attention_prefill_{floor,work_scale}_trtllm_gen_kv_{bf16,fp8}` on gb200-nvl72
  (`emit_attention_trtllm_gen.py`): the writer does not reproduce the committed file at the base commit (the
  vLLM 3b3ffc97 transfer text was written by hand), so a refit would also rewrite other parts' entries. It waits
  for that writer to be fixed.
- The same tables on b200, b300 and gb300: not in this refit; each needs its own gates.

## What the refit reads (X8, D1)

- Fit: for each group, the gb200 vLLM 0.32.0 collection of its op (attention, mla, gemm, moe, linear_attention,
  kda, comm), added to registry/inputs/aisim-collections.txt, in place of the older collection for gb200-nvl72 only.
  Old and new versions of a table are never pooled in one fit: an older version measures an older kernel, and BLIS
  pins vLLM 0.35. Where the 0.32.0 table lacks the op's kernel or the shapes the fit needs (the writer finds no
  fit, or refuses), the group keeps the table it reads today, and the report names it. No other part reads a 0.32.0
  collection. The fitting method does not change.
- Every other source the family's record lists stays as it is: aisimulate-fpm, inferencex, sglang-nightly,
  sglang-traces, vllm-ci-perf. This refit reads only aisimulate.
- Selection: each writer's own held-out rule, as the writer states it at the base of the refit.
- Held-out: the accuracy-dashboard gate job, once, after selection (defaults.yaml `heldout`).

## Success gates

A group's refit replaces its values only if G1, G3 and G4 hold. Otherwise the group keeps its values. G2 is recorded when it runs (see Gate status); it is not a merge requirement in this repository.

- G1 (kernel level). The writer runs to completion with its own checks unchanged; a writer that refuses (an
  identifiability, grid-edge or held-out check) leaves its group as it is. Each writer's printed fit error and
  point counts are recorded in the rationale, as the writer renders them.
- G2 (whole run). The dashboard gate of refit-kernel-keyed holds, with target lanes vllm on gb200-nvl72 and sglang on
  gb200-nvl72 (the entries are kernel-keyed, so both engines read them). Thresholds are defaults.yaml: margin 0 on
  error and distance for tpot_us and ttft_us, paired bootstrap BCa over role keys, alpha 0.05, Holm across lanes,
  min_points 10.
- G3 (nothing else moves). No entry outside the gb200-nvl72 scope changes, and every lane on another chip has
  identical predictions.
- G4 (one revision). A group that fails may be revised once under a new pre-registration, then reverts
  (defaults.yaml `revision`).

## Deviations

The refit departs from the rule above (0.32.0 wherever it has the op and the shapes the fit
needs) for two groups. The 0.32.0 tables have the op and the shapes for both; each is held on
its older table for a writer dependency instead. A maintainer must accept each deviation, or
direct the revision G4 allows, before the refit merges.

- R1, the prefill pooled pair (`attention_prefill_floor`, `attention_prefill_work_scale`), stays
  on attention/vllm/0.25.0. The trtllm-gen prefill lane is fitted on the same table, and
  validator/test_attention_lane.py::test_the_pooled_pair_still_reproduces_from_every_row requires
  the lane's fitter, given every row, to give the committed pooled pair. The lane's writer,
  `emit_attention_trtllm_gen.py`, does not reproduce its committed file at the base commit, so
  the lane cannot move with the pair.
- R5 bf16 (`gemm_eps_max_bf16`, `gemm_m_half_bf16`) stays on gemm/vllm/0.31.0
  (`relane_gemm_envelope.py` HELD). It is the denominator of the gb200-nvl72 prefill work scales,
  the pooled pair and the trtllm-gen lane. Against the 0.32.0 bf16 ramp the lane's writer gives a
  fp8 work scale of 0.34 where 0.32 is committed, and that writer cannot refit. The fp8,
  fp8_block and nvfp4 ramps move to 0.32.0.

R9 is not a deviation: its writer's transfer gate refused (G1), so it keeps its values.

## Gate status

G2 has not run, so it has no result, and this file does not claim it holds. It runs in
accuracy-dashboard's whole-run gate (orchestrator/gate/), not in this repository. It needs:
the change's gate pre-registration in that repository (state/gate/preregistrations/), a base
gate-candidate run that fixes `measured_sha256` of refit-kernel-keyed, the role seed (a CI
secret available only to the gate job on main, D7) and the held-out units it draws, and the
lanes named in G2 with at least min_points role keys each. No check in this repository requires
G2 before merge; its result is recorded here when it runs.

## Disclosure

Before this file was written, one local run of scripts/rederive.sh during the source move read the dataset's whole
op-latency tree, before the collection list existed. The writers that read the newest collection under a directory
read 0.32.0 tables (and other new collections) in `--check` mode; three of them failed their check for it
(`relane_gemm_envelope.py`, `relane_moe_imbalance.py`, `relane_attention_mla.py`). Nothing was written, and their
output was not read: only the names of the failing tests were. The gates above do not depend on it.
