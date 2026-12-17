# The vLLM 3b3ffc97 refit and its success gates

<p class="lede">The pin moves to vLLM 3b3ffc977c2a and FlashInfer 0.7.6.post1. Four groups of coefficients price code
that changed (registry/docs/pin-3b3ffc97-build-audit.json, scripts/audit_pin_builds.py). Until a refit passes the gates
below, each keeps its value and is a transfer to the new build, with the change named as its risk. These gates were
written and committed before any fit or held-out read under them.</p>

## What changed, and which entries it covers

- K1, trtllm-gen prefill on SM103 (b300, gb300): the eight `attention_prefill_{floor,work_scale}_trtllm_gen_kv_{bf16,fp8}`
  entries. The FlashInfer launcher now runs the Static tile scheduler on SM103 paged context (flashinfer #9700), so a
  different cubin runs. The gb200-nvl72 (SM100) pair is not in K1: there the kernel is the same.
- K2, sparse MLA fa3 on h200: `attention_{prefill,decode}_{floor,rate}_sparse_mla` scoped to glm-5.3 and glm-5.3-flash
  (four entries). The device sources are the same; vLLM's SM90 backend plans through a new native path.
- K3, FlashInfer CUTLASS fp8 grouped MoE on h100 and h200: `gemm_{eps_max,m_half,floor}_fp8_grouped_flashinfer_cutlass`
  (six entries). The CUTLASS MoE sources changed on SM90 (flashinfer #9380, #9493, #9507, #9514, #9640).
- H, the vLLM host path (code_ids host c8c35a81ddb3): every vLLM entry of cost-model-host-overheads keyed by it.
  `Scheduler.schedule` and `update_from_output` add work every step. The graphs path (898e7d15b852) is the same on replay.

## What a refit may read (X8, D1, D7)

- Fit: kernel-level rows measured on the new build only: an AISim (ai-dynamo/aisim) or equivalent sweep whose image
  installs FlashInfer 0.7.6.post1 (K1, K2, K3), identified by image digest and the collection_meta.yaml commit; and
  InferenceX or vllm-ci-perf units whose role is `fit` (substrate/ledger/roles.go) and whose run used a vLLM with these
  CodeIDs (H). Each row is cited by source URL plus commit or sha256.
- Selection: the select job's aggregate output only.
- Held-out: the accuracy-dashboard gate job, once, after selection (defaults.yaml `heldout`).

## Success gates

A refit of a group replaces the transfer only if every gate of that group holds. Otherwise the transfer stays.

- G1 (kernel level, K1 to K3). On the new build's rows that the fit did not read, the refit's median relative error of
  the priced kernel time is lower than the transferred value's. Each part is judged on its own rows. A part with fewer
  than 10 such rows has no verdict and keeps the transfer.
- G2 (whole run). The dashboard gate of the family's pre-registration holds: refit-kernel-keyed for K1 to K3 (target
  lanes: vllm on b300 and gb300 for K1, vllm on h200 glm-5.3 for K2, vllm on h100 and h200 for K3), refit-engine-path-vllm
  for H. Thresholds are defaults.yaml: margin 0 on error and distance for tpot_us and ttft_us, paired bootstrap BCa over
  role keys, alpha 0.05, Holm across lanes, min_points 10.
- G3 (nothing else moves). With the refit in place, every lane outside the target lanes has identical predictions, and
  no sglang lane moves.
- G4 (one revision). A group that fails may be revised once under a new pre-registration, then reverts to the transfer
  (defaults.yaml `revision`).

## The measurements that would refit them, and what exists on 2026-12-07

- K1 to K3: an AISim collection at a vLLM image that installs FlashInfer 0.7.6.post1 (vLLM v0.35.0rc0 pins 0.7.6,
  requirements/cuda.txt:13@6b013f57739f; 3b3ffc97 pins 0.7.6.post1). None exists: AISim main 0d8fcbbc7673 states
  `vllm: {current: "0.32.0"}` with "nothing newer has data" (python/aisim/src/aisim_core/systems/query_versions.yaml,
  blob 211c0aecc553), and vLLM 0.32.0 pins FlashInfer 0.7.0.post1.
- H: InferenceX or vllm-ci-perf units at this code identity. None exists: the ledger (substrate/catalog/ledger/units)
  holds no vllm-ci-perf unit at a commit at or after 0fda86a35419 (none of its 38 commits; the latest is ca8bd4c0550, 2026-11-04), and the latest vLLM InferenceX
  unit is dated 2026-11, before 3b3ffc97 (2026-12-07).

So no group can be refit now. All four stay transfers, and the gates above apply when the rows exist.
