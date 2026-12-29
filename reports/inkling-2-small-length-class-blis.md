# Inkling-2-Small staging-matched PD length-class scenario

**Date:** 2026-12-29  
**Branch:** `inkling-length-class-blis`  
**Scenario:** `examplescenarios/inkling-2-small-h100-pd-2p3d-length-class.yaml`  
**Router config:** `examplescenarios/router/length-class.yaml`  
**Staging reference:** `/home/itaijj/agent-worktree-staging-inkling-2-small`

## Deployment match verified against staging

Staging's tail deployment runs:

- **2 prefill groups**, each one 8-GPU TP8 H100 pod = 16 GPUs.
- **2 existing long decode groups**, each one 8-GPU TP8 H100 pod = 16 GPUs.
- **1 new `decode-tail` group**, one 8-GPU TP8 H100 pod = 8 GPUs, labelled
  `llm-d.ai/length-class: short`.
- Total: **5 groups, 40 GPUs**.

Sources checked in the staging worktree:

- `deployment/tail-deployment-report.md` — records the existing 2 prefill and
  2 long decode groups plus the new short decode group running on staging.
- `deployment/isl-length/40-disaggregatedset-tail.yaml` — `replicas: 1`, pod
  label `llm-d.ai/length-class: short`, image `llm-d-cuda-h100`.
- `deployment/isl-length/10-decode-epp-tail-configmap.yaml` — active decode EPP
  config.
- `reports/run-1-report.md` — baseline pool layout: `prefill=16 decode=16`, H100,
  2 prefill engines and 2 decode engines before the short group was added.

The third decode group is a **short class**, not a short-only filter: the
`length-class` plugin scores short endpoints higher but allows short requests to
use long endpoints when short load exceeds the spill-over rule.

## How the ISL scorer and short group are represented in BLIS

- Topology: `pools[].instances` sets 2 prefill instances (`instance_0`,
  `instance_1`) and 3 decode instances (`instance_2`, `instance_3`,
  `instance_4`).
- Short group: `router.instance_labels` puts
  `llm-d.ai/length-class: short` only on `instance_4` (the third decode group).
  The other two decode instances remain unlabelled, which the plugin treats as
  long.
- ISL scorer: `length-class` configured with staging's deployed values:
  - `thresholdPercentile: 25`
  - `updateInterval: 10m`
  - `loadLead: 4`
  - `loadRatio: 3`
  - scheduling profile weight `3` (`1 + prefix-cache 1 + active-request 1`)
  - short endpoint override cap `48`, long cap `28`
  - `isl-metrics-source` scrape interval `10s`
- Decode profile also includes `decode-prefix-scorer` (weight 1),
  `active-request-scorer` (weight 1), `max-score-picker`, and
  `concurrency-detector` used both as filter and flow-control saturation
  detector.

## Unsupported staging features and required modifications

1. **Two-EPP/coordinator topology.** Staging runs a tail coordinator, a separate
   tail decode EPP, and shares the `g5` prefill EPP. BLIS runs one in-process
   router, so the scenario uses one `disagg-profile-handler` with prefill and
   decode profiles.
2. **Peer discovery and load sync.** Staging uses `k8s-peer-discovery` and
   `p2p-syncer`. BLIS refuses `p2p-syncer` and does not host
   `k8s-peer-discovery`; both are omitted. BLIS single-router load is local.
3. **Newer precise-prefix producer fields.** Staging sets
   `requiredKVCacheGroups: 13`, `draftWindowGroup: 12` and
   `indexSlidingWindowGroups: true`. The BLIS router fork (v1.1.0-blis.1 based)
   does not support those fields. The scenario uses one hosted
   `precise-prefix-cache-producer` without them.
4. **Prefix block size.** Staging's vLLM reports `block_size=4` and
   `effective_attention_block_size=256`, and its EPP indexes 256-token blocks.
   BLIS models Inkling with `block_size: 16`; the scenario's precise producer
   uses `blockSizeTokens: 16`. Modeling the real hybrid/effective block layout
   requires a BLIS engine/kernel change.
5. **1M context and memory model.** Staging runs `max_model_len: 1048576` on
   H100 at `gpu_memory_utilization: 0.95` with extensible KV cache/cumem
   allocator and reports ~3.0M KV tokens. BLIS's H100 catalog model needs
   ~32.4 GiB KV at 1M against ~25.6 GiB available, so it refuses 1M. The
   scenario uses `max_model_len: 262144` (the staging AgentX campaign's
   context cap) and leaves `enable_extensible_kv_cache` unset. Supporting the
   real 1M H100 shape requires a BLIS model/memory-capacity change or a
   project-cb vLLM-specific engine model.
6. **Custom MoE backend.** Staging passes
   `--kernel-config '{"moe_backend":"deep_gemm_mega_moe"}'`. The scenario
   states `moe_backend: deep_gemm_mega_moe`; BLIS lists this field as
   `not_modelled`, so it is recorded but not priced separately.
7. **Prefill EPP policy.** Staging's shared `g5` prefill EPP config is not in
   the staging worktree; the scenario's prefill profile is the minimal
   `prefill-filter + max-score-picker`. Modeling the full prefill EPP
   (prefill concurrency guard, flow control, prefix affinity) requires copying
   and reducing the live `g5` prefill config too.
8. **Rollout/DisaggregatedSet behavior.** BLIS does not model the
   DisaggregatedSet revision labels or rolling updates. The staging tail EPP
   omits the rollout screener, so this does not change routing in the current
   single-revision deployment.

## Validation

`blis run --check` passes for the final scenario/config.

A routing smoke test with a temporary 1s threshold/scrape interval (to force
the threshold within a short simulation) logged:

```text
Length class threshold updated ... shortEndpoints=1 longEndpoints=2
```

and completed 1400/1400 requests across all three decode instances
(`instance_2`, `instance_3`, `instance_4`), confirming that the short label is
seen only on the third decode group and the scorer sees two long groups.

The committed scenario keeps staging's deployed `10m` threshold update interval
and `10s` ISL scrape interval.
