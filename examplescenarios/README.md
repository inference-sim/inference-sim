# Example scenarios

Ready-to-run scenario files for the README quickstart and the feature walkthroughs.

Point `--scenarios` at this directory:

```bash
./blis run --scenarios examplescenarios \
  --scenario deepseek-v4.1-flash-h100-tp8-dspark5.yaml \
  --rate 10 --num-requests 100
```

Each file is a `Scenario` + `Deployment` pair (the contracts in `substrate/contracts`), runnable
against the catalog and registry embedded in the binary (`substrate/`). Nothing here is fetched
at run time; BLIS needs only the binary. The scenarios that use speculative decoding pin their acceptance in
the file, so `blis run` needs no `--speculative-*` flag.

## The scenarios

| File | Model / shape |
|---|---|
| `deepseek-v4.1-flash-h100-tp8-dspark5.yaml` | DeepSeek-V4.1-Flash, 1×H100, TP8 EP, DSpark K=5 — the quickstart |
| `gpt-oss-120b-h100-fp4-vllm-tp2.yaml` | gpt-oss-120b (MoE), 1×H100, TP2, nvfp4 |
| `gpt-oss-120b-h100-fp4-vllm-tp2-2node.yaml` | gpt-oss-120b (MoE), 2×H100, TP2 — cluster fixture (up to 8 instances) |
| `glm-5-h200-3p1d-ib.yaml` | GLM-5, 4×H200, 3 prefill + 1 decode (P/D disaggregation) |
| `deepseek-v4-pro-b300-fp4-vllm-tp4-mtp2.yaml` | DeepSeek-V4-Pro (MoE), 1×B300, TP4, nvfp4, MTP K=2 |
| `qwen2.5-7b-b60-vllm-tp1.yaml` | Qwen2.5-7B-Instruct, 1×Intel Arc Pro B60, TP1, BF16 eager |

Each file's header records where its deployment came from.

B60 supports aggregated vLLM Dense BF16 GQA deployments with TP1/2/4, including decoders
with multiple layer kinds that use the supported primitives. vLLM's `block_size` sets tokens
per KV block (default 64); the per-device `kv_cache_memory_bytes` budget and bytes per block
determine the number of blocks. An explicit positive `kv_cache_memory_bytes` overrides the
estimate and is used unchanged. If omitted, BLIS estimates the budget from driver-visible
B60 memory, `gpu_memory_utilization` (default 0.92), model weights, and batch-dependent
overheads calibrated on vLLM 0.35.0+xpu at TP1/2/4. XPU does not support extensible KV cache.
The estimate is not a guarantee of native startup, especially near a context-fit boundary
or outside calibration. To reproduce a deployment's capacity, sample native vLLM/XPU
startup and import the limiting rank's measured bytes as described below.

The 64-token blocks, up to 16 requests and 2048 tokens per step, and up to 9216 context tokens
describe the original B60 calibration settings, not simulator limits. Other settings remain
subject to normal vLLM startup and KV capacity checks; native backend compatibility and
prediction accuracy outside the validated settings are not established. TP2 uses the four-rank
XCCL calibration as an approximation.
P/D disaggregation and KV offload are not supported on B60.

### Importing a native B60 KV budget

On a B60 host, run the sampler in the same `vllm 0.35.0+xpu` environment and with the
same GPUs, model revision, batch bounds, context limit and memory utilization as the
deployment. The sampler starts the vLLM engine (including model load, profiling, KV
allocation and warmup), without opening an HTTP server. It targets dense BF16 eager
deployments with chunked prefill enabled, async scheduling and prefix caching disabled,
and a non-extensible KV cache. Use the deployment's matching device visibility and
ensure no other process changes GPU memory usage during profiling.
For containerized TP2/4, oneCCL needs a usable local network interface for
rendezvous and visibility into `/dev/dri/by-path` as well as the device nodes.
No HTTP port needs to be published.

```bash
python engines/vllm/tools/b60_startup.py sample \
  --model Qwen/Qwen2.5-7B-Instruct --revision a09a35458c702b33eeacc393d103063234e8bc28 \
  --catalog-model qwen2.5-7b-instruct --tp 1 --block-size 64 \
  --max-num-seqs 16 --max-num-batched-tokens 2048 --max-model-len 9216 \
  --gpu-memory-utilization 0.9 --output startup.json
```

Copy the JSON to a BLIS host (no GPU or vLLM needed for import; requires PyYAML).
Pass the BLIS catalog ID for the actual sampled checkpoint as `--catalog-model`;
the template must use that same ID. The importer replaces
the template's parallelism and engine settings with vLLM's resolved settings and uses
the smallest exact budget across the TP ranks, because BLIS takes one budget per
device and vLLM uses a common block count across those ranks.
These are the profiling bytes used to size the pool, not the rounded GiB or an
override suggested by a post-warmup log message.

```bash
python engines/vllm/tools/b60_startup.py import --sample startup.json \
  --template examplescenarios/qwen2.5-7b-b60-vllm-tp1.yaml \
  --output sampled-b60.yaml
./blis run --check --scenarios . --scenario sampled-b60.yaml
```

A sample records both allocated blocks and vLLM's KV-cache concurrency at the
configured context length. This concurrency is a KV sizing figure, not measured
request throughput or scheduler concurrency. Only successful native starts create
sample files. For a different batch, TP or context configuration, sample again.

### Experimental B60 batch-memory fitting

The optional experiment in [`b60_batch_memory.py`](../engines/vllm/tools/b60_batch_memory.py)
does not change the simulator's startup defaults. It estimates BF16 Qwen2 parameter bytes from
the checkpoint config, then fits non-KV runtime bytes from a complete two-by-two grid of
`max_num_seqs` and `max_num_batched_tokens` for each TP width. Each grid cell uses the limiting
rank; keep checkpoint revision, context length, page size, utilization, and device placement
fixed across the grid. Use the driver-visible memory recorded in the samples, not nominal
card capacity. Transfer to another Qwen2 checkpoint scales the token term by activation width
and the sequence term by vocabulary size; the fitted fixed term is unchanged. None of these
assumptions establishes accuracy for a different model, runtime or device layout.

```bash
python engines/vllm/tools/b60_batch_memory.py fit \
  --config substrate/catalog/models/qwen2.5-7b-instruct/config.json \
  tp1-s16-t2048.json tp1-s32-t2048.json tp1-s16-t4096.json tp1-s32-t4096.json \
  > batch-fit.json
python engines/vllm/tools/b60_batch_memory.py predict --fit batch-fit.json \
  --config substrate/catalog/models/qwen2.5-7b-instruct/config.json \
  --tp 1 --max-num-seqs 24 --max-num-batched-tokens 3072 --gpu-memory-utilization 0.78
```

For evaluation only, put a positive predicted `kv_bytes` into a matching scenario's
`kv_cache_memory_bytes` and compare BLIS `run --check` and Result KV capacity against a
separate native startup. Do not infer a safe production budget from this experiment.

For attribution, add `--profile-breakdown` to `b60_startup.py sample`. This opt-in mode
observes the pinned vLLM worker's actual profiling pass; it does not run an extra forward
or change the cache allocation. It records driver-free bytes and PyTorch allocated, reserved
and peak bytes at initialization, before the dummy forward, before cleanup, after Python GC
but before `empty_cache()`, and after cleanup.
[`b60_component_memory.py`](../engines/vllm/tools/b60_component_memory.py) checks that
the resulting live allocation, allocator cache, driver-untracked delta and transient headroom
sum to the actual non-KV charge. The driver-untracked delta is an accounting residual, not an
attribution to any particular kernel or driver allocation.

The component experiment is limited to TP1 full-attention Qwen2 BF16. `fit` takes two
independently sampled checkpoints (`--config-a/--config-b`, `--samples-a/--samples-b`), each
with identical token anchors at `--reference-seqs` and two sequence endpoints at
`--sequence-anchor`. `predict` takes an independent checkpoint config, `--seqs`, `--tokens`,
`--context` and `--utilization`. It interpolates each component locally over the shared batch
points and then between the two checkpoint widths. It does not extrapolate, infer the exact
location of a step between anchors, or change any BLIS default.

`fit-track` takes the same two checkpoints but fits a measured sequence/token track for
one TP width at a time (TP1/2/4). Each sample contributes the limiting rank. This tests
expansion beyond the original batch range without treating arbitrary combinations of
sequence and token bounds as validated. A successful capacity estimate away from the
context limit is not sufficient to validate startup at the limit.

### Workload shapes

The scenario fixes only the *deployment*. The workload — arrival rate, request count, token
lengths — is set on the command line. gpt-oss-120b's scored single-turn shapes include **8k/1k**
(ISL 8192 / OSL 1024), run as:

```bash
./blis run --scenarios examplescenarios \
  --scenario gpt-oss-120b-h100-fp4-vllm-tp2.yaml \
  --prompt-tokens 8192 --prompt-tokens-min 8192 --prompt-tokens-max 8192 --prompt-tokens-stdev 0 \
  --output-tokens 1024 --output-tokens-min 1024 --output-tokens-max 1024 --output-tokens-stdev 0 \
  --rate 10 --num-requests 100
```

## Notes

The `--rate`/`--num-requests` in the quickstart is a synthetic open-loop workload, not a
benchmark reproduction. For a deployment authored from a recipe, settings BLIS does not
model are dropped and noted in the file header. Absolute latencies for deployments outside the kernel's
scored set are estimates; see the design (https://inference-sim.github.io/blis-design/).
