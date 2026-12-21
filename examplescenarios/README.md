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
estimate and is used unchanged. If omitted, BLIS uses the same KV block calculation as
other vLLM scenarios, but estimates the byte budget from driver-visible B60 memory,
`gpu_memory_utilization` (default 0.92), model weights, and batch-dependent startup
overheads calibrated on vLLM 0.35.0+xpu at TP1/2/4. XPU does not support extensible KV cache.
The estimate is not a guarantee of native startup, especially near a context-fit boundary
or outside calibration.

The 64-token blocks, up to 16 requests and 2048 tokens per step, and up to 9216 context tokens
describe the original B60 calibration settings, not simulator limits. Other settings remain
subject to normal vLLM startup and KV capacity checks; native backend compatibility and
prediction accuracy outside the validated settings are not established. TP2 uses the four-rank
XCCL calibration as an approximation.
P/D disaggregation and KV offload are not supported on B60.

To reproduce a native vLLM/XPU deployment's capacity, match its model revision, TP,
block size, batch limits, and context length. Set `kv_cache_memory_bytes` in the
deployment pool's `engine` block to the smallest exact KV budget reported across
the native TP ranks, not a rounded GiB value. Validate the scenario with `blis run --check`.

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
