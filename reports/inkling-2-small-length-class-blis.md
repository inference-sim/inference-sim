# Inkling-2-Small length-class routing — BLIS run

**Date:** 2026-12-29  
**Branch:** `inkling-length-class-blis`  
**Model:** `inkling-2-small`  
**Scenario:** `examplescenarios/inkling-2-small-b200-tp8-2node-length-class.yaml`  
**Router config:** `examplescenarios/router/length-class.yaml`

## What ran

Two 8-GPU B200 nodes over 400G InfiniBand, running two aggregated TP8 EP
Inkling-2-Small engines: one engine per node. The router labels `instance_0` as
the short class (`llm-d.ai/length-class: short`) and `instance_1` as long. The
`length-class` scorer derives the short/long prompt-token boundary from the
engines' `vllm:request_prompt_tokens` histogram, scraped through
`metrics-data-source`.

Pinned router fork commit:

```text
github.com/itaijj/llm-d-router v0.10.0-rc.1.0.20261229095219-988fed470654
```

`length-class` is an Alpha plugin, so the scenario passes
`--allow-experimental-plugins`.

## Command

```bash
./blis run \
  --scenarios examplescenarios \
  --scenario inkling-2-small-b200-tp8-2node-length-class.yaml \
  --num-instances 2 \
  --rate 15 --num-requests 2000 \
  --prompt-tokens 16000 --prompt-tokens-stdev 12000 \
  --prompt-tokens-min 1024 --prompt-tokens-max 200000 \
  --output-tokens 16 --output-tokens-stdev 8 \
  --output-tokens-min 1 --output-tokens-max 32 \
  --seed 1 --timeout -1 \
  --output /tmp/inkling-length-class-result.json
```

## Result

- Generated: 2000 requests
- Completed: 2000
- Timed out: 0
- Window: 194.74 s
- Output throughput: 164.99 tok/s, 10.31 tok/s/GPU
- Request throughput: 10.27 req/s
- Preemptions: 0

| Metric | Value |
| --- | ---: |
| TTFT mean | 18,333.6 ms |
| TTFT p99 | 59,947.6 ms |
| TPOT mean | 81.6 ms |
| TPOT p99 | 84.9 ms |
| E2E mean | 19,563.0 ms |
| E2E p99 | 61,393.7 ms |

## Routing validation

The run's median prompt length was 15,882 tokens, and both instances served both
length classes as expected during the threshold warm-up and overflow phases.

| Instance | Class label | Requests | Short prompts | Long prompts |
| --- | --- | ---: | ---: | ---: |
| `instance_0` | short | 1005 | 653 | 352 |
| `instance_1` | long | 995 | 347 | 648 |

Using the median prompt length as the split point:

- Short prompts (1000 requests): TTFT mean 14,207 ms, TTFT p99 28,211 ms, E2E mean 15,437 ms.
- Long prompts (1000 requests): TTFT mean 22,460 ms, TTFT p99 61,193 ms, E2E mean 23,689 ms.

The router computed the threshold from engine metrics; both the short and long
classes were present and both instances received traffic. This is a single
routing-validity run, not a performance comparison against an all-long control.

## Code changes used by this run

Router fork (`itaijj/llm-d-router`, branch `blis-length-class`, commit
`988fed4706540f372c680904f9428f9cd4ecbf27`):

- ported `pkg/epp/framework/plugins/scheduling/scorer/lengthclass/` from
  `ronenkat/llm-d-router` branch `length-class-decode` (`793fa55`);
- routed its clock reads and map iteration through the BLIS hosting runtime;
- registered `length-class` as Alpha in `cmd/epp/runner/runner.go`;
- marked `length-class` audited in `pkg/embed/support.go`.

BLIS (`inference-sim`, branch `inkling-length-class-blis`):

- pinned `go.mod` to the `itaijj/llm-d-router` commit above;
- allow-listed `length-class` in `sim/llmd/support.go`;
- published `vllm:request_prompt_tokens` from simulated engines
  (`sim/engine_records.go`, `sim/engine_driver.go`, `sim/llmd/server.go`);
- added per-instance router labels (`router.instance_labels`);
- added the scenario and router config above.

## Limitations

- The scenario omits the production model-server extras not modeled by BLIS:
  KV CPU/P2P tiers, MTP/DSpark, coordinator, Envoy, and DisaggregatedSet
  revision gating.
- `length-class` is an Alpha plugin and requires `--allow-experimental-plugins`.
- The run validates routing behavior, not that length-class isolation improves
  tail latency; that needs a control comparison at higher load.
