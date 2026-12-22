# inference-sim (BLIS, the Blackbox Inference Simulator)

BLIS is a discrete-event simulator of an LLM serving stack: arrivals and workloads, a cluster of
engine instances, the embedded llm-d router (admission, flow control, routing), KV caching and
offload, prefill/decode disaggregation and autoscaling. It is CPU-only and deterministic: the
same seed gives byte-identical results. The design is at
**https://inference-sim.github.io/blis-design/**, and it is the place to read everything not on
this page.

## What this repository is, owns, and never holds

- It **is** the simulator: the clock and event loop, workload generation and trace replay, the
  cluster and its placement, the control loops that run beside the router (autoscaler, LoRA
  placement), metrics, and the `blis` command.
- It **owns** the simulation of the whole stack and the Result document of a run. It drives each
  instance's engine only through the engine interface of `substrate/contracts`, and asks the
  engine for every step.
- It **never holds** an engine's scheduling logic (`engines/`), a price (the latency kernel in
  `substrate/kernel`), a catalog fact or a fitted coefficient (`substrate/catalog`,
  `substrate/registry`), or a router algorithm (the llm-d router fork). `sim/` and `cmd/` have no
  routing, admission or flow-control logic of their own. Nothing is fetched at run time.

## How it connects

This is one Go module, `github.com/inference-sim/inference-sim`. `stack.json` records what this
release pins, and the build selects exactly those versions.

- **Contains** the substrate (`substrate/`: contracts, the cost model, the catalog and the
  coefficient registry), the vLLM engine (`engines/vllm/`) and the SGLang engine
  (`engines/sglang/`). Imports run one way: the substrate, then the engines, then `sim/` and
  `cmd/` (`internal/repocheck` holds the rule).
- **Pins** the llm-d router fork `inference-sim/llm-d-router`, which replaces
  `github.com/llm-d/llm-d-router` at a `-blis.N` tag.
- **Pinned by** blis-config-search and accuracy-dashboard, which pin the inference-sim release
  tag. No other repository pins it.
- **Implements and consumes** the contracts in `substrate/contracts`: the Scenario and Deployment
  documents it reads, the `engine.Engine` interface it drives, the router `embed` contract it
  hosts, and the Result document it writes. Non-test code imports the vLLM engine at one build
  site, `cmd/engine_build.go`, and the SGLang engine at another, `cmd/sglang_engine.go`.

The reference is printed from the data and the code, not written: `blis schema`, `blis fields`,
`blis metrics`, `blis catalog` and `blis router-configs`, with `--help` on
every command, the JSON Schemas and the Go doc comments. `blis schema catalog` prints the
schema of the listing `blis catalog list --json` writes, the document ConfigIQ reads through
AISimulators.

## Layout

| Path | What it holds |
|---|---|
| `cmd/` | the `blis` command (`run`, `replay`, `front`, `convert`, `schema`, `fields`, `catalog`, ...) and the one site that builds each engine |
| `sim/` | the simulator library: clock, event loop, cluster (`sim/cluster`), workloads (`sim/workload`), the embedded router host (`sim/llmd`), saturation detection |
| `internal/` | repository machinery: `stack` (the `stack.json` record), `repocheck` (layering and path checks), `bytegate` (the byte-identity gate), `substratedata` |
| `substrate/` | `contracts/`, `kernel/` (the cost model), `catalog/`, `registry/`, `ledger/`, `validate/`, `tools/`; its [README](./substrate/README.md) says what each holds |
| `engines/vllm`, `engines/sglang` | the two engine models; see their READMEs |
| `examplescenarios/`, `testdata/` | ready-to-run scenarios; test inputs, the byte-gate goldens |
| `tools/`, `scripts/` | scoring and validation harnesses; CI and delivery scripts |
| `docs/` | [support-matrix.md](./docs/support-matrix.md) (generated, below), [deferred.md](./docs/deferred.md) and [external-catalog.md](./docs/external-catalog.md) (models kept outside the core) |

The router fork is the one external module that is substituted: `go.mod` carries a single
`replace` of `github.com/llm-d/llm-d-router` by `github.com/inference-sim/llm-d-router` at the
tag `stack.json` records. `blis version` prints every pin.

## Testing and CI

`go test ./...` runs everything that needs no Python or network; `golangci-lint run ./...`
(v2.14.0) lints. CI (`.github/workflows/ci.yml`) runs the jobs a change needs: `scripts/ci-changes.sh`
maps each changed path to path classes (`core`, `cluster`, `kernel`, `cmd`, `substrate`, `vllm`,
`sglang`, ...) and a path no class names runs everything. A change under `substrate/` runs every
class, one under `engines/vllm` or `engines/sglang` every class but the other engine's and
`substrate`, and a test file or a `testdata/` file only its own class. The substrate's catalog and
registry validators, the cost model's mutation check, and the engines' oracle jobs (each
engine's decisions compared with the upstream project's own classes, GPU mocked) are jobs of the
same workflow; each engine's README gives its commands. `docs/support-matrix.md` is generated:
`go test ./cmd -run ClusterMatrix -update-matrix` rewrites it and `docs/support-matrix.tsv` by
running every cell; never edit either by hand. The TSV lists only the cells that differ from the
default (every refusal, and every cell that runs above tensor-parallel size 1 or the smallest block
size; a P/D pool on an NVL72 tray defaults to the tray's 4 GPUs); the full matrix with its counts is the `support-matrix` artifact of the `contracts-nightly`
workflow.

## Engines

A scenario names its engine kind: `engine: {kind: vllm}` or `engine: {kind: sglang}`, and states no
release (a `version` field is refused as unknown). `stack.json` names the engine commits this build runs,
`blis version` prints them (`--json` for a caller that parses), and every Result records them under
`engine`. Per engine kind, `blis version` reports the engine's own `version`/`commit` — the pair
`stack.json` records and every Result's `engine` record repeats, and the tree its rules were ported
from — beside the release whose engine behaviour the cost model runs
(`kernel_behaviour_version`/`kernel_behaviour_commit`) and the deployment roles the build can run it
in. An engine whose rules encode its own release reports the same pair twice. An SGLang
pool's `engine:` block states SGLang's own `ServerArgs` field names (`mem_fraction_static`,
`chunked_prefill_size`, ...) and a name that is not one is refused naming it; `blis fields` prints each
engine's field list. Two SGLang scenarios run in CI, `testdata/kernel/sglang/glm-5-h200-fp8-sglang-tp8.yaml`
and `deepseek-r1-h200-fp8-sglang-tp8.yaml`. A feature an engine does not model is refused, naming the
issue that holds it; [docs/support-matrix.md](./docs/support-matrix.md) says which models, chips and
serving modes run and why the others are refused, and [docs/deferred.md](./docs/deferred.md) lists what M3.2
leaves out on purpose.

The host adopts an SGLang run from the SGLang engine itself: the scenario's model, hardware, parallel widths
and nodes come from the substrate's documents, and the KV page, the batch bounds, the context length and the
stream interval are what the built engine states (`engine.Adopt`, `cmd/host_sglang.go`). No rule of another
engine runs on an SGLang scenario. A prefill/decode pair runs on the default path (inference-sim#2351, delivered in v0.22.0); the prefill-side options it refuses are named in inference-sim#2805.

## Build, test and run

<!-- BEGIN GENERATED from stack.json: toolchain -->
Requires Go 1.27.4, the toolchain substrate/contracts/toolchain names.
<!-- END GENERATED -->

```bash
git clone https://github.com/inference-sim/inference-sim.git
cd inference-sim
go build -o blis .
go test ./...                      # CI runs the full set; run the packages you touch
./blis run --scenarios examplescenarios \
  --scenario deepseek-v4.1-flash-h100-tp8-dspark5.yaml \
  --rate 10 --num-requests 100
```

Every `blis run` and `blis replay` needs a scenario directory (`--scenarios <dir>`, any directory
of scenario YAMLs; `examplescenarios/` ships ready-to-run ones) and a scenario (`--scenario <file>`
within it). The catalog and the coefficient registry default to the copies embedded from
`substrate/catalog` and `substrate/registry`; `--catalog`/`BLIS_CATALOG` and
`--registry`/`BLIS_REGISTRY` replace them whole (the flag wins). The Result records which data the
run read under `data`.

### Gateway latency

The deployment's `router.environment` can charge a fixed delay per request and a delay
proportional to the full prompt length before the Endpoint Picker sees it. Both settings
are non-negative integers and default to zero.

```yaml
router:
  environment:
    gateway_latency_us: 1700
    gateway_latency_per_1k_tokens_us: 1850
```

With these [example settings](https://github.com/inference-sim/inference-sim/issues/2985),
a 1,500-token prompt adds 1,700 + 1.5 × 1,850 = 4,475 µs. BLIS rounds the total to the
nearest microsecond, with a minimum of 1 µs for a positive delay. Each turn includes
the prompt tokens shared with earlier turns. A trace records both settings for replay.

### Check inputs without simulating with `blis run --check` and `blis replay --check`

`blis run --check` and `blis replay --check` take the same flags as the full command. They apply every start-up rule (the scenario load, the catalog resolve, the deployment adoption and lowering, the capacity gates, the engine build and the router) and stop before the first simulated step.

Both commands check that `--output` and `--trace-output` are writable without creating or truncating the requested files. `blis run --check` also reports sampler errors on the first request, a warm-up that covers the request cap and invalid `--fitness-weights`. With only a time limit, the full run must count the requests to tell whether any remain after warm-up.

Each check prints one JSON document to standard output.

```bash
./blis run --check --scenarios examplescenarios \
  --scenario gpt-oss-120b-h100-fp4-vllm-tp2.yaml --num-requests 1000000000
# {"valid":true,"refusals":[],"warnings":["...","skipped rule quantization-known: ..."]}
```

- **refusals** holds the message a full run refuses with, word for word. The check stops at the first refusal.
- **warnings** holds each warning the start-up logs, the skipped-rule findings among them, whatever `--log` says.
- **Exit status** follows `blis schema validate`: 0 valid, 1 refused, 2 could not run: a usage error (an unknown flag, `--replications`, an invalid `--log`, no `--scenario`, no workload source or two) or a file that cannot be read.
- **Not seen**: rules that act only while the run runs, such as an SGLang prefill/decode request the engine drops as unservable, or an instance the autoscaler adds later.

Every Result carries each opened pool's memory under `reports.kernel.<role>.memory`: the device,
the engine whose sizing it states, the memory the pool may use (`budget_bytes`), the kernel's
request-independent occupancy decomposed, and the KV pool the remainder was cut into (the block
size, bytes a block, `num_gpu_blocks`, the usable `kv_blocks` of one data-parallel rank,
`data_parallel` and the instance's `aggregate_blocks`). The terms are the engine's sizing, not a
second derivation: `kv_pool_bytes` is the memory the engine's rules left for KV, and `slack_bytes`
is the part of the budget neither an occupancy term nor the KV pool claims. vLLM charges every
admitted term to the budget, so it leaves no slack; SGLang subtracts the weights and a flat
memory-fraction slack instead, and states what that leaves. The block size and byte figures are
the ones the run admits against, and `per_replica` holds the same figures summed over the GPUs of
one replica. The block is a component report, not a typed part of the Result schema: `blis schema
result` does not describe its fields yet, and its shape is unstable until SUB-19 types it in
`substrate/contracts/spec/result` (inference-sim/inference-sim#2761).

To see how much prompt computation each KV tier saved, read
`reports.engine.cluster.prompt_tokens_cached_by_source`. It counts tokens from `device` (GPU),
`host` (CPU), `disk` (including the file-system tier), `p2p` (a peer) and
`external_unspecified` (a connector that supplied no source). Each `<source>_tier_hit_rate`
divides that count by all prompt tokens queried on first admission, excluding warm-up and
repeat lookups after preemption. With no queries the rates are zero. `cache_hit_rate` is the
device rate. `cpu_tier_hit_rate` now counts only host hits. For a CPU plus file-system run,
add `host_tier_hit_rate` and `disk_tier_hit_rate` to recover the former combined rate.

In a disaggregated run, `breakdowns.pd.cpu_tier_hit_rate_prefill` and
`breakdowns.pd.cpu_tier_hit_rate_decode` count only host hits, even when a peer transfer
passes through host memory. Each divides by that pool's prompt tokens queried over the
whole run, including warm-up. A pool with no queries omits the field. The cluster's
`p2p_tier_hit_rate` covers measured lookups across both pools.

On a request with hits, `cached_tokens_by_source.device` equals `cached_local_tokens` and
the other four counts sum to `cached_external_tokens`. A disaggregated request's row uses
its prefill lookup. In the server series, `prompt_tokens_external_kv_transfer_by_source`
splits each engine's `prompt_tokens_external_kv_transfer` into those four sources.
NIXL pulls count as `p2p` transfers. A remote prefill adds no second lookup at decode.
The transfer counts in the bin of the first output token, which can follow the lookup by
several steps. A request that never emits a token contributes no transfer to the series.

For online scaling, each Ready or Draining vLLM pod publishes cumulative token counts
to control-loop plugins, including warm-up. The simulated model server exposes the same
counts to the router. SGLang pods omit these vLLM counters. A plugin can measure prefill
work from the change in `prompt_tokens_local_compute_total` between two samples of the
same pod.

| Model server counter | Control-loop metric |
|---|---|
| `vllm:prefix_cache_queries_total` | `prefix_cache_queries_total` |
| `vllm:prefix_cache_hits_total` | `prefix_cache_hits_total` |
| `vllm:prompt_tokens_by_source_total{source="…"}` | `prompt_tokens_<source>_total` for `local_compute`, `local_cache_hit` and `external_kv_transfer` |
| `vllm:prompt_tokens_cached_total` | `prompt_tokens_cached_total` |
| `vllm:prompt_tokens_cached_by_source_total{source="…"}` | `prompt_tokens_cached_<source>_total` for the five KV sources above |

Prefix queries, local hits and cached counts by source advance when the admission step
ends. Prompt counts by source and the cached total advance with the first output token.
For a local prefix hit rate over a window, divide the increase in hits by the increase
in queries when the latter is positive.

To read a catalog of your own:

<!-- BEGIN GENERATED from stack.json: data-checkout -->
```bash
export BLIS_CATALOG=$PWD/substrate/catalog   # optional: replaces the embedded catalog (or pass --catalog)
```
<!-- END GENERATED -->

Contributing: [CONTRIBUTING.md](./CONTRIBUTING.md) holds the engineering standards and the pull
request workflow; [CLAUDE.md](./CLAUDE.md) is the operating context for agents.

## Citation

If you use BLIS in your research, please cite our paper, published in Proc. ACM Meas.
Anal. Comput. Syst. (to appear at ACM SIGMETRICS): [doi.org/10.1145/3857382](https://doi.org/10.1145/3857382).

```bibtex
@article{guhathakurta2026blis,
  title     = {Simulate Before You Scale: High-Fidelity LLM Inference Planning Without GPUs},
  author    = {Guhathakurta, Dipanwita and Toslali, Mert and Parthasarathy, Srinivasan and Chen, Jing and Kalantar, Michael and Masluk, Nicholas A. and Ramani, Vishakha and Tantawi, Asser and Oliveira, Fabio},
  journal   = {Proc. ACM Meas. Anal. Comput. Syst.},
  publisher = {Association for Computing Machinery},
  year      = {2026},
  doi       = {10.1145/3857382},
  url       = {https://doi.org/10.1145/3857382}
}
```

## License

Apache License, Version 2.0. See [LICENSE](./LICENSE).
