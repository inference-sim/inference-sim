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
| `cmd/` | the `blis` command (`run`, `replay`, `estimate`, `front`, `convert`, `schema`, `fields`, `catalog`, ...) and the one site that builds each engine |
| `sim/` | the simulator library: clock, event loop, cluster (`sim/cluster`), workloads (`sim/workload`), the embedded router host (`sim/llmd`), saturation detection |
| `internal/` | repository machinery: `stack` (the `stack.json` record), `repocheck` (layering and path checks), `bytegate` (the byte-identity gate), `substratedata` |
| `substrate/` | `contracts/`, `kernel/` (the cost model), `catalog/`, `registry/`, `ledger/`, `validate/`, `tools/`; its [README](./substrate/README.md) says what each holds |
| `engines/vllm`, `engines/sglang` | the two engine models; see their READMEs |
| `examplescenarios/`, `testdata/` | ready-to-run scenarios; test inputs, the byte-gate goldens |
| `tools/`, `scripts/` | scoring and validation harnesses; CI and delivery scripts |
| `docs/` | [support-matrix.md](./docs/support-matrix.md) (generated, below) and [deferred.md](./docs/deferred.md) |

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
running every cell; never edit either by hand.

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
issue that holds it; [docs/support-matrix.md](./docs/support-matrix.md) lists every model, chip and
serving mode that runs or is refused, and [docs/deferred.md](./docs/deferred.md) lists what M3.2
leaves out on purpose.

The host adopts an SGLang run from the SGLang engine itself: the scenario's model, hardware, parallel widths
and nodes come from the substrate's documents, and the KV page, the batch bounds, the context length and the
stream interval are what the built engine states (`engine.Adopt`, `cmd/host_sglang.go`). No rule of another
engine runs on an SGLang scenario. A prefill/decode pair runs on the default path (inference-sim#2351, delivered in v0.22.0); the prefill-side options it refuses are named in inference-sim#2805.

## Build, test and run

<!-- BEGIN GENERATED from stack.json: toolchain -->
Requires Go 1.27.2, the toolchain substrate/contracts/toolchain names.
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

### `blis estimate`: the same scenario's figures, fast

`blis estimate` takes the same scenario, workload and frame as `blis run`, with the same flags, and writes the same Result document, so it can stand in for `run` where only the headline figures matter, as in a sweep over many candidate configurations:

```bash
./blis estimate --scenarios examplescenarios \
  --scenario deepseek-v4.1-flash-h100-tp8-dspark5.yaml \
  --concurrency 64 --num-requests 640
```

- **What it answers.** It does not step the event loop request by request. It solves the scenario's steady state with a reduced form of each pool (a closed loop of clients, an open loop at a rate, a P/D pair), and prices each step by the engine's own step price, the one `run` uses. It shares `run`'s start-up and plan resolution, so it refuses exactly the inputs `run` refuses, with `run`'s cause.
- **What it states.** Only the headline figures the reduced form determines: mean and tail TTFT, mean and p90 TPOT, interactivity, ITL, step interval, and output, request and per-GPU throughput (`reducedFigures`, `cmd/estimate.go`). Other percentiles, per-request records and per-step series are absent from the Result, not zero.
- **Open gaps.** A regime `run` answers but that has no reduced form yet (think time, sessions, shared prefixes, KV offload, LoRA, priorities, some agentic replays, and the rest listed in `cmd/estimate_gaps.go`) is answered by `run`'s event loop. `estimate` warns on stderr, and the Result's `evaluator.path` names the gap. The open gaps are tracked in inference-sim#2887.
- **How to tell which form answered.** The Result's `evaluator` section names the form, the regime and the path.

### `blis run --check`: the start-up's verdict, without simulating

`blis run --check` and `blis replay --check` take the same flags as the full command. They apply every start-up rule (the scenario load, the catalog resolve, the deployment adoption and lowering, the capacity gates, the engine build and the router) and stop before the first simulated step. Standard output is one JSON document instead of a Result:

```bash
./blis run --check --scenarios examplescenarios \
  --scenario gpt-oss-120b-h100-fp4-vllm-tp2.yaml --num-requests 1000000000
# {"valid":true,"refusals":[],"warnings":["...","skipped rule quantization-known: ..."]}
```

- **refusals** holds the message a full run refuses with, word for word. A start-up stops at its first refusal, so it holds at most one.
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
