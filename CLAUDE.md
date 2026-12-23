# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

> **Charter — read before adding anything here.** CLAUDE.md is agent *operating context*, not a
> changelog. It is loaded into every session, so it stays small. Per-PR rationale, "behavior
> change" notes, migration tables, and byte-identity evidence go in the **commit body** and the
> design (the version `design.lock` names, linked at the top of `AGENTS.md`) — never here. Add to CLAUDE.md only a durable fact an agent needs
> *every* session that has no more-authoritative home; when a fact has a canonical doc, CLAUDE.md
> carries a **pointer, not a copy**. A CI job enforces a size ceiling on this file.

## Project Overview

BLIS (Blackbox Inference Simulator) is a discrete-event simulator for LLM inference serving systems. It models multi-instance clusters with configurable admission control, request routing, KV-cache dynamics (including tiered GPU+CPU offloading), scheduling policies, and token generation. Every step time and memory figure is priced by the cost model in `substrate/kernel/` (the only latency backend; adapter `engines/vllm/core/kernelmodel`).

This repo holds no vLLM code: it keeps the clock, event loop, cluster, router, workloads and reports, and drives every engine through the `Engine` interface of `substrate/contracts/engine` (`sim.EngineDriver`, `sim/engine_driver.go`). This is one Go module, `github.com/inference-sim/inference-sim`, with the substrate in `substrate/`, the vLLM engine in `engines/vllm/` and the SGLang engine in `engines/sglang/`. Non-test code under `sim/` and `cmd/` imports the vLLM engine at one build site, `cmd/engine_build.go`, and the SGLang engine at `cmd/sglang_engine.go` alone; imports run one way, substrate ← engines ← `sim/`, `cmd/` (`internal/repocheck`). The router fork is the one other pinned module; the exact versions are in `stack.json`. Every scenario states `engine: {kind: vllm}` or `{kind: sglang}` (no default, no version: the build runs the commits `stack.json` names).

The simulator is CPU-only, deterministic, and designed for capacity planning, policy optimization research, and performance prediction across deployments without requiring real GPUs.

## Catalog and deployment rules (mandatory)

Every `blis run` / `blis replay` obeys these; see README.md and `blis --help` for detail.

1. **The data in use.** A run reads the catalog and registry embedded from `substrate/catalog` and `substrate/registry`; no flag or env var is needed, and nothing is fetched. `--catalog <dir>` (or `BLIS_CATALOG`) and `--registry <dir>` (or `BLIS_REGISTRY`) name a directory with the layout of `substrate/catalog/` or `substrate/registry/` that replaces that embedded copy whole; the flag wins, announced on stderr. `--catalog-overlay`/`--registry-overlay` add entries by identity (the run opens its data once, overlays included, and every engine reads that Data). The Result records the data under `data`. To use a checkout (`README.md` is canonical):

<!-- BEGIN GENERATED from stack.json: data-checkout -->
```bash
export BLIS_CATALOG=$PWD/substrate/catalog   # optional: replaces the embedded catalog (or pass --catalog)
```
<!-- END GENERATED -->
2. **A model runs iff it is in the catalog.** It is resolved from its derived graph, `<catalog>/models/<short-name>/graph.yaml`, never from `config.json`; an absent entry is refused naming that path (NS-6). No run-time HuggingFace fetch; no command creates or modifies a catalog file. Add a model by adding its catalog entry to `substrate/catalog/`.
3. **A scenario is required** on both `run` and `replay`: `--scenario <file> --scenarios <dir>`. The scenario (a `substrate/contracts` Scenario + Deployment YAML) fixes model, hardware, parallelism and engine settings; there are no `--model`/`--hardware`/`--tp` flags. Pinned releases: `stack.json` (README.md prints them).
4. **Named workload presets** come from `<catalog>/workloads/<name>.yaml` — used by `run --workload` and `convert preset --name` (both read the catalog in use).
5. **Every input is a field of exactly one of three documents** ([SIM-19](https://inference-sim.github.io/blis-design/v11.1.0/blis-target-design.html#s5-4)): the scenario states what serves, the workload what arrives, and the frame document (`--frame <file>`, `cmd/frame_document.go`, §8.6) how the run is measured: the seed, stop rule, warm-up, replications and metric definitions. A field stated in another document, or twice, is refused naming the document it belongs in; the command line names documents and controls only the process. The Result records the frame document (`input.frame_document`) and every resolved input with its source (`input.resolved`, [SIM-20](https://inference-sim.github.io/blis-design/v11.1.0/blis-target-design.html#s5-4)); `--from-result <Result>` takes a run's documents out of its Result whole.

## Build and Run Commands

One canonical form per command. `--help` and the guides carry the full flag surface — by home:

- routing, admission, flow control: the embedded llm-d router (the scenario's `router:` block) → the design; the router fork → `.github/agent-prompts/llm-d-router-fork.md`
- the latency kernel, scenarios, P/D, DP/EP, speculative decoding → the design; `blis schema` and `blis fields` print the scenario reference
- KV-offload (the scenario's `offload` block) → the design and `blis schema`
- `replay`, trace header modes, closed-loop/corpus sessions → the design; `blis replay --help`
- workloads & `convert` → `blis convert --help` and the design
- saturation detectors → `.github/agent-prompts/saturation-analyzer-extension.md`

```bash
# Build (a package build stamps the commit into every Result's revisions)
go build -o blis .

# Run. Scenario required; catalog and registry default to the embedded copies.
./blis run --scenario llama-3.1-70b-instruct-h200-fp8-vllm-tp4.yaml \
  --scenarios testdata/kernel/aisimulate --rate 10 --num-requests 100

# Run and export the workload as a TraceV2 (prefix auto-appends .yaml/.csv)
./blis run --scenario <file> --scenarios <dir> --trace-output traces/run1

# Replay a captured TraceV2 through the DES (identical flags reproduce run metrics — INV-13)
./blis replay --trace-header t.yaml --trace-data d.csv --scenario <file> --scenarios <dir>

# Convert a workload/agentic trace to a TraceV2 (preset | servegen | inference-perf | otel | weka)
./blis convert preset --name chatbot --rate 10 --num-requests 100

# Rank candidates: Pareto fronts, pair probabilities, certified pairs (docs/workflows.md, Part 1)
./blis front results/*.json --all-pairs
./blis front fit --measured <dir> --simulated <dir> --roles roles.json --out <dir>   # refit on measured runs
```

## Testing

```bash
go test ./...                      # all tests
go test ./sim/...                  # a package tree
go test ./sim/cluster/ -run TestInstance_GoldenDataset # a single test
go test -cover ./...               # with coverage
golangci-lint run ./...            # lint (v2.14.0); run before pushing
```

## Development Guidelines

### Design Principles

BLIS follows a layered design-document hierarchy (read the design guidelines first when designing anything new):

- **Design guidelines** (`.github/agent-prompts/templates/design-guidelines.md`): target architecture, DES foundations, module contracts, extension framework.
- **Design docs** (per-feature): behavioral specs — what modules do and why, never how.
- **RFC** (multi-PR features): tracking issue with holes/surfaces/contracts (`.github/agent-prompts/rfc.md`), split into sub-issues.
- **Implementation plans** (single PR): behavioral contracts + TDD tasks — follow `.github/agent-prompts/pr-workflow.md`.

**Module architecture:** a domain-agnostic simulation kernel (event queue, clock, RNG, statistics) plus domain-specific modules (router, scheduler, KV cache manager, latency model, autoscaler, batch formation). Each module has a six-aspect behavioral contract; see design guidelines §4–§5 for the module map and the four extension recipes.

### BDD/TDD, PR Workflow, Standards — pointers (canonical sources)

- **BDD/TDD:** write behavioral contracts first, tests before code, table-driven tests, test laws not just values, and prefer tests that survive a rewrite. Canonical: `.github/agent-prompts/standards/principles.md` (BDD/TDD section).
- **PR workflow:** follow `.github/agent-prompts/pr-workflow.md` (worktree → source audit → plan → review → implement → self-audit → commit). Before approving a plan, validate it: task dependencies are startable, all template sections present, the executive summary is clear to a newcomer, and no task is under-specified. An RFC (`.github/agent-prompts/rfc.md`) precedes implementation for changes that introduce/modify module boundaries; smaller changes go straight to the PR workflow.
- **Code review:** check antipattern rules R1–R23 — `.github/agent-prompts/standards/rules.md`. Watch R8–R10 (exported mutable maps, YAML pointer types, strict config parsing). Always run `go test ./...` and lint after fixes.
- **Engineering principles** (`.github/agent-prompts/standards/principles.md`): `sim/` is a library (never terminates); dependency direction `cmd/ → sim/cluster/ → sim/`; single-method interfaces with factory validation; config grouped by module (R16); canonical constructors in one place (R4); **stdout = one `Result` document (#1871), stderr = diagnostics**; CLI errors → `logrus.Fatalf`, library → `error`/`panic`, never a silent `continue` (R1).

### Key Invariants

Full registry (19 core invariants INV-1…INV-19 plus INV-A, the LoRA/PD/pool families, and NS-6), with verification strategies: **`.github/agent-prompts/standards/invariants.md`** — the canonical source; every `INV-*` cited in `sim/`/`cmd/` resolves there. The ones you touch most:

- **INV-1 Request conservation** — injected == completed + all still-in-flight/dropped/rejected terms at end (ten-term cluster form; five-term single-instance form).
- **INV-6 Determinism** — same resolved input at the same revisions ⇒ byte-identical `Result` (stdout) outside `runtime`; wall-clock timing goes to stderr.
- **INV-13 Run/Replay parity** — a trace exported by `run` and replayed with identical flags (including `--horizon`) yields equal `metrics`, `requests` and `breakdowns`; unsupported replay features `logrus.Fatalf` at startup.
- **NS-6 Catalog is authoritative and read-only** — see *Catalog and deployment rules* above; binds the CLI only.

### Notable subsystems (pointers)

Every cluster run routes with the real llm-d router (EPP) embedded in-process (`sim/llmd`); BLIS has no routing/admission/flow-control logic of its own: the design. LoRA control plane, MoE data-parallel placement + expert parallelism, speculative decoding/MTP, tiered KV-offload, and per-detector saturation live in the design and the code (and `git log` for history). Extension recipes for schedulers, KV tiers, trace records, and metrics: `.github/agent-prompts/extension-recipes.md`.

### Code Style

- Composition over inheritance (e.g. `InstanceSimulator` wraps a `sim.EngineDriver`).
- Timestamp-based event ordering via min-heap; the cluster queue uses `(time, class, sender, sender's count)` ([DEV-2](https://inference-sim.github.io/blis-design/v11.1.0/blis-target-design.html#s8-10), `sim/cluster/cluster_event.go`), each instance's queue `(timestamp, priority, seqID)`; cluster ties broken by lowest instance index.
- Every random draw comes from a named stream, `sim.NewStream` ([DEV-6](https://inference-sim.github.io/blis-design/v11.1.0/blis-target-design.html#s8-10)).

### CI/CD

GitHub Actions run on all PRs to main:

- `.github/workflows/ci.yml` — build (`go build ./...`), lint (`golangci-lint`, v2.14.0), tests, the substrate and engine checks, and a CLAUDE.md size-ceiling check. `scripts/ci-changes.sh` maps changed paths to the jobs a change runs; a path it does not classify runs everything.

## Cross-Repository Changes (BLIS repositories)

A change that also touches the llm-d router fork is one review set, released bottom-up (substrate and engines are directories of this repository); this repo's steps: `.github/agent-prompts/cross-repo-changes.md`. Rules an agent must follow: never write internal project, customer or colleague names in public artifacts (run the name scan before a push); never commit third-party data, and give derived values their source URL plus commit or sha256; pin dependencies by release tag or exact pushed head, never a `go.mod` `replace` (sole exception: the llm-d router fork, see `.github/agent-prompts/llm-d-router-fork.md`), and push the router fork -> inference-sim; compare the same quantity on the same points, with gates declared before the data and held-out evidence from a script; mutation-check every behaviour-change test; use the shared tooling (the substrate's validators, push gate, `git merge-tree --write-tree origin/main HEAD`).

## Agent Behavioral Instructions

The following are for Claude Code and other AI assistants. Human contributors can skip this section.

### GitHub Action: PR Reviews

When triggered via `@claude /blis-pr-review` on a PR, follow the blis-pr-review skill exactly. For all other triggers (questions, debugging, etc.), respond normally without creating a PR unless explicitly asked.

The `/blis-pr-review` path runs with a **read-only** token (`contents: read`, #1697): it can post the review comment but cannot push. Report findings — do not fix them, and do not attempt a commit or push (it fails with 403). Every other `@claude` trigger keeps `contents: write`. See `.github/agent-prompts/standards/agent-trust.md`.

### Context Management

When running multi-agent PR reviews, keep individual agent scopes narrow and summarize concisely. Never synthesize all parallel agent outputs into one massive prompt. If hitting context limits, deliver incremental per-agent summaries rather than a consolidated report.

### Task Agent Guidelines

1) Do NOT poll repeatedly — check at reasonable intervals (every 30–60s, not continuously). 2) If a sub-agent goes idle or fails, fall back to doing the work directly rather than retrying indefinitely. 3) Keep sub-agent scopes focused to avoid context overflow.

### Issue Filing

<!-- Keep in sync with .github/ISSUE_TEMPLATE/ — update when templates change -->

Pick the template that matches your situation, reproduce its structure, and apply its front-matter labels (every issue needs at least one label):

1. Bug or wrong simulation result → `Bug report` (`.github/ISSUE_TEMPLATE/bug_report.md`)
2. Porting a feature from an external repo (llmd, gaie, vllm, sglang) → `Cross-repo feature` (`cross_repo_feature.md`) — requires source permalinks
3. New BLIS-native capability → `Feature request` (`feature_request.md`)
4. Hypothesis or experiment → `Hypothesis Proposal` (`hypothesis.md`)
5. Antipattern / hardening / refactoring → `Hardening / refactoring` (`custom.md`)

## Latency Estimation

The cost model (`substrate/kernel/`, adapter `engines/vllm/core/kernelmodel`) is the only backend: it prices step time, KV/fixed memory, P/D transfer, offload tier transfer and host overheads; coefficients come from `substrate/registry/`. There is no `--latency-model` flag.

## Post-Hoc Saturation Detection

Analyzes completed runs (distinct from the real-time flow-control detector). Package `sim/saturation/`: one steady-state detector ([DEV-10](https://inference-sim.github.io/blis-design/v11.1.0/blis-target-design.html#s8-10)), `settle`, classifying the measured window SETTLED, OVERLOADED or INCOMPLETE from the trend of the backlog; the earlier roster (composite, threshold, backlog-drift, peak-rate) is gone. CLI (on `run` and `replay`): `--detectors settle`, `--saturation-report <path>` (writes the verdict). Statistic and measured false-alarm rate and power: `.github/agent-prompts/saturation-analyzer-extension.md`.

## File Organization

The layout table is in `README.md`; per-directory rules are in `substrate/AGENTS.md`, `engines/vllm/AGENTS.md` and `engines/sglang/AGENTS.md`.

## Key Data Flow

Request pipeline: Arrival → Admission → Routing → WaitQueue → Batch Formation → Step Execution → Completion. Admission and Routing apply in cluster mode only; single-instance skips to WaitQueue.

## Project Governance Documents

### Standards (what rules apply)

- `.github/agent-prompts/standards/rules.md` — 23 antipattern rules (R1–R23), each with evidence and enforcement.
- `.github/agent-prompts/standards/invariants.md` — the invariant registry (see *Key Invariants* above).
- `.github/agent-prompts/standards/principles.md` — engineering principles; also the source-of-truth map for where each fact is canonical.
- `.github/agent-prompts/standards/agent-trust.md` — agent trust boundaries (Trusted / Verify-after / Never-trust).

### Process (how to do each activity)

- `.github/agent-prompts/pr-workflow.md` — end-to-end PR workflow. **Step 1.5:** the source document is the issue body **plus** the design refinements in its comment thread; `scripts/deliver-issue-refinements.sh <issue>` prints the comments that carry authority (author holds `admin`/`write`/`maintain`; a refinement overrides the body; later refinements win; target branch / `Depends on:` stay body-only).
- `.github/agent-prompts/issue-comment-authority.md` — decision record for that rule.
- `.github/agent-prompts/automated-delivery.md` — the L1 `/approve-issue-for-pr-delivery` loop.
- `.github/agent-prompts/rfc.md`, `.github/agent-prompts/templates/rfc-to-plan.md` — RFC template and turning an agreed RFC into sub-issues.

### Templates & Plans

- `.github/agent-prompts/templates/design-guidelines.md` — start here when designing anything new.
- Active plans: a local plans directory, gitignored. Archived design docs are gone.

## Active Technologies

- Go, at the toolchain `stack.json` names, with `gopkg.in/yaml.v3` (strict parsing), `gonum` (stats), `cobra`, `logrus`.
- In-memory node/GPU inventory maps; no external storage.

## Change History

See `git log --oneline main` for the definitive commit history. Durable cross-cutting facts live in the standards docs and topic guides (admission, routing, scheduling, replay, workloads, latency models, KV offload, saturation, configuration reference).
