# Agent instructions for the vLLM engine

These rules apply to every AI-assisted change under `engines/vllm/`. Human contributors follow the
same rules; they are written here so an agent reads them first. The rules for the whole
repository are in the root `CLAUDE.md`.

## Rules for the whole repository

The substrate, both engines and the simulator are one Go module, so a change that touches more than
one of them is one pull request (design §3.1). In short:

1. **Public artifacts.** Never write internal project, customer or colleague names in a commit,
   code, comment, document, issue or pull request. Refer to private measurements by what they
   are ("internal deployment reports"). Run the name scan before every push.
2. **Data.** What may be committed, and how a derived value cites its source: [X12](https://inference-sim.github.io/blis-design/v11.1.0/blis-target-design.html#s4-proc).
3. **Versions.** Pin dependencies by release tag. The one `replace` in `go.mod` is the llm-d router
   fork (`.github/agent-prompts/llm-d-router-fork.md`).
4. **Tests.** Each behaviour change follows [X13](https://inference-sim.github.io/blis-design/v11.1.0/blis-target-design.html#s4-proc). Mutation-check its test:
   revert the fix, see the test fail, restore, and say so in the commit message.

## This directory

- **One release.** A build models one vLLM release (`Upstream` in `provenance.go`). Every
  statement about vLLM cites `vllm/<path>:<lines>@<commit8>` at that release.
- **Ported files.** A Go file translated from vLLM keeps vLLM's licence and records its source:
  ```go
  // SPDX-License-Identifier: Apache-2.0
  // SPDX-FileCopyrightText: Copyright contributors to the vLLM project
  // Derived from vllm/v1/core/sched/scheduler.py at vLLM v0.35.0+3b3ffc977c2a (3b3ffc977c2acdaebfd3b02ac61ad88584266408).
  ```
  `TestEveryFileStatesItsProvenance` (`architecture_test.go`) enforces it.
- **No clock, no goroutines.** Nothing reads `time.Now`, sleeps or starts a goroutine;
  `TestNoClockNoGoroutines` enforces it.
- **The oracle decides.** Behaviour is checked against vLLM's own classes in CI (`oracle/`).
  The oracle may patch only the GPU, the clock, transports and external services, never a
  decision; every patch is listed in `oracle/mocks.json`, and CI fails on a patch of decision
  code. Never change a golden trace's decisions without a `golden-reviewed: <trace>: <reason>` trailer, and a "Golden changes" section in the pull request body (`oracle/README.md`).
- Tests: `go test ./...`; lint: `golangci-lint run ./...` (v2.14.0); the oracle tiers: the
  `oracle-scenarios`, `oracle-inertness` and `oracle-fuzz` jobs of `.github/workflows/oracle-vllm.yml`, step by step, from a Python with `oracle/requirements.lock` installed
  (`pip install --require-hashes --no-deps -r oracle/requirements-hashed.txt`, Linux x86_64;
  `oracle/README.md` gives each runner's command and the environment variables the Go fuzz
  tests read).
- **Which CI jobs a change runs.** The repository-root `.github/workflows/ci.yml` (one CI for the
  single module; the header of `scripts/ci-changes.sh` gives the path classes); this directory
  holds no workflows.
- **Process checks.** the repository-root `.github/workflows/blis.yml` runs the shared checks;
  `.github/workflows/private-names.yml` is the name scan. The section below and
  `.github/pull_request_template.md` are generated from the invariant registry and the design
  version `design.lock` names (`go run ./substrate/tools/invariants render -design <blis-design checkout>`); the `design` job of `ci.yml` checks them.

<!-- BEGIN GENERATED: design, blis-vllm (go run ./substrate/tools/invariants render -design <blis-design checkout>; do not edit) -->
## The design

This repository follows [BLIS design v11.1.0](https://inference-sim.github.io/blis-design/v11.1.0/blis-target-design.html), the version `design.lock` names ([X31](https://inference-sim.github.io/blis-design/v11.1.0/blis-target-design.html#s4-proc)).
Each rule below applies to a change here and asks something of a person or an agent; each
links to its section of that version. The checks this repository runs for every rule are in
the invariant registry, `substrate/contracts/invariants/`.

### Agent guidance

Follow these on every change you write or review.

- [X20](https://inference-sim.github.io/blis-design/v11.1.0/blis-target-design.html#s4-proc)
- [X24](https://inference-sim.github.io/blis-design/v11.1.0/blis-target-design.html#s4-proc)

### Maintainer practices

A maintainer with write access keeps each one for this repository as a whole and confirms
it when the repository's settings change.

- [ ] [X17](https://inference-sim.github.io/blis-design/v11.1.0/blis-target-design.html#s4-proc)
- [ ] [X20](https://inference-sim.github.io/blis-design/v11.1.0/blis-target-design.html#s4-proc)
- [ ] [X29](https://inference-sim.github.io/blis-design/v11.1.0/blis-target-design.html#s4-proc)
- [ ] [LIF-1](https://inference-sim.github.io/blis-design/v11.1.0/blis-target-design.html#s14-2)
- [ ] [LIF-3](https://inference-sim.github.io/blis-design/v11.1.0/blis-target-design.html#s14-2)

### Review questions

The design asks each question below in the rule's section, numbered in the order it gives
them. When a pull request changes one of the paths listed (`go run ./substrate/tools/invariants
questions -repo <repository> -changed <file>`), the review agent answers it yes or no in a
review comment, with the files and lines that support the answer. No check waits on a
question.

- [X3](https://inference-sim.github.io/blis-design/v11.1.0/blis-target-design.html#s4) question 1. The review agent decides whether it applies, and may mark it with the label `review:X3`.
- [X5](https://inference-sim.github.io/blis-design/v11.1.0/blis-target-design.html#s4) question 1. Paths: `oracle/mocks.json`.
- [X6](https://inference-sim.github.io/blis-design/v11.1.0/blis-target-design.html#s4) question 1. The review agent decides whether it applies, and may mark it with the label `review:X6`.
- [X7](https://inference-sim.github.io/blis-design/v11.1.0/blis-target-design.html#s4) question 1. The review agent decides whether it applies, and may mark it with the label `review:X7`.
- [X9](https://inference-sim.github.io/blis-design/v11.1.0/blis-target-design.html#s4) question 1. Paths: `surface.json`.
- [X26](https://inference-sim.github.io/blis-design/v11.1.0/blis-target-design.html#s4-proc) question 1. The review agent decides whether it applies, and may mark it with the label `review:X26`.
<!-- END GENERATED: design -->
