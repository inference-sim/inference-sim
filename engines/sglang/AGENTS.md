# Agent instructions for the SGLang engine

These rules apply to every AI-assisted change under `engines/sglang/`. Human contributors follow the
same rules; they are written here so an agent reads them first. The rules for the whole
repository are in the root `CLAUDE.md`.

## Rules for the whole repository

The substrate, both engines and the simulator are one Go module, so a change that touches more than
one of them is one pull request (design §3.1). In short:

1. **Public artifacts.** Never write internal project, customer or colleague names in a commit,
   code, comment, document, issue or pull request. Refer to private measurements by what they
   are ("internal deployment reports"). Run the name scan before every push.
2. **Data.** What may be committed, and how a derived value cites its source: [X12](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s4-proc).
3. **Versions.** Pin dependencies by release tag. The one `replace` in `go.mod` is the llm-d router
   fork (`.github/agent-prompts/llm-d-router-fork.md`).
4. **Tests.** Each behaviour change follows [X13](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s4-proc). Mutation-check its test:
   revert the fix, see the test fail, restore, and say so in the commit message.

## This directory

- **One release.** A build models one SGLang release (`Upstream` in `provenance.go`, the
  `harness.Upstream` type of `substrate/contracts/harness`). Every statement about SGLang
  cites `python/sglang/<path>:<lines>@<commit8>` at that release. An upgrade moves to a tag or a
  commit, after checking that the target is not older than the pin: a release tag sits on SGLang's
  release branch and need not descend from the pin (`.claude/skills/blis-sglang-upgrade/SKILL.md`).
- **Nothing from the vLLM engine.** Shared machinery comes from `substrate/contracts/harness`
  (design §5); `imports_test.go` fails on an import of `engines/vllm`, or of `substrate` outside
  `contracts/`.
- **Ported files.** A Go file translated from SGLang keeps SGLang's licence and records its source:
  ```go
  // SPDX-License-Identifier: Apache-2.0
  // SPDX-FileCopyrightText: Copyright 2023-2024 SGLang Team
  // Derived from python/sglang/srt/managers/scheduler.py at SGLang v0.5.23 (297e54fd105e974cdf401e5b4d20253a22c16f90).
  ```
  Any other Go file starts with `// Original to blis-sglang.`
  `TestEveryFileStatesItsProvenance` (`architecture_test.go`) enforces it ([SGL-2](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s5-2)).
- **No clock, no goroutines.** Nothing reads `time.Now`, sleeps or starts a goroutine;
  `TestNoClockNoGoroutines` enforces it ([X6](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s4)).
- **Shared files are generated.** `.golangci.yml` and `oracle/{check_lock,check_mocks,check_goldens,hf_fetch}.py` are
  copies of `substrate/contracts/harness`. Never edit them; regenerate, from the repository root,
  with `go run ./substrate/contracts/harness/cmd/harnessfiles`.
  `TestHarnessCopiesAreCurrent` fails when one differs. `oracle/harness.json` is this
  repository's configuration of the oracle checks. Its `upstream_names` are matched by function
  name alone, whatever class or module defines the function. Its `decision_prefixes`, with
  `oracle/modules.json`, must classify every sglang module the scheduler's files import;
  `oracle/check_modules.py` fails on one that is not.
- **The oracle decides.** Behaviour is checked against SGLang's own classes (`oracle/`). The
  oracle may replace only the GPU, the clock, transports, the environment, the platform and
  outside services, never a decision; every replacement is listed in `oracle/mocks.json`, and
  `oracle/check_mocks.py` fails on one that is not, on one under a decision module, and on a copy
  of upstream code that is not declared as a transcription ([FID-1](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s7-7), [FID-8](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s7-7)). Never change a golden
  trace's decisions without a `golden-reviewed: <trace>: <reason>` trailer ([FID-3](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s7-7)).
- **Surface list.** `surface.json` lists every feature the pinned SGLang can select, read from its
  registration and selection code by `engines/sglang/tools/surface/gen_surface.py` ([X9](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s4), [SGL-4](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s5-2), [SGL-6](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s5-2)). Never edit
  it by hand: change a status in `engines/sglang/tools/surface/status.json` and regenerate with
  `python3 -I tools/surface/gen_surface.py <sglang-source> tools/surface/status.json > surface.json`.
  A refused item cites an open inference-sim issue ([X28](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s4-proc)); a framework is modelled only with recorded
  and direct traces at its interface ([FID-5](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s7-7)).
  The list also records the particulars of Table DC at the modelled commit: the settings of
  `gen_surface.py`'s `SETTINGS`, the P/D allocation policy, the tree cores (the Rust core is the
  default; the oracle's divergences are `tree_core_divergence` items), the scheduler loops and
  overlap conditions, the memory budget, the KV-event hashing, the NIXL plugins and the drafter
  architectures. Add one by adding it to the generator, never to `surface.json`.
- Tests: `go test ./...`; lint: `golangci-lint run ./...` (v2.14.0).
- **Process checks.** the repository-root `.github/workflows/blis.yml` runs the shared checks;
  `.github/workflows/private-names.yml` is the name scan. The section below and
  `.github/pull_request_template.md` are generated from the invariant registry and the design
  version `design.lock` names (`go run ./substrate/tools/invariants render -design <blis-design checkout>`); the `design` job of `ci.yml` checks them.

<!-- BEGIN GENERATED: design, blis-sglang (go run ./substrate/tools/invariants render -design <blis-design checkout>; do not edit) -->
## The design

This repository follows [BLIS design v11.2.0](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html), the version `design.lock` names ([X31](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s4-proc)).
Each rule below applies to a change here and asks something of a person or an agent; each
links to its section of that version. The checks this repository runs for every rule are in
the invariant registry, `substrate/contracts/invariants/`.

### Agent guidance

Follow these on every change you write or review.

- [X20](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s4-proc)
- [X24](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s4-proc)

### Maintainer practices

A maintainer with write access keeps each one for this repository as a whole and confirms
it when the repository's settings change.

- [ ] [X17](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s4-proc)
- [ ] [X20](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s4-proc)
- [ ] [X29](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s4-proc)
- [ ] [LIF-1](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s14-2)
- [ ] [LIF-3](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s14-2)

### Review questions

The design asks each question below in the rule's section, numbered in the order it gives
them. When a pull request changes one of the paths listed (`go run ./substrate/tools/invariants
questions -repo <repository> -changed <file>`), the review agent answers it yes or no in a
review comment, with the files and lines that support the answer. No check waits on a
question.

- [X3](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s4) question 1. The review agent decides whether it applies, and may mark it with the label `review:X3`.
- [X5](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s4) question 1. Paths: `oracle/mocks.json`.
- [X6](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s4) question 1. The review agent decides whether it applies, and may mark it with the label `review:X6`.
- [X7](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s4) question 1. The review agent decides whether it applies, and may mark it with the label `review:X7`.
- [X9](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s4) question 1. Paths: `surface.json`.
- [X26](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s4-proc) question 1. The review agent decides whether it applies, and may mark it with the label `review:X26`.
<!-- END GENERATED: design -->
