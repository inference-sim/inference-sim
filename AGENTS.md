# Agent instructions for inference-sim

The operating context for an agent working in this repository is in `CLAUDE.md`. The block below is
generated; do not edit it by hand.

<!-- BEGIN GENERATED: design, inference-sim (go run ./substrate/tools/invariants render -design <blis-design checkout>; do not edit) -->
## The design

This repository follows [BLIS design v9.0.0](https://inference-sim.github.io/blis-design/v9.0.0/blis-target-design.html), the version `design.lock` names (X31).
Each rule below applies to a change here and is not decided by a check; each links to its
section of that version. The checks this repository runs for every rule are in the invariant
registry, `substrate/contracts/invariants/`.

### Agent guidance

Follow these on every change you write or review.

- [X24](https://inference-sim.github.io/blis-design/v9.0.0/blis-target-design.html#s4-proc)

### Maintainer practices

A maintainer with write access keeps each one for this repository as a whole and confirms
it when the repository's settings change.

- [ ] [X17](https://inference-sim.github.io/blis-design/v9.0.0/blis-target-design.html#s4-proc)
- [ ] [X20](https://inference-sim.github.io/blis-design/v9.0.0/blis-target-design.html#s4-proc)
- [ ] [X29](https://inference-sim.github.io/blis-design/v9.0.0/blis-target-design.html#s4-proc)
- [ ] [LIF-1](https://inference-sim.github.io/blis-design/v9.0.0/blis-target-design.html#s14-2)
- [ ] [LIF-3](https://inference-sim.github.io/blis-design/v9.0.0/blis-target-design.html#s14-2)

### Review questions

The registry gives each rule below a review question (`go run ./substrate/tools/invariants
questions`). When a pull request changes one of the paths listed, the review agent answers it
yes or no in a review comment, with the files and lines that support the answer. No check
waits on a question.

- [X2](https://inference-sim.github.io/blis-design/v9.0.0/blis-target-design.html#s4) The review agent decides whether it applies, and may mark it with the label `review:X2`.
- [X3](https://inference-sim.github.io/blis-design/v9.0.0/blis-target-design.html#s4) The review agent decides whether it applies, and may mark it with the label `review:X3`.
- [X3](https://inference-sim.github.io/blis-design/v9.0.0/blis-target-design.html#s4) Paths: `sim/engine_driver*.go`, `sim/instance_state.go`, `sim/request.go`, `sim/event_queue.go`, `sim/engine_records.go`, `sim/dp_modes.go`, `sim/cluster/**`, except `**/*_test.go`.
- [X6](https://inference-sim.github.io/blis-design/v9.0.0/blis-target-design.html#s4) The review agent decides whether it applies, and may mark it with the label `review:X6`.
- [X7](https://inference-sim.github.io/blis-design/v9.0.0/blis-target-design.html#s4) The review agent decides whether it applies, and may mark it with the label `review:X7`.
- [X26](https://inference-sim.github.io/blis-design/v9.0.0/blis-target-design.html#s4-proc) The review agent decides whether it applies, and may mark it with the label `review:X26`.
<!-- END GENERATED: design -->
