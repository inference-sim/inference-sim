# Agent instructions for inference-sim

The operating context for an agent working in this repository is in `CLAUDE.md`. The block below is
generated; do not edit it by hand.

<!-- BEGIN GENERATED: design, inference-sim (go run ./substrate/tools/invariants render -design <blis-design checkout>; do not edit) -->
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

- [X2](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s4) question 2. The review agent decides whether it applies, and may mark it with the label `review:X2`.
- [X3](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s4) question 1. The review agent decides whether it applies, and may mark it with the label `review:X3`.
- [X3](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s4) question 2. Paths: `sim/engine_driver*.go`, `sim/instance_state.go`, `sim/request.go`, `sim/event_queue.go`, `sim/engine_records.go`, `sim/dp_modes.go`, `sim/cluster/**`, except `**/*_test.go`.
- [X6](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s4) question 1. The review agent decides whether it applies, and may mark it with the label `review:X6`.
- [X7](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s4) question 1. The review agent decides whether it applies, and may mark it with the label `review:X7`.
- [X26](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s4-proc) question 1. The review agent decides whether it applies, and may mark it with the label `review:X26`.
<!-- END GENERATED: design -->
