# Agent instructions for substrate

These rules apply to every change under `substrate/`, by a person or an agent. The rules for the whole repository are in the root `CLAUDE.md`. They are written
here so that an agent reads them first. The rules come from the BLIS target design; each names
its invariant identifier.

## What belongs here

The substrate holds what is true whatever engine runs (design §2.2). Before adding a fact, ask
whether a second engine would need the same edit. If it would not, the change belongs under
`engines/`.

- Outside tests, no engine name, engine version or engine policy ([X2](https://inference-sim.github.io/blis-design/v9.0.0/blis-target-design.html#s4)).
- The cost model resolves nothing: every default, backend choice, padding and capture decision
  arrives in the plan or the step shape ([SUB-6](https://inference-sim.github.io/blis-design/v9.0.0/blis-target-design.html#s5-1)).
- The catalog holds declared facts, each with a citation; fitted and assumed values go in the
  coefficient registry ([SUB-3](https://inference-sim.github.io/blis-design/v9.0.0/blis-target-design.html#s5-1), [SUB-18](https://inference-sim.github.io/blis-design/v9.0.0/blis-target-design.html#s5-1)). A chip field is a cited
  datasheet fact about the part — a peak, a capacity or a vendor maximum — never a rate or a
  deployment assumption; those belong in the registry or with the client that models the
  deployment.
- Every coefficient is written by its family's writer script, never by hand ([SUB-4](https://inference-sim.github.io/blis-design/v9.0.0/blis-target-design.html#s5-1)).
- Packages under `contracts/` import only the Go standard library, the YAML parser and each
  other, and change only compatibly ([SUB-1](https://inference-sim.github.io/blis-design/v9.0.0/blis-target-design.html#s5-1)). A new seam contract may start experimental
  (inference-sim/inference-sim#2888 H6): listed in `experimentalContracts` in
  `substrate/tools/prcheck/apidiff.go` and saying so in its package documentation, it is
  outside the compatibility check until a maintainer graduates it.
- One Go module: no `go.mod` below the root ([SUB-13](https://inference-sim.github.io/blis-design/v9.0.0/blis-target-design.html#s5-1)).

## Before a pull request

Run the checks for every directory the change touches, from `substrate/`:

```sh
gofmt -l . && go vet ./... && go test ./...
go run ./validate/cmd/validate-catalog catalog
go run ./validate/cmd/validate-registry registry
(cd catalog && python3 scripts/derive_graph.py --check && python3 -m pytest tests -q)
(cd registry && python3 -m pytest validator -q)
(cd .. && go run ./substrate/tools/invariants render -design <blis-design checkout> -check)
go run ./tools/prcheck workflows
go run ./tools/prcheck versions
go run ./tools/prcheck docrefs
```

- Each behaviour change follows [X13](https://inference-sim.github.io/blis-design/v9.0.0/blis-target-design.html#s4-proc).
- A new or changed data field ships with its validator, a failing example for each way it can
  be wrong, and regenerated JSON Schemas: `go run ./tools/schemagen` ([SUB-2](https://inference-sim.github.io/blis-design/v9.0.0/blis-target-design.html#s5-1)).
- Never commit third-party data; a derived value cites its source by URL and commit or hash
  ([X12](https://inference-sim.github.io/blis-design/v9.0.0/blis-target-design.html#s4-proc)). Never write a private name in a file, commit or pull request ([X12](https://inference-sim.github.io/blis-design/v9.0.0/blis-target-design.html#s4-proc)).

## A change here must also update

- The README and the doc comments that describe what the change removes, renames or alters. A path,
  symbol, issue reference or supported-feature statement in a page is checked ([X26](https://inference-sim.github.io/blis-design/v9.0.0/blis-target-design.html#s4-proc)).
- The generated blocks, with `go run ./substrate/tools/invariants render -design <blis-design checkout>` from the repository root, when an
  invariant registry record or `design.lock` changes; and the record itself, when a check is added
  or a status moves (design §13.1).
- The JSON Schemas, with `go run ./tools/schemagen`, when a schema or data field changes.
- The registry's engine CodeIDs, with `substrate/tools/codepaths/export_code_ids.py` (its docstring gives
  the command), when an engine's `code_paths.json` changes. The tables are regenerated from the
  engine's pinned release by `substrate/tools/codepaths/regen.py`. The substrate names no path of an
  engine module ([X7](https://inference-sim.github.io/blis-design/v9.0.0/blis-target-design.html#s4)).
- The registry's copy of each engine's kernel-implementation table, with
  `substrate/tools/kernelimpls/export_kernel_impls.py` (its docstring gives the command), when an engine's
  `kernel_impls.json` changes.
- The issue the change closes, named on a `Closes` line; an issue cited as a gap stays open until
  the change that removes its last citation ([X28](https://inference-sim.github.io/blis-design/v9.0.0/blis-target-design.html#s4-proc)).

## Agents may not

Edit a generated file by hand; weaken, skip or delete a check; change a success criterion after
reading held-out data, or the ledger's cut-points or partition version; approve a pull request
they wrote or pushed to; cut a release; review a change they wrote themselves (design §13.7). An
agent may act as the review agent: it answers each review question below in a review comment,
with the files and lines that support the answer, and its approving review counts toward branch
protection. After each fix an author agent replies on the review thread with the outcome and the
commit and resolves the thread ([X24](https://inference-sim.github.io/blis-design/v9.0.0/blis-target-design.html#s4-proc)); no check waits for a person to do either.

## Reruns

CI reruns a failed run automatically in one case only: the hosted runner was shut down ("The
runner has received a shutdown signal"), on the first attempt, for every failed job
(the `rerun` subcommand of `substrate/tools/prcheck`). It is announced in the job summary and a
comment. Any other red is a defect or a gate: read the log, fix it, and do not rerun it hoping
it passes. A flaky test is reported, not quarantined or retried.

## Where to look next

The design is the target this repository implements, at the version linked below; each rule
above links to its section there, and the invariant registry (`contracts/invariants`) records its
scope, checks and status.

<!-- BEGIN GENERATED: design, blis-substrate (go run ./substrate/tools/invariants render -design <blis-design checkout>; do not edit) -->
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
- [ ] [X24](https://inference-sim.github.io/blis-design/v9.0.0/blis-target-design.html#s4-proc)
- [ ] [X29](https://inference-sim.github.io/blis-design/v9.0.0/blis-target-design.html#s4-proc)
- [ ] [LIF-1](https://inference-sim.github.io/blis-design/v9.0.0/blis-target-design.html#s14-2)
- [ ] [LIF-3](https://inference-sim.github.io/blis-design/v9.0.0/blis-target-design.html#s14-2)

### Review questions

The registry gives each rule below a review question (`go run ./substrate/tools/invariants
questions`). When a pull request changes one of the paths listed, the review agent answers it
yes or no in a review comment, with the files and lines that support the answer. No check
waits on a question.

- [X1](https://inference-sim.github.io/blis-design/v9.0.0/blis-target-design.html#s4) Paths: `contracts/spec/scenario/**`.
- [X2](https://inference-sim.github.io/blis-design/v9.0.0/blis-target-design.html#s4) Paths: `catalog/**`, `registry/**`, `kernel/**`, except `**/*_test.go`, `**/testdata/**`, `**/tests/**`.
- [X2](https://inference-sim.github.io/blis-design/v9.0.0/blis-target-design.html#s4) The review agent decides whether it applies, and may mark it with the label `review:X2`.
- [X3](https://inference-sim.github.io/blis-design/v9.0.0/blis-target-design.html#s4) The review agent decides whether it applies, and may mark it with the label `review:X3`.
- [X6](https://inference-sim.github.io/blis-design/v9.0.0/blis-target-design.html#s4) The review agent decides whether it applies, and may mark it with the label `review:X6`.
- [X7](https://inference-sim.github.io/blis-design/v9.0.0/blis-target-design.html#s4) The review agent decides whether it applies, and may mark it with the label `review:X7`.
- [X8](https://inference-sim.github.io/blis-design/v9.0.0/blis-target-design.html#s4) Paths: `registry/scripts/**`, `registry/validator/**`.
- [X26](https://inference-sim.github.io/blis-design/v9.0.0/blis-target-design.html#s4-proc) The review agent decides whether it applies, and may mark it with the label `review:X26`.
<!-- END GENERATED: design -->
