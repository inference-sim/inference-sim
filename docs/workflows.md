# Workflows: using Decisim, and keeping BLIS and Decisim correct

This page has two parts. Part 1 is for an operator who wants a serving configuration for a model, a
GPU count and a workload, chosen with the simulator and the decision stage (`blis front`). Part 2 is
for a maintainer of BLIS or of the decision stage: what to do, and which checks must pass, when a
model, an engine release, a coefficient or the data changes. Each part states commands that exist in
this tree. A command that does not exist yet is marked **pending**, with no flags guessed.

Rules are cited by their identifier in the design (<https://inference-sim.github.io/blis-design/>,
v4.2.0; the DEC rules are those of v5.0.0). This page does not restate them.

## Part 1. The operator's workflow

The workflow is a loop: describe the scenario, search, read, measure a few candidates, refit, and
search again. Three of the steps can be driven by the config-search skill, which writes the sweep
spec and runs the search; the same steps work by hand with `blis`.

| # | Step | Command | You provide | You get | You decide |
|---|---|---|---|---|---|
| 1 | Describe the scenario | `blis catalog resolve --model <name> --chip <chip>` | model, hardware, GPU count, workload, SLOs | catalog names, or a refusal naming where the entry belongs | the SLO, the load ladder, the run budget |
| 2 | Write the sweep spec | the skill; then `validate` and `run --dry-run` | the scenario | `<name>.yaml` and `<name>.evidence.md` | whether the space and its controls are right |
| 3 | Search | `run ... --front-blis <blis>` | the spec | a run directory | when to stop |
| 4 | Read the report | `report --blis-only` | the run directory | `report.html`, `report.json` | which candidates to measure |
| 5 | Measure a few | your own benchmark | the chosen candidates | measured throughput, interactivity, TTFT | whether the simulator's order held |
| 6 | Refit | `blis front fit` | your measured runs, the simulator's results for them | a decision artifact with its held-out grades | whether to use it |
| 7 | Repeat | step 3 with `--front-artifact` | the new artifact | a new report | whether the front has settled |

### 1. Describe the scenario

Give the model, the hardware, the GPU count, the workload and the SLOs, for example
`itl_p99: 20ms, ttft_p99: 30s`. Choose a load ladder whose first rung meets the latency caps and
whose last rung is one past the expected knee, and a budget in BLIS runs (the skill's own guidance
is about 250 for a real scenario and 6 for a smoke test).

A model or chip that is not in the catalog cannot be searched. `blis catalog resolve` says so and
names where the entry belongs; adding one is a maintainer task (Part 2, item 1).

### 2. The skill writes the sweep spec

The skill turns the scenario into a spec and an evidence file: each knob it sweeps has a source (a
published recipe, a past measurement, a benchmark's configuration), and a layout that real vLLM
refuses is left out. The spec has a `search:` block:

```yaml
search: {method: decisim, budget: 250, batch: 8}
```

| Method | Use it when |
|---|---|
| `decisim` (recommended) | you want the Pareto front of throughput per GPU, interactivity and TTFT. After each batch the decision stage scores the evaluated configurations and proposes the ones whose place on the front is most uncertain. |
| `tpe` | you want one best configuration under the SLO, and the stage is not available. |
| `front` | you want the front without the decision stage: a model-based selector inside the skill. |

Check the spec before spending runs:

```sh
.venv/bin/python -m blis_sweep.search validate runs/<name>/<name>.yaml
.venv/bin/python -m blis_sweep.search run runs/<name>/<name>.yaml --out runs/<name>/blis --dry-run
```

`validate` refuses unknown knobs, catalog names and SLO keys. The dry run prints the size of the
space and the budget. **Decide** here: the space and the controls. The evidence file records what
each choice rests on; a choice marked exploratory has no source.

### 3. Search

```sh
.venv/bin/python -m blis_sweep.search run runs/<name>/<name>.yaml --out runs/<name>/blis \
  --front-blis /path/to/blis
```

`--front-blis` names a BLIS build that has `blis front` (this stage). The skill's own pinned BLIS
may predate it; a binary without the command is refused before any run. `--front-artifact DIR` and
`--front-context FILE` pass `blis front --artifact` and `--context`.

BLIS simulates in batches. After each batch the search does two things, both through `blis front`:

- **Scores.** Each evaluated configuration gets the probability that it is on the front: the largest,
  over its runs, of the mean over the four fronts of the run's probability among the evaluated runs.
  A run that missed the SLO is not a feasible point and is not sent.
- **Proposes.** Each unevaluated configuration is put to the stage as a refusal document that states
  its deployment at the middle rung of the ladder; the stage estimates it. The next batch is the
  configurations whose membership is most uncertain: those for which the largest probability that
  another point dominates them is nearest one half.

A run the simulator refuses is not dropped. The stage places it from its configuration with a
fallback model, and the point is labelled `estimated` (DEC-3). Nothing in the search is random: the
same spec proposes and scores the same.

`blis front` can also be used on its own, on the Result documents of the candidates of one case:

```sh
blis front result-a.json result-b.json refusal-c.json --all-pairs
blis front a.json b.json --pair <name-a>:<name-b> --front XI
```

It prints a `FrontReport` as JSON. Each point has `basis` (`simulated`, `estimated` or
`not_simulated`) and, for each of the four fronts XI, XT, IT and XIT, `on_front` (no other point
dominates it with probability above one half) and `probability`. `--pair` and `--all-pairs` add
`p_a_dominates_b` and `p_b_dominates_a`. The stage's artifact, its training data hash and its writer
commit are in the report's `artifact` member.

**Decide** here: when to stop. `search.stop_when_settled` stops after two batches in a row that grow
the front's hypervolume by less than one percent; otherwise the budget ends the search.

### 4. Read the report

```sh
.venv/bin/python -m blis_sweep.report --blis-only runs/<name>/blis/<spec name> --out runs/<name>/report
```

What to read, and how far to trust it:

- **Front probabilities.** The `P(front)` column is the probability that a configuration's best run is
  on the front of the evaluated runs, averaged over the four fronts. It is a model's estimate of a
  ranking, not a latency. A configuration with a high value and a run that meets the SLO is a
  candidate; one near one half is undecided.
- **Estimated labels.** `estimated` means the simulator gave no figure and the stage placed the point
  from its configuration. Treat it as a lead to measure, not as an answer. On points the simulator
  does answer, the estimate adds little to the ranking (the table below).
- **Simulated latencies.** Check the SLO against the level rows (the TTFT, ITL and end-to-end
  percentiles of each run). They are the simulator's predictions. The SLO check says what the
  simulator predicts, not what the hardware will do.
- **Certified pairs.** With `--pair` or `--all-pairs`, each pair carries `certified`, and the report
  has a `certification` member: `alpha`, and for each front its `bound`, the training pairs behind it,
  the pairs placed, how many are `certified` (`coverage`), and how many of the pairs in which the
  simulator predicts a winner (`dominance_pairs`) are certified (`certified_dominance`). A pair is
  certified when the smaller of its two margins exceeds the front's bound, strictly. The margin is how
  far the simulator's predicted differences stand beyond the 5 percent tolerance (the amount by which
  the predicted relation, a wins, b wins or neither, would have to be wrong); the bound is the 1 - alpha
  quantile (alpha is 0.10 in the shipped artifact) of the separating error, the larger of the two
  points' errors in a difference of predictions, over training pairs of which one point measurably
  dominates. It uses training rows only (DEC-2) and nothing of your case.

  What it gives, from the held-out folds of the paper's analysis (its protocol, section 62; keys
  `cert-folds-blis-a10-share` and `-acc`, and `-fon-share` for front points): about nine in ten certified
  pairs are right (0.92), and 3 percent of the pairs with a measured winner are certified. So a certified
  pair can be relied on, most pairs are not certified, and front membership is almost never certifiable:
  the report certifies pairs, not front points. The share is of pairs with a measured winner; the
  `coverage` in your report is over every pair of your points, which includes the pairs that neither
  point dominates, so the two are not the same number. A pair with an estimated point is never certified,
  and an artifact without bounds (schema version 1 or 2) certifies nothing and says
  `"available": false`. `blis front fit` writes the bounds of your own fit, from your training rows, and
  grades them on held-out groups: `chosen.grades.certification` in its `artifact.json`.

### 5. Measure a few

Measure two kinds: the top candidates (high `P(front)`, SLO met in simulation) and the most
uncertain ones (`P(front)` near one half, or `estimated`, or a pair with `p_a_dominates_b` and
`p_b_dominates_a` both small). The first confirms the answer; the second is where a measurement
changes the ranking most. Measure at the same concurrencies as the ladder. Record the throughput per
GPU, the interactivity and the p90 TTFT of each, at cluster scope, as `blis front` reads them.

### 6. Refit

`blis front fit` refits the decision artifact on your measured runs. It runs the writer of the shipped
artifact, `substrate/tools/frontfit/frontfit.py`, on your data, so the same rows give the same models. It
needs python3 with the packages in `substrate/tools/frontfit/requirements.txt` (numpy, scikit-learn,
xgboost 2.1.4), and it finds the tool in a checkout, or at `$BLIS_FRONTFIT`.

You give it three things, one file per point named by the point:

- `measured/`: the Result document of each measured run. Its `input` states the deployment, its figures
  `total_tokens_per_second_per_gpu`, `itl_p90_ms` and `ttft_p90_ms` (cluster scope) are what you measured.
- `simulated/`: the simulator's Result for the same point (`blis run` on the same scenario), or a refusal
  document. A point with no document, or a refusal, is one the simulator did not answer; only the
  fallback model learns from it.
- `roles.json`: `{"<name>": "fit"}`, one entry per point, each `fit`, `select` or `validate`. A point
  marked `held` or `anchor`, or not marked, is refused (DEC-2), and nothing is written. A point may also
  carry `{"role", "unit", "case", "group"}` to name its ledger unit, its decision case or its model-chip
  group; otherwise they come from the Result (the scenario's model and hardware, and its workload).

```sh
blis front fit --measured measured --simulated simulated --roles roles.json \
    --context context.json --out artifact
blis front --artifact artifact simulated/*.json --front XIT
```

`--context` is the file `blis front --context` takes (the model and chip properties the Results do not
hold). Before it writes anything, the fit is graded on held-out units (DEC-5): each model-chip group of
your points is held out in turn (`--cv-by case` holds out cases, for one group), the models are fitted
on the rest, and the front F1 and configuration order of the combined rule are printed beside those of
the simulator alone, and stored in `artifact.json` with the same for the artifact being replaced
(`--replaces`, by default the shipped one). It refuses to fit when fewer than two units can be held
out. `artifact.json` also records the hash of the training data, the role counts, epsilon, the writer's
commit and the digests of your input files. Read the grades before you use the artifact: with few
points, the simulator alone can score higher than the refit.

A small run, on 108 made-up points (three model-chip groups; the made-up serving law is in the tool's
test), prints the grades of each front and writes the artifact:

```
wrote artifact: training data sha256:45806d6d..., role counts {'fit': 72, 'select': 36, 'validate': 0}
  XI: held-out front F1 0.859 (simulator alone 0.811), configuration order 0.984
  XT: held-out front F1 0.762 (simulator alone 0.680), configuration order 0.994
  IT: held-out front F1 0.622 (simulator alone 0.657), configuration order 0.989
  XIT: held-out front F1 0.740 (simulator alone 0.755), configuration order 1.000
```

Here the refit beats the simulator alone on two fronts and not on the other two: use the artifact
where its grades are better, and say which fronts. `blis front --artifact artifact` then reports
`certification` with the bounds of this fit (`--alpha`, default 0.10; `--min-pairs`, default 30, below
which a front has no bound and certifies nothing).

To start from the shipped artifact's training data and add yours, give `--base POINTER.json`, a
`{"kind": "TrainingDataPointer", "path": "<table>", "sha256": "<digest>"}` that names the points table
of the training data (one JSON line per point, as the shipped writer exports it). The table stays where
it is: its digest is checked, its rows are read and not copied, and `artifact.json` records the pointer
and the digest. The rows whose ledger unit is `held`, `anchor` or cannot be told are left out of the
fit, as in the shipped writer. Given the shipped table alone, the tool writes the shipped artifact's
models byte for byte on macOS, on arm64 and x86-64 (the two agree to 1.2e-7 on the parity fixture). On
Linux the same rows, settings and versions give the same training-data hash and a different forest: in the
fixture check, fits that sample columns differ and fits that only sample rows do not, so the column sampler
draws differently there. Its predictions differed by up to 0.095 on the fixture's 160 probe rows.

### 7. Repeat

Run step 3 again, now with `--front-artifact <the refitted directory>`, and with the measured
configurations in the evidence file. Stop when the front stops moving and the measured candidates
agree with the simulated order.

### When to trust what

The numbers come from the Decisim paper's generated results (the key in the last column), on the
ported BLIS v0.19.0 base. "Decisim" is the paper's method: the simulator, a posterior over measured
outcomes and the pairwise stage. The artifact shipped here is the pairwise stage; its own
held-out grades are in the pull request that added it (inference-sim#2714). An interval is a 95%
interval.

| You are asking about | What the results say | Key |
|---|---|---|
| Familiar configurations: cases like those in the training data (83 held-out decision cases) | A learner with no simulator input is level with Decisim. Decisim's front F1 is 0.672 and order 0.716; the learner's are 0.688 and 0.678. Decisim minus the learner is -0.016 in F1 (-0.037 to +0.004) and +0.039 in order (-0.010 to +0.092); neither is distinguishable from zero. Most of Decisim's lead over BLIS alone (F1 0.413, order 0.293) is that it answers every candidate: BLIS answers 0.502 of the points, and on the points both answer the F1 lead is +0.046. | `x19-f1-dec`, `x19-ord-dec`, `x19-f1-nosimall`, `x19-ord-nosimall`, `x19-d-f1-nosimall`, `x19-d-order-nosimall`, `x19-f1-v19`, `x19-ord-v19`, `x19-cov-v19`, `x19-d-f1common-v19` |
| Where nothing was measured: speculative decoding | With speculation removed from training, Decisim orders the affected pairs better than the learner by +0.218 (+0.144 to +0.297; adjusted p = 0.00327; 17 groups). The simulator's differences carry information the measurements do not. | `f19-order-nosimall-specon` and its `-lo`, `-hi`, `-p`, `-groups` |
| Where nothing was measured: data-parallel attention | With it removed from training, +0.127 (+0.038 to +0.240; adjusted p = 0.0367; 18 groups). Weaker evidence than speculation. | `f19-order-nosimall-dpa` and its `-lo`, `-hi`, `-p`, `-groups` |
| An unmeasured cluster size | The simulator does not help. Differences from the learner are -0.018 (2 GPUs), -0.025 (4), +0.021 (8) and +0.048 (more than 8; 6 groups, too few to detect a modest gain); every adjusted p is 1. Measure at the size you will run. | `f19-order-nosimall-sz2`, `-sz4`, `-sz8`, `-szgt8`, `-sz4-p`, `f19-order-nosimall-szgt8-groups` |
| Certified pairs | `blis front` marks them (step 4). On the ten folds, 223 of 7,504 eligible pairs (0.030) clear the bound, and 0.924 of them are right (0.881 to 0.955), against 0.691 of all answered pairs and 0.680 of the uncertified. On the 75 non-tuning cases, 83 of 2,062 (0.040) are certified at 0.916. Of 3,510 predicted on-front points, 0 are certified. So a certified pair can be relied on; most pairs are not certified, and front membership almost never is. | `cert-folds-blis-a10-cert`, `-elig`, `-share`, `-acc`, `-acc-lo`, `-acc-hi`, `-accans`, `-unc`, `-fon-cert`, `-fon`; `cert-s40-blis-a10-cert`, `-elig`, `-share`, `-acc` |

Two cautions. The cases are InferenceX decision cases on NVIDIA hardware; the numbers say nothing
about other families. And the folds remove one kind of setting at a time from training, so they
measure an unmeasured kind, not an unmeasured model.

## Part 2. The maintainer's workflow

BLIS and Decisim stay correct as models, engines, hardware and data change by one practice: every
change names the rule it follows, runs the checks that rule has, and shows a test that fails without
it. The checks below are the ones the tree already has. Run them from the repository root unless a
block says otherwise; the substrate checks run from `substrate/`. `substrate/AGENTS.md` lists the
commands for each directory a change touches.

### 1. Onboard a model

Rules: SUB-3 (the catalog holds declared facts, and a graph is generated, never edited), SUB-15 (a
graph holds what the checkpoint states; lowering is the engine's).

1. Add `substrate/catalog/models/<name>/model.yaml`. Pin the Hugging Face repository at an exact
   revision. Commit `config.json` only when its licence is on the allow-list; otherwise commit its
   SHA-256, and pin each safetensors shard header (and the shard index) by hash, as the existing
   entries do (X12).
2. Derive the graph, then check it. From `substrate/catalog/`:

```sh
python3 scripts/derive_graph.py --model <name>
python3 scripts/derive_graph.py --check
python3 scripts/fetch_pinned_configs.py <outdir>
python3 scripts/derive_graph.py --check --fetched <outdir> --allow-unfetched
```

   The first writes `graph.yaml`; `--check` re-derives every graph and fails on a hand edit. An entry
   whose `config.json` is pinned by hash is re-derived only with the fetched files.
3. Validate and test, from `substrate/`:

```sh
go run ./validate/cmd/validate-catalog catalog
(cd catalog && python3 -m pytest tests -q)
go test ./...
```

4. Check lowering coverage: which cells of the support matrix run for the model, and which refuse
   and why.

```sh
BLIS_MATRIX_MODELS=<name> go test ./cmd -run ClusterMatrix -update-matrix
go test ./cmd -run ClusterMatrix
```

   The first searches the model's cells and rewrites `docs/support-matrix.tsv` and
   `docs/support-matrix.md`; commit both. A refusal is either a limit (the model does not fit, or
   upstream refuses it) or a defect, which cites an open issue (X28). A defect means an engine does
   not lower the architecture: fix it in the engine (SUB-15), never in the catalog.
5. Run the documentation check (below) and `blis catalog resolve --model <name> --chip <chip>`.
6. Price it. For every primitive family and catalog chip some registry entry has a value, and a missing
   measured value never causes a refusal (VAL-2). A missing measurement is priced from a roofline or
   assumed entry, and each Result lists the method of every entry it used (`selected_entries`). New
   entries follow §3.
7. The decision stage answers the new model without a refit: it reads the simulator's results and the
   configuration's features, and the model's size and the chip's figures come from `--context` (a
   value left out is missing, which the trees route). The artifact's grades are those of the models it
   was graded on, not of this one, until measured runs of it exist. Once they do, refresh the artifact
   (§4).

### 2. Move to a new engine version

Rules: one upstream per release (LIF-5; X11 for the pin), SIM-4 (the byte gate), SUB-6 (the cost
model resolves nothing, so the lowering states every launch), VLM-1 and FID-3 (decisions match the
upstream, and a golden changes only with a reviewed line).

1. State the target: one upstream commit, named in the engine's `Upstream` record
   (`engines/vllm/provenance.go`). Code for another commit does not remain, except a model
   backport the record lists.
2. Preflight the move with the upgrade report:

```sh
python3 -I engines/upgrade/upgrade_report.py --engine vllm --repo . \
  --source <engine checkout at the new commit> --old-source <checkout at the pin>
```

   It lists the surface items added or removed, fields that changed, ported files whose upstream file
   changed, models whose support changes, and coefficients that name code the new commit does not.
3. Port the changed files as a diff from the previous release. Each ported file keeps the licence and
   a `Derived from ... at <release> (<commit>)` header; `go test ./engines/vllm -run
   TestEveryFileStatesItsProvenance` enforces it. Regenerate the engine's recorded tables with the
   exporters named in `substrate/AGENTS.md`.
4. Run the oracle tiers against the upstream's own code on CPU. The oracle's environment, runners and
   the variables they read are in `engines/vllm/oracle/README.md`; the CI jobs are
   `oracle-scenarios`, `oracle-inertness` and `oracle-fuzz` of `.github/workflows/oracle-vllm.yml`
   (the SGLang engine has `.github/workflows/oracle-sglang.yml`). The guards:

```sh
python -I oracle/check_mocks.py oracle/mocks.json
python -I oracle/check_goldens.py <base> <head>
```

   run from `engines/vllm/`. A recorded trace's decisions change only in a commit whose
   `golden-reviewed: <trace>: <reason>` trailer names the trace (FID-3).
5. Keep byte identity on the scenarios that answered before the move:

```sh
go test ./internal/bytegate
```

   A moved golden is a behaviour change. Regenerate it with `go test ./internal/bytegate -update` and
   put a `Golden change:` line in a commit message of the change saying what moved and why; the
   `golden-change` workflow reads commit messages, not the pull request body
   (`testdata/bytegate/README.md`).
6. State the lowering launches (SUB-6): in the pull request, which launches the new release adds,
   removes or changes, from the report's source and kernel-implementation parts. The plan states
   every launch; no default is resolved in the cost model.
7. Update `stack.json` in the same change; `blis version` prints the pins.
8. Refresh the decision artifact (§4), because the simulator's results moved. Then the release is
   scored once, and COV-9 (design v4.2.0, §11.9) holds it to the previous release: "Against the previous
   release on the same anchor units, it does not lower the number of scored points, the share in G1
   and G2, the weighted share of modelled surface items (X9) or the accuracy on any headline metric,
   judged by the paired interval of two releases (§11.8) against the margin d of VAL-6, unless the
   release notes name the cause: a defect in another term (VAL-11) or a change of the unit set."

What a move to a new engine version changes, and what it must not change:

| Layer | Changes when the engine moves? | How |
|---|---|---|
| Engine module: scheduler, KV managers, connectors, resolution, lowering | yes | ported as a diff, oracle-equal on CPU (steps 3 to 5) |
| The launches each step states | where upstream changed them | stated in the pull request (step 6); FID-11 |
| Device coefficients, keyed by kernel implementation and chip | no, unless the release runs a kernel implementation the registry has no entry for; that one gets its own entry by §3 | registry |
| Host costs of the engine's own code paths, keyed by code identity | only where that code changed | §3 |
| Catalog | no | |
| Decision artifact | refreshed | step 8 |

Today a launch is priced at its host entry, `host_launch_per_kernel`, once per kernel the step
launches (`launchSeconds` in `substrate/kernel/kernel.go`), and added to the step's device time: it does
not overlap with device work. So a release that changes the number of launches moves every step's
price, at every batch size. For that reason, a change in launch counts also runs the end-to-end gate of
§3 step 4.

### 3. Refit registry coefficients

Rules: SUB-4 (a coefficient comes from its family's writer, never by hand), D1 and D5 (a fitted
coefficient cites only fit-role units, and was fitted on the kernel it is keyed by), X12 (raw data by
pointer and digest), VAL-6 (the landing gate).

1. Write the pre-registration first: a record under `substrate/registry/gates/preregistrations/`
   that names the coefficient sets, the sources, the target lanes and the criteria, with every
   threshold taken from `substrate/registry/gates/defaults.yaml`. It is committed before any fit
   reads the new data.
2. Fit from kernel and trace data only. Never from end-to-end outcomes of the scenarios the change
   will be graded on, and never from a held-out or anchor unit. Raw third-party data is not
   committed; a derived value cites its source by URL and commit or hash.
3. Run the family's writer, then its check. A writer that supports it takes `--check` and exits
   non-zero when the committed file would change; the re-derivation gate runs them all with the data
   present:

```sh
cd substrate/registry
python3 scripts/<writer>.py --check
scripts/rederive.sh
```

   The environment variables the re-derivation script reads are listed at the top of
   `substrate/registry/scripts/rederive.sh`.
4. Run the end-to-end gate on the fit-role points. Both metrics (TPOT and TTFT) improve on the lanes
   the change targets, and no model group is significantly worse, by the paired bootstrap of
   `defaults.yaml` (bias-corrected and accelerated, Holm across lanes, margin 0). Judge the kernel-level gain
   and the end-to-end change together, by model group: a kernel gain that worsens end-to-end is
   investigated for an error it was offsetting before it ships. The held-out verdict is read once,
   after selection (VAL-6).

### 4. Refresh the shipped decision artifact

Rules: DEC-2 (training-role rows only), DEC-3 and DEC-4 (the combined rule), DEC-5 (provenance and
held-out grades before landing), D2 (no unit under two roles).

The artifact is `substrate/decision/artifact/`; `substrate/decision/README.md` describes its files.

1. Write it with `blis front fit` (step 6 of the operator's workflow), on the shipped training data
   through `--base`.
2. Train on rows whose ledger role is `fit` or `select` only. The writer drops `held` and `anchor`
   rows and every row whose role cannot be told, and fails when one is among its inputs; a record in
   no ledger unit is kept and counted in `chosen.ledger`.
3. Record provenance in `artifact.json`: the writer's commit, the content hash of the training table,
   the role counts, the tolerance, the feature list, the certification bounds and the chosen settings.
4. Load it under the same checks the build applies, then run the stage's tests:

```sh
blis front --artifact <directory> <result files>
go test ./substrate/decision ./cmd -run Front
```

5. Land it only with its held-out decision grades beside those of the artifact it replaces and of the
   simulator alone (DEC-5, VAL-6): front F1 and configuration order, on cases whose model-chip group
   was held out of the fit.

### 5. Data roles

Rules: D1 to D4 and D9; the ledger of `substrate/catalog/ledger/`.

| Role | What the unit may be used for |
|---|---|
| `fit` | fit a coefficient |
| `select` | choose between candidate methods or forms |
| `validate` | measure a method's typical error; sanity checks |
| `held` | judge an accuracy change at its landing gate |
| `anchor` | report public accuracy on the dashboard |

Roles are drawn per role key by a keyed rule, so every unit that shares a key has one role, and a
unit is never read under two roles (D2, D4). Only the `fit` and `anchor` lists are published. The
training-only sources are `vllm-ci-perf`, `sglang-nightly` and `sglang-traces`: they take `fit`,
`select` or `validate`, never `held` or `anchor` (D9; `substrate/ledger/trainingonly.go`).
`configiq` is anchor-only and no pre-registration may name it. To check the ledger, from
`substrate/`:

```sh
go run ./ledger/cmd/ledger check catalog/ledger
go run ./ledger/cmd/ledger scan-roles <root>
```

### 6. Release

Rules: X10 (inference-sim is the only repository whose release is required), X11 (pins are exact
commits), LIF-1 (a tag is never moved).

inference-sim is tagged. The lower repositories (the router fork, the config-search driver, the
dashboard) are pinned by commit; a tag for them is optional. The steps are a maintainer's; an agent
may not cut a release (`substrate/AGENTS.md`). Read before tagging:

- `.github/workflows/release.yml` runs on every pushed `v*` tag: it builds and pushes the simulator
  image, and advances `latest` only for a tag without a pre-release suffix.
- `substrate/tools/release` is the release tool of design section 13.6; its header documents the
  dry run (no `-apply`, no `-tag`), which prints each tag, pin and refusal and changes nothing.
- inference-sim merges by squash. A tag is an annotated tag on the merge commit, signed, pushed after
  `origin/main` is that commit; check afterwards that the ref's type is `tag`.

### 7. The quality bar

- **Behavioural tests.** Every behaviour change has a test that fails without it (X13). The test
  asserts what a run produces, not source text, order, hashes or recorded output. Show the failure:
  revert the change, watch the test fail, restore, and say so in the commit message. CI runs the
  substrate's mutation check (`substrate-mutants`) and the engines' oracle mutation sweeps.
- **Byte identity** wherever nothing should change (SIM-4): `go test ./internal/bytegate`. A pure
  speed-up, refactor or data move shows the same bytes before and after.
- **CI groups.** `scripts/ci-changes.sh` maps changed paths to jobs. Its groups are `build`, `lint`,
  `core`, `cluster`, `kernel`, `workload`, `cmd`, `root`, `scripts`, `llmd`, `bytegate`, `other`,
  `stack`, `selected`, `actionlint`, `claudemd`, `structure`, `substrate`, `vllm` and `sglang`; a path
  no rule names runs everything. A catalog or registry change moves what `blis run` prints, so the
  `bytegate` group has to run on it. At this commit a non-test file under `substrate/` turns every
  group on; a trigger that names the catalog and registry directly is being added separately. Until
  it is merged, read the pull request's checks and confirm `bytegate` ran.
- **Documentation.** A path, symbol, issue or supported-feature statement in a page is checked
  (X26): `cd substrate && go run ./tools/prcheck docrefs`. Commit a new page first; the check reads
  tracked files.
- **Commits.** One `Assisted-by: Claude Code (<model id>)` line last, a `Signed-off-by` line, and no
  `Co-Authored-By` line naming a tool (X20). No private names, in any file, commit or description
  (X12).
