# Workflows: choosing a configuration with the decision stage, and keeping BLIS correct

This page has two parts. Part 1 is for an operator who wants a serving configuration for a model, a
GPU count and a workload, chosen with the simulator and the decision stage (`blis front`). Part 2 is
for a maintainer of BLIS or of the decision stage: what to do, and which checks must pass, when a
model, an engine release, a coefficient or the data changes. Each part states commands that exist in
this tree. A command that does not exist yet is marked **pending**, with no flags guessed.

Rules are cited by their identifier in the design (<https://inference-sim.github.io/blis-design/>,
v4.2.0; the DEC rules are those of v5.0.0). This page does not restate them.

## Part 1. The operator's workflow

The workflow is a loop: describe the scenario, simulate the candidate configurations, read the
predicted front, measure a few candidates, refit, and read the front again. Every step is a `blis`
command. A search tool that runs `blis run` for you can do steps 2 and 3; `blis front` reads its
Results the same way.

| # | Step | Command | You provide | You get | You decide |
|---|---|---|---|---|---|
| 1 | Describe the scenario | `blis catalog resolve --model <name> --chip <chip>` | model, hardware, GPU count, workload, SLOs | catalog names, or a refusal naming where the entry belongs | the SLO and the load ladder |
| 2 | Write the candidates | one scenario file per configuration | the layouts and engine settings to compare | scenario files | which configurations are worth simulating |
| 3 | Simulate | `blis run ... --output <file>` | the scenario files, the ladder | one Result per configuration and concurrency | |
| 4 | Read the front | `blis front <files> --all-pairs` | the Results, and a refusal document for each refused configuration | the predicted front with each point's front score (a ranking, not a probability), and each pair's probabilities | which candidates to measure |
| 5 | Measure a few | your own benchmark | the chosen candidates | measured throughput, interactivity, TTFT | whether the simulator's order held |
| 6 | Refit | `blis front fit` | your measured runs, the simulator's results for them | a decision artifact with its held-out grades | whether to use it |
| 7 | Repeat | step 4 with `--artifact` | the new artifact | a new front | whether the front has settled |

### 1. Describe the scenario

Give the model, the hardware, the GPU count, the workload and the SLOs, for example
`itl_p99: 20ms, ttft_p99: 30s`. Choose a load ladder whose first rung meets the latency caps and
whose last rung is one past the expected knee.

A model or chip that is not in the catalog cannot be searched. `blis catalog resolve` says so and
names where the entry belongs; adding one is a maintainer task (Part 2, item 1).

### 2. Write the candidates

Write one scenario file per configuration you want to compare: the same model, chip, GPU count and
workload, with different layouts (tensor-, expert- and data-parallel widths, prefill and decode
pools) or engine settings. `examplescenarios/` shows the format; the two `gpt-oss-120b-h100-*`
files there are two candidates of one case. A configuration BLIS does not support is refused by
name when you run it; keep it in the case (step 4).

**Decide** here: which configurations are worth simulating. Each one costs a run per rung of the
ladder, a few seconds for a fixed-length workload and up to hours for an agentic trace.

### 3. Simulate

Run each candidate at each concurrency of the ladder and keep each Result:

```sh
mkdir -p results
for f in gpt-oss-120b-h100-fp4-vllm-tp2 gpt-oss-120b-h100-fp4-vllm-tp2-2node; do
  for c in 8 64; do
    blis run --scenarios examplescenarios --scenario $f.yaml --concurrency $c \
      --num-requests 400 --seed 1 --log error --output results/$f-c$c.json
  done
done
```

For a configuration BLIS refuses, write a refusal document instead, so that the decision stage can
still place it: `kind: Refusal`, `name`, `reason` (BLIS's message), and the `engine`, `input` and
`frame` blocks as a Result states them, with the refused configuration's deployment. A refused point
is placed by a fallback model from its configuration and labelled `estimated` (DEC-3).

### 4. Read the front

`blis front` reads the Results and refusal documents of the candidates of one case. It reports four
fronts, one for each choice of objectives: XI is throughput per GPU (X) against interactivity (I), XT
throughput against time to first token (T), IT interactivity against time to first token, and XIT all
three.

```sh
blis front results/*.json refusal-c.json --all-pairs
blis front a.json b.json --pair <name-a>:<name-b> --front XI
```

It prints a `FrontReport` as JSON. Each point has `basis` (`simulated`, `estimated` or
`not_simulated`) and, for each of the four fronts XI, XT, IT and XIT, `on_front` (no other point
dominates it with probability above one half, or it is in a cycle of such judgements that nothing outside
dominates) and `front_score`. `--pair` and `--all-pairs` add `p_a_dominates_b` and `p_b_dominates_a`.
The stage's artifact, its training data hash and its writer commit are in the report's `artifact`
member. The report's `schema_version` is 2; version 1 called the score `probability`.

`blis front` gives each candidate the case figures its model's and chip's training rows had: the
model's size and the chip's HBM, bandwidth and FP8 rate from the artifact, and the workload's input
and output lengths from the Result (`--prompt-tokens` and `--output-tokens`, or the run's defaults).
A model or chip the artifact does not hold is refused with the figures named; give them with
`--context` (below). Nothing is filled in silently.

What to read, and how far to trust it:

- **On the front, and the front score.** `on_front` is the stage's answer: the point is in a source
  component of the graph that has an edge from q to p when the stage gives q a probability above one half
  of dominating p. With no cycle among the judgements, that is the points nothing dominates with
  probability above one half. Three points that each beat the next, with none beaten from outside, all
  stay on the front instead of leaving it empty; the front is never empty. `front_score` is not a
  probability. It is the product, over the other points q, of one minus the probability that q dominates
  the point, so it is 1 for a point nothing challenges and falls as candidates are added: the events are
  not independent, it was never fitted or checked against measured fronts, and it means nothing beside
  a score from another case or another number of candidates. Use it to order the points of one report
  (a higher score is challenged less), and use `on_front` and the pair probabilities to decide.
- **Estimated labels.** `estimated` means the simulator gave no figure and the stage placed the point
  from its configuration. Treat it as a lead to measure, not as an answer. On points the simulator
  does answer, the estimate adds little to the ranking (the table below).
- **Simulated latencies.** Check the SLO against the level rows (the TTFT, ITL and end-to-end
  percentiles of each run, in its Result). They are the simulator's predictions. The SLO check says what the
  simulator predicts, not what the hardware will do.
- **Certified pairs.** With `--pair` or `--all-pairs`, each pair carries `certified`, and the report
  has a `certification` member: `alpha`, and for each front its bounds (`strata`: for each stratum,
  a bound on each objective of the front), the training pairs behind them,
  the pairs placed, how many are `certified` (`coverage`), and how many of the pairs in which the
  simulator predicts a winner (`dominance_pairs`) are certified (`certified_dominance`). A pair is
  certified when one point is certified to dominate (on every objective, its margin exceeds that
  objective's bound, strictly) or when each point is certified not to dominate the other (on some
  objective, its shortfall exceeds that objective's bound). The margin on an objective is how
  far the simulator's predicted difference stands beyond the 5 percent tolerance; the bound on it is
  the 1 - alpha quantile (alpha is 0.10 in the shipped artifact) of that objective's separating error,
  the absolute difference between two points' errors (the error of the predicted log-ratio of the two
  configurations: an error both share cancels), over the training pairs of the pair's stratum. A stratum is
  a workload regime and a pair kind. The regime is fixed-length when both points state their input and
  output lengths, and other (a trace or an agentic workload) when either does not. The kind is one setting
  when the points have the same engine and differ in at most one setting, and several otherwise. The training
  pairs are every pair of one case at one load with different configurations, of points of one training
  role. A stratum with fewer than 30 training pairs has no bounds and certifies nothing: the shipped artifact
  has none for the other regime. The bounds use training rows only (DEC-2) and nothing of your case.

  What it gives, from the shipped artifact's own out-of-fold grades (`chosen.grades.certification`), over the
  3,289 pairs of the held-out model-chip groups on each front: 265 (8.1 percent) on XI, 79 (2.4) on XT,
  49 (1.5) on IT and 148 (4.5) on XIT are certified, and 22, 6, 5 and 4 of those are not the measured
  relation (8.3, 7.6, 10.2 and 2.7 percent; Wilson 95 percent intervals 5.5 to 12.2, 3.5 to 15.6, 4.4 to 21.8 and 1.1 to 6.7).
  Of the pairs in which one point is measured to dominate the other, 9.4 percent on XI and under 1 percent
  on the other fronts are certified and right. Most pairs are not certified, and the intervals are wide: do not rely on a
  certified pair beyond what you measure yourself. Front membership is
  almost never certifiable: the report certifies pairs, not front points. The share is of all pairs of the held-out groups,
  and the `coverage` in your report is over every pair of your points; the two are measured alike. A pair with an estimated point is never certified
  without its estimate error, and an artifact without bounds (schema version 1 or 2) certifies nothing and says
  `"available": false`. `blis front fit` writes the bounds of your own fit, from your training rows, and
  grades them on held-out groups: `chosen.grades.certification` in its `artifact.json`.

### 5. Measure a few

Measure two kinds: the top candidates (on the predicted front with a high `front_score`, SLO met in
simulation) and the most uncertain ones (a low `front_score` with `on_front` true, `estimated`, or a pair
with `p_a_dominates_b` and `p_b_dominates_a` both small). The first confirms the answer; the second is where a measurement
changes the ranking most. Measure at the same concurrencies as the ladder. Record the throughput per
GPU, the interactivity and the p90 TTFT of each, at cluster scope, as `blis front` reads them.

### 6. Refit

`blis front fit` refits the decision artifact on your measured runs. It runs the writer of the shipped
artifact, `substrate/tools/frontfit/frontfit.py`, on your data, so the same rows give the same models. It
needs python3 with the packages in `substrate/tools/frontfit/requirements.txt` (numpy, scikit-learn,
xgboost 2.1.4), and it finds the tool in a checkout, or at `$BLIS_FRONTFIT`.

You give it three things, one file per point named by the point:

- `measured/`: the Result document of each measured run. Its `input` states the deployment, its figures
  `total_tokens_per_second_per_gpu`, `tpot_p90_ms` (the P90 over requests of each request's time per output token, so interactivity is 1000 over it) and `ttft_p90_ms` (cluster scope) are what you measured.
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

`--context` is the file `blis front --context` takes: `{"<name or *>": {"m_tot", "m_act", "c_hbm", "c_bw",
"c_fp8", "lisl", "losl"}}`, an override of the case figures (the log total and active parameters in billions
of the model, the chip's HBM in GB, bandwidth in TB/s and FP8 rate in PFLOP/s, and the logs of the input and
output lengths) that a Result does not state and the artifact does not hold for your model or chip. There is
no data-source or model-identifier input. Before it writes anything, the fit is graded on held-out units (DEC-5): each model-chip group of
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
and the digest. Every row is checked against the ledger (`--ledger`, by default
this checkout's `substrate/catalog/ledger`), whatever role the table states: a row trains only when its
unit is in the ledger with role `fit` or `select`, or it is a row of a source the ledger classifies as
training-only (the vLLM CI performance runs and the SGLang nightly metrics). Rows in no ledger unit, of
a held, anchor or undetermined unit, or of any other source are left out and counted by reason in
`artifact.json` (`chosen.ledger`); a table whose role for a unit differs from the ledger's is refused. Given the shipped table alone
(`blis front fit --base POINTER.json --out DIR --replaces none`, with no `--measured`), the tool writes the shipped artifact, grading each
model-chip group out of fold as above; its models come out byte for byte the same on macOS, on arm64 and x86-64 (the two agree to 1.2e-7 on the parity fixture). On
Linux the same rows, settings and versions give the same training-data hash and a different forest: in the
fixture check, fits that sample columns differ and fits that only sample rows do not, so the column sampler
draws differently there. Its predictions differed by up to 0.095 on the fixture's 160 probe rows.

### 7. Repeat

Run step 4 again with `blis front --artifact <the refitted directory>`, on the same Results and any new
candidates. Stop when the front stops moving and the measured candidates agree with the predicted
order.

### When to trust what

The numbers come from a held-out evaluation, outside this repository, on the BLIS v0.19.0 base.
That evaluation graded the whole decision method: the simulator, a calibration model of measured
outcomes (design section 15.2, not in this release) and the pairwise stage. The artifact shipped here
is the pairwise stage alone. Its own grades are in its `artifact.json`, under `chosen.grades`, and are
out of fold: the writer (`blis front fit --base`) held each of the 43 model-chip groups out of every
row of its fit and graded the group's cases (83 in all) with the models fitted without it, never with the
shipped models on the cases they were fitted on. So read the table below for where the simulator helps and
where it does not, not as the shipped artifact's own scores; for those, read `chosen.grades`. "The method" below is the whole decision method. An interval is a
95% interval.

| You are asking about | What the results say |
|---|---|
| Familiar configurations: cases like those in the training data (83 held-out decision cases) | A learner with no simulator input is level with the method. Its front F1 is 0.672 and order 0.716; the learner's are 0.688 and 0.678. the method minus the learner is -0.016 in F1 (-0.037 to +0.004) and +0.039 in order (-0.010 to +0.092); neither is distinguishable from zero. Most of the method's lead over BLIS alone (F1 0.413, order 0.293) is that it answers every candidate: BLIS answers 0.502 of the points, and on the points both answer the F1 lead is +0.046.  |
| Where nothing was measured: speculative decoding | With speculation removed from training, the method orders the affected pairs better than the learner by +0.218 (+0.144 to +0.297; adjusted p = 0.00327; 17 groups). The simulator's differences carry information the measurements do not.  |
| Where nothing was measured: data-parallel attention | With it removed from training, +0.127 (+0.038 to +0.240; adjusted p = 0.0367; 18 groups). Weaker evidence than speculation.  |
| An unmeasured cluster size | The simulator does not help. Differences from the learner are -0.018 (2 GPUs), -0.025 (4), +0.021 (8) and +0.048 (more than 8; 6 groups, too few to detect a modest gain); every adjusted p is 1. Measure at the size you will run.  |
| Certified pairs | `blis front` marks them (step 4). On the ten folds, 223 of 7,504 eligible pairs (0.030) clear the bound, and 0.924 of them are right (0.881 to 0.955), against 0.691 of all answered pairs and 0.680 of the uncertified. On the 75 non-tuning cases, 83 of 2,062 (0.040) are certified at 0.916. Of 3,510 predicted on-front points, 0 are certified. Most pairs are not certified, and front membership almost never is. The shipped stage's own out-of-fold certification is far smaller (step 4).  |

Two cautions. The cases are InferenceX decision cases on NVIDIA hardware; the numbers say nothing
about other families. And the folds remove one kind of setting at a time from training, so they
measure an unmeasured kind, not an unmeasured model.

## Part 2. The maintainer's workflow

BLIS and the decision stage stay correct as models, engines, hardware and data change by one practice: every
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
   configuration's features; the model's size and the chip's figures come from the artifact's
   `case_context` for a model and chip in its training data, and otherwise from `--context` (`blis front`
   refuses a point whose figures it cannot fill, and names them). The artifact's grades are those of the models it
   was graded on, not of this one, until measured runs of it exist. Once they do, refresh the artifact
   (§4).

### 2. Move to a new engine version

Rules: one upstream per release (LIF-5; X11 for the pin), SIM-4 (the byte gate), SUB-6 (the cost
model resolves nothing, so the lowering states every launch), VLM-1 and FID-3 (decisions match the
upstream, and a golden changes only with a reviewed line). A move that changes prices or scheduling follows step 8 before it lands.

1. State the target: one upstream commit, named in the engine's `Upstream` record
   (`engines/vllm/provenance.go` or `engines/sglang/provenance.go`). Code for another commit does
   not remain, except a model backport the record lists.
2. Preflight the move with the upgrade report:

```sh
python3 -I engines/upgrade/upgrade_report.py --engine vllm --repo . \
  --source <engine checkout at the new commit> --old-source <checkout at the pin>
```

   For SGLang, pass `--engine sglang` with SGLang checkouts.

   It lists the surface items added or removed, fields that changed, ported files whose upstream file
   changed or was renamed, changed upstream files a Go comment cites, models whose support changes, and
   coefficients that name code the new commit does not.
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
   after selection (VAL-6). A refit that can move the published scores follows step 8.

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

### 8. Changes that move published accuracy

Two public scoreboards grade BLIS releases:
- the accuracy dashboard (`inference-sim/accuracy-dashboard`) scores every release on the InferenceX points of the ledger;
- configiq's simulator scorecard (`redhat-performance/configiq`, published daily) scores a pinned BLIS build on Red Hat's vLLM runs and an InferenceX snapshot. It sends only the model, chip, input and output lengths, tensor-parallel size and concurrency.

A change that can move either one is any change to pricing, scheduling, defaults or coverage. Develop it in stages, using each project's own scoring code as the instrument, with the current release as the baseline:

1. **Validate the instruments.** Run each project's scoring code locally against the current release's binary on about 20 points, and check that it gives that project's published numbers for those points. Don't trust a local score until it does.
2. **Canary.** About 20 points through both instruments, stratified by engine, model, chip and concurrency, to catch a broken build, new refusals or unit errors in minutes.
3. **Fixed samples.** About 300 dashboard points and about 200 configiq points, stratified by engine, model group, chip family, concurrency band, workload kind and ledger role, and mostly fit and select units. Keep whole configurations together for configiq, which averages per configuration first. Record the ids and the seed, so every candidate is judged on the same points. A candidate is:
   - adopted when both headline metrics improve and no model group is worse by a paired sign test (p < 0.05);
   - set aside when the aggregate is worse or any group is significantly worse.
   
   Adopted moves are stacked and the stack is judged again, because fixes interact.
4. **Full run.** Only the adopted stack runs on the full point sets, through the end-to-end gate of section 3 (item 4) on held-out points, and through both scoreboards' full scoring. A pull request states only these numbers, against the current release.

Anchor data, configiq's included (D9), is measured and never fitted or tuned on. Fits read fit units and choices read select units, as in section 3.

