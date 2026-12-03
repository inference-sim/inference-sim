# The decision stage

`substrate/decision/` gives, for an ordered pair of points of one case and one front (XI, XT, IT,
XIT), the probability that the first dominates the second (design §15.3). `blis front` reads it. How an operator uses it, and how a maintainer keeps it correct, is in
`docs/workflows.md`.

## The artifact

`artifact/` is the stage of this release: `artifact.json` and, for each front, two XGBoost 2.1 JSON
models. It is embedded in the build (`LoadShipped`); `blis front --artifact DIR` reads another
directory under the same checks (`LoadStage`), so a candidate can be judged before it lands.

| File | What it is |
|---|---|
| `model-<front>.json` | the simulator model: it reads the simulator's predicted differences of the two points, and is monotone in them. It is fitted on pairs whose two points the simulator answered. |
| `fallback-<front>.json` | the fallback model: the same inputs with every simulator difference missing. It is fitted on every pair, answered or not. |
| `artifact.json` | schema version 3 (below), the dominance tolerance, the content hash of the training table, the role counts, the writer's commit, the feature list, and the settings chosen. |

### The combined rule

For a pair whose two points the simulator answers on the front, the simulator model gives the
probabilities. For any other pair the fallback gives them, and every answer for a point the
simulator did not answer is labelled `estimated` (DEC-3). In both cases the model's two estimates for
the pair are normalised together, `pi_pq = g_pq / max(1, g_pq + g_qp)`, so the two probabilities sum to
at most one and do not depend on the order of the pair (DEC-4). The predicted front is the set of points in a
source component of the graph that has an edge from q to p when pi_qp is above one half (`OnFrontSet`): with no cycle among the
judgements, the points no other point dominates with probability above one half; a cycle (a beats b, b beats c, c beats a) stands or falls
together, so the front is never empty. Each point also carries a `FrontScore`, the product of 1 - pi_qp over the other points: an uncalibrated
ranking score within one case, not a probability (the events are dependent, and it falls as candidates are added). A point is one the simulator did not answer exactly when the simulator's status for it is not ok, or it gave no value for an objective of the front (the training pipeline's mask, checked against the status column of the simulator's predictions: 1,863 of 2,895 S40 points answered, 1,032 refused or failed, 0 differences). A stage without a fallback (schema
version 1, the test fixture) places only the points the simulator answered.

### Schema version 2

Version 2 adds to version 1 the four `fallback-<front>.json` files and the field
`fallback_masked_features`: the features the fallback never reads (`dX`, `dI`, `dT`, the simulator's
differences). The stage passes them to the fallback as missing, as they were in every row it was fitted on.
`LoadStage` refuses a version 2 artifact with a missing or mismatched fallback model, with no masked list, or
with a masked name that is not a feature. Version 1 artifacts still load.

### Schema version 3: certification

Version 3 is version 2 with `certification` (and, when the writer is given the training table, `case_context`, below): `alpha`, `min_pairs`, and for each front a `bound` (null when
fewer than `min_pairs` training pairs were eligible) and the `pairs` it rests on. The bound is the
1 - alpha quantile (the smallest order statistic at or above it) of the separating error over the training pairs of one case with
different configurations and the same concurrency, one measured above the other by more than the
tolerance on every objective of the front, both answered by the simulator. The separating error of a
pair is the larger, over the front's objectives, of the difference between the two points'
simulator errors (prediction minus measurement). It reads fit-role training rows only (DEC-2).
`Stage.Certified` certifies a pair when both points are answered on the front and the smaller of the
two margins of the simulator's predicted relation exceeds the bound, strictly; `blis front` also
withholds it from any pair with an estimated point. Versions 1 and 2 load, and certify nothing. The writer
computes the bounds in the same pass as the models and the grades; there is no step that adds them to an artifact afterwards (a version 2
artifact is not upgraded: it is written again). Its test, `certify_test.go`, holds the decisions to those of the analysis that defined
them (`substrate/decision/testdata/certify/parity.json`, written by that analysis's own code).

### The case context

`case_context` records, for each model and chip of the training table, the case figures its rows carried (`m_tot`, `m_act`: log total and
active parameters in billions; `c_hbm` in GB, `c_bw` in TB/s, `c_fp8` in PFLOP/s), with the catalog names that stand for each. It is a record
of what the stage was fitted on and is never an input: `blis front` derives every case figure from the catalog's model graph and chip entry and the
Result's workload, with the function (`figures.go`, `ParametersOfGraph` and `ChipFiguresOf`, and `cmd/front_case.go`) that the training table's
figures are held to. The writer refuses a table row whose figures differ from that function's output for its model and chip, naming the row and
the figure (`blis front figures --model --chip` prints them), so training and serving cannot diverge; `figures_test.go` holds the record to the
function for every model and chip. A chip's HBM is the catalog's `MemoryGiB` in decimal GB (191.5 GB for the B200, whose datasheet says 180), its
bandwidth the catalog's `BwPeakTBs` (7.7 TB/s for the B200, where an earlier table said 8.0), its FP8 rate the catalog's dense `TFlopsFP8` over a
thousand. A model's parameters are counted from its graph: every GEMM's n x k, three n x k matrices for each expert of a grouped GEMM, the head,
and the embedding table once; the active count takes top_k of the experts and leaves the embedding out.

### The training support

`training_support` (optional; the writer records it: a dimension that is a column of the training table and varied within a training case; the instance count, router and scheduler are not columns, so they are never listed, `{"dimensions": {name: {min, max} or {values}}}`) records each configuration dimension that varied within the
training cases, with its range (DEC-5). The names are `decision.SupportDimensions`: engine, layout_kind, tp, ep, dp, pd, speculative,
max_num_seqs, max_num_batched_tokens, concurrency, instances, router, scheduler. A listed dimension varied; an unlisted one did not.
With it, `blis front` reports each dimension along which the points of a case differ in a class (design section 15.1): (a) varied in
training, no flag; (b) not varied, but modelled with the upstream's code (router, scheduler), with the simulator's own verdict beside
the stage's for every pair that differs only along such dimensions, disagreements marked (`class_b_pairs`); (c) neither, marked
extrapolated. The command never refuses on a class. An artifact without `training_support` is classified nowhere, and a case whose every
difference is class (a) is reported as before.

### No identifier is an input

The stage reads what a case is, never which one it is (DEC-4, design §15.3): no feature names a model, a chip or a data source. Model and
chip enter as measurable properties (size, memory bandwidth, peak rate), and the data-source code the first stage took as its 29th input is
gone (28 features). `contract_test.go` holds this: no feature name has an identifier word, a `Point` has no field beyond the listed numbers,
no feature reads a point's label, and `LoadStage` refuses an artifact that lists `src`, `source`, `model_id` or `chip_id`.

## The writer

The artifact is written offline, in the way coefficients are (§9), by `substrate/tools/frontfit/frontfit.py`, which
`blis front fit` runs; its tests are `substrate/tools/frontfit/test_frontfit.py`. Given the shipped training table (`--base`, with no `--measured`) it
writes the shipped artifact, grading it out of fold (each of the 35 model-chip groups is removed from every fit and graded by the models fitted
without it; `chosen.grades`), and on macOS the models byte for byte (arm64 and x86-64 agree to
1.2e-7 on the parity fixture). On Linux the hash is the same and the column sampler draws differently, so the
forest differs, by up to 0.095 in probability on the fixture. `artifact.json` records the writer's commit and the
content hash of the training table the models were fitted on (DEC-5). CI refuses a change under `substrate/decision/artifact/` whose
`artifact.json` has no held-out grades, or whose grades are lower than those of the artifact it replaces by more than a margin (`prcheck artifact`).
The writer:

- refuses a row that names no ledger unit, or a unit the ledger does not list (DEC-2); it never keeps such a row, and never leaves it out silently.
  The shipped table's 1,153 such rows and its 6,559 rows of the two training-only sources (a point there is a median over many records and names
  no unit) are not in the table of this release; the counts are in the pointer's record of what was left out;
- fits each model on the fit-role pairs only: a pair joins two points of one case that hold the same role, so a fit point and a select point are
  never paired; the select job chooses each model's form among the three candidate forms by log loss on select-role pairs, of the model fitted on
  the fit pairs; the error job reports the log loss and accuracy of the fitted models on validate-role pairs (none in this ledger yet: the roles
  validate and select are drawn by the seed-holding jobs, and only fit and anchor are published, so a unit is fit when it is on the published
  fit list, select when its legacy side is FIT and it is not, and any other unit is held, anchor or undetermined and trains nothing);
- reads each row's objectives by their descriptor (the pointer's `objective_sets`): a registry metric, a scope and the version of the metric's
  definition. The stage's objectives are total tokens per second per GPU, `interactivity_p90` (1000 over the P90 over requests of each request's time per
  output token) and `ttft_p90_ms`, all at cluster scope. A case whose rows state one objective by two descriptors is refused, naming the source,
  the row and the objective; a case whose rows state an objective by another descriptor than the stage's (a median, a figure the registry does not
  define) is never paired on a front that uses it, and the artifact's `chosen.objectives` counts the points by source and set;
- gives the models the 28 pair features this package computes (`PairFeatureNames`). The calibration
  stage's columns, the adjusted-TTFT column and the engine-version columns are not inputs.

A new artifact lands only with its held-out decision grades against those of the artifact it replaces and
of the simulator alone (DEC-5, VAL-6).

## Tests

- `combined_test.go`: parity of the combined probabilities, memberships and front against an independent
  Python computation on real points (`substrate/decision/testdata/combined/parity.json`, written by `substrate/decision/testdata/gen_parity.py` with `substrate/decision/testdata/pairlib.py`, whose
  pair features equal those the training pipeline wrote in `substrate/decision/testdata/features.json`; tolerance 1e-6); DEC-3 for
  points the simulator refused; DEC-4 for the combined rule; the loader's refusals.
- `frontset_test.go`: the front rule on acyclic cases (equal to the one-half rule), a three-cycle with no outside dominator (all on the front),
  a cycle dominated from outside (off), and that no case has an empty front, over random pairwise probabilities.
- `contract_test.go`: no model, chip or data-source identifier is an input (above).
- `stage_test.go`, `artifact_test.go`, `xgboost_test.go`: the simulator model alone, the evaluator and
  schema version 1, on `substrate/decision/testdata/` (the fixture artifact is written by `substrate/decision/testdata/gen_artifact.py`).
