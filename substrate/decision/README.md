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
simulator errors (prediction minus measurement). It reads training rows only (DEC-2).
`Stage.Certified` certifies a pair when both points are answered on the front and the smaller of the
two margins of the simulator's predicted relation exceeds the bound, strictly; `blis front` also
withholds it from any pair with an estimated point. Versions 1 and 2 load, and certify nothing. The writer
computes the bounds in the same fit as the models (`frontfit.py --add-certification DIR --base POINTER` adds them to a version 2 artifact
and changes no model). Its test, `certify_test.go`, holds the decisions to those of the analysis that defined
them (`substrate/decision/testdata/certify/parity.json.gz`, written by that analysis's own code).

### The case context

`case_context` holds, for each model and chip of the training table, the case figures its rows carried (`m_tot`, `m_act`: log total and
active parameters in billions, null when the table had none; `c_hbm` in GB, `c_bw` in TB/s, `c_fp8` in PFLOP/s, as the table states them), with
the catalog names that stand for each. `blis front` gives a candidate the figures of its model and chip from it, so that its trees take the
branches its training rows took; a model or chip it does not hold is refused by name unless `--context` supplies the figures. It is the
training table's own figures, not the catalog's datasheet values, which differ slightly (the catalog's B200 bandwidth is 7.7 TB/s, the table's 8.0).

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
writes the shipped artifact, grading it out of fold (each of the 43 model-chip groups is removed from every fit and graded by the models fitted
without it; `chosen.grades`), and on macOS the models byte for byte (arm64 and x86-64 agree to
1.2e-7 on the parity fixture). On Linux the hash is the same and the column sampler draws differently, so the
forest differs, by up to 0.095 in probability on the fixture. `artifact.json` records the writer's commit and the
content hash of the training table the models were fitted on (DEC-5). The writer:

- fits both models of each front on every training row, with no unit held out for grading;
- checks every base row against the ledger and fits only rows whose unit is in the ledger with role `fit` or `select` (computed from the
  published lists and the legacy table, never read from the table's role string; a table that states another role is refused) and rows of a
  source the ledger classifies as training-only, `vllm-ci-perf` and `sglang-nightly` (DEC-2). A row in no ledger unit, of a held, anchor or
  undetermined unit, or of another source is left out; the count of each reason is in `chosen.ledger.rows_left_out_by_reason`. The shipped
  artifact: 4,606 of 13,259 rows left out (1,391 anchor, 2,046 held, 16 undetermined, 1,153 in no ledger unit), 1,546 fit and 517 select
  units and 3,546 training-source rows used;
- takes the hyper-parameters each front's cross-fit selected most often (the vote counts are in
  `chosen`);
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
