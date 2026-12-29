# Stewarding a chip: grids, attempts, the candidate gate and support levels

This guide is for a chip's steward (design LIF-8, D12, VAL-6). It starts where the ledger's
[Stewarded sources](../../catalog/ledger/README.md#stewarded-sources) section ends: the steward
has a stewardship record, an approved measurement space for each engine, and a stewarded source
in `catalog/ledger/sources.yaml`. The field tables below are checked against the published
schemas (`blis schema stewardship-grid`, `blis schema stewardship-attempts`) by
`ledger/cmd/ledger`'s `TestTheStewardsGuideStatesEveryField`.

Every command runs from the `substrate` directory, offline and with no secret, except where it
says a job runs it.

## 1. A grid is drawn

A grid is a set of configurations of the space in force, drawn from the partition secret, at
which the steward measures. Nobody chooses it, and nothing about it can be known before the draw.

- **Release grid.** A release grid is drawn only when the steward asks for one, by a pull
  request adding `catalog/stewardship/requests/<chip>-<engine>-<n>.yaml`, `n` counting from 1
  with no gap (the next request of the chip and engine takes the next number):

  ```yaml
  kind: ReleaseGridRequest
  chip: example-npu
  engine: vllm
  ```

  A request names no release. CI checks the chip is stewarded and the engine has a space in
  force, and the stewardship-approval check (below) that the pull request's author or a standing
  approver of its head commit is a member of the chip's steward team; a merged request is never
  changed or removed. Each night, and when dispatched, the release-grids job
  (`.github/workflows/ledger.yml`) answers each unanswered request once, with a release grid of
  the newest release published at the draw, drawn from main's stewardship records; a release
  that ships between the merge and the draw is the one drawn. When the chip and engine already
  have a grid of that release, it answers the request and no second grid is drawn. The draws
  record names the grid that answers each request, and CI refuses a request answered twice or a
  release grid that answers none. A steward who does not ask owes
  nothing: no grid is drawn, nothing lapses, and the chip keeps its level while the releases move
  none of its prices (section 4). A measured attempt on a release grid is a prospective anchor
  unit of the release. It judges the release version (`vX.Y.Z`), so the dashboard scores the
  same release, and records the commit the release's tag names. A grid whose version never
  became a published release is void: no job judges it.
- **Candidate grid.** When a steward's pre-registered candidate (step 3) merges, the gate job
  draws one grid for it. Its configurations are held: they judge the candidate and no fit reads
  them.

Each draw takes `min_points` deployments (`registry/gates/defaults.yaml`) whose role keys draw
the grid's role and that no earlier grid of the chip and engine drew, so a key judges once, and
for each one concurrency of the space, drawn with it. A deployment is a configuration without
its concurrency: every concurrency of one shares its role key. The
moment a grid is drawn, the drawing job's `record-draws` job appends it to the draws record,
`draws.yaml` on the branch `stewardship-draws`, which only that job pushes. The budget, the keys
already drawn and the one release grid per release are counted from the record, and CI refuses a
committed grid the record does not hold, so a grid comes only from a job. The job's bot commits
the grid under `catalog/stewardship/grids/<chip>-<engine>-<index>.yaml`; a merged grid is never
edited, and every job that holds the secret draws it again and refuses it if it differs or its
seal does not match. A space too small for a draw is reported and grows by a new space version.

### Grid fields

| Field | Required | Meaning |
| --- | --- | --- |
| `kind` | yes | `StewardshipGrid` |
| `type` | yes | `release` or `candidate` |
| `chip` | yes | the stewarded chip |
| `engine` | yes | the engine whose space the grid was drawn from |
| `space_version` | yes | the space version in force at the draw |
| `index` | yes | the grid's number among the chip and engine's grids, from 1 |
| `judges` | yes | the release version (`vX.Y.Z`), or the candidate's `values_sha256` |
| `commit` | no | for a release grid, the commit the release's tag names, at which the release-grids job drew the grid |
| `candidate` | no | the pre-registration a candidate grid judges |
| `drawn_at` | yes | the draw time, RFC 3339 in UTC |
| `deadline_not_before` | yes | 60 days after `drawn_at` |
| `partition_version` | yes | the partition version of the secret the grid was drawn with |
| `seed_sha256` | yes | the SHA-256 of that secret |
| `configurations` | yes | the drawn configurations, in the space's order |
| `seal` | yes | the secret's HMAC over every other field; an edited grid does not verify |

## 2. Attempts are submitted

The steward measures each configuration of the grid and submits every attempt, a failed one
included, in a submission file `catalog/stewardship/attempts/<grid>/<name>.yaml`. The data stays
on the steward's own host; the file pins it by SHA-256. The reference harness writes the file:

```bash
MEASURE=./my-benchmark.sh ledger/templates/harness.sh GRID SOURCE fingerprint.yaml sha256:<image> https://data.example.com/npu catalog/stewardship/attempts/GRID/run-1.yaml
```

`MEASURE CONFIG FILE` is the steward's benchmark. The harness calls `ledger attempt` for each
configuration, which numbers the attempt (attempts at a configuration count from 1, starting at
the draw), stamps the fingerprint and pins the data; `ledger grid-status -configs catalog GRID`
lists the configurations. A merged submission file is never changed, so each pull request adds a
new file.

The data file a measured attempt pins is one JSON document, `schemas/steward-measurement.v1.json`
of the accuracy dashboard: `kind: StewardshipMeasurement`, the `configuration` measured, the
`requests` the benchmark sent (`input_tokens` and `output_tokens` of each), and the client's
`ttft_mean_ms` and `tpot_mean_ms` over them. The dashboard replays exactly those requests at the
configuration's concurrency; a file whose hash or configuration differs is not scored.

### Attempt fields

| Field | Required | Meaning |
| --- | --- | --- |
| `kind` | yes | `StewardshipAttempts` |
| `grid` | yes | the grid id; the file is in the grid's directory |
| `source` | yes | the stewarded source the measurements are filed under |
| `attempts` | yes | the attempts, in the order they were made |
| `attempts[].configuration` | yes | a configuration the grid drew |
| `attempts[].number` | yes | the attempt's number at its configuration |
| `attempts[].outcome` | yes | `measured` or `failed` |
| `attempts[].fingerprint` | yes | the environment fingerprint, field for field the space's |
| `attempts[].image_digest` | yes | the engine image the attempt ran, `sha256:<64 hex>` |
| `attempts[].data` | no | the data a measured attempt wrote: required when measured |
| `attempts[].data.url` | yes | where the steward hosts the file, an https URL |
| `attempts[].data.sha256` | yes | the file's SHA-256 |
| `attempts[].reason` | no | why a failed attempt failed: required when failed |

### When an attempt is submitted

An attempt's submission time is the `merged_at` time GitHub records for the newest pull request
whose merge changed its file on `main`, so an attempt appended to a merged file takes the later
time. Nothing the submitter writes is read: not a commit date,
not when the pull request was opened. A pull request opened before the deadline and merged after
it is late. The jobs build the times from the GitHub API (`ledger/stewardship-times.sh`), never
from a file a pull request changes.

### The deadline

A grid's deadline is the later of `deadline_not_before` and the first MINOR or MAJOR release cut
(`vX.Y.0`, a published release of this repository) after the draw. Until that cut exists the
deadline is not yet set and the grid stays open.

### How each attempt is judged

`ledger grid-status [-times FILE] catalog [GRID...]` classifies every attempt, in this order:

1. **late**: submitted at or after the deadline;
2. **misnumbered**: an attempt submitted earlier (by time, then file path, then entry) holds its number, or it follows a number with no attempt;
3. **over the repeat bound**: its number exceeds the space's `repeats`;
4. **wrong fingerprint**: its fingerprint differs from the space's;
5. **valid** otherwise.

Only a valid measured attempt is a prospective unit and keeps the held or anchor role its key
draws; every other stewarded unit whose key draws held or anchor takes no role. A drawn
configuration with no valid measured attempt at the deadline is a missing point. For a release
grid, `grid-status` lists the missing configurations; for a candidate grid it gives only their
count, since its configurations are held.

## 3. A candidate is pre-registered and judged

A steward who fits new values for its chip fixes them before their grid is drawn. The fitting
template writes the set, each entry with its method (`measured` or `calibrated`, never
`assumed`) and the fit units it read, and the pre-registration that names the values by hash:

```bash
VALIDATED=tpot_us RATIONALE="..." ledger/templates/fit.sh ID CHIP ENGINE SET_NAME FIT_UNIT,FIT_UNIT registry/gates/steward/sets/ID.yaml NAME=VALUE:UNITS:calibrated
```

The fit reads only units on the release's fit list (`catalog/ledger/published/fit.yaml`). The
pull request commits `registry/gates/steward/<ID>.yaml` and the set,
`registry/gates/steward/sets/<ID>.yaml`; `ledger candidate-hash -chip CHIP SET_FILE` prints
the hash the pre-registration records, the content hash of the set's entries scoped to the
chip alone.

When it merges, the gate job draws the candidate's grid. A chip and engine may draw two candidate
grids between two release cuts; the third is refused until the next cut. The budget is the
stewarded source's own and never moves the partition version.

After the grid's deadline the gate job writes the verdict under
`registry/gates/steward/verdicts/<ID>.yaml`. It refuses values that do not hash to the
pre-registration, a fitted entry that is not measured or calibrated, and a cited unit that is not
on the fit list. A missing point fails the candidate on every lane. Otherwise the candidate
passes only if every lane passes in the dashboard's scoring of the candidate grid
(`data/supplemental/steward/lanes/<ID>.json` in accuracy-dashboard, at a commit of its main that
the gate job's dispatch pins): the release's registry against the same registry with only the
chip's entries of the set the candidate's (`ledger candidate-set`), whose hash the lanes record
and the gate requires to be the pre-registered one. A lane passes only if the candidate's
held-out error improves on the release's there (VAL-6 Criteria); "not worse" is not enough. The gate job seals the verdict
with the partition secret; the release job refuses a verdict whose seal does not verify. The pull
request that lands a passing verdict lands exactly the pre-registered values in
`registry/coefficients/<SET_NAME>.yaml`; `ledger check-base` refuses any other.

## 4. Support levels and refresh items

Every night the dashboard computes a support level for each catalog chip and engine from
`ledger support-inputs` (design COV-14), naming the release whose prices it judged: **priced**
(the cost model prices it), **calibrated** (every selected coefficient is measured, calibrated or
not charged), **steward-checked** (a closed release grid judging the release, with no missing
point and no lane worse than the margin, has a band within the bound) or **validated** (independent
anchors at `min_points` role keys within the bound; they override the steward's). A level stands
while the releases after the one it judged move none of the chip's prices, still naming the
release it judged; a release that moves them, other than entries a passing verdict landed,
publishes no level above calibrated until a grid requested for a release with those prices
judges it. The stewarded band is published per chip with its interval,
beside the headline and never in it; the release publishes the stewarded sources' units on its
lists in `stewarded.yaml` beside the published lists, so the dashboard keeps them out of the
headline. A release grid's missing configurations are published; a candidate grid's only as a
count.

Each closed release grid is scored once, against the release it judges and the one before it
(COV-9); the dashboard writes its judgment (`data/supplemental/steward/judgments/<grid>.json`). At
the next release cut the release job takes the judgments from the dashboard commit its dispatch
pins, by SHA-256, and seals them (`ledger seal-judgments`); a closed release grid without one, or
whose judgment counts other missing points than the intake, stops the release. A unit the
scoring lost is counted apart (`not_scored`): it makes the lane worse but does not stop the
release. A unit the release before cannot price (a model, layout or chip it lacks) is
`unpaired`: it counts in the band from the release's score, stays out of the comparison and
regresses nothing. While the chip's latest judged release grid regressed, the release carries the
values of the last release whose grid did not, or, with none, of the release before the regressed
one, until a candidate drawn after it passes.

The stewardship nightly (`../.github/workflows/stewardship-nightly.yml`) opens one refresh item per
chip, engine and trigger: from the dashboard, a lane regression, a disagreement between the
independent and stewarded bands, prices that moved, or an engine upgrade; from the substrate
(`ledger steward-findings`), an entry of the chip served below calibrated while the ledger holds
fit units on it (`fit_available`), an entry keyed to a kernel no pinned engine release publishes
(`unmatched_entry`), or a space in force that no longer covers what is required
(`coverage_drift`; a merged space is never refused for it); and a steward team GitHub no longer
has. GitHub cannot assign an issue to a team, so the item carries the label `steward-refresh`
and mentions the team. Its window closes at the second MINOR or MAJOR release cut after it
opened. The steward answers an item by closing it before then, whether it fixed the cause,
requested a release grid, or accepts the lower level (a `prices_moved` item asks for no grid).
An item still open then, or closed after it, lapses: it stops the stewarded evidence
counting and the release's carry-forward of the chip's values, and refuses no run. An item of
the record (a missing team) lapses every engine of the chip. A steward whose items lapsed in two
consecutive windows is inactive: it gets no new item and its requests draw no grid; a window
that closes with no lapse starts the count again. Inactivity comes only from items left open;
requesting no grid is never a lapse. The
nightly also records each team's members and departures on the `stewardship-state` branch,
which the catalog check reads.

A request for a release grid is the steward team's: its pull request's author, or a reviewer
whose standing APPROVED review GitHub holds on its head commit, is a member of the chip's team in
the nightly's record, judged by the same check.

A new space's approver is the maintainer whose standing APPROVED review GitHub holds on the pull
request's head commit, with write access, judged on the day of that review
(`../.github/workflows/stewardship-approval-check.yml`, which main runs on each completed run of
`stewardship-approval.yml`, including one a review starts); `approval.by` must name that
maintainer. A pull request adds spaces and never modifies or deletes one, and leaves the
stewardship record of each chip it adds a space for as main holds it: the approver is judged
against the team and refresh window in force.

## Maintainer setup

- The secret `STEWARD_TEAMS_TOKEN`: a token with `read:org` on each steward's organization, for
  the stewardship nightly to read the teams.
- The GitHub environment `stewardship`, whose branch policy allows only main, holding the secret
  `STEWARDSHIP_DEPLOY_KEY`: the private half of a deploy key with write access. Only the
  record-draws job and the stewardship nightly run in it, to push `stewardship-draws` and
  `stewardship-state`.
- A ruleset on the branches `stewardship-state` and `stewardship-draws` whose only bypass actor
  is deploy keys, so no workflow's `GITHUB_TOKEN` can push them, and that blocks force-pushes and
  deletion: the catalog check, the draw budget and the release take their inputs from them.
- The commit status `stewardship-approval` as a required status check on main (with the merge
  queue, the same name: its `merge_group` run sets it).
- A CODEOWNERS entry requiring a maintainer's review for `.github/`, so no pull request changes
  a workflow, or adds one, unreviewed.
- At a release: dispatch the ledger workflow with `job: release`, `release` and
  `dashboard_commit` before the tag, as the published lists are committed then. Release grids
  need no dispatch: the nightly run of the same workflow draws the requested ones (`job:
  release-grids` draws them at once), recording the commit the release's tag names.

## Commands

| Command | Who runs it |
| --- | --- |
| `ledger validate catalog [FILE...]` | the steward, as CI does |
| `ledger grid-status [-times FILE \| -configs] catalog [GRID...]` | the steward |
| `ledger attempt ...` | the reference harness |
| `ledger fit-entry ...` | the fitting template |
| `ledger candidate-hash -chip CHIP SET_FILE` | the steward |
| `ledger candidate-set -chip CHIP -set NAME -values SHA256 -registry DIR CANDIDATE_SET` | the dashboard's nightly |
| `ledger preregister -id ID -chip CHIP -engine ENGINE -out FILE SET_FILE` | the fitting template |
| `ledger draw-grids (-release VERSION -commit SHA \| -candidate ID) -draws FILE ...` | the release-grids and gate jobs |
| `ledger record-draws -record FILE GRID...` | the record-draws job (`ledger/stewardship-draws.sh`) |
| `ledger steward-gate -candidate ID -lanes FILE -draws FILE ...` | the gate job |
| `ledger support-inputs -release VERSION=COMMIT (-tree VERSION=DIR... \| -repo DIR) -draws FILE ...` | the dashboard's nightly |
| `ledger teams`, `ledger members ...`, `ledger refresh-items ...`, `ledger steward-findings ...` | the stewardship nightly |
| `ledger seal-judgments -dashboard DIR -commit SHA ...`, `ledger carry-forward ...` | the release job |
