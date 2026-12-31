---
name: blis-vllm-upgrade
description: Move BLIS to a new upstream vLLM tag or commit with `/blis-vllm-upgrade <tag or commit>`. Ports every upstream change that BLIS models, keeps every feature and every answered setup, proves conformance against the real vLLM with the oracle, protects accuracy with a tiered check, refits coefficients when the release needs it, and updates the catalog. Delivers one draft PR, with the upgrade checklist in its description.
---

# BLIS vLLM upgrade

Input: an upstream vLLM tag (`v0.35.0`) or a full commit. Forks are out of scope. Output: one draft PR in inference-sim that makes the new release the one BLIS runs, with the evidence below in its body.

Related:
- Design discussion: https://github.com/inference-sim/inference-sim/discussions/2775.
- The onboard-model skill (.claude/skills/onboard-model/SKILL.md, #2778) adds a model at the current pin. It reports when a model needs a newer vLLM, and does not move the pin. This skill moves the pin.
- `.claude/skills/blis-pr-review/SKILL.md` is the self-review. The auto-review skill (.claude/skills/auto-review/SKILL.md) is the team review loop: comment `/auto-review` on a pull request.

Run the commands below from `engines/vllm/`, as CI does. The exceptions run from the repository root: `engines/upgrade/upgrade_report.py`, `go test ./internal/repocheck/` and `python -m pytest substrate/registry/validator`.

The commit SHAs cited below are on inference-sim#2890. inference-sim squash-merges, so after #2890 merges, fetch them with `git fetch origin pull/2890/head`.

## The finish line (one goal, checked by running)

The upgrade is done only when ALL of these are true. Never defer one to a follow-up issue. The one deferred part is the full accuracy check of finish 4 (the api-nightly preview and Tier C below): the PR author runs it after merge, and a regression it finds gets its own issue and fix PR. The maintainers decided this on inference-sim#2890 (comments 7526662865 and 7527250459).

1. **The new release runs.** The vLLM entry in `stack.json`, the oracle lock and every ported file name the new tag and commit. The dashboard's deployment set runs on the new release: each answered point is still answered. The one exception is a point that uses a feature the new release removes or breaks upstream. It may become refused by name, but only with the upstream commit cited and the point listed in the PR. Such points are the only loss allowed by finishes 3 and 5.
2. **Conformance holds.** Every oracle tier passes at zero mismatches against traces recorded from the real vLLM at the new commit ([VLM-1](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s5-2); the `oracle-vllm` workflow, `.github/workflows/oracle-vllm.yml`, jobs `oracle-scenarios`, `oracle-inertness`, `oracle-fuzz`). Every trace that changed has a `golden-reviewed: <trace>: <reason>` trailer with the upstream reason ([FID-3](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s7-7)).
3. **No feature is lost.** `engines/vllm/surface.json` and `engines/vllm/fields.json.gz` (the field list, committed gzipped) are regenerated from the new tree (`engines/vllm/tools/surface/gen_surface.py`, `engines/vllm/fields/gen_fields.py`, piped into `python3 -I oracle/goldengz.py store fields.json` as `engines/vllm/README.md` shows). Every new or changed item is modelled, proven inert, or refused with an issue ([VLM-3](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s5-2), [VLM-4](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s5-2), [VLM-7](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s5-2)). Nothing that was modelled before becomes "not modelled", except a feature that upstream removes (finish 1).
4. **Accuracy does not drop where the measurements fit the new release.** The PR merges on green CI, the per-stage sample checks and the approvals. The full check (the api-nightly pre-release preview and Tier C below) runs after merge, not per PR. No schedule starts it: the PR author (or the upgrade agent) dispatches it on the merge commit, and posts its results on the merged PR. The reason: Tier C's verdict is `unjudged` today (Tier C step 7), so it cannot gate a PR. api-nightly's cron scores the next tagged stable release on its own, so it is a backstop after the release, not this check. An accuracy regression found there gets its own issue and fix PR. The full check shows no lost point and no worse error, with the gates written down before the data. It gates only on points whose recorded image or revision is the exact target commit (or an equivalence the ledger grade permits, stated with its reason). Points measured on any other vLLM, older or later, are reported, and a worse figure there is filed, not used to block. If a lane has no target-valid point, it is marked unjudged, and a maintainer approves it explicitly in a comment on the merged PR; it is not reported as "no worse". A correct port can move away from an old measurement when upstream really changed, and a verification change is never rejected for exposing an error elsewhere ([X13](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s4-proc), [VAL-11](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s9-4)). Oracle conformance (finish 2) decides whether the port is correct.
5. **Coverage does not drop, and grows where the release allows.** Count answered points per source (accuracy dashboard, InferenceX, configiq) before and after. Upstream-forced refusals (finish 1) are counted apart and do not count as a drop.
6. **The catalog is current, and the coefficients fit.** Catalog entries are added for models the release newly supports. If the release changes a priced kernel so much that the old coefficients no longer fit, the same PR refits them as its last stage. The port and the refit are judged apart ([DEV-12](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s8-10)): the port by the stages scored with the old coefficients, and the refit by its own held-out gate (step 5).
7. **Cost does not regress.** On one pinned real-size agentic replay, run on the same machine for both pins, take the median of 3 runs of wall time, CPU time and peak RSS. The gate is at most +10% on each, written down before the runs. Measure with `/usr/bin/time -v` on Linux or `/usr/bin/time -l` on macOS, and the live heap with `GODEBUG=gctrace=1`.

## Steps

### 0. Scope (about 10 to 30 minutes; the v0.35.0rc0 dry run took 10)

- Resolve the input to a full commit. Read the old pin from `stack.json`. One build runs one vLLM commit ([LIF-6](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s14-2), `cmd/engine_select.go`), and a scenario states no engine version. So a model that needs a newer vLLM needs this skill, a full upgrade for every model. Older releases stay available through older inference-sim tags, so there is no compat engine to keep.
- Write the metric manifest for the new commit. Run it from `engines/vllm/`, because its default paths are relative to that directory: `go run ./cmd/metricsmanifest -vllm <vllm@new> -out <manifest>`. It fails on a metric family that `engines/vllm/cmd/metricsmanifest/classes.json` does not classify; classify it first.
- Write the kernel implementations table for the new commit, from `engines/vllm/`: `python3 -I kernels/regen.py <new tag or commit> --out <kernel_impls.json>`. Without it the report compares the committed table with itself, and the kernel and coefficient parts come out empty.
- Run the upgrade report against a vLLM checkout at the new commit (Python 3.10 or newer, because vLLM's source uses `match`):
  `python3 -I engines/upgrade/upgrade_report.py --engine vllm --repo . --source <vllm@new> --old-source <vllm@old> --manifest <manifest> --new-kernel-impls <kernel_impls.json> --demand <demand.json>`.
  The `--source` checkout must also hold the old pin. The report derives the new field list from `--source`; `--new-fields` is optional. The generators fail closed on a new upstream structure (for example a new loader, or new config base classes). Fixing them is stage 0 of the upgrade.
  It lists:
  - the surface items added, removed or changed, with "unstatused" for the undecided ones;
  - the fields added, removed or changed;
  - the ported files whose upstream file changed (with renames), the changed upstream files that a Go comment cites (`source.cited_files_changed`), and the code paths and kernels whose hash changed;
  - per catalog model, its support before and after;
  - the coefficients that no longer name a kernel of the new commit.
- Treat the report as a starter, not as the full list or the truth. Cross-check it against `git diff -M --name-status <old>..<new>` (with `-M`, so renames show both names) of every vLLM path that any BLIS file cites, in a provenance header or in a comment, and against the regenerated `surface.json` and field list. Fix the script when the two disagree. The upgrade also goes beyond the report: add every new-release feature that InferenceX, configiq or a private report uses, even when the report does not list it.
- Build `demand.json`, which says which settings measured runs use: `{"<vLLM field>": {"<value>": <points>}}`. Write field names exactly as the field list writes them (bare names, no `env.` prefix), and values as they appear in it (for example `true`, not `"True"`). Build it from InferenceX, configiq and the accuracy dashboard. If the user gives a private report that the agent can read, add its demand too. Call it a "private report" in all outputs, and never name its source, models or numbers. Never commit private data (including a `demand.json` built from it) and never paste it into the PR. Keep it outside the repository.
- Write the upgrade checklist in the PR description (not as a file in the repository) from that report: one row per item, with the Go file, the decision (port / inert / refuse + issue), and its status. Keep it short. It is the checklist, not a report.

### 1. Move the pin (mechanical, one commit)

- The vLLM entry in `stack.json`, written with `go run ./internal/stack/cmd/stackgen` (it also writes `cmd/blismain/stack.json`); `engines/vllm/oracle/requirements.lock`, then `engines/vllm/oracle/lock.sh`; the Upstream record in `engines/vllm/internal/upstream/upstream.go`.
- Copy the new kernel implementations table over `engines/vllm/kernel_impls.json` (CI checks it: "kernel_impls.json is current for the modelled release").
- Version strings and provenance headers: `python3 -I tools/reversion/reversion.py <old> <new> --header <old commit> <new commit> --write <files>`.
- Re-record the oracle goldens at the new commit with the runners (`BLIS_VLLM_ALLOW_GOLDEN_UPDATE=1`, see `engines/vllm/oracle/README.md`). Refresh their provenance from CI's environment with `.github/workflows/oracle-traces-vllm.yml` (`workflow_dispatch`). Check the oracle environment on CI:
  - If an oracle process pool is sized with `os.cpu_count()` alone, size it from the pod's CPU quota instead: the fewest of the cgroup CPU quota (`cpu.max`), the CPU affinity and `os.cpu_count()`. Use a `ProcessPoolExecutor`, so a dead worker fails the run. On the 4-CPU runner pods of 224-CPU nodes, a pool of 223 workers that each import vLLM wedged all 6 self-hosted oracle runners (proven in a0742160a4ed4ec2280dae1f7da91921c4f8684d).
  - If vLLM refuses to start on x86 CPUs ("requires Triton (triton-cpu)"), add a shim that sets `HAS_TRITON` as vLLM's CPU build does, and a test that keeps the shim working (0982f2496e89ada2a2d5c9a8328d5fcda5017b4c, 76f31821efcf278960f7c3adc5fcc33de8de07c2, 6a8db258e98acb1d8191df1c1d41429f00300e24).
  - A runner whose vLLM code walks a set of hashed keys starts through `fix_hash_seed` (`engines/vllm/oracle/fixed_hash_seed.py`). Without it, the goldens change order between runs (294149caeb7fe3308eeae15421613dcce6fc91eb, `run_tiering.py`).
- Run a canary immediately: one `blis run` and one `blis replay` on the new release. If they do not run, that is the first thing to fix, not a follow-up.

### 2. Port, in small pieces

Group the checklist rows into about 4 to 6 **stages** in dependency order. For example: (1) the scheduler and KV; (2) connectors and offload; (3) spec decode; (4) DP and EP; (5) catalog models; (6) the refit, only if needed, always last. Stages 1-5 are scored with the old coefficients, so their tables judge the port alone, before any coefficient changes. Each stage is a series of small **steps**, one per row. For each step:
- Port the upstream change line for line. Keep vLLM's licence header and the provenance line.
- Run the oracle tier for that row and the targeted Go tests locally. Get zero mismatches before the next step.
- **What to port.** Start fresh at every upgrade: go through every feature and setting of the new release (the regenerated `surface.json` and field list). Do not inherit old labels; they may be wrong or out of date. Each item gets a decision for this release, with its reason and its evidence (code at the new commit, a test, or a run) in the checklist.
  - **Must port:**
    1. Every modelled feature that the release changed.
    2. Every feature that InferenceX or configiq runs use, on the newest versions they run, nightlies included. A release usually has no public runs yet, so the newest runs stand in for it.
    3. Every feature a private report needs, when the user gives one.
    4. Every new default that changes existing scenarios.
    5. Every feature that a catalog model needs to run on the new release.
  - **Also port, when cheap:** a new option of a part that is already ported, if the oracle can test it in the same stage.
  - **Follow-up:** a feature that needs a new subsystem (a new connector or a new kernel model) and that no measured run uses. Put it on the "not delivered" list. A feature that a measured run uses is must-port even when it needs a new subsystem.
  - A must-port item is never moved to "not delivered". If one is truly stuck, stop and ask the user.
  - **Inert:** a changed item that does not affect timing or memory. It needs a passing inertness proof at the new commit ([VLM-3](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s5-2), `engines/vllm/oracle/inertness/`) before it is labelled inert.
  - **Not delivered:** keep one list in the checklist for everything else. Each item has a clear reason (out of scope, or a gap and what it needs), checked against the code at the new commit. Decide the list again at each upgrade; never carry it over. Open one tracking issue per upgrade with the whole list. BLIS refuses each item by name when a scenario sets it, and the refusal cites that issue. Never ignore an item silently.
  - Double-check every decision: re-read the upstream code, then prove it with a test or a run.
- **A rule that moves upstream.** When the release moves a scheduling rule to another component (at 3b3ffc97 the prefill cadence moved from the Scheduler into the engine core), find every BLIS guard that read the rule in its old place and point it at the rule's new home. Prove the guard still fires for both loops, closed (`--concurrency`) and open (`--rate`).
- **The byte gate runs on arm64 and amd64.** arm64 fuses `a + b*c` into one FMA and amd64 does not, so the last bit differs. Write `a + float64(b*c)` (design [X6](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s4)), and run the byte gate with `GOARCH=amd64` too, under Rosetta on a Mac (781c188b0b5b87da4e373e4a05c084a058b61d97).
- Commit after every step. CI and the sample accuracy check run once per stage, not per step (step 3).

**When the port is finished** (after the last port stage, before step 3's port-only checkpoint):
- Re-record the agreement space at the new pin. The ratchet (`internal/ratchetcheck`) must take the new counts as the baseline only when they were recorded at the head's `upstream.Commit` and count 0 `accepts_refused` cases; any other re-record still runs the count ratchet. If the ratchet does not have this rule, add it (proven in 9a344bce64f409faeb91152c88f0b804f288ee2e).
- Add the outgoing pin to the old-vLLM gate. Do it here, not in step 1: the gate runs in CI, and each stage must pass CI. The gate knows only two fixed lists in `internal/repocheck`: `OldVLLMCommits` (7-character commit prefixes) and `OldVLLMNames` (release numbers and package names). Add the old pin's 7-character commit prefix to `OldVLLMCommits` and its release (for example `0\.35\.[0-9]` and `v0_35`) to `OldVLLMNames`. Without this, the gate cannot catch a file that still names the pin this upgrade replaces. If `internal/repocheck` has no old-vLLM gate (a test that fails when a file under `engines`, `substrate`, `sim` or `cmd` names an old vLLM commit or release), add one with these two lists. If the gate skips JSON, `.gz` (read decompressed) or testdata, extend it to read them (dfa85e3dd1bdab878c43c5d64da7cee640d3c6b5).
- Run the old-vLLM gate with `go test ./internal/repocheck/` (the bullet above added the old pin to its lists). Re-cite or regenerate each finding. Add a line to the gate's allow list only for a comparison kept on purpose, and its reason names the file:line (and test) that keeps it (a9a40e09b65c0bf8a26002ca224893083c990383, 3db6651d57647854c421a1a7a41a490c34bc640b). Run it again on the final head, after any refit.

### 3. Check accuracy in tiers (the full dashboard is too slow to rerun per change)

Simulating is cheap and scoring is slow. So simulate first, and score only the points whose Result moved.

- **The sample:** a stratified list of about 45 dashboard deployments, one per model family × engine × layout. Each deployment is tagged with the features it uses: DP, EP, P/D, connector, spec method, offload tier, KV spec type (Mamba, SWA, MLA), attention backend, chip and agentic. Generate the list and its tags with a script from the dashboard's deployment index, and rerun it at each upgrade, so the list follows the dashboard. Commit the list only if the index is public; otherwise generate it at run time.
- **Per step (local, about 1 minute):** run the canary set, one scenario per family (dense, MoE + EP, DP, P/D, spec decode, offload, hybrid Mamba, agentic). Each must run, and each Result's `revisions` must name the new vLLM commit. Nothing is scored.
- **Per stage: impact-based sample check.**
  1. Tag the stage's rows with the features they touch (from the upgrade report: changed ported files, code paths, surface items).
  2. Select the sample deployments whose tags overlap, plus 2 controls that should not move.
  3. Simulate them on the commit before the stage and on the commit after it. Compare Results byte for byte, minus `runtime`, `revisions` and catalog hashes.
  4. A control that moved means the impact map is wrong. Widen the selection to the whole sample.
  5. Score only the deployments that moved, against the gates written before the data (for example: no point lost; TTFT within ±10% per point; TPOT within ±1% per point). Explain any larger move by an upstream change in the checklist, or treat it as a bug.
- **After the last port stage (stage 5), before any refit commit:** simulate the whole sample against the old pin, and score only what moved. This is the port-only checkpoint: it catches interactions between the port stages, with the old coefficients.
- **After the refit stage, if one ran:** score the refit alone, against the port-only checkpoint, with its own gate (step 5).
- **Tier C (after merge, not a merge gate, on the merge commit):** the accuracy dashboard's held-out gate, old build against new build. The PR author (or the upgrade agent) dispatches it by hand, with the full lane, after the PR merges; no schedule runs it (gate-candidate.yml has only `workflow_dispatch`). Its verdict is `unjudged` today (step 7), so it cannot gate a PR. The dashboard is a separate repository (inference-sim/accuracy-dashboard), so its files are named here as plain text. Follow its gate README (docs/m3/gate/README.md there), in this order:
  0. **Preflight.** Check on the dashboard's main that the gate can evaluate at all: the seed environment is provisioned, and the gate ledger (state/gate/ledger.json) has a non-null criterion ceiling and a non-null evaluation budget. If any is missing, stop and ask a maintainer; the gate refuses every evaluation until they are set. Never report Tier C as run.
  1. **Base run.** After merge, and right before step 2, dispatch gate-candidate.yml on the dashboard's main, with a `today` and a `label`. Record the exact dashboard commit it ran on (B). Its summary prints the measured table's SHA-256.
  2. **Candidate branch, from B.** Right away, before main moves, create the dashboard branch for this change from B, not from a later main. The gate requires the base run's commit to be the candidate pull request's merge base (whole-run-gate.yml checks it), so never rebase this branch onto main or merge main into it afterwards.
  3. **Pre-registration.** Write it with that SHA-256 (its required `measured_sha256`) and the gates: no point lost; error not worse on points measured at the exact target commit; the per-point tolerances. Commit it to the dashboard's main through its own dashboard pull request, whose body has the line `Gate: not an accuracy change - <reason of at least 10 characters>`. It is never edited afterwards ([X8](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s4)).
  4. **Candidate pull request.** On the branch from step 2, move the simulator pin (SIM_REF in its .github/stack-pins.env) to the PR's merge commit on inference-sim main. Open its pull request with the line `Gate: pre-registration <id>` in its body, and apply the `gate-rule` label, which turns on its gate-rule check. Without the label the check is skipped.
  5. **Candidate run.** Dispatch gate-candidate.yml on that branch, with the same `today` and `label`. These runs hold no secret; each keeps a Predictions document.
  6. **Gate.** Dispatch whole-run-gate.yml on the dashboard's main with the pre-registration, the pull request number and the two run ids. It alone holds the partition seed and posts aggregates only ([D7](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s10-4)). A maintainer commits its ledger artifact to main, and gate-rule reads it.
  7. **Verdict.** Report the verdict the gate posts. If it is `unjudged` (today it always is, because the distance criterion is unjudged until per-request samples exist), post it on the merged PR as unjudged. It does not block the merge, which has already happened (finish 4). A maintainer acknowledges it there, by the README's maintainer exception, which names the pull request, its merge commit and the unjudged verdict. Never report an unjudged Tier C as passed.
  
  The agent never reads held units or private rows, and never runs PR code where the dashboard's secrets are. Points measured on other vLLM versions, older or later, are reported and filed, not gated; a lane with no target-valid point is unjudged (finish 4).
  - The full lane is api-nightly.yml's pre-release preview. Its cron does not run it: the cron scores the oldest unscored stable release. The PR author dispatches api-nightly.yml by hand on a scratch dashboard branch, with `sim_commit=<merge commit>` and `configiq_preview=true`, right after merge. That run commits data/ and state/ to the scratch branch only. configiq's scorecard (score-configiq.yml) is reported next to the gate; it is not the held-out gate and does not decide finish 4.
  - When the preview and Tier C (if its preflight allows it) are done, the PR author posts the Tier C table and the full-lane results on the merged PR. If the preflight stops Tier C, post that instead. The task stays open until both are posted.
  - If Tier C or the full lane finds an accuracy regression: open its own issue and a fix PR, get it reviewed, and run Tier C again on the fix.
- Read the numbers yourself. Do not trust a status line.

### 4. Coverage

- Before and after, count answered and refused points per source, and group the refusals by reason (missing coefficients, missing drafter, unmodelled setting, missing model).
- The report's demand section says which refusals the new commit can answer. Port those settings first. Report the change by reason. Coverage never drops.
- The dashboard must read every setting the new pin models. A modelled field that a run sets and the ingest cannot place is `setting_differs`. That is a run fault, not a refusal: the point goes to `failed.jsonl`, and the night publishes nothing (accuracy-dashboard orchestrator/ingest/CONTRACT.md "Failed points", [COV-8](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s11-9); `refused_faults` and `PublishRefused` in orchestrator/build_summary_v2.py). At 3b3ffc97 this hit 74 of the 85 answered points, all from runs already measured: DeepSeek-V4 22, Kimi-K2.5 13, MiniMax-M3 39 (accuracy-dashboard PR 230, merged as aa8a0faaaf0b17280ebf4aaa7eee8e260916f6b7).
- The rule, the same in the onboard-model skill: every modelled field that a measured run or a catalog recipe sets gets its entries in accuracy-dashboard's orchestrator/ingest/settings.py before the pin move lands: a `LOCATIONS` entry, a `VLLM_BLOCK_MOVES` move if vLLM nests it in a config block, and a `MODELLED_ONLY` entry, so older releases that do not model the key still score. When no committed log sets the field yet, add a `test_locations.py` case for it. File only fields that nothing sets. Prove it: score the committed logs with the old and new ingest, and list the new `fields.json`'s modelled fields that have no location. accuracy-dashboard#232 lists recipe fields that still need placing (the Ergo recipe sets 4 of its 5).

### 5. Refit and catalog

- Start from the report's coefficients part: the coefficients whose kernel code changed. If the port's tables (stages 1-5, old coefficients) show that they no longer fit, for example after a new default attention or MoE kernel, refit them in the last stage of the same PR. Keeping the refit in the PR means the new release never merges with prices known to be wrong.
- The refit stage is a validation change inside the PR, judged on its own ([DEV-12](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s8-10)):
  - its own commits, after the port's tables are posted;
  - the release's own measurements (vLLM CI performance runs, InferenceX rows at the new version), each with its source URL plus commit or sha256;
  - training on fit rows only (the fit list is published; select roles stay secret). Model selection uses only the select job's aggregate output ([D7](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s10-4));
  - a success gate committed before it reads held-out data ([X8](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s4));
  - scoring on held units only through the dashboard's gate job ([D7](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s10-4)).
  
  Keep the old coefficients if the refit is not better. The PR states both change classes and shows the two sets of tables apart.
- **A coefficient that is not refit.** A coefficient re-keyed to new code that changed, with no measured point on it, is a transfer, not a calibration: `method: transferred`, `fitted: false`, `transferred_from` with the old CodeID, and a `transfer_rule` that names the changed functions (9cbe978fc3c15ee8ef42035f1f1aac80c140e8b4). When a method changes, update the registry validator's tables in the same commit (the fitted-count ratchet in `substrate/registry/validator/test_coefficient_properties.py`, and `test_host_overheads_code_keys.py`), then run `python -m pytest substrate/registry/validator`. Tests that need fetched curves run on CI only (6dadf49a440cb7b6a48f2ed670c3b1ee629bcddd). Name the old code by its CodeID, never by the old pin's commit, or the old-vLLM gate fails once the pin has been added to the gate's lists at the end of the port (c59ffab3d087bcecdd425c13ac76c7c7de9ab2f6).
- Catalog: add the models the release newly supports and the dashboard measures. For each one, run phases 1, 2, 4 and 5 of the onboard-model skill (#2778) at the new pin. This upgrade moves the pin. Its Phase 3 asks for an explicit go-ahead before a refit; the refit stage of this skill is that go-ahead. Check [FID-7](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s7-7) for each one by hand; its CI check does not exist yet.

### 6. PR and review

- One draft PR. Its body has:
  - the old and new pins (full SHAs);
  - the checklist;
  - the conformance results;
  - the per-stage sample tables, against their pre-written gates (the Tier C table and the full-lane results are posted on the merged PR after the post-merge runs);
  - the coverage change by reason;
  - the refit tables (if a refit stage ran), apart from the port's tables, and the catalog evidence;
  - the cost table.
- Commit messages, comments and PR bodies name an upstream pull request as "vLLM PR 72024". Never write the repository-qualified form, a bare `#N` (it links an inference-sim issue) or a vLLM URL: those make links and backlinks on the wrong project (bcb51416ed83d565d03367110fb31673b55ea2a1, c912262955741a3f21f413e523e00a5fca2226ee).
- Self-review with `/blis-pr-review`. Check the change against the design's rules (the version linked at the top of `AGENTS.md`), with the invariant registry (`substrate/contracts/invariants/`) for each rule's scope and checks, and against the cost table. Fix what it finds.
- Team review: a maintainer comments `@claude /auto-review` on the PR (#2784). It reviews again after each push or comment, until the PR is merged or closed. Answer every finding with a fix or with evidence.
- The PR merges on green CI, the per-stage sample checks and the approvals. Never merge it yourself.
- Right after merge, the PR author (or the upgrade agent) dispatches the full lane and Tier C (step 3) on the merge commit, and posts their results on the merged PR. A regression gets its own issue and fix PR.
- After the release: bump the downstream pins (for example blis-config-search) and run their smoke checks.

## How to run it: a lightweight PR workflow, not a long loop

One agent delivers the PR in chunks. It does not run as an open-ended loop.

1. Work in a git worktree on a new branch. Open the draft PR first, with the empty checklist in its description.
2. Work test first. For each checklist row, write or re-record the oracle trace or the Go test that fails at the new commit, then port until it passes.
3. Commit after every step. Push at the end of each stage, so CI runs once per stage. Fix CI before starting the next stage.
4. Run accuracy in stages, not on every commit:
   - the canary on every step (local);
   - the impact-based sample check per stage;
   - the whole sample after the last port stage, before any refit; the refit scored on its own after it;
   - after merge, dispatch the full lane and Tier C on the merge commit; post their results on the merged PR.
5. Self-review at the end of each stage. Do the full self-review before asking for team review.

Lessons from the 0.32 port:
- **One goal.** The PR's finish line is the list above, and the agent cannot defer any of it. The 0.32 loop built the new engine on the side and filed "run on 0.32" as a follow-up.
- **Track progress by oracle conformance:** count the oracle traces that match the real vLLM at the new commit, and the checklist rows that are done. Do not count commits or CI runs, and do not count "it runs": after the pin moves, every Result names the new commit before anything is ported.
- **Time boxes:** about 30 minutes at most for a survey. Run one mutation sweep, at the end. Do one final verification, not repeated wording passes. While work is in progress, fix only blocking issues.
- **No overlap:** do not run parallel agents on the same files. Keep fewer than about 20 uncommitted files.
- **Supervise:** the person who launched the agent checks every 5 minutes. After 10 minutes with no new commit and no new running deployment, ask what blocks it.
- **Scope:** inference-sim models events and time; the vLLM port models vLLM's decisions only. Draft PRs only.
