---
name: blis-sglang-upgrade
description: Move BLIS to a new upstream SGLang tag or commit with `/blis-sglang-upgrade <tag or commit>`. Checks that the target is not older than the pin, ports every upstream change that BLIS models, keeps every feature and every answered setup, proves conformance against the real SGLang with the oracle, protects accuracy with a tiered check, refits coefficients when the release needs it, and updates the catalog. Delivers one draft PR, with the upgrade checklist in its description.
---

# BLIS SGLang upgrade

Input: an upstream SGLang tag (`v1.0.1`) or a full commit. Forks are out of scope. Output: one draft PR in inference-sim that makes the new SGLang the one BLIS runs, with the evidence below in its body.

This is the SGLang counterpart of the vLLM upgrade skill (.claude/skills/blis-vllm-upgrade/SKILL.md, #2790). The finish line, the stages, the accuracy tiers, the refit rules, the cost gate and the PR workflow are the same. The steps below say where SGLang differs.

Related:
- Design: https://github.com/inference-sim/inference-sim/issues/2792 (with a dry run from the pin to SGLang `main` at `01bf6252265dd37b0e15ab2efef555b0d3461000`).
- The SGLang support of the upgrade report and of the reversion tool comes from #2796.
- The onboard-model skill (.claude/skills/onboard-model/SKILL.md, #2778) adds a model at the current pin, for both engines. It reports when a model needs a newer SGLang, and does not move the pin. This skill moves the pin.
- `.claude/skills/blis-pr-review/SKILL.md` is the self-review. The auto-review skill (.claude/skills/auto-review/SKILL.md) is the team review loop: comment `/auto-review` on a pull request.

Run the commands below from `engines/sglang/`, as CI does (`.github/workflows/oracle-sglang.yml` sets that working directory). From anywhere else, the surface generator's test cannot find `oracle/treecore-divergences.json`. Each exception names its own directory.

## The finish line (one goal, checked by running)

The upgrade is done only when ALL of these are true. Never defer one to a follow-up issue. The one deferred part is the full accuracy check of finish 4 (the api-nightly preview and Tier C below): the PR author runs it after merge, and a regression it finds gets its own issue and fix PR. The maintainers decided this on inference-sim#2890 (comments 7526662865 and 7527250459).

1. **The new release runs.** The SGLang entry in `stack.json`, `Upstream` (`Version`, `Tag`, `Commit`) in `engines/sglang/provenance.go` and every ported file name the new SGLang, and the oracle lock follows its dependencies. The dashboard's deployment set runs on it: each answered point is still answered. The one exception is a point that uses a feature the new release removes or breaks upstream. It may become refused by name, but only with the upstream commit cited and the point listed in the PR. Such points are the only loss allowed by finishes 3 and 5.
2. **Conformance holds.** Every oracle job passes at zero mismatches against traces recorded from the real SGLang at the new commit ([SGL-1](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s5-2); the `oracle-sglang` workflow, `.github/workflows/oracle-sglang.yml`, jobs `oracle-checks`, `oracle-env`, `oracle-run`, `oracle`, `treecore-diff` and `fields`). KV events follow [SGL-5](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s5-2). A step that consumes a HiCache layered load follows [SGL-7](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s5-2); its oracle check is still `new` in `substrate/contracts/invariants/sgl.yaml`, so the PR states the wait points it ports and how it checked them. Every trace that changed has a `golden-reviewed: <trace>: <reason>` trailer with the upstream reason ([FID-3](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s7-7)).
3. **No feature is lost.** `engines/sglang/surface.json` and `engines/sglang/fields.json.gz` (the field list, committed gzipped; with `engines/sglang/fields/declarations.json`) are regenerated from the new tree. Every new or changed item is modelled, proven inert, or refused with an issue ([SGL-3](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s5-2), [SGL-4](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s5-2), [SGL-6](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s5-2)). Nothing that was modelled before becomes "not modelled", except a feature that upstream removes (finish 1).
4. **Accuracy does not drop where the measurements fit the new release.** The PR merges on green CI, the per-stage sample checks and the approvals. The full check (the api-nightly pre-release preview and Tier C below) runs after merge, not per PR. No schedule starts it: the PR author (or the upgrade agent) dispatches it on the merge commit, and posts its results on the merged PR. The reason: Tier C's verdict is `unjudged` today (Tier C step 7), so it cannot gate a PR. api-nightly's cron scores the next tagged stable release on its own, so it is a backstop after the release, not this check. An accuracy regression found there gets its own issue and fix PR. The full check shows no lost point and no worse error, with the gates written down before the data. It gates only on points whose recorded image or revision is the exact target commit (or an equivalence the ledger grade permits, stated with its reason). Points measured on any other SGLang, older or later, are reported, and a worse figure there is filed, not used to block. If a lane has no target-valid point, it is marked unjudged, and a maintainer approves it explicitly in a comment on the merged PR; it is not reported as "no worse". A correct port can move away from an old measurement when upstream really changed, and a verification change is never rejected for exposing an error elsewhere ([X13](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s4-proc), [VAL-11](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s9-4)). Oracle conformance (finish 2) decides whether the port is correct.
5. **Coverage does not drop, and grows where the release allows.** Count answered points per source (accuracy dashboard, InferenceX, configiq) before and after. Upstream-forced refusals (finish 1) are counted apart and do not count as a drop.
6. **The catalog is current, and the coefficients fit.** Catalog entries are added for models the release newly supports. If the port's tables show that the old coefficients no longer fit, the same PR refits them as its last stage. The port and the refit are judged apart ([DEV-12](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s8-10)): the port by the stages scored with the old coefficients, and the refit by its own held-out gate (step 5).
7. **Cost does not regress.** On one pinned real-size agentic replay, run on the same machine for both pins, take the median of 3 runs of wall time, CPU time and peak RSS. The gate is at most +10% on each, written down before the runs. Measure with `/usr/bin/time -v` on Linux or `/usr/bin/time -l` on macOS, and the live heap with `GODEBUG=gctrace=1`.

## Steps

### 0. Scope (about 10 to 30 minutes)

- **Resolve the input** to a full commit, in an SGLang clone with its tags and `origin/main` (`git rev-parse <tag>^{commit}`). Read the old pin from `stack.json`. It must equal `Upstream.Commit` in `engines/sglang/provenance.go` and the `engine.commit` of `engines/sglang/code_paths.json`, which is where the report reads the pin. One build runs one SGLang release ([LIF-6](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s14-2)), so a model that needs a newer SGLang needs this skill, a full upgrade for every model.
- **Check that the target is not older than the pin.** SGLang tags a release on a release branch, with fixes that `main` lacks, so a release tag need not descend from the pin. Run these in the SGLang clone:
  1. `git merge-base --is-ancestor <pin> <target>`. If it succeeds, the target is newer. Go on.
  2. Otherwise, find where each one leaves `main`: `git merge-base <pin> origin/main` and `git merge-base <target> origin/main`. Go on only when the target's point is a later `main` commit than the pin's (`git merge-base --is-ancestor <pin point> <target point>` succeeds and the two differ). List the pin commits the target lacks (`git rev-list --count <target>..<pin>`) in the checklist, and check each one that a ported file depends on.
  3. Otherwise, refuse the target: it is older than the pin in content. For example, `v1.0.0` (`168f85b3a1d85935da845cef2dd7fdd777329db1`) leaves `main` at `aa83b0376b23c647b1272fbb0f47f64e2a74b8bd`, which is older than the current pin `c4af57ff93f301846fa1da4c31f8523c08c7510d`; it lacks 489 of the pin's commits, and the report reads it as a downgrade.
- **Run the upgrade report** from the repository root, with Python 3.12 as CI uses:
  `python3.12 -I -B engines/upgrade/upgrade_report.py --engine sglang --repo . --source <sglang@new> --old-source <sglang@old> --demand <demand.json>`.
  The `--source` checkout must be a full clone (not `--filter=blob:none`, whose missing blobs make `git log -S` fail) that also holds the pin, because the report runs `git diff -M --name-status <pin> <new>` in it. That diff compares the two trees, so it works when the target does not descend from the pin. The report derives the new surface, field list and declarations from `--source`; `--new-fields` is optional. `--manifest` and `--new-kernel-impls` do not apply to SGLang. The generators fail closed on a new upstream structure (for example a new pool class, or a setting read in a new way). Fixing them is stage 0 of the upgrade.
  It lists:
  - the surface items added, removed or changed, with the keys that changed and "unstatused" for the undecided ones; `surface.relined` holds the items whose only change is line numbers;
  - the fields added and removed (`fields.added`, `fields.removed`), the fields whose status changed (`fields.status_changed`), and `fields.declarations`: the server arguments and environment variables whose type, default or choices changed (new defaults, rule 4 below);
  - the ported files whose upstream file changed (every `Derived from` line of a header counts), the changed upstream files that a Go comment cites (`source.cited_files_changed`, with SGLang's short citations resolved under `python/sglang/srt/`), the host and graph code paths whose hash changed, and `source.code_path_moves`: the code-path functions that moved to another file;
  - per catalog model, its support before and after;
  - the CodeIDs that no coefficient names (`coefficients.code_ids`). It is `null`, with `code_ids_unknown`, when the code paths could not be hashed. Never read `null` as "nothing is missing". A non-empty map means the host or graph code changed, so the coefficients must be re-keyed to the new CodeIDs in step 1; that alone changes no value. Whether they still fit is decided by the port-only tables (step 5).
- **No SGLang kernel table.** SGLang has no kernel implementations table: `engines/sglang/` has no `kernel_impls.json`, and the registry's only copy is `substrate/registry/inputs/kernel_impls.vllm.json`. So `source.kernel_impls` is `null` and `coefficients.kernel_code_hashes` is always empty for SGLang. Read that as "not tracked", never as "no kernel changed". The refit signal comes from the port-only accuracy tables and the host and graph CodeIDs (step 5). An SGLang kernel table is future engine work, outside this skill.
- **Feed the report every input it compares.** The report reads two things from the committed tree, not from the new commit: the tree-core divergences (`oracle/treecore-divergences.json`, which the `treecore-diff` job checks) and the code-path spec (`code_paths/spec.json`, whose moved entries the report resolves on its own). The `treecore-diff` job at the new commit and the regenerated `code_paths.json` (step 1) are what show those changes. Say so in the checklist.
- **Write the metric manifest** for the new commit: `go run ./cmd/metricsmanifest -sglang <sglang@new> -out <manifest>`. Its defaults, `engines/sglang/docs/metrics-classes.json` and `engines/sglang/docs/metrics-manifest.json`, are relative to `engines/sglang/`. It fails on a metric family that the classes file does not classify; classify it first.
- **Treat the report as a starter,** not as the full list or the truth. Cross-check it against `git diff -M --name-status <pin> <new>` of every SGLang path that any BLIS file cites:
  - in every `Derived from` line of a header (a file may carry many);
  - in a comment, where SGLang paths are usually short: relative to `python/sglang/srt/` (`mem_cache/registry.py:151`), sometimes to `python/sglang/` or `python/`, relative to a subdirectory (`kv/alloc/demand.py`), or a bare file name (`static_kv_storage.py`). The report (#2796) resolves each to the one upstream file it names. A name that several files share (`tp_worker.py`) stays as written; resolve it by hand from the citing comment;
  - and for classes and functions that moved between files, which `git diff -M` does not show (`Req` moved from `managers/schedule_batch.py` to `managers/req.py`). Start from `source.code_path_moves`, then search the new tree for each class or function a ported file names.
  Also cross-check against the regenerated `surface.json`, field list and declarations. Fix the script when the two disagree. The upgrade also goes beyond the report: add every new-release feature that InferenceX, configiq or a private report uses, even when the report does not list it.
- **Build `demand.json`,** which says which settings measured runs use: `{"<SGLang field>": {"<value>": <points>}}`. Write field names exactly as the field list writes them, and values as they appear in it. The format has no version, so build it only from runs at the newest versions, and record each run's image or version in the checklist. A demand key the new field list does not have (the report lists it as absent) is checked by hand: a flag that upstream removed is not ported, and a renamed or aliased one is mapped to its new name. Sources:
  - **InferenceX** gives the newest-version demand: its SGLang runs use recent releases and nightly or dev images (395 of the 884 role configs that name an image, at the dry run).
  - **The accuracy dashboard's** SGLang points mostly use old images (326 of its 362 points ran v0.5.2rc2 or v0.5.5 at the dry run). Count them for coverage, but they say little about new features.
  - **configiq** had no SGLang configs at the dry run. Check again at each upgrade.
  - **A private report:** if the user gives one that the agent can read, add its demand too. Call it a "private report" in all outputs, and never name its source, models or numbers. Never commit private data (including a `demand.json` built from it) and never paste it into the PR. Keep it outside the repository.
- **Write the upgrade checklist** in the PR description (not as a file in the repository) from that report: one row per item, with the Go file, the decision (port / inert / refuse + issue), and its status. Keep it short. It is the checklist, not a report.

### 1. Move the pin (mechanical, one commit)

- The SGLang entry in `stack.json`, and `Upstream` in `engines/sglang/provenance.go`. For a release tag, `Tag` is the tag. For a commit that no release names, follow the label form that the comment on `Upstream` explains (`1.0.0+c4af57ff93f3`).
- The oracle lock: re-derive the direct pins in `oracle/requirements.txt` from the new `python/pyproject.toml`, regenerate `oracle/requirements.lock` as `engines/sglang/oracle/README.md` says, then run `oracle/lock.sh`. CI checks them with `oracle/check_lock.py` and `oracle/lock.sh --check`. The vLLM-only paths (`engines/vllm/internal/upstream/upstream.go`) do not apply.
- Version strings and provenance headers, with the reversion tool, which moves SGLang with `--engine sglang` (#2796). From the repository root: `python3 -I engines/vllm/tools/reversion/reversion.py <old version> <new version> --engine sglang --header <old commit> <new commit> --write <files>`.
- The code paths: in `code_paths/spec.json`, set the engine block to the new release and move each entry that `source.code_path_moves` lists. Then, from the repository root (`substrate/AGENTS.md`):
  1. `python3 -I substrate/tools/codepaths/regen.py --spec engines/sglang/code_paths/spec.json --out engines/sglang/code_paths.json`;
  2. `python3 -I substrate/tools/codepaths/export_code_ids.py --out substrate/registry/inputs/engine_code_ids.json sglang=engines/sglang/code_paths.json vllm=engines/vllm/code_paths.json`;
  3. `python3 -I substrate/registry/scripts/emit_host_overheads_scope.py` (it needs PyYAML), which re-keys the coefficients' `code_ids` to the new CodeIDs and never changes a value. So the port stages are still scored with the old coefficients.
- The generated lists, with the commands the `oracle-checks` and `fields` jobs run, writing the file instead of `--check`: `surface.json`, `fields.json` (piped into `python3 -I oracle/goldengz.py store fields.json`, which commits it as `fields.json.gz`), `fields/declarations.json`, `fields/value_classes.json`, `config/serverargs_gen.go`, the metric manifest (step 0), and `oracle/platform_reads.json` (`oracle/gen_platform_reads.py --write`).
- Re-record the oracle goldens at the new commit. Push, run `.github/workflows/oracle-sglang.yml` (`workflow_dispatch`), and download the trace artifacts of its `oracle` job: `oracle-traces` for `oracle/testdata/golden/`, and the `oracle-traces-*` artifacts for the other golden directories (`golden_dirs` in `oracle/harness.json`, and the directories the job's `compare_goldens.py` steps name). Refresh each golden directory from its artifact with `BLIS_SGLANG_ALLOW_GOLDEN_UPDATE=1 python3 -I oracle/refresh_provenance.py <golden dir> <artifact dir>` (`engines/sglang/oracle/README.md`). It copies provenance only, and refuses a golden whose decisions changed. Such a golden is re-recorded with its runner, and its commit carries the `golden-reviewed:` trailer ([FID-3](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s7-7)).
- Re-record the four other files the `oracle-sglang` jobs compare with SGLang at the pin, which `golden_dirs` does not list:
  - `sglangengine/testdata/sglang_refusals.json`: copy `refusals.json` from the `oracle-traces` artifact (`BLIS_SGLANG_ALLOW_GOLDEN_UPDATE=1`, `engines/sglang/oracle/README.md`). `compare_refusals.py` and `TestRefusalsAreSGLangsOwn` fail on a file recorded at another commit.
  - `config/testdata/serverargs.json`: merge the `serverargs-*.json` shard files from `oracle-traces` into it (shard I of N holds the cases at positions I mod N); `compare_serverargs.py` compares it with each shard.
  - `lower/testdata/sglang_lower.json`: merge the `lower-*.json` shard files from `oracle-traces` into it, the same way; `compare_lower.py` and `TestLowerAgainstSGLang` read it.
  - `oracle/refusal_quotes.json`: re-cite each quote at the new commit, with the port's refusals, until `python3 -I oracle/check_refusal_quotes.py <sglang@new>` passes.
  Both merged files are committed as `.gz`: store them with `python3 -I oracle/goldengz.py pack <dir>` (`engines/sglang/oracle/README.md`), so the plain file does not stay in the tree. Each file that changed also gets a `golden-reviewed:` trailer ([FID-3](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s7-7)).
- Re-run each existing inertness proof at the new commit (`oracle/inertness.py sglang-source <proof> --check` for each `oracle/inertness/*.json`, as the `oracle-run` job does), and regenerate each one that changed.
- Run a canary immediately: one `blis run` and one `blis replay` on the new release. If they do not run, that is the first thing to fix, not a follow-up.

### 2. Port, in small pieces

Group the checklist rows into about 4 to 6 **stages** in dependency order. For example: (1) config resolution and new defaults; (2) the scheduler, KV pools and the radix tree; (3) KV events and metrics; (4) the features InferenceX uses that BLIS does not yet model for SGLang (below), one stage per feature if needed; (5) catalog models; (6) the refit, only if needed, always last. Stages 1-5 are scored with the old coefficients, so their tables judge the port alone, before any coefficient changes. Each stage is a series of small **steps**, one per row. For each step:
- Port the upstream change line for line. Keep SGLang's licence header and the `Derived from` line ([SGL-2](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s5-2), `engines/sglang/AGENTS.md`).
- Run the oracle part for that row and the targeted Go tests locally. Get zero mismatches before the next step.
- **What to port.** Start fresh at every upgrade: go through every feature and setting of the new release (the regenerated `surface.json`, field list and declarations). Do not inherit old labels; they may be wrong or out of date. Each item gets a decision for this release, with its reason and its evidence (code at the new commit, a test, or a run) in the checklist.
  - **Must port:**
    1. Every modelled feature that the release changed.
    2. Every feature that InferenceX or configiq runs use, on the newest versions they run, nightlies included. A release usually has no public runs yet, so the newest runs stand in for it.
    3. Every feature a private report needs, when the user gives one.
    4. Every new default that changes existing scenarios (`fields.declarations`).
    5. Every feature that a catalog model needs to run on the new release.
  - **The first SGLang upgrade is large.** At the dry run, InferenceX's SGLang role configs set speculative decoding, HiCache, P/D disaggregation, expert parallelism and `page_size`. At the pin, `engines/sglang/fields.json.gz` (read it with `gzip -dc`) lists `speculative_algorithm`, `enable_hierarchical_cache`, `disaggregation_mode`, `ep_size` and `page_size` as not modelled. By rule 2 each is must-port, so that upgrade brings them in, in stages like any other work.
  - **Also port, when cheap:** a new option of a part that is already ported, if the oracle can test it in the same stage.
  - **Follow-up:** a feature that needs a new subsystem (a new transfer backend, a new HiCache storage backend) and that no measured run uses. Put it on the "not delivered" list. A feature that a measured run uses is must-port even when it needs a new subsystem.
  - A must-port item is never moved to "not delivered". If one is truly stuck, stop and ask the user.
  - **Inert:** a changed item that does not affect timing or memory. It needs a passing inertness proof at the new commit (`oracle/inertness/`, checked by `oracle/inertness.py` in the `oracle-run` job) before it is labelled inert.
  - **Not delivered:** keep one list in the checklist for everything else. Each item has a clear reason (out of scope, or a gap and what it needs), checked against the code at the new commit. Decide the list again at each upgrade; never carry it over. Open one tracking issue per upgrade with the whole list. BLIS refuses each item by name when a scenario sets it, and the refusal cites that issue ([X28](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s4-proc)). Never ignore an item silently.
  - Double-check every decision: re-read the upstream code, then prove it with a test or a run.
- Commit after every step. CI and the sample accuracy check run once per stage, not per step (step 3).

### 3. Check accuracy in tiers (the full dashboard is too slow to rerun per change)

Simulating is cheap and scoring is slow. So simulate first, and score only the points whose Result moved.

- **The sample:** a stratified list of about 45 dashboard deployments, one per model family × engine × layout. Each deployment is tagged with the features it uses: DP, EP, P/D, transfer backend, spec method, HiCache tier, KV pool type (Mamba, SWA, MLA), attention backend, chip and agentic. Generate the list and its tags with a script from the dashboard's deployment index, and rerun it at each upgrade, so the list follows the dashboard. Commit the list only if the index is public; otherwise generate it at run time.
- **Per step (local, about 1 minute):** run the canary set, one scenario per family (dense, MoE + EP, DP, hybrid Mamba, agentic, and each feature stage 4 adds). Each must run, and each Result must record the new SGLang commit (`UpstreamCommit` in `engines/sglang/provenance.go`). Nothing is scored.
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
  
  The agent never reads held units or private rows, and never runs PR code where the dashboard's secrets are. Points measured on other SGLang versions, older or later, are reported and filed, not gated; a lane with no target-valid point is unjudged (finish 4).
  - The full lane is api-nightly.yml's pre-release preview. Its cron does not run it: the cron scores the oldest unscored stable release. The PR author dispatches api-nightly.yml by hand on a scratch dashboard branch, with `sim_commit=<merge commit>` and `configiq_preview=true`, right after merge. That run commits data/ and state/ to the scratch branch only. configiq's scorecard (score-configiq.yml) is reported next to the gate. SGLang's own nightly runs (`substrate/ledger/sglangnightly/`) record the commit they ran, so they can give target-valid points. They are not the held-out gate and do not decide finish 4.
  - When the preview and Tier C (if its preflight allows it) are done, the PR author posts the Tier C table and the full-lane results on the merged PR. If the preflight stops Tier C, post that instead. The task stays open until both are posted.
  - If Tier C or the full lane finds an accuracy regression: open its own issue and a fix PR, get it reviewed, and run Tier C again on the fix.
- Read the numbers yourself. Do not trust a status line.

### 4. Coverage

- Before and after, count answered and refused points per source, and group the refusals by reason (missing coefficients, missing drafter, unmodelled setting, missing model).
- The report's demand section (`fields.blocked_points`, `fields.demand`) says which refusals the new commit can answer. Port those settings first. Report the change by reason. Coverage never drops.

### 5. Refit and catalog

- Start from the port-only tables (stages 1-5, old coefficients) and the host and graph CodeIDs. The report has no kernel signal for SGLang (step 0). If the tables show that the old coefficients no longer fit, refit them in the last stage of the same PR. Keeping the refit in the PR means the new release never merges with prices known to be wrong.
- The refit stage is a validation change inside the PR, judged on its own ([DEV-12](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s8-10)):
  - its own commits, after the port's tables are posted;
  - the family `substrate/registry/gates/preregistrations/refit-engine-path-sglang.yaml` says what a refit of the SGLang host overheads may read (InferenceX, SGLang's nightly runs and its CI traces) and the bar it is held to;
  - the release's own measurements, each with its source URL plus commit or sha256;
  - training on fit rows only (the fit list is published; select roles stay secret). Model selection uses only the select job's aggregate output ([D7](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s10-4));
  - a success gate committed before it reads held-out data ([X8](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s4));
  - scoring on held units only through the dashboard's gate job ([D7](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s10-4)).

  Keep the old coefficients if the refit is not better. The PR states both change classes and shows the two sets of tables apart.
- Catalog: add the models the release newly supports and the dashboard measures. For each one, run phases 1, 2, 4 and 5 of the onboard-model skill (#2778) at the new pin. This upgrade moves the pin. Its Phase 3 asks for an explicit go-ahead before a refit; the refit stage of this skill is that go-ahead. Check [FID-7](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s7-7) for each one by hand; its CI check does not exist yet.

### 6. PR and review

- One draft PR. Its body has:
  - the old and new pins (full SHAs), and the result of the ancestry check;
  - the checklist;
  - the conformance results;
  - the per-stage sample tables, against their pre-written gates (the Tier C table and the full-lane results are posted on the merged PR after the post-merge runs);
  - the coverage change by reason;
  - the refit tables (if a refit stage ran), apart from the port's tables, and the catalog evidence;
  - the cost table.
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

Lessons from the 0.32 vLLM port and the SGLang dry run:
- **One goal.** The PR's finish line is the list above, and the agent cannot defer any of it. The 0.32 loop built the new engine on the side and filed "run on 0.32" as a follow-up.
- **Track progress by oracle conformance:** count the oracle traces that match the real SGLang at the new commit, and the checklist rows that are done. Do not count commits or CI runs, and do not count "it runs": after the pin moves, every Result names the new commit before anything is ported.
- **Check the direction first.** A release tag can be older than the pin in content. The ancestry check in step 0 comes before any other work.
- **Time boxes:** about 30 minutes at most for a survey. Run one mutation sweep (`.github/workflows/mutation-sglang.yml`), at the end. Do one final verification, not repeated wording passes. While work is in progress, fix only blocking issues.
- **No overlap:** do not run parallel agents on the same files. Keep fewer than about 20 uncommitted files.
- **Supervise:** the person who launched the agent checks every 5 minutes. After 10 minutes with no new commit and no new running deployment, ask what blocks it.
- **Scope:** inference-sim models events and time; the SGLang port models SGLang's decisions only. Draft PRs only.
