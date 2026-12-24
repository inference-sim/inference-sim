---
name: onboard-model
description: Use when adding a new LLM model to BLIS that is not yet in substrate/catalog/models — checking whether the pinned vLLM or SGLang release supports its architecture, what engine-side pricing changes it needs, deriving its catalog graph, and setting up scenarios for new hardware/network targets.
---

# Onboarding a model into BLIS

## Overview

Onboarding a model BLIS doesn't yet simulate runs from "does our engine support it" through
"can I run a scenario against it on the hardware I care about." Phase 1 (engine support + engine
gap, for both vLLM and SGLang by default) is the highest-risk step — get it wrong and every
later phase prices the model against the wrong code path. The rest is comparatively mechanical.

## When to use

Model is absent from `substrate/catalog/models/`. Not for re-pricing an existing catalog entry,
and not a substitute for hardware/scenario-only tuning that doesn't touch a new model.

## Step 0 — Decide engine scope and the target hardware/network set

**Engine scope:** by default, do this onboarding for **both** vLLM and SGLang — run Phase 1
against each, and Phase 4 builds scenarios for each. Only narrow to one engine if the user
explicitly says so (e.g. "just vLLM," "we only care about SGLang"); don't infer a single-engine
scope from a recipe source that happens to only cover one engine — that's a gap in the source,
not a scope decision (bring in the other engine's own recipe source too, per Step B).

**Hardware/network set:** settle this *before* Phase 1, not after: if the user names specific hardware/network targets,
use exactly those — **as long as BLIS already catalogs them** (`substrate/catalog/hardware/`,
`substrate/catalog/networks/`). If a user-named target isn't already there, don't try to onboard
it (that's a separate, out-of-scope piece of work — see Phase 4); tell the user it isn't
supported yet and proceed with whatever part of their ask is catalogued — this applies equally
to any target BLIS doesn't already catalog, not just unfamiliar-looking ones. When checking
whether a target is already there, grep carefully — a naive substring match returns false
positives (e.g. a short name matching inside an unrelated word); confirm any hit is a real
reference, not a word fragment. Always also include any
additional recipe source(s) the user explicitly hands you — those are always in scope, on top of
whatever else applies. If the user names no targets at all, default to: every hardware tier the
model's own vLLM/SGLang recipe(s) publish a config for, intersected with what's already in
`substrate/catalog/hardware/` (h100, h200, gb200-nvl72, b200, b300, gb300, a100-80, a100-sxm,
l40s, rtx6000pro-server) — i.e. pull the recipe for each hardware tier BLIS already supports and
try it, rather than guessing a single target or attempting every tier the recipe publishes
regardless of whether BLIS catalogs that silicon yet. **If that intersection is empty** — the
model's own recipes don't cover any hardware BLIS already catalogs — stop and tell the user
exactly that, rather than substituting a target they didn't ask for. Don't fall back to a
"reasonable" GPU of your own choosing.

This set isn't just for Phase 4. vLLM's own kernel and feature support is itself
generation-conditioned — e.g. `musefusion`'s fused-kernel oracle branches explicitly on GPU
compute capability and NVLink multicast support, so a fused kernel available on one GPU
generation in scope may not be on another. So Phase 1's Steps D-G can have a *different* answer
per hardware target in this set, not one global answer — run them once per distinct generation in
scope, not once for the model as a whole, whenever the recipe or the engine's own decisions
branch on hardware.

## Phase map

| Phase | Goal | Key files/tools |
|---|---|---|
| 1. Engine support & engine gap | is it supported, what's new for the cost model — per hardware target and per engine from Step 0 (both vLLM and SGLang by default) | `stack.json`; vLLM: `engines/vllm/internal/upstream/upstream.go`, `engines/vllm/surface.json`, `engines/vllm/tools/surface/status.json`, `engines/vllm/oracle/`, `engines/vllm/code_paths/spec.json`; SGLang: `engines/sglang/provenance.go`, `engines/sglang/surface.json`, `engines/sglang/tools/surface/status.json`, `engines/sglang/oracle/`, `engines/sglang/code_paths.json` |
| 2. Catalog entry | config.json → graph.yaml/model.yaml (engine-neutral) | `substrate/catalog/scripts/derive_graph.py` |
| 3. Registry/pricing | confirm existing coefficients cover it; never refit without the user's explicit go-ahead | `substrate/registry/coefficients/` (shared physics); `substrate/registry/gates/preregistrations/refit-engine-path-{vllm,sglang}.yaml` (engine-specific host/launch overhead) |
| 4. Hardware/scenario | build the Step 0 targets into scenarios | `substrate/catalog/hardware/`, `substrate/catalog/networks/`, `blis schema` |
| 5. Oracle validation | prove engine-side decisions match the real engine's own decisions | vLLM: `.github/workflows/oracle-vllm.yml`, `engines/vllm/oracle/README.md`; SGLang: `.github/workflows/oracle-sglang.yml`, `engines/sglang/oracle/README.md` |

## Phase 1 — engine support & engine-side gap (do this first, in order)

Run against each hardware target decided in Step 0, for each engine in scope from Step 0 (both
vLLM and SGLang by default). Most architectures have one global
native-vs-fallback answer (Step D doesn't vary by GPU), but don't assume that — a fused kernel
(Step E) or a recipe-stated feature (Step F) can be available on one GPU generation and not
another, so check per target whenever the recipe or the engine's own code branches on hardware.

Steps C-H below are written with vLLM's concrete file paths since that's the common case; for a
scenario targeting SGLang, use these equivalents instead (verified real, not assumed symmetric):

| vLLM reference used below | SGLang equivalent |
|---|---|
| `stack.json`'s `engines[].kind=="vllm"` / `upstream.go`'s `Commit` | `stack.json`'s `engines[].kind=="sglang"` / `engines/sglang/provenance.go`'s `Upstream.Commit` — no `OracleCommit` drift concept here: SGLang pins strictly to a release tag, vLLM's pin runs ahead of its last tag |
| `engines/vllm/surface.json` / `engines/vllm/tools/surface/status.json` | `engines/sglang/surface.json` / `engines/sglang/tools/surface/status.json` — same `transformers_fallback` category, and the *same* tracking issue (#2286) for that gap across both engines |
| raw fetch of `vllm/model_executor/models/registry.py` | same technique, SGLang's own model-registry source at its pinned commit (exact path has moved across versions too) |
| `engines/vllm/oracle/`, `code_paths/spec.json` | `engines/sglang/oracle/`, `engines/sglang/code_paths.json` |
| connector/offload/cache-policy surface categories | SGLang's own categories: `transfer_backend`, `nixl_plugin`, `kv_event_*`, `hicache_*` (KV/offload), `moe_a2a_backend` (MoE dispatch), `spec_algo`/`spec_worker`/`drafter_arch` (speculative decoding) |
| `engines/vllm/AGENTS.md` provenance/oracle rules | `engines/sglang/AGENTS.md` — same discipline, read it for SGLang's exact wording |

**Step A — Read the model's own architecture.** Pull its HF `config.json` to understand the
architecture (if the canonical repo is gated, an open mirror — e.g. `unsloth/<model>` or
`NousResearch/<model>` — is fine for *this investigative step only*; the fields that matter
rarely differ). Note `architectures`/`model_type`, MoE fields (`num_experts`,
`num_experts_per_tok`), attention type (MHA/GQA/MLA), `tie_word_embeddings`, and any custom-op
hints in the model card. **A mirror is not evidence of anything about licensing or redistribution
rights, and is not interchangeable with the canonical checkpoint** — Phase 2's actual catalog
entry pins the canonical repository, never a mirror, unless the mirror is itself separately
pinned and justified as the source of record (rare; don't default to it).

**Step B — Read the recipe as a matrix, not a single recommendation.** The user can bring in any
recipe source they want onboarded — an internal deployment report, a third-party guide, a custom
config someone hands you — not just an engine's own official one. Treat every source the same
way: extract the same fields below from whatever format it's actually in. The two official
sources differ in shape:

- `recipes.vllm.ai` pages are typically query-string parameterized —
  `?hardware=<tier>&nodes=<n>&strategy=<s>&variant=<v>&features=<f>` (plus a JSON-mirror
  endpoint) — so re-fetching with different param values surfaces a different command, not a
  different page.
- SGLang's own recipes live in its cookbook (`docs.sglang.ai`/`lmsysorg.mintlify.app/cookbook/autoregressive/<family>/<model>`):
  one page per model with a vLLM-recipes-style configurator (pick hardware + a named strategy
  tier, e.g. "Low-Latency"/"Balanced"/"High-Throughput", to generate a command) *plus* a lot of
  static per-hardware-tier documentation (quantization variants, speculative-decoding tuning,
  disaggregation setup) sitting alongside it on the same page, rather than split across query
  params — read both the generated-command part and the static accordions/tabs, not just one.

Before extracting "the" config, check what the full selectable matrix is (which `hardware`
values, `strategy` values like `single_node_tp`/`multi_node_tep`/`pd_cluster`,
`variant`/quantization values) — this is what Step 0 needs when the user hasn't named a
hardware/network target themselves, and what Phase 1/Phase 4 need per target either way. Per
selection, extract: the `strategy` (maps to BLIS's TP/PP/DP/EP/PD scenario knobs), the `variant`
(quantization — often a *separate* catalog entry, not a flag on one entry: check Step C for each
variant/draft-model you care about, not just the base model), any named connector/router for
`pd_cluster`-style strategies (`pd_connector`/`pd_router` values, or SGLang's
`transfer_backend`/`nixl_plugin` — these map directly to the target engine's own
connector-like categories in `engines/vllm/tools/surface/status.json` or
`engines/sglang/tools/surface/status.json`, see Step E), and any
speculative-decoding config (draft model,
method — the draft model is typically its own catalog entry too). Note the stated minimum
version/commit for the base config and separately for any individual feature that calls one out
— a recipe can gate one specific feature behind a version or commit newer than the one its base
config needs (see Step F).

**Step C — Check for sibling precedent first.** `grep -rh 'architecture:' substrate/catalog/models/*/graph.yaml` for the same architecture string — grep `graph.yaml`, not `config.json`: every entry has a `graph.yaml` with the architecture recorded under `global.architecture`, but `config.json` is absent for hash-pinned entries (`glm-4.6`, `opt-350m`, `minimax-m2.7` among others), so grepping `config.json` alone silently misses every sibling whose config isn't committed. If an existing cataloged model already shares it, the catalog/graph-shape analysis is already settled by precedent — don't redo it; go straight to confirming the new model doesn't diverge (different MoE shape, different attention, etc.). This shortcuts Step A and this step only — it does not shortcut Step B (reading the recipe matrix is still needed regardless of architecture precedent). **Still run Step D's current-pin support check** even with strong sibling precedent — the vLLM pin can move between onboardings, so a sibling's support status isn't guaranteed current.

**Step D — Check native-vs-fallback status.** Grep `engines/vllm/surface.json` and
`engines/vllm/tools/surface/status.json` for the architecture string. BLIS already classifies
every architecture it's seen, at its pinned commit (`stack.json` / `upstream.go`'s `Commit`), as
`native` or `transformers_fallback` (the latter: vLLM runs it through the generic
`TransformersForCausalLM` wrapper, which BLIS's cost model doesn't price). That's the whole
check when the architecture is already in either file — but confirm `surface.json`'s own
embedded `commit` field still matches the pin you just read; it won't always, since the pin can
move between onboardings (same drift Step C already warns about).

If it's in **neither** (new to BLIS): fetch `vllm/model_executor/models/registry.py` from
`raw.githubusercontent.com/vllm-project/vllm/<BLIS's pinned commit>/...` and check which table it's
in — `_TEXT_GENERATION_MODELS` (native), `_TRANSFORMERS_SUPPORTED_MODELS` (fallback),
`_PREVIOUSLY_SUPPORTED_MODELS` (removed), `_OOT_SUPPORTED_MODELS` (plugin-only), or none of the
four. If it's in none of the four, find the earliest upstream tag or commit that does add it —
state that exact version/commit in the gap report, even if it's unreleased/nightly, not just
"unsupported." **Don't try to port just that model's feature in on its own** — BLIS models
exactly one vLLM release at a time, and every ported file must name that exact release and
commit (design [SIM-1](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s5-4), [VLM-2](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s5-2), [LIF-5](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s14-2)), so a feature outside the pin needs a full upgrade first,
never a selective one. This is architecture-level, not one feature of an otherwise-working
model: there's no partial support to fall back to, so it ends onboarding for this model on this
engine entirely (other engines or hardware targets still in scope from Step 0 are unaffected
unless they hit the same gap). This skill doesn't perform that upgrade itself, not even by
invoking the upgrade skill unprompted: tell the user plainly that a pin upgrade is needed and to
which version/commit, and go no further on this engine for this model.

**The upgrade-skill invocation rule, stated once here and referenced everywhere else it comes
up (Step F, Step H, Common mistakes):** only if the user explicitly says to proceed, check
whether `.claude/skills/blis-<engine>-upgrade/` (`blis-vllm-upgrade` for vLLM, `blis-sglang-upgrade`
for SGLang) actually exists. If it does, invoke it rather than attempting any part of the
upgrade here — then resume this skill's Phase 1 at the new pin once that upgrade lands. **If it
doesn't**, tell the user plainly that the upgrade workflow isn't available yet and stop — don't
attempt the upgrade by hand as a substitute.

**Step E — If native: diff against what's already generically priced.**
- Any `(op, role)` string Phase 2's deriver newly emits (not already in `engines/vllm/core/lowering/sharding_tables.go`'s
  `decoderTP`, or `engines/sglang/lower/sharding_tables.go`'s equivalent) needs an entry stating
  how that node shards across TP ranks — the full set `plan.TPLayout` allows is `column`/`row`
  (on a GEMM: output or input width splits across ranks) and `sharded`/`replicated` (on an
  Elementwise or Attention node), or `""` to let the consumer infer it; add an architecture
  override in `decoderTPByArch` instead if it diverges from the default only for this
  architecture. Both tables are held to `testdata/graph-sharding/pre-strip.tsv` (named in each
  file's own header), which is frozen: a new model adds rows there only for a node whose rule
  inputs (architecture, op, role, section class, whether its layer and its model run routed
  experts) no recorded model has, and `TestTheEnginesShardingRulesAreWhatTheGraphsStated` names
  each such node. A model built from recorded inputs adds none. This is genuinely engine-side
  (what a model graph holds: [SUB-15](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s5-1)) even though
  it's triggered by a new architecture; sibling precedent (Step C) usually covers it for free
  when the new model reuses an existing architecture's node/role vocabulary — it only becomes
  real work when the deriver introduces a role nothing has emitted before (e.g. a new tower or
  node kind).
- Fused/custom kernels the model's vLLM code uses that no existing oracle in `engines/vllm/oracle/`
  covers (look for `@ignore_torch_compile`, a model package with its own `ops/` or
  hardware-vendor subdirectory, "Fused*" class names) → a new `oracle/<name>/oracle.py`, CPU-only,
  decided against vLLM's own decision functions, not hand-guessed.
- Any new vLLM function the cost now depends on → add to `engines/vllm/code_paths/spec.json`,
  regenerate (`substrate/tools/codepaths/gen_code_paths.py`).
- A new KV connector / offload spec / tier / cache policy the model's recipe calls for → match
  the exact name the recipe uses (e.g. a `pd_connector`/`pd_router` value from Step B) against
  `engines/vllm/tools/surface/status.json`'s other categories (connector, offload_spec,
  secondary_tier, cache_policy, backpressure_class, offload_medium, offload_backend), add an
  entry if missing.
- Any new/touched ported Go file needs a provenance header citing `vllm/<path>:<lines>@<commit8>`;
  no new decision ships without an oracle-backed test (`TestEveryFileStatesItsProvenance`, "the
  oracle decides").

**Step F — Check the recipe's specific feature requirements against the pin, separately from
architecture support.** A recipe states a minimum vLLM *version* for a flag, kernel, or
optimization (e.g. "requires vLLM >= 0.9.0 for `--enable-eplb`") — not a commit, and that version
string doesn't reliably map to one resolvable commit. Don't try to resolve the recipe's version
to a commit and compare commit-to-commit. Instead, go straight to BLIS's own pinned commit (same
one read in Step D, `upstream.go`'s `Commit`) and grep its source directly for the specific
flag/class the recipe names — the only question that matters is whether *that exact feature* is
present in the source at BLIS's pin, regardless of what version number either side uses. A
feature can land in a vLLM point release behind what the recipe's README states, or BLIS's pin
can already be past it under a different flag name — the recipe's cited version is only a rough
hint of roughly when the feature appeared, never the thing you fetch.

Some recipes cite an actual **commit**, not a version, for a bleeding-edge/nightly-only feature
(e.g. "requires a nightly build at or after `<commit8>`, not in the tagged image, available on
vLLM main since `<date>`"). When one does, that's directly checkable — confirm whether BLIS's
pinned commit is a descendant of (came after) the cited one in vLLM's own history, rather than
grepping for the feature by name; it's a strictly stronger signal than a version-string
comparison. If BLIS's pin predates it, the feature is unavailable at the pin, full stop — handle
exactly as the "genuinely absent" case below.

If that specific feature is genuinely absent at the pin: note it in the gap report, same as
Step D's unsupported case — not yours to resolve here, and not something to bring in on its own
(same [SIM-1](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s5-4)/VLM-2/LIF-5 reasoning as Step D: BLIS models one release at a time, so a feature
outside it needs a full upgrade, not a selective port). Tell the user plainly and go no further
on that feature — unlike Step D's case, this is one feature of an otherwise-working model, so
the rest of the onboarding continues (see below); only on their explicit go-ahead does this
follow Step D's upgrade-skill invocation rule — never on its own. Always state the exact version or
commit that *does* have it, even if that's an unreleased/nightly commit, not just "needs a newer
version" — whoever reads the gap report needs to know precisely what's being asked for. Onboard
the model against the subset of the recipe realizable at the current pin, note which recipe
feature(s) are deferred pending that upgrade, and file/cite an issue —
report and move on, don't block.

**Step G — If fallback-only (status `transformers_fallback`): this is not new work scoped to
this model.** BLIS prices native-kernel architectures; a Transformers-fallback architecture's
real kernel/op structure is unmodelled regardless of which specific model uses it. Before
proposing anything: `gh issue list --repo inference-sim/inference-sim --search "<architecture
name> transformers"` (or search by keyword) to check whether the gap is already tracked — cite
the existing issue rather than re-deriving the analysis or opening a duplicate. Report the
approximation and move on to Phase 2; don't block catalog onboarding on a cross-cutting gap that
already applies to every sibling model sharing the architecture. Carry this caveat forward
explicitly into the Phase 2 catalog PR description, not just the gap report — don't let it get
lost between phases.

**Step H — Produce a gap report** (this phase's output): support status + evidence (file:line or
commit URL), itemized new engine-side artifacts each cited to an upstream `path:lines`, or — if
native and nothing new needed, or fallback-only and already tracked — say exactly that. **Don't
invent oracle/surface/code-path work that isn't needed.**

**Everything below turns on one question: is the feature already at BLIS's current pin?**

- **No — it only exists in a newer vLLM (Steps D/F found it missing).** Never build any part of
  it, at any size. Tell the user plainly that a pin upgrade is needed and name the exact
  version/commit; then go no further on whichever is blocked — the whole model on this engine,
  if it's Step D's architecture-level gap (there's no partial support to fall back to), or just
  that one feature, if it's Step F's (the rest of the onboarding continues against the current
  pin). Not the entire onboarding across every target either way — other engines or hardware
  targets in scope are unaffected unless they hit the same gap. This skill does not perform
  that upgrade itself, and does not invoke the upgrade skill on its own — only on the user's
  explicit go-ahead does it follow Step D's upgrade-skill invocation rule. This is a hard rule,
  not a judgment call: BLIS models exactly one vLLM release at a time, and every ported
  file must name that release and commit ([SIM-1](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s5-4), [VLM-2](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s5-2), [LIF-5](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s14-2)), so a feature from a newer
  release cannot be pulled in piecemeal no matter how small it looks.

- **Yes — vLLM already has it at the pin, BLIS just hasn't modeled it in Go yet.** No version
  change is involved, so there's nothing to ask permission for on that front — but *size* still
  decides whether to build it directly or ask first:
  - **Small** (build it): a one-off oracle addition, a single
    `code_paths.json`/`code_paths/spec.json` entry, one new surface status. Most users are fine
    with "catalog entry + a small engine-side change."
  - **Substantial** (stop and ask): several new oracles, non-trivial kernel modeling, anything
    that starts to look like a module-boundary change rather than a one-off addition. Tell
    whoever you're doing this onboarding for what it involves, before proceeding further.
    Stopping here isn't a refusal — it's a gate: if they say go ahead, build it, oracle-backed
    and provenance-cited like everything else in `engines/vllm/`/`engines/sglang/` (Step E's
    rules still apply at any size); the skill just doesn't start it unprompted.

## Phase 2 — catalog entry

**Don't assume this is just the three new files, and don't assume `config.json` alone is
enough.** Before deriving anything, check a couple of recent real model-onboarding commits on
`main` (`git log --oneline -- 'substrate/catalog/models/*/graph.yaml'`) and see everything they
actually touched — then expect the same breadth here, not less.

**Provenance and licensing come first, per the canonical procedure (`docs/workflows.md`'s
"Onboard a model" §1, `CONTRIBUTING.md`'s "Adding a New Model to the Catalog"), not as an
afterthought:**
1. Pin the *canonical* HF repository (never a mirror used in Step A) at an exact revision, with
   the retrieval date, in `model.yaml`. **Also record the licence itself**: `licence.id` and
   `licence.evidence` (the URL it was read from at that exact pinned revision — the model
   card's front matter, the provider's API record, or the licence file when the card names
   none); every entry has both (`substrate/catalog/models/glm-4.6/model.yaml:7-9` is one
   example). Checking the allow-list without recording this evidence doesn't satisfy [X8](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s4).
2. Check the licence against BLIS's allow-list (`substrate/contracts/vocab/licence.go`). If
   it's on the list, commit `config.json` as-is. **If it isn't, do not commit `config.json` at
   all**: commit only its SHA-256 (in `model.yaml`'s `config:` block, [X12](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s4-proc)).
   `substrate/catalog/models/opt-350m/` is the real precedent: its licence
   (`LicenseRef-opt-175b`) forbids redistribution, so its directory holds only `graph.yaml` and
   `model.yaml` (`minimax-m2.7` is another). Open access on HF is not evidence that
   redistributing the file itself is licensed. Hash-pinning the config does not by itself
   require shard pins: `headers`/`shard_index` are for a checkpoint whose `config.json` alone
   does not give the deriver its stored widths or tensor shapes (step 3;
   `substrate/contracts/spec/model/identity.go:54-65`), a separate question from licensing.
   `opt-350m` and `minimax-m2.7` both pin none.
3. **Separately, check whether `config.json` alone gives the deriver the checkpoint's stored
   widths and tensor shapes** (`docs/workflows.md`, "Onboard a model", step 1). When it does
   not, pin each shard's safetensors header and the shard index by hash, whether or not
   `config.json` itself is committed. That covers three cases:
   - a quantized checkpoint whose `config.json` states no quantization: the widths live in a
     separate quant-config file (such as `hf_quant_config.json`) and the shard headers
     (`deepseek-r1-0528-fp4-v2`);
   - a checkpoint whose stated quantization does not cover every tensor (`inkling-2-small`: its
     `config.json` states ModelOpt NVFP4, but the deriver refuses it without the headers);
   - a shape only the tensors hold (the n-gram embedding of `qwen3.8-flash-next`).

   A checkpoint whose `config.json` gives all of these, quantized or not, pins none (`opt-350m`).
   Skipping this for a quantized checkpoint silently prices it at the wrong width. Check it
   explicitly, rather than assuming a `config.json` that parses is sufficient.

Only then derive the graph — and the two licence cases from step 2 derive differently; this was
verified directly (`python3 scripts/derive_graph.py --model <name>` and `--check --fetched
<outdir> --allow-unfetched` both refuse a brand-new hash-pinned entry outright, because there is
no committed `graph.yaml` yet for either to compare a fetched hash against — "re-deriving" only
works once a first graph already exists).

- **Allow-listed (config.json committed):** run `python3 scripts/derive_graph.py --model
  <short-name>` from `substrate/catalog/`. This writes `graph.yaml` directly.
- **Hash-pinned (no config.json committed):** (1) with `model.yaml` *not yet* stating
  `config: {sha256: ...}`, place the real `config.json` in the entry's directory on disk only;
  never `git add` or commit it at any point ([X12](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s4-proc)); (2) run the same plain `--model
  <short-name>` derive, which writes `graph.yaml` and records the real file's hash in its own
  `derived_from.sha256`; (3) only now add `config: {sha256: ...}` to `model.yaml` (that same
  hash) and delete the temporary `config.json` (never commit it); (4) verify with
  `python3 scripts/fetch_pinned_configs.py <outdir>` (fetches the pinned file fresh and checks
  it against `model.yaml`'s hash) and `python3 scripts/derive_graph.py --check --fetched
  <outdir> --allow-unfetched` (confirms the committed `graph.yaml` still matches) — both run
  from `substrate/catalog/`, same as the plain derive.

Its own tests: `substrate/catalog/tests/test_derive_graph.py`. Never hand-write `graph.yaml`;
never fetch HF live at run time (NS-6). If the deriver refuses or mis-derives something, that's
real deriver work, not a sign you're doing something wrong — figure out what's actually needed
from how it
fails and from the precedent commits, rather than assuming the scope in advance. Each
quantization **variant** and each speculative-decoding **draft model** the recipe names (Step B)
is usually its own catalog entry, not a flag on one entry — run Phase 1 Step C's sibling-precedent
check and this derivation separately per variant/draft model actually in scope. A deferred/unpriced
piece is fine to leave as a cited, open issue — same "report, don't block" posture as Phase 1.
Adding any catalog entry shifts the repo's catalog-hash byte-gate goldens
(`testdata/bytegate/golden/*.json`) — regenerate them, and state the change in the exact form
`scripts/golden-change-check.sh` requires, not just prose describing it: a line starting
literally `Golden change:`, followed by at least 8 words (same line or the lines below it, up to
the next blank line), in the commit that moves the goldens. For example: `Golden change: the six
byte-gate goldens move only in data.catalog.hash and data.catalog.combined_hash, because the
catalog gains the <model> entry; no metric, request or breakdown field changes.` A prose
explanation elsewhere in the message doesn't satisfy the check — it only recognizes that literal
prefix. Same discipline as the oracle goldens in Phase 5. **Done when:** `derive_graph.py`
succeeds, whatever else the precedent commits revealed is also done, and
`docs/support-matrix.tsv` (regenerated via `go test ./cmd -run ClusterMatrix -update-matrix`)
reflects it: the model's rows are its refusals and the cells it runs above the default sizes, and
no row means every cell runs at tensor-parallel size 1 (4, the whole tray, for a P/D pool on an
NVL72 tray) and the smallest block size.

**Regenerate and gate in one run.** After the catalog entry is in place, run
`scripts/onboard-regen.sh`: it regenerates the embedded snapshot, the attention-backend domain, the
agreement causes (a model new to the catalog gets its unenrolled cause written for it), the support
matrix and the byte-gate goldens in dependency order, then runs every gate CI runs on them
(snapshot, `validate-catalog`, both vLLM oracle tables, agreement, matrix, ratchets, byte gate,
module size) and lists each failure at the end. `--gates` reruns only the gates. A gate it marks as
needing a Linux recording (the attention-backend table, the pin's and the as-recorded block-size
tables, agreement enrolment) cannot be
produced on a macOS host: commit and push the branch, then run `scripts/onboard-regen.sh --linux`. It
dispatches the `oracle-regen` workflow on the pushed HEAD (the same pinned Linux environment the
checks use), waits for it, unpacks the recorded tables into the tree and then regenerates and gates
as above; review the diff and commit it. It needs write access to inference-sim/inference-sim and
the branch pushed there; for a fork's branch, ask a maintainer to dispatch `oracle-regen`. `ORACLE_TABLES=attention-backends,blocksize` limits what it
records. Agreement enrolment records only the new model's own cases and the shared rows it takes over
(about 90 for vLLM, 55 for SGLang) and reuses every other verdict (`record.py --reuse`), so it takes
minutes, not the hour per engine a full re-record takes. A model whose config.json equals a catalog sibling's reuses that sibling's
attention-backend rows and needs no such recording.

## Phase 3 — registry/pricing

**This skill does not refit on its own initiative.** `substrate/registry/coefficients/cost-model-*.yaml`
(attention, memory, collectives, fabric, host-overheads, primitives, recurrent, offload-tiers)
are calibrated per **hardware/primitive family**, not per model. A new model usually needs
**zero new fitting**: if its Phase-2 graph uses primitives (attention pattern, MoE routing
shape, collective pattern) already covered by existing coefficients, it inherits that
calibration transitively — check this first, same "precedent first" instinct as Phase 1. That's
the default path this skill takes without being asked.

If the model introduces a primitive nothing covers — really a Phase 1 engine-gap finding
(Step E), surfacing here: **this is a completeness gap ([VAL-2](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s9-4)), not a refusal, and not something a borrowed value can satisfy.**
Add a new entry for that exact primitive/coefficient key, scoped to the new chip or
architecture, using one of the ranked methods [VAL-1](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s9-4) requires sources for: `roofline` (computed
from catalog facts already known — FLOPs, bandwidth, the formula that justifies the number) or
`assumed` (a written, reasoned derivation — e.g. a transfer from a sibling part's own measured
value with an explicit ratio and justification, the way `cost-model-attention.yaml`'s
`attention_decode_floor_swa` entry for `a100-80`/`a100-sxm` derives from that same part's own
measured sibling rather than guessing). **Never substitute a different, unrelated primitive's
existing value and call it an approximation** — that isn't an entry for the right key at all, so
flagging it doesn't make it satisfy [VAL-1](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s9-4)/VAL-2. Writing a properly-justified `roofline` or
`assumed` entry is real engineering work (the precedent above runs to a full paragraph: the
derivation, alternatives considered and rejected, and a holdout check) — treat it with the same
weight as a large engine-side change: tell the user what's needed before doing it, not after.

A genuine **refit** — recalibrating from new *measured* data, not just filling a missing entry —
is the heavier, formal, gated process (`substrate/registry/gates/defaults.yaml` — the [VAL-6](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s9-4)
landing gate), and the same stop-first posture applies to a large
engine-side change. Both are big enough that the default is to flag them, not do them
unprompted — but neither is permanently off-limits: **if the user explicitly asks for it**, go
do it, through the formal gated process named above, not a shortcut. Moving the engine pin is
handled separately (Steps D and F): this skill never does it itself, and hands off to the
engine's upgrade skill only on the user's explicit go-ahead.

**If an entry's method changes, say so in the registry and its validator.** A coefficient
re-keyed to code that changed, with no measured point on the new code, is a transfer, not a
calibration — `method: transferred`, `fitted: false`, `transferred_from` with the old CodeID, and
a `transfer_rule` naming the changed functions (9cbe978fc3c15ee8ef42035f1f1aac80c140e8b4). The
same commit updates the validator's tables (the fitted-count ratchet in
`substrate/registry/validator/test_coefficient_properties.py`, and
`test_host_overheads_code_keys.py`, which keys entries by method) and runs `python -m pytest
substrate/registry/validator` from the repository root; tests that need fetched curves run on CI only
(6dadf49a440cb7b6a48f2ed670c3b1ee629bcddd). Name the old code by its CodeID, never by an earlier
vLLM pin's commit — where `internal/repocheck` has the old-vLLM gate, `go test ./internal/repocheck/`
(run from the repository root) fails on that commit anywhere under `engines`, `substrate`, `sim`
or `cmd` (c59ffab3d087bcecdd425c13ac76c7c7de9ab2f6). The SHAs cited here are on
inference-sim#2890; after its squash merge, fetch them with `git fetch origin pull/2890/head`.

**Done when:** either no new
coefficients were needed (existing coverage confirmed), or a new entry was added for the actual
missing primitive/chip with a VAL-1-compliant method and rationale; never when a mismatched
coefficient was borrowed and relabeled an approximation, and never when a genuine refit was
started without being asked for.

## Phase 4 — hardware/scenario

Build scenarios for the hardware/network set and engine scope decided in Step 0 — don't re-decide
either here. That means one scenario per {hardware tier} × {engine in scope}, by default both
vLLM and SGLang for every tier, not just one. Pair each tier with the network fabric the recipe
actually states, once the precedent check just below confirms that fabric class exists.

Check precedent: `substrate/catalog/hardware/` already has the tiers listed in Step 0;
`substrate/catalog/networks/` already has reusable fabric classes (`roce-400g`, `roce-800g`,
`ib-400g`, `ib-800g`, `ethernet-100gbe`, `roce-200g`) that pair with a chip at scenario time.
**This skill does not onboard new silicon or new fabric classes.** If a
target names a GPU or network BLIS doesn't already catalog, that's out of scope here — tell the
user directly that it isn't supported yet, rather than adding a new hardware/network file
yourself or silently substituting/dropping the target. Onboarding new hardware is a separate
piece of work with its own validation (real vendor-spec sourcing, cost-model implications across
every existing cataloged model); it's not something to improvise as a side effect of onboarding
one model.

Write/adapt a scenario YAML for each target combo, naming the right `engine: {kind: vllm}` or
`{kind: sglang}` (TP/PP/DP/EP degree per that engine's own recipe, not one borrowed from the
other); `blis schema`/`blis fields` enumerate every knob the scenario schema currently supports
per engine. **Recipe scope:** don't try to support every published recipe variant for the
model — scope to the recipe(s) that match the hardware/parallelism/engine targets actually in
scope from Step 0. A recipe requiring a knob the scenario schema doesn't yet express (an unsupported
speculative-decoding variant, quantization format, offload mode) is a Phase 1-style engine gap:
report it, don't silently drop it or fake support. **These scenario YAMLs are a local
verification tool, not a deliverable** — neither real onboarding commit on `main` added a new
scenario/testdata fixture (checked directly); don't commit or push them. What goes in the PR is
BLIS's own changes: the catalog entry, any deriver/engine-side work, registry, goldens,
support-matrix.

**Check that the accuracy dashboard can read every recipe setting BLIS models.** A modelled
field that a run sets and the dashboard's ingest cannot place is `setting_differs`. That is a run
fault, not a refusal: the point goes to `failed.jsonl`, and the night publishes nothing
(accuracy-dashboard orchestrator/ingest/CONTRACT.md "Failed points", [COV-8](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s11-9); `refused_faults` and
`PublishRefused` in orchestrator/build_summary_v2.py). The rule, the same in the
blis-vllm-upgrade skill: every modelled field that a measured run or the catalog recipe sets gets
its entries in that repo's orchestrator/ingest/settings.py before the catalog entry lands: a
`LOCATIONS` entry, a `VLLM_BLOCK_MOVES` move if vLLM nests the field in a config block, and a
`MODELLED_ONLY` entry so releases that don't model it still score. A new model has no measured run
yet, so add a `test_locations.py` case for each recipe field. File only fields that nothing sets.
Prove it by scoring the same logs before and after. accuracy-dashboard#232 lists recipe fields
that still need placing (the Ergo recipe sets 4 of its 5).

**Done when:** `blis schema`/`blis fields` validate the scenario and a trial
`blis run` executes cleanly for each target hardware+network combo. A refusal citing an open
issue is likely another cross-cutting gap, same pattern as Step G — not necessarily a sign
Phase 1 missed something.

## Phase 5 — oracle validation

Run the target engine's own oracle CI locally before opening the PR — the two engines' tiers are
genuinely different, not mirror images: vLLM's `.github/workflows/oracle-vllm.yml` runs
`oracle-scenarios`/`oracle-inertness`/`oracle-fuzz` (`engines/vllm/oracle/README.md`); SGLang's
`.github/workflows/oracle-sglang.yml` runs a different job set —
`oracle-checks`/`oracle-env`/`oracle-run`/`oracle`/`treecore-diff`/`fields`
(`engines/sglang/oracle/README.md`). If onboarding this model changes which decision an existing
oracle-recorded golden trace makes (not the catalog-hash byte-gate goldens from Phase 2 — a
recorded trace's own decisions), that commit needs a `golden-reviewed: <trace>: <reason>`
trailer on either engine ([FID-3](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s7-7): `engines/vllm/AGENTS.md`, `engines/sglang/AGENTS.md`; SGLang's
`oracle/check_goldens.py` enforces it), plus a "Golden changes" section in the PR body for vLLM.
Same discipline as Phase 2's `Golden change:` statement but a different mechanism and a
different set of files. **Done when** every job in the target engine's workflow is green
locally.

## Completion criteria (overall)

**The actual goal: every recipe in scope (Step 0's target set — the default hardware/network
matrix, plus any additional recipe source the user supplied) runs in BLIS, without errors — as
reduced by whatever Phase 1 explicitly deferred or reported as unsupported, never silently.**
If Step F deferred a feature or Step G flagged a fallback-only architecture, what actually gets
built and run is that reported subset, not the original published recipe unmodified — say so
plainly rather than describing a reduced recipe as having run "as-is." Concretely: for each
target in scope, a scenario YAML derived from that recipe — carrying its real TP/PP/DP/EP,
quantization, speculative-decoding and connector/strategy settings, not a generic stand-in —
passes `blis schema`/`blis fields` validation and `blis run` executes it cleanly end to end.
That's the bar — not "a gap report was written" or "a catalog entry exists." The per-phase "done
when" criteria earlier in this skill are checkpoints toward that bar, not substitutes for it;
the repo's standard PR gates (`go test ./...`, `golangci-lint run ./...`) must also be green.
This is **not** gated on having a measured accuracy benchmark for the new model — one may not
exist yet — but it is gated on honesty about what's approximated (Phase 3) or deferred (Phase 1,
e.g. a cited-but-not-yet-fixed Transformers-fallback gap): an approximated or deferred piece can
still run clean, it just has to say so.

**`go test ./cmd -run ClusterMatrix -update-matrix` is a useful signal, but it is not a
per-recipe check — don't treat it as proof a recipe runs as-is.** It covers only six hardcoded
chips (`cmd/cluster_matrix_test.go`'s `matrixChips`: h100, h200, b200, b300, gb200-nvl72, gb300
— not `a100-80`, `a100-sxm`, `l40s`, or `rtx6000pro-server`, four of Step 0's ten targets), and
every cell it builds is a fixed, generic scenario: a TP sweep and block-size search only, always
`pp: 1`/`dp: 1`/`enable_expert_parallel: false`, one fixed `NixlConnector` for disaggregated
mode, no recipe quantization, no speculative decoding, no recipe-stated strategy. A cell can
score `simulate` while the actual recipe, with its real settings, still fails. Use it as a
broad, generic catalog/engine-support smoke signal after Phases 1-4 — a `refused, a defect` cell
where you expected `simulate` is still worth investigating — but the explicit per-recipe
scenarios from Phase 4 are the real completion check, not this.

**Close by self-reviewing, then opening exactly one PR.** Once everything above is done, review
the whole diff yourself before anyone else does (this repo's own PR-workflow discipline:
self-audit before commit — the `blis-pr-review` skill, if available, is built for exactly this).
If any byte-gate golden moved (Phase 2), check the `Golden change:` statement actually satisfies
the CI gate before pushing, not after:
`git log --format=%B origin/main..HEAD | bash scripts/golden-change-check.sh origin/main HEAD` —
a prose description that doesn't use that exact line prefix will pass your own read-through and
still fail CI. Commit messages, comments and the PR body name an upstream pull request as
"vLLM PR 72024" — never the repository-qualified form, a bare `#N` (it links an inference-sim
issue) or a vLLM URL, which make links and backlinks on the wrong project
(bcb51416ed83d565d03367110fb31673b55ea2a1, c912262955741a3f21f413e523e00a5fca2226ee). Then open **one** PR for the whole onboarding — not one per phase, not a
draft-first pile — per the standing instruction that this lands as a single combined change at
the end.

## Common mistakes

- Assuming a catalog entry (`config.json`/`graph.yaml`/`model.yaml`) is the whole job without
  checking real precedent commits first, or declaring done without checking
  the model's rows in `docs/support-matrix.tsv` afterward.
- Going straight to a raw upstream `registry.py` fetch (or worse, a full repo clone) before
  checking `engines/vllm/surface.json`/`engines/vllm/tools/surface/status.json` — BLIS has usually already
  answered native-vs-fallback for any architecture already touched by the catalog.
- Treating a cross-cutting, pre-existing gap (e.g. Transformers-fallback pricing shared by every
  sibling model with that architecture) as new work scoped to *this* model, instead of citing the
  existing tracking issue.
- Assuming a plain dense decoder needs a new fused-kernel oracle when none of its ops are new.
- Deliberating over whether to bump the pin, or estimating what it would cost: name the exact
  version/commit needed and leave the decision to the user (Steps D and F).
- Forgetting provenance headers on new/touched ported Go files.
- Deriving `graph.yaml` by hand instead of via `derive_graph.py`, or fetching HF config live.
- Burying a large amount of new engine-side work (several new oracles, non-trivial kernel
  modeling) inside the gap report instead of flagging it to the user directly before proceeding.
- Assuming a requested GPU+network combo needs new catalog work before checking
  `substrate/catalog/hardware/`/`substrate/catalog/networks/` for an existing match.
- Adding a new hardware or network catalog file to cover a target BLIS doesn't already support,
  instead of telling the user directly that it isn't supported — onboarding new silicon/fabric is
  out of scope for this skill.
- Picking a hardware target of your own choosing when Step 0's default intersection comes up
  empty, instead of stopping and telling the user — this is a refusal, not a judgment call.
- Starting a genuine refit (recalibrating from new measured data) without the user's explicit
  permission first.
- Borrowing a different, unrelated primitive's existing coefficient value and calling it an
  approximation when a new primitive/chip has no entry at all — [VAL-1](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s9-4)/VAL-2 need a new,
  correctly-scoped entry for that primitive (`roofline` or `assumed`, with a written rationale),
  not a mismatched one relabeled.
- Trying to cover every published recipe variant instead of scoping to the hardware/parallelism
  targets actually requested, and silently dropping (instead of reporting) a recipe knob the
  scenario schema doesn't yet support.
- Committing or pushing the Phase 4 validation scenarios themselves — they're a local check that
  `blis run` works, not a deliverable; the PR is BLIS's own changes only.
- Opening more than one PR for a single onboarding, or skipping the self-review pass before
  opening it.
- Inferring a specific feature/flag is available purely from the recipe's stated version number,
  instead of checking for it directly in the engine's source at the actual pinned commit.
- Porting in a model's feature that needs a newer vLLM than the pin on its own, however small —
  BLIS models exactly one release at a time ([SIM-1](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s5-4), [VLM-2](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s5-2), [LIF-5](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s14-2)), so this always routes to a
  full upgrade, never a selective port. The size-based build-vs-ask rule (Step H) only applies
  to work within the current pin.
- Invoking the upgrade skill unprompted, or assuming it exists without checking — follow
  Step D's invocation rule: explicit go-ahead first, then check it's actually installed before
  invoking it, and say so plainly and stop if it isn't.
- Writing Phase 1 guidance as if only vLLM scenarios exist — SGLang is an equally valid target
  (`engine: {kind: sglang}`); use the engine-equivalence table at the top of Phase 1 rather than
  assuming vLLM's file paths apply.
- Silently narrowing to one engine because a recipe source only covers one, or because vLLM came
  to mind first — the default is both engines; narrowing takes an explicit user request.
