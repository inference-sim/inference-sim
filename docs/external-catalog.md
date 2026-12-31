# Keeping the model catalog outside the BLIS core

The model catalog changes weekly; the simulator core does not. This guide shows how to keep models
(and other catalog data) in a separate directory or repository, so a new model ships without a
BLIS release or any code change.

**In short:** keep your entries in an *overlay* directory and pass `--catalog-overlay <dir>` to
`blis run` and `blis replay`. This works for any model whose architecture BLIS already supports.
A new architecture still needs a change to BLIS itself.

Contents: [How BLIS finds catalog data](#how-blis-finds-catalog-data) ·
[What can live outside the core](#what-can-live-outside-the-core) ·
[Limitations](#limitations) · [Set up an external catalog](#set-up-an-external-catalog) ·
[Add a new model](#add-a-new-model) ·
[With an AI assistant](#with-an-ai-assistant-the-onboard-model-skill) ·
[CI checklist](#ci-checklist-for-an-external-catalog)

## How BLIS finds catalog data

A BLIS binary embeds `substrate/catalog/` and `substrate/registry/` at build time. Each run picks
its data in one of three ways:

| You pass | Effect | Use it for |
|---|---|---|
| nothing | the embedded catalog | released models |
| `--catalog-overlay <dir>` (repeatable) | adds entries on top of the embedded catalog; an entry with the same name replaces the built-in one | **your own models (recommended)** |
| `--catalog <dir>` (or the frame's `data.catalog`) | replaces the embedded catalog completely | a full fork of the catalog |

Prefer the overlay. A full replacement must copy every built-in entry and track every change to
it; an overlay holds only what you add and keeps getting upstream fixes for free.

Coefficients work the same way: `--registry-overlay <dir>` adds coefficient sets, and
`--registry <dir>` replaces the registry.

## What can live outside the core

| Change | Catalog only? | Why |
|---|---|---|
| New model whose architecture BLIS already supports | Yes | The graph is derived from `config.json`; the engines price it from its ops |
| New quantized or fine-tuned variant of a supported model | Yes, if BLIS supports the quantization format | Same architecture, different widths |
| Model whose license forbids redistribution | Yes | Commit only the hash of `config.json` |
| New workload preset | Yes | `workloads/<name>.yaml` |
| New network fabric | Yes | Tested: a new fabric file ran with no other change |
| New GPU | No: also needs a registry overlay | A run refuses a chip with no coefficients (see Limitations) |
| New architecture, op or quantization format | **No** | The deriver and the engines must learn it (code in BLIS) |
| A feature newer than the pinned vLLM or SGLang | **No** | Needs an engine upgrade |

## Limitations

1. **Architecture support lives in code.** BLIS needs three things for an architecture:
   - a handler in the graph deriver (`substrate/catalog/scripts/derive_graph.py`, `HANDLERS`);
   - vLLM lowering for the graph's ops and roles (`engines/vllm/core/lowering/`);
   - for SGLang, an entry in its architecture table (`engines/sglang/lower/facts.go`, `archTable`).
     SGLang supports far fewer architectures than vLLM today.

   The quickest check: if a model already in the catalog has the same architecture (the first
   entry of `architectures` in `config.json`) and runs on your engine (no row of
   `docs/support-matrix.tsv` refuses it there), your model can be catalog-only.

   ```bash
   grep -h 'architecture:' substrate/catalog/models/*/graph.yaml | sort -u
   ```

   Then check that the pinned vLLM runs the architecture natively. If this prints a line, vLLM
   runs it through its Transformers fallback, which BLIS does not model yet (issue #2286). The
   model still runs in BLIS, but its numbers are an approximation. Today this applies to
   `LlamaForCausalLM`, `Qwen2ForCausalLM` and `SarvamMLAForCausalLM`.

   ```bash
   grep '"transformers_fallback:<Architecture>"' engines/vllm/surface.json
   ```

2. **BLIS trusts `graph.yaml` as given.** It does not re-derive the graph at run time. A
   hand-edited graph, even one naming an architecture that does not exist, can run and produce
   plausible but wrong numbers. Always generate graphs with the deriver, and run
   `derive_graph.py --check` in your catalog's CI.

3. **On vLLM, state `block_size`.** vLLM's default block size comes from a table BLIS records for
   each built-in model, so an overlay model run without `block_size` is refused with
   `... is not a combination the oracle resolves`. SGLang has no such field.

4. **On vLLM, state `language_model_only: true` for a multimodal model whose graph omits the
   vision tower.** Without it, vLLM would keep the tower resident, but BLIS prices the text
   decoder only and records a `language_model_only` substitution in the Result. Stating the key
   makes the scenario say what is priced and removes that note. Overlay and built-in models are
   handled the same way.

5. **A catalog is tied to a BLIS version.** The graph format, the deriver and the validators
   change with BLIS. Record the inference-sim commit your catalog was derived with, and re-derive
   and re-validate when you move to a new one.

6. **A new GPU needs coefficients.** A chip with no registry entries is refused with
   `no coefficient in [...] applies to hardware=<chip>`. Add the chip to the catalog overlay and
   its coefficients (roofline or assumed, with sources) to a registry overlay.

7. **Overlay rules.**
   - A model directory replaces a built-in model directory of the same name *whole*.
   - Overlays may not contain `ledger/` or `measurements/` files.
   - Names that differ only in letter case are refused.

8. **Some commands see only `--catalog`.** `blis catalog list` and `blis catalog resolve` do not
   read overlays.

9. **Engine limits still apply.** A catalog entry cannot get around a refusal from the engine
   itself (for example, TP that does not divide the attention heads).

## Set up an external catalog

### 1. Lay out the repository

Mirror the layout of `substrate/catalog/`, holding only your entries:

```text
my-blis-catalog/
  BLIS_COMMIT                 # the inference-sim commit these graphs were derived with
  catalog/
    models/<name>/
      model.yaml              # source, pinned revision, license
      config.json             # the vendor config (omit if the license forbids redistribution)
      graph.yaml              # generated by the deriver, never edited by hand
    licences/                 # only for licenses other than Apache-2.0
    hardware/, devices/, networks/, routers/, workloads/   # optional
  registry/                   # optional, only for new hardware
    coefficients/<set>.yaml
  scenarios/                  # optional: smoke-test scenarios for CI
```

### 2. Get the tools

The deriver and the validators live in inference-sim. Check out the commit in `BLIS_COMMIT` and
build the binary from it. You need Go and Python 3 with PyYAML.

```bash
git clone https://github.com/inference-sim/inference-sim && cd inference-sim
git checkout "$(cat ../my-blis-catalog/BLIS_COMMIT)"
go build -o blis .
```

### 3. Run with it

```bash
./blis run --scenario my-scenario.yaml --scenarios ./scenarios \
  --catalog-overlay ../my-blis-catalog/catalog \
  --rate 4 --num-requests 100
```

A frame document can name the overlay instead of the flag (`data.catalog_overlays`).

Every Result records the overlay's content hash and a combined hash under `data.catalog`, so you
can tell which catalog produced a number. Keep the overlay in version control so a Result can be
reproduced.

## Add a new model

All commands run from the root of the inference-sim checkout, with `$CAT` set to the absolute
path of your overlay:

```bash
export CAT=$PWD/../my-blis-catalog/catalog
```

### The files

A model is one directory, `models/<name>/`, where `<name>` is the short, lowercase name scenarios
use (e.g. `qwen2.5-1.5b-instruct`).

| File | What it is | Where it comes from |
|---|---|---|
| `model.yaml` | where the checkpoint lives, its pinned revision and its license | you write it (about 10 lines) |
| `config.json` | the vendor's model config | downloaded from Hugging Face at the pinned revision |
| `graph.yaml` | the model as BLIS prices it | **generated** by `derive_graph.py`; never edit it |
| `licences/index.yaml` and the license text | the license that travels with `config.json` | only for licenses other than Apache-2.0; you add them |

Only `model.yaml` and `graph.yaml` are read at run time. `config.json` and the license files are
there for provenance, the deriver and the validator.

**Why in-tree onboardings change many more files.** A model added to `substrate/catalog/` usually
touches 15 to 40 files. None of the extra ones are needed for an overlay:

| Extra files in an in-tree onboarding | Why they change | For an overlay |
|---|---|---|
| support matrix, byte-gate goldens, embedded snapshot, engine oracle tables | records and tests over the embedded catalog, which just grew; `scripts/onboard-regen.sh` regenerates them all | not needed: the embedded catalog does not change |
| vLLM's block-size table, keyed by model | lets a run leave `block_size` unstated | not available: see Limitation 3 |
| `derive_graph.py`, engine Go code | the deriver or an engine needed new support | not catalog-only: needs a BLIS change |

### What is automated

| Step | Tool |
|---|---|
| Find the revision, download `config.json` | none; two `curl` commands (below) |
| Write `model.yaml` | none; copy a sibling's and edit it |
| Generate `graph.yaml` | `substrate/catalog/scripts/derive_graph.py` |
| Check the graph matches its config | `derive_graph.py --check` |
| Check the whole entry (license, pins, links) | `substrate/validate/cmd/validate-catalog` |
| Fetch hash-pinned files for checking | `substrate/catalog/scripts/fetch_pinned_configs.py` |
| The whole process, including the support check | the `onboard-model` skill, if you use an AI assistant ([below](#with-an-ai-assistant-the-onboard-model-skill)) |

### Steps

This walk-through adds `Qwen/Qwen2.5-1.5B-Instruct`. Every command was run as written, and the
model ran on both vLLM and SGLang.

**1. Check the architecture is supported.** Open the model's `config.json` on Hugging Face and
read `architectures`. Here it is `Qwen2ForCausalLM`, which the catalog already has
(`qwen2.5-7b-instruct`) and which runs on both engines (`docs/support-matrix.tsv` refuses none of its cells). On vLLM it is
a Transformers-fallback architecture, so its vLLM numbers are approximate (Limitation 1). If
yours is not in the catalog at all, see
[When the architecture is not supported](#when-the-architecture-is-not-supported).

**2. Pin the revision and download the config.**

```bash
REPO=Qwen/Qwen2.5-1.5B-Instruct
NAME=qwen2.5-1.5b-instruct
SHA=$(curl -s https://huggingface.co/api/models/$REPO | python3 -c 'import json,sys; print(json.load(sys.stdin)["sha"])')
mkdir -p $CAT/models/$NAME
curl -sfL -o $CAT/models/$NAME/config.json https://huggingface.co/$REPO/resolve/$SHA/config.json
```

For a gated repository, add `-H "Authorization: Bearer $HF_TOKEN"` to both `curl` commands.

**3. Find the license.** Open the model card at that revision
(`https://huggingface.co/$REPO/raw/$SHA/README.md`) and read `license:` in its front matter.
Write it as an SPDX identifier (`apache-2.0` becomes `Apache-2.0`). Then:

- **On the allow-list** (`substrate/contracts/vocab/licence.go`): keep `config.json`. If the
  license is not Apache-2.0, also add its text under `licences/` and an entry in
  `licences/index.yaml`, in the format of `substrate/catalog/licences/index.yaml`. The validator
  says exactly what is missing.
- **Not on the allow-list:** do not commit `config.json`; see
  [A license that forbids redistribution](#a-license-that-forbids-redistribution).

**4. Write `model.yaml`.** The license evidence URL must name the pinned revision.

```yaml
name: qwen2.5-1.5b-instruct
source:
  provider: huggingface
  repo: Qwen/Qwen2.5-1.5B-Instruct
  revision: 989aa7980e4cf806f80c7fef2b1adb7bc71aa306
  retrieved: 2026-12-18
licence:          # the field's real spelling
  id: Apache-2.0
  evidence: https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/raw/989aa7980e4cf806f80c7fef2b1adb7bc71aa306/README.md
```

**5. Generate and check the graph.**

```bash
python3 substrate/catalog/scripts/derive_graph.py "$CAT" --model $NAME
python3 substrate/catalog/scripts/derive_graph.py "$CAT" --check
```

**6. Validate the entry.**

```bash
go run ./substrate/validate/cmd/validate-catalog "$CAT"    # ends with "all N artifact(s) validate"
```

**7. Run it.** A minimal scenario (note the fields that differ by engine):

```yaml
kind: Scenario
name: qwen2.5-1.5b-h200-vllm
engine:
  kind: vllm                 # or sglang
model: qwen2.5-1.5b-instruct
coefficients: [cost-model-primitives, cost-model-collectives, cost-model-host-overheads, cost-model-attention, cost-model-memory]
cluster:
  hardware: h200
  nodes: 1
  gpus_per_node: 8
---
kind: Deployment
name: qwen2.5-1.5b-h200-vllm
pools:
  - role: colocated
    nodes: 1
    parallel: {tp: 1, pp: 1, dp: 1}
    engine:
      max_model_len: 4096    # SGLang: context_length: 4096
      block_size: 16         # vLLM only; required for an overlay model
```

```bash
./blis run --scenario q.yaml --scenarios <dir> --catalog-overlay "$CAT" --rate 4 --num-requests 20
```

Without `--catalog-overlay` the same run is refused with `model "qwen2.5-1.5b-instruct" is not in
the data in use`, which confirms the overlay is what adds it. `blis schema` lists every scenario
field, and `testdata/kernel/aisimulate/` has many complete scenarios to start from.

### Special cases

#### A quantized checkpoint

Give each variant its own entry (e.g. `example-8b-instruct-fp8`) and follow the steps above.

If `config.json` states the quantization (`quantization_config`), nothing else is needed. If it
does not (common for ModelOpt checkpoints, which state it in `hf_quant_config.json`), the real
widths are in the safetensors headers, and skipping them prices the model as BF16. Pin the shard
index and every shard's header by hash in `model.yaml`. Headers are always fetched without a
token, so this works only for a public repository. No script writes the pins; this helper prints
them, reading only the headers, never the weights:

```python
# pin_headers.py REPO SHA   (run from the inference-sim root)
import hashlib, json, sys, urllib.request
sys.path.insert(0, "substrate/catalog/scripts")
from fetch_pinned_configs import fetch, header_of
repo, rev = sys.argv[1], sys.argv[2]
index = fetch(f"https://huggingface.co/{repo}/resolve/{rev}/model.safetensors.index.json")
if not isinstance(index, bytes):
    sys.exit(f"shard index: not fetched ({index}); header pins need a public repository")
print(f"shard_index:\n  path: model.safetensors.index.json\n  sha256: {hashlib.sha256(index).hexdigest()}\nheaders:")
for shard in sorted(set(json.loads(index)["weight_map"].values())):
    h = header_of({"repo": repo, "revision": rev}, shard, urllib.request.urlopen)
    if not isinstance(h, bytes):
        sys.exit(f"{shard}: not fetched ({h}); header pins need a public repository")
    print(f"  - path: {shard}\n    sha256: {hashlib.sha256(h).hexdigest()}")
```

Append its output to `model.yaml` (it makes two small requests per shard, so a large checkpoint
takes a minute or two), then fetch the headers and derive with them:

```bash
python3 pin_headers.py $REPO $SHA >> $CAT/models/$NAME/model.yaml
python3 substrate/catalog/scripts/fetch_pinned_configs.py --catalog "$CAT" /tmp/fetched
python3 substrate/catalog/scripts/derive_graph.py "$CAT" --model $NAME --fetched /tmp/fetched
```

`substrate/catalog/models/deepseek-r1-0528-fp4-v2/` is a working example; the helper reproduces
its pins exactly.

#### A license that forbids redistribution

Do not commit `config.json`. Commit only its hash:

1. Download `config.json` into the entry's directory, locally only.
2. Generate the graph (step 5).
3. Add `config: {sha256: <hash>}` to `model.yaml` (the same hash as `derived_from.sha256` in the
   graph), then delete the local `config.json`.
4. In CI, fetch and check it:

   ```bash
   python3 substrate/catalog/scripts/fetch_pinned_configs.py --catalog "$CAT" <outdir>
   python3 substrate/catalog/scripts/derive_graph.py "$CAT" --check --fetched <outdir> --allow-unfetched
   ```

   For a **gated** repository this passes without checking anything: with no token the fetch is
   refused (HTTP 401), the entry is left unfetched, and both commands still exit 0. Run the check
   in a job that holds a token, with `--token-env HF_TOKEN --require-all` on the fetch and
   without `--allow-unfetched` on the derive.

`substrate/catalog/models/opt-350m/` is a working example.

#### A speculative-decoding drafter

A drafter is its own entry, linked both ways: the drafter's `model.yaml` lists `targets: [...]`,
and each target lists it under `drafters: [...]`. If the target is a built-in model, your overlay
must carry a copy of the target's whole directory with the new `drafters` line, because an
overlay replaces a model directory whole. That copy no longer gets upstream fixes to the target,
so re-copy it (and re-add the line) whenever `BLIS_COMMIT` moves.

#### When the architecture is not supported

You will see one of these errors:

| Where | Message |
|---|---|
| Deriver | `no handler for architecture 'FooForCausalLM'; add one rather than letting a default misprice the model` |
| SGLang | `architecture FooForCausalLM is not lowered (inference-sim/inference-sim#2344)` |
| vLLM | a refusal naming the op, role or setting it cannot lower |

None of these can be fixed in the catalog. Open an issue on inference-sim (the `Cross-repo
feature` template), or use the `onboard-model` skill below to plan the BLIS change. Once that
change lands, the model itself can still stay in your external catalog.

## With an AI assistant: the onboard-model skill

The steps above are all a person needs. If you use an AI coding assistant, the `onboard-model`
skill (`.claude/skills/onboard-model/SKILL.md`) runs the same process faster. It also does the
part that is hardest by hand: checking whether the pinned vLLM and SGLang releases support the
architecture and every setting the model's published recipe uses.

What it does, in order:

1. **Support check**, per engine and GPU: is the architecture native, are any ops new, is any
   recipe feature missing from the pinned release. It writes a gap report.
2. **Catalog entry:** pins the revision and license, downloads the config, generates the graph.
3. **Pricing check:** confirms existing coefficients cover the model. It never refits on its own.
4. **Scenarios:** builds and runs one scenario per GPU and engine from the model's recipe.
5. **Engine checks:** runs the engines' oracle checks (needed only for in-tree onboarding).

It stops and asks before large work: an engine upgrade, a refit, or new engine code.

**How to use it.** In Claude Code, from the inference-sim checkout, type `/onboard-model` and
then what you want. With another assistant, ask it to read and follow `SKILL.md`.

By default the skill adds the entry to `substrate/catalog/` and opens one pull request on
inference-sim. For an external catalog, say so explicitly. Examples:

```text
/onboard-model Qwen/Qwen2.5-1.5B-Instruct. Write the entry to my overlay at
../my-blis-catalog/catalog, not substrate/catalog, and open no pull request; skip the
goldens, support matrix and oracle steps. Pass the overlay as the root to derive_graph.py
and validate-catalog, and run with --catalog-overlay. Check vLLM and SGLang on h200, run a
smoke scenario for each (state block_size on vLLM), and say whether vLLM runs the
architecture natively or through its Transformers fallback.
```

```text
/onboard-model RedHatAI/Meta-Llama-3.1-8B-Instruct-FP8, vLLM only, on b200 and h200.
Only run the support check and tell me whether this can be a catalog-only entry, meaning
model.yaml, config.json and a derived graph.yaml in an overlay, with no BLIS code change.
Change nothing in the repository; scratch files go under /tmp. Report native or
Transformers fallback, the license, whether shard pins are needed, and a trial run
with block_size stated.
```

```text
/onboard-model example-org/Example-8B-Instruct, following the recipe at <url>.
Put it in ../my-blis-catalog/catalog and add a smoke scenario under ../my-blis-catalog/scenarios.
```

Whatever the assistant produces, run the [CI checklist](#ci-checklist-for-an-external-catalog)
before relying on the entry.

## CI checklist for an external catalog

Run on every change, against the inference-sim commit in `BLIS_COMMIT`:

```bash
python3 substrate/catalog/scripts/derive_graph.py "$CAT" --check
go run ./substrate/validate/cmd/validate-catalog "$CAT"
./blis run --catalog-overlay "$CAT" ...   # one short smoke scenario per new model and engine
```

For entries pinned by hash, also run `fetch_pinned_configs.py` and `derive_graph.py --check
--fetched` (see [Special cases](#special-cases)). For a gated repository, run them with a token,
`--require-all` and no `--allow-unfetched`; otherwise the entry is skipped and the check passes.

When you move `BLIS_COMMIT`, re-derive every graph and rerun the checklist before using the new
binary.

## Moving an entry into the core catalog (optional)

An external entry can be upstreamed into `substrate/catalog/` at any time. That path adds the
regenerated files an overlay avoids (`scripts/onboard-regen.sh` produces them); follow
`docs/workflows.md`, Part 2, "Onboard a model", or the `onboard-model` skill with its defaults.
