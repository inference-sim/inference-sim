# Original to blis-sglang.
"""The engine-agreement space: the scenarios whose accept-or-refuse verdict BLIS must share with SGLang.

For every catalog model, the space crosses the chips of the catalog, the layouts a pool can state
(tensor width, attention data-parallel groups, expert parallelism, pipeline stages) and the options
that decide whether SGLang starts: the attention backends, the MoE runner and all-to-all backends,
the KV dtype, the quantization method, the speculative algorithm, the page size, chunked prefill,
the radix cache and the context length. Every value of an option is SGLang's own choice list at
the checkout, read from its argument parser (ServerArgs.add_cli_args), with the values SGLang 1.0
removed (arg_groups/choices.py REMOVED_CHOICES), which it refuses by name.

The full product is far too large, so the cases are seeded constructions (fixed seed) that give
every value of every factor, and every pair of values of two factors, in at least one case. Each
model's cases depend on nothing but that model, the catalog's chips and SGLang's choice lists, so a
catalog change draws, and record.py --reuse records, only the cases of the models it touches
(design §7.4, T1):

  per model   for each model, every value of every other factor beside it ("<kind>-<model>-NN")
  shared      a greedy all-pairs covering array over the factors other than the model ("<kind>-NNNN");
              each row runs on one catalog model, the one that ranks highest for the row by
              sha256(row name, model), so a new model takes only the rows it ranks highest for

for two kinds, and a drafter's own cases:

  layouts   chip x tp x dp x ep x pp, every option left at SGLang's default
  options   chip x tp x dp x ep x pp x every option

A case is stated in BLIS's terms (the pool's layout and its engine block) and in SGLang's (the
keyword arguments of ServerArgs). The two are one launch: llm-d starts a pool of tp x dp GPUs with
--tp-size tp*dp and, with attention groups, --attn-dp-size dp; expert parallelism spans the pool
(--ep-size tp*dp); --pp-size is the stage count. The other options are passed as they are. No
case passes --trust-remote-code: the catalog holds a model's config.json and none of its vendor
code, so a model whose configuration needs that code has no verdict (record.py says why).

Usage: python -I oracle/agreement/gen_cases.py <sglang checkout> <catalog dir> > oracle/agreement/cases.json
"""
import argparse
import gzip
import hashlib
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 20261206

LAYOUT = {"tp": [1, 2, 4, 8, 16], "dp": [1, 2, 4], "ep": [False, True], "pp": [1, 2]}
# Options SGLang reads at start-up, by ServerArgs name. A list is the values the parser does not
# enumerate; None for each option is SGLang's default (the option unset).
OPTIONS = ["attention_backend", "moe_runner_backend", "moe_a2a_backend", "kv_cache_dtype", "quantization",
           "speculative_algorithm", "page_size", "chunked_prefill_size", "disable_radix_cache", "context_length"]
NUMERIC = {"page_size": [1, 16, 64], "chunked_prefill_size": [-1, 2048, 8192], "disable_radix_cache": [True],
           "context_length": [4096]}


def covering(factors, seed, candidates=40):
    """Rows (dicts) of a greedy all-pairs covering array over factors {name: [values]}.

    Each row is the best of `candidates` random rows, scored by the uncovered pairs it covers, with
    its first two still-uncovered values fixed so every row covers at least one new pair. The seed
    fixes the rows."""
    rng = random.Random(seed)
    names = list(factors)
    uncovered = set()
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            for x in range(len(factors[a])):
                for y in range(len(factors[b])):
                    uncovered.add((a, x, b, y))
    rows = []
    while uncovered:
        a, x, b, y = min(uncovered)  # deterministic anchor
        best, score = None, -1
        for _ in range(candidates):
            r = {n: rng.randrange(len(factors[n])) for n in names}
            r[a], r[b] = x, y
            s = 0
            for i, p in enumerate(names):
                for q in names[i + 1:]:
                    if (p, r[p], q, r[q]) in uncovered:
                        s += 1
            if s > score:
                best, score = r, s
        for i, p in enumerate(names):
            for q in names[i + 1:]:
                uncovered.discard((p, best[p], q, best[q]))
        rows.append({n: factors[n][best[n]] for n in names})
    return rows


def sglang_choices(src):
    sys.path.insert(0, os.path.join(src, "python"))
    sys.path.insert(0, os.path.dirname(HERE))
    from run_serverargs import stub_cuda_packages

    stub_cuda_packages()
    from sglang.srt.arg_groups.choices import REMOVED_CHOICES
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    p = argparse.ArgumentParser()
    ServerArgs.add_cli_args(p)
    out = {}
    for a in p._actions:
        if a.dest in OPTIONS and a.choices is not None:
            vals = list(a.choices) + sorted(REMOVED_CHOICES.get(a.dest, {}))
            out[a.dest] = [v for v in vals if v not in ("none", "auto")]
    out["speculative_algorithm"] = [m.name for m in SpeculativeAlgorithm if m.name != "NONE"]
    out.update(NUMERIC)
    missing = [o for o in OPTIONS if o not in out]
    if missing:
        raise SystemExit("no value list for %s" % missing)
    return {o: out[o] for o in OPTIONS}


def chips(catalog):
    """The catalog's chips with the facts SGLang reads of a device: compute capability and the MiB
    nvidia-smi reports (the catalog's MemoryGiB is the driver total, which is what SGLang reads
    through torch; the harness reports it in MiB)."""
    out = {}
    for f in sorted(os.listdir(os.path.join(catalog, "hardware"))):
        if not f.endswith(".yaml"):
            continue
        facts = {}
        for line in open(os.path.join(catalog, "hardware", f)):
            k, _, v = line.partition(":")
            if k in ("ComputeCapability", "MemoryGiB", "GPUsPerNode"):
                facts[k] = v.strip().strip('"')
        major, minor = facts["ComputeCapability"].split(".")
        out[f[:-5]] = {"capability": [int(major), int(minor)],
                       "nvidia_smi_memory_total_mib": int(float(facts["MemoryGiB"]) * 1024),
                       "gpus_per_node": int(facts.get("GPUsPerNode", 8)),
                       "source": "substrate/catalog/hardware/%s (ComputeCapability, MemoryGiB)" % f}
    return out


def targets_of(model_yaml):
    """The targets a separate drafter's model.yaml names (`targets: [a, b]`), or none."""
    for line in open(model_yaml):
        if line.startswith("targets:"):
            return [x.strip() for x in line.split(":", 1)[1].strip().strip("[]").split(",") if x.strip()]
    return []


def sglang_args(layout, options):
    """The keyword arguments llm-d launches SGLang with for a pool of this layout and engine block."""
    world = layout["tp"] * layout["dp"]
    args = {"tp_size": world}
    if layout["dp"] > 1:
        args["attn_dp_size"] = layout["dp"]
    if layout["ep"]:
        args["ep_size"] = world
    if layout["pp"] > 1:
        args["pp_size"] = layout["pp"]
    args.update({k: v for k, v in options.items() if v is not None})
    return args


def singles(factors, seed):
    """Rows that hold every value of every factor at least once: as many rows as the largest factor has
    values, each factor's values in a seeded order, then seeded draws once a factor's values run out."""
    rng = random.Random(seed)
    order = {}
    for n in factors:
        order[n] = list(range(len(factors[n])))
        rng.shuffle(order[n])
    rows = []
    for j in range(max(len(v) for v in factors.values())):
        rows.append({n: factors[n][order[n][j] if j < len(order[n]) else rng.randrange(len(factors[n]))] for n in factors})
    return rows


def model_seed(kind, model):
    """The seed of a model's own rows of a kind: its name's, so no other model moves them."""
    return int.from_bytes(hashlib.sha256(("%d:%s:%s" % (SEED, kind, model)).encode()).digest()[:8], "big")


def owner(row, models):
    """The model a shared row runs on: the one that ranks highest for the row (rendezvous hashing), so
    adding a model moves only the rows it ranks highest for, and removing one moves only its own."""
    return max(models, key=lambda m: hashlib.sha256(("%s\0%s" % (row, m)).encode()).digest())


def config_sha256(catalog, m):
    """The SHA-256 of the configuration record.py gives SGLang for a model: the catalog's config.json (or
    its .gz, decompressed), or the hash model.yaml pins for one fetched at its revision; a reused verdict
    needs it unchanged."""
    d = os.path.join(catalog, "models", m)
    for name, opener in (("config.json", open), ("config.json.gz", gzip.open)):
        if os.path.exists(os.path.join(d, name)):
            with opener(os.path.join(d, name), "rb") as f:
                return hashlib.sha256(f.read()).hexdigest()
    section = None
    with open(os.path.join(d, "model.yaml")) as f:
        for line in f:
            if not line.startswith(" "):
                section = line.split(":", 1)[0]
            elif section == "config" and line.strip().startswith("sha256:"):
                return line.split(":", 1)[1].strip()
    return None


def draw(kind, factors, models, seed):
    """The cases' rows of a kind: the shared all-pairs rows, each on its owner, then each model's own."""
    rows = [("%s-%04d" % (kind, i), owner("%s-%04d" % (kind, i), models), r) for i, r in enumerate(covering(factors, seed))]
    for m in models:
        rows += [("%s-%s-%02d" % (kind, m, j), m, r) for j, r in enumerate(singles(factors, model_seed(kind, m)))]
    return rows


def main(argv):
    if len(argv) != 2:
        print(__doc__.split("Usage:", 1)[1].strip(), file=sys.stderr)
        return 2
    src, catalog = argv
    choices = sglang_choices(src)
    entries = sorted(d for d in os.listdir(os.path.join(catalog, "models"))
                     if os.path.exists(os.path.join(catalog, "models", d, "model.yaml")))
    drafters = {d: targets_of(os.path.join(catalog, "models", d, "model.yaml")) for d in entries}
    drafters = {d: t for d, t in drafters.items() if t}
    models = [m for m in entries if m not in drafters]
    chipfacts = chips(catalog)
    base = {"chip": sorted(chipfacts), **LAYOUT}
    cases = []
    for kind, factors, seed in (("layouts", base, SEED),
                                ("options", {**base, **{o: [None] + v for o, v in choices.items()}}, SEED + 1)):
        for name, m, r in draw(kind, factors, models, seed):
            layout = {k: r[k] for k in LAYOUT}
            options = {o: r.get(o) for o in OPTIONS}
            options = {k: v for k, v in options.items() if v is not None}
            cases.append({"name": name, "model": m, "chip": r["chip"], "layout": layout,
                          "engine": options, "args": sglang_args(layout, options)})
    # A separate drafter is served only beside a target: each runs with every target it names, on every
    # chip, under every speculative algorithm SGLang has (all pairs of chip, algorithm and layout).
    for d in sorted(drafters):
        factors = {"target": sorted(drafters[d]), "chip": sorted(chipfacts), "speculative_algorithm": choices["speculative_algorithm"], **LAYOUT}
        for i, r in enumerate(covering(factors, SEED + 2)):
            layout = {k: r[k] for k in LAYOUT}
            options = {"speculative_algorithm": r["speculative_algorithm"], "speculative_draft_model_path": "<models>/" + d}
            cases.append({"name": "drafter-%s-%03d" % (d, i), "model": r["target"], "drafter": d, "chip": r["chip"], "layout": layout,
                          "engine": options, "args": sglang_args(layout, options)})
    doc = {"description": __doc__.split("\n\n")[0], "seed": SEED, "choices": choices, "layout": LAYOUT, "chips": chipfacts,
           "models": {m: {"revision": "catalog", "config_sha256": config_sha256(catalog, m)} for m in entries}, "drafters": drafters, "cases": cases}
    json.dump(doc, sys.stdout, indent=None, sort_keys=True)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
