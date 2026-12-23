# Original to blis-vllm.
"""The engine-agreement space: the scenarios whose accept-or-refuse verdict BLIS must share with vLLM.

For every catalog model, the space crosses the chips of the catalog, the layouts a pool can state
(tensor, data and pipeline widths, expert parallelism) and the options that decide whether vLLM
starts: the attention, MoE, linear and all-to-all backends, the KV and Mamba cache dtypes, the
quantization method, the speculative method, chunked prefill, prefix caching, the block size and
the maximum model length. Every value is vLLM's own at the checkout: the argument parser's choice
lists (EngineArgs.add_cli_args), and for the options whose type is a list of literals or an enum
rather than a parser choice, that list (CacheDType, QuantizationMethods, SpeculativeMethod,
AttentionBackendEnum).

Each model's cases depend on nothing but that model, the catalog's chips and vLLM's choice lists,
so a catalog change draws, and record.py --reuse records, only the cases of the models it touches
(design §7.4, T1). Two seeded constructions (fixed seed) give every value of every factor, and
every pair of values of two factors, in at least one case:

  per model   for each model, every value of every other factor beside it ("<kind>-<model>-NN")
  shared      an all-pairs covering array over the factors other than the model ("<kind>-NNNN");
              each row runs on one catalog model, the one that ranks highest for the row by
              sha256(row name, model), so a new model takes only the rows it ranks highest for

for two kinds, and a drafter's own cases:

  layouts   chip x tp x dp x ep x pp, every option at vLLM's default
  options   chip x tp x dp x ep x pp x every option
  drafter   for a separate drafter, each target it names x chip x speculative method x layout

A case is stated in BLIS's terms (the pool's layout and its engine block) and in vLLM's (the keyword
arguments of EngineArgs); the two are one launch: --tensor-parallel-size, --data-parallel-size,
--pipeline-parallel-size and --enable-expert-parallel are the pool's layout, and the engine block's
keys are EngineArgs' own.

Usage: python -I oracle/agreement/gen_cases.py <vllm checkout> <catalog dir> > oracle/agreement/cases.json
"""
import gzip
import hashlib
import json
import os
import random
import sys
import typing

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 20261206

LAYOUT = {"tp": [1, 2, 4, 8, 16], "dp": [1, 2, 4], "ep": [False, True], "pp": [1, 2]}
OPTIONS = ["attention_backend", "moe_backend", "linear_backend", "all2all_backend", "kv_cache_dtype", "mamba_cache_dtype",
           "quantization", "speculative_method", "enable_chunked_prefill", "enable_prefix_caching", "block_size",
           "max_model_len"]
NUMERIC = {"enable_chunked_prefill": [False], "enable_prefix_caching": [False], "block_size": [16, 64, 128, 256],
           "max_model_len": [4096]}


def covering(factors, seed, candidates=40):
    """Rows of a greedy all-pairs covering array over factors {name: [values]} (as in the SGLang oracle's
    gen_cases.py): each row is the best of `candidates` random rows by the uncovered pairs it covers, with
    the smallest uncovered pair fixed in it. The seed fixes the rows."""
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
        a, x, b, y = min(uncovered)
        best, score = None, -1
        for _ in range(candidates):
            r = {n: rng.randrange(len(factors[n])) for n in names}
            r[a], r[b] = x, y
            s = sum(1 for i, p in enumerate(names) for q in names[i + 1:] if (p, r[p], q, r[q]) in uncovered)
            if s > score:
                best, score = r, s
        for i, p in enumerate(names):
            for q in names[i + 1:]:
                uncovered.discard((p, best[p], q, best[q]))
        rows.append({n: factors[n][best[n]] for n in names})
    return rows


def vllm_choices(src):
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "blocksize"))
    import oracle as blocksize

    blocksize.load_vllm(src)
    from vllm.config.cache import CacheDType
    from vllm.config.speculative import SpeculativeMethod
    from vllm.engine.arg_utils import EngineArgs
    from vllm.model_executor.layers.quantization import QuantizationMethods
    from vllm.utils.argparse_utils import FlexibleArgumentParser
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    p = FlexibleArgumentParser()
    EngineArgs.add_cli_args(p)
    out = {}
    for a in p._actions:
        if a.dest in OPTIONS and a.choices:
            out[a.dest] = [v for v in a.choices if v not in (None, "auto")]
    out["kv_cache_dtype"] = [v for v in typing.get_args(CacheDType) if v != "auto"]
    out["quantization"] = list(typing.get_args(QuantizationMethods))
    out["speculative_method"] = list(typing.get_args(SpeculativeMethod))
    out["attention_backend"] = [m.name for m in AttentionBackendEnum]
    # --moe-backend has no choice list since 9172ffc42e (#68968): its type is InTreeMoEBackend | str,
    # the str for out-of-tree platforms' names (vllm/config/kernel.py:128-158@3b3ffc97); the in-tree
    # literals are the values.
    from vllm.config.kernel import InTreeMoEBackend
    out.setdefault("moe_backend", [v for v in typing.get_args(InTreeMoEBackend) if v != "auto"])
    out.update(NUMERIC)
    missing = [o for o in OPTIONS if o not in out]
    if missing:
        raise SystemExit("no value list for %s" % missing)
    return {o: out[o] for o in OPTIONS}


# The name each chip's driver reports (torch.cuda.get_device_name), as the catalog's hardware files cite it.
DEVICE_NAMES = {"a100-80": "NVIDIA A100 80GB PCIe", "a100-sxm": "NVIDIA A100-SXM4-80GB", "b200": "NVIDIA B200",
                "b300": "NVIDIA B300 SXM6 AC", "gb200-nvl72": "NVIDIA GB200", "gb300": "NVIDIA GB300",
                "h100": "NVIDIA H100 80GB HBM3", "h200": "NVIDIA H200", "l40s": "NVIDIA L40S",
                "rtx6000pro-server": "NVIDIA RTX PRO 6000 Blackwell Server Edition"}


def chips(catalog):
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
        out[f[:-5]] = {"capability": [int(major), int(minor)], "memory_gib": float(facts["MemoryGiB"]),
                       "gpus_per_node": int(facts.get("GPUsPerNode", 8)), "device_name": DEVICE_NAMES[f[:-5]],
                       "source": "substrate/catalog/hardware/%s (ComputeCapability, MemoryGiB)" % f}
    return out


def targets_of(model_yaml):
    for line in open(model_yaml):
        if line.startswith("targets:"):
            return [x.strip() for x in line.split(":", 1)[1].strip().strip("[]").split(",") if x.strip()]
    return []


def engine_block(options):
    """The engine block of a case's options: EngineArgs' keys, with the speculative method as the
    speculative_config it is passed in."""
    block = {}
    for k, v in options.items():
        if v is None:
            continue
        if k == "speculative_method":
            block["speculative_config"] = {"method": v, "num_speculative_tokens": 1}
        elif k == "drafter":
            block.setdefault("speculative_config", {})["model"] = "<models>/" + v
        else:
            block[k] = v
    return block


def vllm_args(layout, block, gpus_per_node):
    """EngineArgs for the pool's launch. An engine wider than a node runs on --nnodes nodes; a data-parallel
    group wider than a node runs --data-parallel-size-local engines on each, as llm-d's multi-node guides launch it."""
    world = layout["tp"] * layout["pp"]
    args = {"tensor_parallel_size": layout["tp"], "data_parallel_size": layout["dp"],
            "pipeline_parallel_size": layout["pp"], "enable_expert_parallel": layout["ep"]}
    if world > gpus_per_node:
        args["nnodes"] = -(-world // gpus_per_node)
    elif world * layout["dp"] > gpus_per_node:
        args["data_parallel_size_local"] = max(gpus_per_node // world, 1)
    args.update(block)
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
    """The SHA-256 of the configuration record.py gives vLLM for a model: the catalog's config.json (or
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
    choices = vllm_choices(src)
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
            block = engine_block({o: r.get(o) for o in OPTIONS})
            cases.append({"name": name, "model": m, "chip": r["chip"], "layout": layout,
                          "engine": block, "args": vllm_args(layout, block, chipfacts[r["chip"]]["gpus_per_node"])})
    for d in sorted(drafters):
        factors = {"target": sorted(drafters[d]), "chip": sorted(chipfacts), "speculative_method": choices["speculative_method"], **LAYOUT}
        for i, r in enumerate(covering(factors, SEED + 2)):
            layout = {k: r[k] for k in LAYOUT}
            block = engine_block({"speculative_method": r["speculative_method"], "drafter": d})
            cases.append({"name": "drafter-%s-%03d" % (d, i), "model": r["target"], "drafter": d, "chip": r["chip"],
                          "layout": layout, "engine": block, "args": vllm_args(layout, block, chipfacts[r["chip"]]["gpus_per_node"])})
    doc = {"description": __doc__.split("\n\n")[0], "seed": SEED, "choices": choices, "layout": LAYOUT, "chips": chipfacts,
           "models": {m: {"revision": "catalog", "config_sha256": config_sha256(catalog, m)} for m in entries},
           "drafters": drafters, "cases": cases}
    json.dump(doc, sys.stdout, sort_keys=True)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
