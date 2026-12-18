# Original to blis-vllm.
"""Kimi-K3.1's packed block size: vLLM's own arithmetic, run unmodified.

A hybrid model's attention block size is the smallest that holds one Mamba page
(Platform._align_hybrid_block_size, platforms/interface.py). A model that packs every layer's page
into one block row (the BLHNC layout) sizes the row itself: the platform asks the model class for
get_packed_hybrid_block_size and, when it answers, takes that as the block size and pads no page
(interface.py:1190-1209). Kimi-K3.1 answers with packed_dsa_block_size
(vllm/models/kimi_k3/common/dsa_cache.py), over the indexer's entry bytes
(indexer_cache_entry_bytes) and the page of one token of the main latent.

The functions are plain Python over small objects, but their module imports torch and CUDA wheels.
This script parses the module with `ast`, takes the named definitions out as written, and runs them
in a namespace that holds only what they read. Nothing is rewritten (FID-8). What stands in for
something is listed in oracle/kimik3/replacements.json (FID-1).

The cases are a grid over what the arithmetic reads: the DSA and KDA layer counts, the KDA state
page, the main latent's bytes a token, the indexer's head width and key format, a dense MLA
drafter's bytes a token, the tensor-parallel width and the alignment. The grid holds the model's layer counts
(the catalog graph of kimi-k3.1) and neighbours, so a change to any term is seen.

Usage:
    python -I oracle/kimik3/oracle.py <vllm source root> print          the cases and vLLM's answers, as JSON
    python -I oracle/kimik3/oracle.py <vllm source root> check <file>   fail unless <file> is what print gives

<vllm source root> is a directory holding vllm/ at commit 3b3ffc977c2acdaebfd3b02ac61ad88584266408, the pin.
"""
import __future__
import ast
import itertools
import json
import math
import os
import sys
import types

COMMIT = "3b3ffc977c2acdaebfd3b02ac61ad88584266408"
MODULE = "vllm/models/kimi_k3/common/dsa_cache.py"


def parse(root, rel):
    with open(os.path.join(root, rel), encoding="utf-8") as f:
        return ast.parse(f.read(), rel)


def pick(tree, *names):
    """The top-level definitions called names, in file order, as written."""
    out = [n for n in tree.body if getattr(n, "name", None) in names]
    got = {n.name for n in out}
    if got != set(names):
        raise SystemExit(f"definitions not found: {sorted(set(names) - got)}")
    return out


def constant(tree, name):
    """The top-level assignment `name = <value>`, as written."""
    out = [n for n in tree.body if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == name for t in n.targets)]
    if len(out) != 1:
        raise SystemExit(f"assignment not found: {name}")
    return out[0]


def run(nodes, ns, rel):
    mod = ast.Module(body=nodes, type_ignores=[])
    ast.fix_missing_locations(mod)
    # Annotations are not evaluated (as under `from __future__ import annotations`): the signatures
    # name vLLM types (VllmConfig) this namespace does not hold, and no decision reads an annotation.
    exec(compile(mod, rel, "exec", flags=__future__.annotations.compiler_flag), ns)


def load(root):
    ns = {"__builtins__": __builtins__, "math": math}
    run(pick(parse(root, "vllm/utils/math_utils.py"), "cdiv"), ns, "vllm/utils/math_utils.py")
    run([constant(parse(root, "vllm/model_executor/layers/sparse_attn_indexer.py"), "MXFP4_BLOCK_SIZE")], ns,
        "vllm/model_executor/layers/sparse_attn_indexer.py")
    tree = parse(root, MODULE)
    run([constant(tree, "_PD_REFERENCE_TP")], ns, MODULE)
    run(pick(tree, "indexer_cache_entry_bytes"), ns, MODULE)
    # The two functions packed_dsa_block_size calls that read a live engine: replaced by the case.
    ns["_case"] = {}
    ns["kimi_k3_indexer_uses_fp4"] = lambda vllm_config: ns["_case"]["fp4"]
    ns["dense_mla_draft_bytes_per_token"] = lambda vllm_config: ns["_case"]["draft_bytes"]
    run(pick(tree, "packed_dsa_block_size"), ns, MODULE)
    return ns


def vllm_config(c):
    """The fields packed_dsa_block_size reads of a VllmConfig, built from the case."""
    text = types.SimpleNamespace(
        dsa_config=types.SimpleNamespace(index_head_dim=c["index_head_dim"]),
        linear_attn_config={"full_attn_layers": list(range(c["num_dsa"])), "kda_layers": list(range(c["num_kda"]))})
    return types.SimpleNamespace(
        model_config=types.SimpleNamespace(hf_text_config=text),
        parallel_config=types.SimpleNamespace(tensor_parallel_size=c["tp"]))


def cases():
    out = []
    # kimi-k3.1's layer counts (the catalog graph's: 24 DSA layers, 69 KDA layers) and three other hybrids.
    for (dsa, kda), state, mla, head, fp4, draft, tp, align in itertools.product(
            ((24, 69), (12, 36), (8, 24), (10, 54)),
            (9437184, 4718592, 841728, 814080),  # KDA state page bytes: two model-sized pages, and Kimi-K3.1's at tensor parallelism 8 with three drafted tokens and with none
            (656, 1152, 576),              # one token of the main latent: fp8_ds_mla, bf16, fp8
            (128, 64),                     # the indexer's head width
            (False, True),                 # MXFP4 indexer keys
            (0, 41472),                    # no dense MLA drafter, and one of 36 layers x 1152 B
            (1, 2, 4, 8, 16),
            (16, 64, 128)):
        out.append(dict(num_dsa=dsa, num_kda=kda, state_bytes=state, mla_bytes=mla, index_head_dim=head,
                        fp4=fp4, draft_bytes=draft, tp=tp, alignment=align))
    return out


def answers(root):
    ns = load(root)
    res = []
    for c in cases():
        ns["_case"].clear()
        ns["_case"].update(c)
        res.append(dict(c, block=ns["packed_dsa_block_size"](vllm_config(c), c["mla_bytes"], c["state_bytes"],
                                                             c["alignment"]),
                        index_bytes=ns["indexer_cache_entry_bytes"](c["index_head_dim"], c["fp4"])))
    return {"commit": COMMIT, "cases": res}


def main(argv):
    if len(argv) < 3 or argv[2] not in ("print", "check") or (argv[2] == "check" and len(argv) != 4):
        raise SystemExit(__doc__)
    text = json.dumps(answers(argv[1]), indent=1, sort_keys=True) + "\n"
    if argv[2] == "print":
        sys.stdout.write(text)
        return
    with open(argv[3], encoding="utf-8") as f:
        if f.read() != text:
            raise SystemExit(f"{argv[3]} is not what vLLM's own packed_dsa_block_size answers")
    print(f"ok: {len(json.loads(text)['cases'])} cases equal")


if __name__ == "__main__":
    main(sys.argv)
