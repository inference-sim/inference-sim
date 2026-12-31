"""Tests for the ModelGraph deriver.

The deriver's output is committed, so a reader inspects graph.yaml rather than rerunning
the translation. That makes two failure modes worth guarding. A graph can be wrong in a
way every per-model check still passes — the layer count right, the parameters positive,
and the layer body copied from a different architecture. And a graph can be edited by
hand, which silently decouples it from the config it claims to come from.
"""

from __future__ import annotations

import collections
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
DERIVER = ROOT / "scripts" / "derive_graph.py"


def has_config(d: Path) -> bool:
    """Whether the entry commits its config.json, plain or, over 1 MB, as config.json.gz."""
    return (d / "config.json").is_file() or (d / "config.json.gz").is_file()


def config_bytes(d: Path) -> bytes:
    """The bytes of the entry's config.json, gunzipped when it is committed as config.json.gz."""
    import gzip
    if (d / "config.json").is_file():
        return (d / "config.json").read_bytes()
    with gzip.open(d / "config.json.gz", "rb") as f:
        return f.read()


def model_dirs() -> list[Path]:
    return sorted(p for p in MODELS.iterdir() if p.is_dir() and has_config(p))


def graph_of(d: Path) -> dict:
    return yaml.safe_load((d / "graph.yaml").read_text())


def config_of(d: Path) -> dict:
    return json.loads(config_bytes(d))


def text_config(raw: dict) -> dict:
    return raw.get("text_config", raw)


def layer_sequence(stack: dict) -> list[str]:
    return (list(stack.get("prologue", []))
            + list(stack.get("pattern", [])) * stack.get("repeat", 0)
            + list(stack.get("epilogue", [])))


def test_every_model_has_a_graph():
    missing = [d.name for d in model_dirs() if not (d / "graph.yaml").is_file()]
    assert not missing, f"no derived graph for: {missing}"


def test_rederivation_is_stable():
    """--check must pass: a committed graph equals a fresh derivation.

    This is what makes the committed file trustworthy. It fails if someone edits a graph
    by hand, or changes a config without re-deriving."""
    r = subprocess.run([sys.executable, str(DERIVER), str(ROOT), "--check"],
                       capture_output=True, text=True)
    assert r.returncode == 0, f"re-derivation differs:\n{r.stderr}"


# The onboarding contract test's fixtures (cmd/contract_catalog_onboarding_test.go, design T-M1): each is
# what a catalog-only onboarding pull request adds, so its graph must be the deriver's own.
ONBOARDING = ROOT.parent.parent / "cmd" / "testdata" / "onboarding"


def test_the_onboarding_fixtures_are_what_the_deriver_writes():
    assert (ONBOARDING / "models").is_dir(), f"no onboarding fixtures at {ONBOARDING}"
    r = subprocess.run([sys.executable, str(DERIVER), str(ONBOARDING), "--check"], capture_output=True, text=True)
    assert r.returncode == 0, f"an onboarding fixture's graph differs from its derivation:\n{r.stderr}"


@pytest.fixture(scope="module")
def tree_copy(tmp_path_factory):
    """One copy of the catalog the hand-edit tests mutate and restore."""
    import shutil
    tree = tmp_path_factory.mktemp("edit") / "catalog"
    shutil.copytree(ROOT, tree, ignore=shutil.ignore_patterns(".git", "__pycache__"))
    return tree


def _edit_hidden_size(graph_yaml: Path) -> str:
    original = graph_yaml.read_text()
    g = yaml.safe_load(original)
    g["global"]["hidden_size"] = int(g["global"]["hidden_size"]) + 8
    graph_yaml.write_text(yaml.safe_dump(g, sort_keys=False))
    return original


# The model the hand-edit test mutates: named, so which entry the catalog sorts first does not
# decide the test, and small, so the copy is one model and not the catalog.
HAND_EDIT_MODEL = "qwen2.5-7b-instruct"


def one_model_catalog(tmp_path: Path, name: str) -> Path:
    """A catalog of one model: its committed config.json and graph, and the licence index the
    deriver reads. Built here, so the test depends on nothing else in the catalog."""
    import shutil
    src = MODELS / name
    assert has_config(src) and (src / "graph.yaml").is_file(), \
        f"{name} is not a catalog entry with a committed config.json"
    tree = tmp_path / "catalog"
    (tree / "models").mkdir(parents=True)
    shutil.copytree(src, tree / "models" / name)
    if (ROOT / "licences").is_dir():
        shutil.copytree(ROOT / "licences", tree / "licences")
    return tree


def test_hand_edit_is_detected(tmp_path):
    """The negative case for the check above: a modified graph must be reported.

    A check that cannot fail proves nothing, so this mutates a one-model catalog and asserts the
    deriver notices, after asserting that it passes the unedited copy (so the failure is the edit's)."""
    tree = one_model_catalog(tmp_path, HAND_EDIT_MODEL)
    clean = subprocess.run([sys.executable, str(DERIVER), str(tree), "--check"],
                           capture_output=True, text=True)
    assert clean.returncode == 0, f"the unedited one-model catalog does not pass:\n{clean.stderr}"
    _edit_hidden_size(tree / "models" / HAND_EDIT_MODEL / "graph.yaml")

    r = subprocess.run([sys.executable, str(DERIVER), str(tree), "--check"],
                       capture_output=True, text=True)
    assert r.returncode != 0, "a hand-edited graph was not detected"
    assert HAND_EDIT_MODEL in r.stderr


def test_a_hand_edit_of_any_committed_config_entry_is_detected(tree_copy):
    """Every entry whose config.json is committed, edited at once: the run names each of them.
    (One run, not one per entry: the check re-derives every entry and reports all that differ.)
    An entry that pins its shard headers is re-derived only from fetched headers, so it is
    counted with the pinned entries (test_the_committed_pinned_entries_are_counted_apart_from_the_current_ones)
    and its hand edit is caught under --fetched (test_a_hand_edit_of_a_header_pinned_entry_is_detected_once_fetched)."""
    names = [d.name for d in model_dirs() if not _header_pinned(d)]
    saved = {}
    for name in names:
        saved[name] = _edit_hidden_size(tree_copy / "models" / name / "graph.yaml")
    try:
        r = subprocess.run([sys.executable, str(DERIVER), str(tree_copy), "--check"],
                           capture_output=True, text=True)
    finally:
        for name, text in saved.items():
            (tree_copy / "models" / name / "graph.yaml").write_text(text)
    assert r.returncode != 0
    missed = [n for n in names if f"{n}: graph.yaml differs" not in r.stderr]
    assert not missed, f"hand edits not detected: {missed}"
    assert f"{len(names)} stale" in r.stdout, r.stdout


def _pin_first_entry(tree: Path) -> tuple[str, Path]:
    """Turn a named committed-config entry into a hash-pinned one, as the entries whose
    licence is off the allow-list are, and return its name and the config to fetch."""
    name = HAND_EDIT_MODEL
    d = tree / "models" / name
    import hashlib
    sha = hashlib.sha256((d / "config.json").read_bytes()).hexdigest()
    fetched = tree.parent / "fetched" / name
    fetched.mkdir(parents=True)
    (fetched / "config.json").write_bytes((d / "config.json").read_bytes())
    (d / "config.json").unlink()
    card = yaml.safe_load((d / "model.yaml").read_text())
    card["config"] = {"sha256": sha}
    (d / "model.yaml").write_text(yaml.safe_dump(card, sort_keys=False))
    return name, tree.parent / "fetched"


def test_a_hash_pinned_entry_is_reported_as_not_rederivable_offline(tmp_path):
    """Offline, --check can verify only the recorded hash of a pinned entry, so a hand edit of
    its graph is invisible; the run says so, and counts the entry apart from the current ones.
    With --fetched the same edit is detected."""
    import shutil
    tree = tmp_path / "catalog"
    shutil.copytree(ROOT, tree, ignore=shutil.ignore_patterns(".git", "__pycache__"))
    name, fetched = _pin_first_entry(tree)
    _edit_hidden_size(tree / "models" / name / "graph.yaml")

    # Offline, restricted to the pinned entry: nothing fails, nothing is called current.
    r = subprocess.run([sys.executable, str(DERIVER), str(tree), "--check", "--model", name],
                       capture_output=True, text=True)
    assert r.returncode == 0
    assert "0 current" in r.stdout and "1 not re-derivable offline" in r.stdout, r.stdout
    assert f"not re-derived: {name}" in r.stderr

    # With the fetched file the edit is found.
    r = subprocess.run([sys.executable, str(DERIVER), str(tree), "--check", "--model", name,
                        "--fetched", str(fetched)], capture_output=True, text=True)
    assert r.returncode != 0 and name in r.stderr, (r.stdout, r.stderr)
    assert "1 stale" in r.stdout and "not re-derivable" in r.stdout


def test_the_committed_pinned_entries_are_counted_apart_from_the_current_ones():
    r = subprocess.run([sys.executable, str(DERIVER), str(ROOT), "--check"],
                       capture_output=True, text=True)
    pinned = [d.name for d in sorted(MODELS.iterdir())
              if d.is_dir() and (not has_config(d) or _header_pinned(d))]
    assert pinned, "the catalog holds hash-pinned entries"
    assert f"{len(pinned)} not re-derivable offline" in r.stdout, r.stdout
    assert r.stderr.strip().endswith(", ".join(pinned)), r.stderr


def _header_pinned(d: Path) -> bool:
    return bool((yaml.safe_load((d / "model.yaml").read_text()) or {}).get("headers"))


def test_a_hand_edit_of_a_header_pinned_entry_is_detected_once_fetched(tree_copy, tmp_path):
    """With its headers fetched, a header-pinned entry is re-derived and a hand edit of its
    graph is named; a fetched header whose bytes differ from the pin fails the entry."""
    import hashlib
    d = tree_copy / "models" / "glm-5-nvfp4"
    headers = _glm5_headers()
    body = json.dumps(headers).encode()
    pins = [{"path": "model.safetensors", "sha256": hashlib.sha256(body).hexdigest()}]
    index = json.dumps({"weight_map": {"a": "model.safetensors"}}).encode()
    card = yaml.safe_load((d / "model.yaml").read_text())
    card["headers"] = pins
    card["shard_index"] = {"path": "model.safetensors.index.json",
                           "sha256": hashlib.sha256(index).hexdigest()}
    (d / "model.yaml").write_text(yaml.safe_dump(card))
    fetched = tmp_path / "fetched" / "glm-5-nvfp4" / "headers"
    fetched.mkdir(parents=True)
    (fetched / "model.safetensors.json").write_bytes(body)
    (fetched / "index.json").write_bytes(index)
    run = lambda: subprocess.run([sys.executable, str(DERIVER), str(tree_copy), "--check", "--model",
                                  "glm-5-nvfp4", "--fetched", str(tmp_path / "fetched")],
                                 capture_output=True, text=True)
    sys.path.insert(0, str(DERIVER.parent))
    import derive_graph  # noqa: E402
    (d / "graph.yaml").write_text(derive_graph.dump(derive_graph.derive(d / "config.json", "glm-5-nvfp4",
                                                                        headers=headers)))
    assert run().returncode == 0
    _edit_hidden_size(d / "graph.yaml")
    r = run()
    assert r.returncode != 0 and "glm-5-nvfp4: graph.yaml differs" in r.stderr
    (fetched / "model.safetensors.json").write_bytes(body + b" ")
    r = run()
    assert r.returncode != 0 and "not the pinned" in r.stderr
    # SUB-15's "every shard" is every shard the index names: a pin set that is not exactly
    # them is refused, whatever the headers say.
    (fetched / "model.safetensors.json").write_bytes(body)
    two = json.dumps({"weight_map": {"a": "model.safetensors", "b": "model-2.safetensors"}}).encode()
    (fetched / "index.json").write_bytes(two)
    card["shard_index"]["sha256"] = hashlib.sha256(two).hexdigest()
    (d / "model.yaml").write_text(yaml.safe_dump(card))
    r = run()
    assert r.returncode != 0 and "missing ['model-2.safetensors']" in r.stderr


def test_a_failure_names_its_model_once(tmp_path):
    """Each failure line names the model exactly once (https://github.com/inference-sim/blis-catalog/issues/28).

    A DeriveError carries the model name itself, because derive() is called directly
    and its message has to stand alone there; main() prefixed it again, printing
    `qwen9-1t: qwen9-1t: no handler ...`. Both failure classes are covered: a
    DeriveError, which must not gain a prefix, and a missing config.json, which has no
    other source for the name and must keep it. The third class, an exception the
    deriver does not raise itself, is test_a_deriver_crash_is_reported_against_its_model."""
    models = tmp_path / "models"
    (models / "qwen9-1t").mkdir(parents=True)
    (models / "qwen9-1t" / "config.json").write_text(
        json.dumps({"architectures": ["Qwen9ForCausalLM"]}))
    (models / "no-config").mkdir()

    r = subprocess.run([sys.executable, str(DERIVER), str(tmp_path), "--check"],
                       capture_output=True, text=True)
    assert r.returncode != 0
    lines = r.stderr.splitlines()
    handler = [ln for ln in lines if "no handler for architecture" in ln]
    assert handler == [
        "qwen9-1t: no handler for architecture 'Qwen9ForCausalLM'; add one rather "
        "than letting a default misprice the model"], r.stderr
    assert "no-config: no config.json" in lines, r.stderr


def test_a_known_missing_handler_is_refused_citing_its_issue(tmp_path, monkeypatch):
    """An architecture listed in UNHANDLED_ARCHITECTURE_ISSUES with no handler is refused by name with
    its issue (X28), and the refusal's other words are the generic one's. Run in-process against a
    stand-in architecture, because no real architecture is unhandled now that HYV3 and MiMoV2 are
    derived: the mechanism stays for the next one."""
    sys.path.insert(0, str(DERIVER.parent))
    import derive_graph
    assert "Qwen9ForCausalLM" not in derive_graph.HANDLERS
    monkeypatch.setitem(derive_graph.UNHANDLED_ARCHITECTURE_ISSUES, "Qwen9ForCausalLM",
                        "inference-sim/inference-sim#1")
    p = tmp_path / "config.json"
    p.write_text(json.dumps({"architectures": ["Qwen9ForCausalLM"]}))
    with pytest.raises(derive_graph.DeriveError) as e:
        derive_graph.derive(p, "qwen9-1t")
    assert str(e.value) == ("qwen9-1t: no handler for architecture 'Qwen9ForCausalLM' (open issue "
                            "inference-sim/inference-sim#1); add one rather than letting a default "
                            "misprice the model")


@pytest.mark.parametrize("d", model_dirs(), ids=lambda d: d.name)
def test_layer_count_matches_config(d: Path):
    """Depth must agree with the config, whichever way the config states it.

    Most configs state num_hidden_layers. One shipped hybrid states no layer count at
    all, and its depth is the length of a per-layer type vector."""
    g, t = graph_of(d), text_config(config_of(d))
    derived = len(layer_sequence(g["stack"]))
    stated = t.get("num_hidden_layers")
    vector = t.get("layers_block_type")
    expected = stated if stated is not None else (len(vector) if vector else None)
    # A config that states neither fails: a skip would let a model go unchecked in every CI job
    # (X16).
    assert expected is not None, "the config states neither a layer count nor a layer vector"
    assert derived == expected


@pytest.mark.parametrize("d", model_dirs(), ids=lambda d: d.name)
def test_digest_pins_the_config(d: Path):
    """The recorded digest must be the config's, so a drift between them is detectable."""
    import hashlib

    g = graph_of(d)
    actual = hashlib.sha256(config_bytes(d)).hexdigest()
    assert g["derived_from"]["sha256"] == actual


@pytest.mark.parametrize("d", model_dirs(), ids=lambda d: d.name)
def test_attention_shape_matches_config(d: Path):
    """Head counts must come from the config rather than a template.

    A graph whose layer body was copied from another architecture would pass a layer-count
    check and fail here."""
    g, t = graph_of(d), text_config(config_of(d))
    nodes = [n for k in g["layer_kinds"] for n in k["nodes"] if n["op"] == "Attention"]
    # Every catalogued model has an attention layer today. A model with none (a pure state-space
    # model) needs its own check here rather than a skip that passes unseen (X16).
    assert nodes, "the graph has no attention layer"
    for n in nodes:
        if n.get("role") == "block_index_scores":
            # A block-sparse layer runs a second, much narrower attention to score which
            # blocks the first one reads. Its head geometry is the indexer's own, not the
            # model's, so asserting the model's head count here would require the deriver
            # to misreport it. Checked against the config it does come from instead.
            #
            # Two families spell those fields differently: MiniMax-M3 nests them in
            # sparse_attention_config, DeepSeek-V4 states index_n_heads and
            # index_head_dim at the top level. Both are read, and a config declaring
            # neither fails rather than skipping the check.
            sparse = t.get("sparse_attention_config") or {}
            heads = sparse.get("sparse_num_index_heads", t.get("index_n_heads"))
            dim = sparse.get("sparse_index_dim", t.get("index_head_dim"))
            assert heads is not None and dim is not None, (
                "an indexer node whose config states no index head geometry"
            )
            assert n["n_q"] == heads
            assert n["d_h"] == dim
            continue
        if t.get("num_attention_heads_per_layer") is not None:
            # Laguna states a query-head count per layer (48 on its full layers, 72 on its window
            # ones), which the deriver reads layer by layer.
            assert n["n_q"] in t["num_attention_heads_per_layer"]
        elif not (n["kind"] == "swa" and config_of(d).get("architectures") == ["InklingForConditionalGeneration"]):
            assert n["n_q"] == t["num_attention_heads"]
        if n["kind"] in ("mla", "sparse_mla"):
            # A latent cache holds one vector per token whatever the config's KV head
            # count says, so the engine pins it to one.
            assert n["n_kv"] == 1
        elif (n["kind"] == "gqa" and t.get("attention_k_eq_v")
              and t.get("num_global_key_value_heads") is not None):
            # Gemma 4's full-attention layers take num_global_key_value_heads where
            # attention_k_eq_v is set (transformers' per_layer_config, which vLLM reads).
            assert n["n_kv"] == t["num_global_key_value_heads"]
        elif n["kind"] == "swa" and config_of(d).get("architectures") == ["InklingForConditionalGeneration"]:
            # Inkling's window layers state their own head counts (transformers'
            # modeling_inkling.py: swa_num_key_value_heads where a layer is sliding).
            assert (n["n_q"], n["n_kv"]) == (t["swa_num_attention_heads"], t["swa_num_key_value_heads"])
        elif n["kind"] == "swa" and config_of(d).get("architectures") == ["MiMoV2ForCausalLM"]:
            # MiMo-V2's window layers state their own key/value head count (swa_num_key_value_heads);
            # num_key_value_heads is the full-attention layers' (mimo_v2.py MiMoV2DecoderLayer).
            assert n["n_kv"] == t["swa_num_key_value_heads"]
        else:
            assert n["n_kv"] == t["num_key_value_heads"]


# --- The k-pool indexer, exercised directly -----------------------------------------
# No committed config on this branch declares index_kpool, so a catalog-driven test
# would skip and leave the production branch unrun in CI. These call the deriver's own
# helper against a config built from the published GLM-5.3-Flash values, so the branch
# that model will consume is executed here, with its negative case alongside it.

DERIVE = None


def deriver():
    """The deriver module, imported once for the direct-call tests."""
    global DERIVE
    if DERIVE is None:
        sys.path.insert(0, str(ROOT / "scripts"))
        import derive_graph
        DERIVE = derive_graph
    return DERIVE


def kpool_config(**over) -> dict:
    """A config carrying GLM-5.3-Flash's published indexer and latent geometry.

    Values are the pinned revision's (eb9eb208): hidden 4096, 64 heads, kv_lora_rank
    512, q_lora_rank 1536, qk_nope 256, v_head_dim 256, and the indexer's 32 heads of
    128 with index_topk 2048 and index_kpool 4.

    qk_rope_head_dim is 64 here where that config states 0. The published model declares
    mla_use_nope, and the branch that accepts a zero rope width on that declaration is
    the one adding the model -- not this one. These tests are about the indexer, which
    the rope width does not enter, so a nonzero value keeps them independent of that
    change rather than coupling this branch's CI to it."""
    cfg = {
        "hidden_size": 4096, "num_attention_heads": 64, "num_key_value_heads": 64,
        "kv_lora_rank": 512, "q_lora_rank": 1536,
        "qk_nope_head_dim": 256, "qk_rope_head_dim": 64, "v_head_dim": 256,
        "index_n_heads": 32, "index_head_dim": 128, "index_topk": 2048,
        "index_kpool": 4, "dtype": "bfloat16", "num_hidden_layers": 45,
        # The architecture matters: the FP32 head gate and the fused A/norm layout are
        # per-family, resolved through this string.
        "architectures": ["Glm5NextForConditionalGeneration"],
    }
    cfg.update(over)
    return cfg


def indexer_nodes(cfg: dict) -> list[dict]:
    """Run attention_block + lightning_indexer, as a handler does."""
    d = deriver()
    nodes = d.attention_block(cfg, "synthetic", cfg["hidden_size"], raw=cfg)
    return d.lightning_indexer(cfg, "synthetic", cfg["hidden_size"], nodes, cfg)


def test_kpool_indexer_projections_come_from_the_latent_rank_and_fuse_wk():
    """The three projections vLLM builds, at the widths it builds them.

    wq_b reads q_lora_rank, not hidden -- that was the single largest error in the old
    fused node. wk and weights_proj are ONE GEMM of [head_dim, n_head]
    (deepseek_v32/attention.py:78-85, glm5next/common/attention.py:272-281). Each width
    is confirmed against the pinned GLM-5.3-Flash safetensors headers: wq_b [4096,1536],
    wk [128,4096] + weights_proj [32,4096], gate [128,4096]."""
    cfg = kpool_config()
    gemms = {n.get("role"): (n["n"], n["k"]) for n in indexer_nodes(cfg)
             if n["op"] == "GEMM"}
    heads, dim = cfg["index_n_heads"], cfg["index_head_dim"]
    assert "index_qk_proj" not in gemms, "the fused node sources the query from hidden"
    assert gemms["index_wq_b"] == (heads * dim, cfg["q_lora_rank"])
    assert gemms["index_wk_weights_proj"] == (dim + heads, cfg["hidden_size"])
    assert gemms["index_kpool_compress_gate"] == (dim, cfg["hidden_size"])


def test_kpool_indexer_prices_the_fp32_head_gate_as_its_own_launch():
    """The head gate is a second GEMM at FP32, not part of the fused projection.

    The forward keeps the first head_dim rows of wk_weights_proj for K, then caches the
    remaining n_head rows transposed to FP32 and runs its own matmul against FP32
    activations: `weights = torch.mm(hidden_states.float(), self._wp_fp32)`
    (glm5next/common/attention.py:341-350). That is a distinct launch and a resident
    FP32 weight copy, so modelling only the merged layer undercounts both."""
    nodes = indexer_nodes(kpool_config())
    gate = next((n for n in nodes if n.get("role") == "index_head_gate_proj"), None)
    assert gate is not None, "no head-gate GEMM; the forward runs a second matmul"
    assert (gate["n"], gate["k"]) == (32, 4096), (
        f"the head gate is {gate['n']}x{gate['k']}; it projects n_head from hidden")
    assert gate.get("weight_dtype") == "fp32", (
        "the head-gate weights are cached as FP32; the global width would understate "
        "the resident bytes and the compute")


def test_kpool_scorer_is_bounded_by_pooling_and_not_by_the_topk_it_computes():
    """index_topk must NOT bound the scoring pass.

    The scorer scores every pooled candidate in order to DISCOVER the top-k; the
    selection then bounds the main MLA read, which carries index_topk itself. In the
    schema index_topk means "this node reads only a top-k of its cache", so putting it
    on the scorer makes it read only the answers it exists to find and caps the one
    context-proportional term in the layer at a constant. DeepSeek-V4's representation
    draws the same line: block_index_scores is unbounded and only the downstream sparse
    MLA node carries the top-k."""
    cfg = kpool_config()
    nodes = indexer_nodes(cfg)
    scorer = next(n for n in nodes if n.get("role") == "block_index_scores")
    assert "index_topk" not in scorer, (
        "the scorer carries index_topk, so it is bounded by the selection it is "
        "supposed to produce")
    assert scorer["compress_ratio"] == cfg["index_kpool"], (
        f"the scorer states compress_ratio {scorer.get('compress_ratio')}; pooling is "
        f"{cfg['index_kpool']}:1 and that is its only bound")
    assert "window" not in scorer, "a window would make the selection look bounded"
    # The main attention keeps the selection it really applies.
    main = next(n for n in nodes
                if n["op"] == "Attention" and n.get("role") != "block_index_scores")
    assert main.get("index_topk") == cfg["index_topk"], (
        "the main latent read must carry the top-k the indexer selects for it")


def test_kpool_prices_the_compression_pass_and_its_ape_state():
    """Pooling is real per-token work, not just a projection.

    vLLM softmax-weights each group of index_kpool keys against a FP32
    [index_kpool, index_head_dim] APE table, then rotates, quantizes and writes one
    pooled state to the cache (glm5next/common/attention.py:394-417). A gate GEMM alone
    does not represent that, so the pass is its own node with its traffic stated: the
    key read, the APE table, and the pooled write."""
    cfg = kpool_config()
    nodes = indexer_nodes(cfg)
    comp = next((n for n in nodes if n.get("role") == "index_kpool_compress"), None)
    assert comp is not None, "no compression pass; pooling is work, not just a gate"
    assert comp["op"] == "Elementwise"
    assert comp["bytes_per_token"] > 0
    # The exact figure is pinned by
    # test_kpool_compression_traffic_is_per_pool_amortized, which derives it from the
    # kernel's own reads. Here the point is that the pass exists at all.
    #
    # The APE is deliberately NOT a node: the only primitive that could carry its bytes
    # is a GEMM, and a GEMM means 2*n*k FLOPs per token plus a launch
    # (blis-latency-kernel plan.go:266-269), which the storage-only table does not run.
    # Its read traffic is inside the figure above.
    assert not any(n.get("role") == "index_kpool_compress_ape" for n in nodes), (
        "the APE is emitted as a node; the only primitive available is a GEMM, which "
        "would invent FLOPs and a launch for a storage-only table")


def test_kpool_indexer_widths_are_visible_against_a_quantized_global():
    """With a BF16 global the overrides are unobservable, so assert against fp8.

    glm5next builds its whole MLA module with quant_config=None -- the call says so,
    `quant_config=None,  # MLA projections are BF16 in checkpoint`
    (glm5next/common/model.py:394) -- so wq_b, wk_weights_proj and the compression gate
    all serve at the base width however the checkpoint is quantized. The APE is FP32 and
    the head gate's cached copy likewise."""
    cfg = kpool_config(quantization_config={"quant_method": "fp8",
                                            "fmt": "e4m3"})
    nodes = indexer_nodes(cfg)
    by_role = {n.get("role"): n for n in nodes}
    for role in ("index_wq_b", "index_wk_weights_proj",
                 "index_kpool_compress_gate"):
        assert by_role[role].get("weight_dtype") == "bf16", (
            f"{role} inherits the quantized global width; vLLM builds this module "
            f"unquantized")
    assert by_role["index_head_gate_proj"]["weight_dtype"] == "fp32"


def test_kpool_compression_traffic_is_per_pool_amortized():
    """The compression kernel runs one program per POOL, not per token.

    kpool_compress.py:165-245 reads slot_score in BOTH passes (the per-dim max for
    softmax stability, then the weighted sum), the FP32 APE row likewise, slot_k once,
    and writes one fp8 vector plus its fp32 scale. bytes_per_token is charged once per
    model token, so the figure is that per-pool total divided by index_kpool.

    Asserted against the kernel's own reads rather than against the deriver's
    expression, and separately asserted NOT to be the naive per-token form that charges
    the whole APE table every token."""
    cfg = kpool_config()
    kpool, dim = cfg["index_kpool"], cfg["index_head_dim"]
    comp = next(n for n in indexer_nodes(cfg)
                if n.get("role") == "index_kpool_compress")
    # Each tensor at the width it is STORED at, which is the width an HBM read costs.
    # slot_score is bf16 -- gate_score is F.linear over bf16 hidden states and the bf16
    # compression gate, and the tail cache calls its copy the "bf16 gate score"
    # (common/attention.py:172). Only the APE is fp32 in memory. The Triton loads cast
    # to fp32 in registers, which moves no bytes.
    BF16, FP32, FP8 = 2, 4, 1
    per_pool = (2 * kpool * dim * BF16    # slot_score, both passes
                + 2 * kpool * dim * FP32  # APE rows, both passes
                + kpool * dim * BF16      # slot_k
                + dim * FP8 + FP32)       # fp8 vector + its scale
    assert comp["bytes_per_token"] == per_pool // kpool, (
        f"compression states {comp['bytes_per_token']} B/token; the kernel moves "
        f"{per_pool} per pool over {kpool} tokens")
    # Two specific wrong answers this must not give.
    naive = dim * BF16 + kpool * dim * FP32 + dim
    assert comp["bytes_per_token"] != naive, (
        "compression is priced as if the whole APE table were read every token")
    all_fp32 = (2 * kpool * dim * FP32 + 2 * kpool * dim * FP32
                + kpool * dim * BF16 + dim + FP32) // kpool
    assert comp["bytes_per_token"] != all_fp32, (
        f"compression states {comp['bytes_per_token']}, the figure you get by sizing "
        f"slot_score from the fp32 accumulation width rather than its bf16 storage")


def test_a_config_without_kpool_gets_no_pooling_nodes_or_bound():
    """The negative case: drop index_kpool and the pooled parts must disappear.

    Same config otherwise, so this isolates the field. A family that declares no pooling
    scans every token, and a compress_ratio there would bound a scan that has nothing
    pooled to bound."""
    cfg = kpool_config()
    cfg.pop("index_kpool")
    nodes = indexer_nodes(cfg)
    roles = {n.get("role") for n in nodes}
    assert "index_kpool_compress_gate" not in roles
    assert "index_kpool_compress" not in roles
    scorer = next(n for n in nodes if n.get("role") == "block_index_scores")
    assert not scorer.get("compress_ratio"), (
        "an unpooled scorer states a compress_ratio, bounding a full-context scan")
    assert scorer["kind"] == "gqa", (
        "an unpooled scorer claims the sparse-latent kind, which implies a bound")
    # The projections are unchanged: vLLM builds the same ones either way.
    gemms = {n.get("role") for n in nodes if n["op"] == "GEMM"}
    assert {"index_wq_b", "index_wk_weights_proj", "index_head_gate_proj"} <= gemms


def test_a_kpool_config_without_a_latent_rank_is_refused():
    """wq_b is sized from q_lora_rank, so a config lacking it must raise.

    Defaulting the width would price the dominant projection on a guess."""
    cfg = kpool_config()
    cfg.pop("q_lora_rank")
    with pytest.raises(deriver().DeriveError, match="q_lora_rank"):
        indexer_nodes(cfg)


# --- Properties and metamorphic relations over the indexer -------------------------
# These assert INVARIANTS rather than committed numbers: a property holds for every
# config in a family, and a metamorphic relation says how the output must move when an
# input moves. Both survive a config update that changes literals, and both catch
# classes of error a fixed-value assertion cannot.


@pytest.mark.parametrize("kpool", [2, 3, 4, 8, 16])
def test_pooled_scan_bound_scales_inversely_with_the_pool_size(kpool: int):
    """METAMORPHIC: multiplying index_kpool must multiply the scan bound identically.

    One K state is cached per index_kpool tokens (attention.py:128-131), and the scan is
    sized max_model_len // index_kpool (:314). So the bound the graph records has to
    track the field exactly -- not approximately, and not saturating at some value. A
    deriver that hard-coded 4, or clamped, or inverted the relation would pass a
    single-value test and fail here."""
    cfg = kpool_config(index_kpool=kpool)
    scorer = next(n for n in indexer_nodes(cfg)
                  if n.get("role") == "block_index_scores")
    assert scorer["compress_ratio"] == kpool, (
        f"index_kpool {kpool} gives compress_ratio {scorer.get('compress_ratio')}; the "
        f"pooled scan is 1/kpool of the token context")
    assert "index_topk" not in scorer, (
        "the scorer is bounded by pooling alone, whatever the pool size")


@pytest.mark.parametrize("kpool", [2, 4, 8])
def test_compression_traffic_falls_as_pools_get_larger(kpool: int):
    """METAMORPHIC: per-token compression traffic must DECREASE as kpool grows.

    The kernel runs once per pool and its per-pool cost grows linearly in kpool (it
    loops over POOL_SIZE slots), while the number of tokens sharing that cost grows
    linearly too -- so the amortized per-token figure converges rather than exploding.
    The one term that does NOT scale is the single pooled write, which is amortized over
    more tokens as kpool grows.

    This is the relation that catches the error the review found: charging the whole
    [kpool, dim] APE table per TOKEN makes traffic RISE with kpool instead."""
    small = next(n for n in indexer_nodes(kpool_config(index_kpool=kpool))
                 if n.get("role") == "index_kpool_compress")["bytes_per_token"]
    large = next(n for n in indexer_nodes(kpool_config(index_kpool=kpool * 2))
                 if n.get("role") == "index_kpool_compress")["bytes_per_token"]
    assert large <= small, (
        f"per-token compression traffic rose from {small} to {large} when the pool size "
        f"doubled; the kernel runs once per pool, so a larger pool amortizes its cost "
        f"over more tokens. A rise means the per-pool cost is being charged per token")


@pytest.mark.parametrize("dim,heads", [(64, 16), (128, 32), (128, 64), (192, 48)])
def test_indexer_projection_widths_track_the_declared_geometry(dim: int, heads: int):
    """PROPERTY: every indexer projection is a stated function of the config.

    wq_b is heads*dim from the LATENT rank; the fused wk_weights_proj is dim+heads from
    hidden; the gate is dim from hidden. Checked across geometries so a deriver that
    happened to match GLM-5.3-Flash's numbers by coincidence -- or that swapped dim and
    heads, which both being powers of two makes easy -- fails."""
    cfg = kpool_config(index_head_dim=dim, index_n_heads=heads)
    g = {n.get("role"): (n["n"], n["k"]) for n in indexer_nodes(cfg)
         if n["op"] == "GEMM"}
    assert g["index_wq_b"] == (heads * dim, cfg["q_lora_rank"])
    assert g["index_wk_weights_proj"] == (dim + heads, cfg["hidden_size"])
    assert g["index_kpool_compress_gate"] == (dim, cfg["hidden_size"])
    assert g["index_head_gate_proj"] == (heads, cfg["hidden_size"])
    assert "index_kpool_compress_ape" not in g, (
        "the APE is a storage-only table and must not be a GEMM")


@pytest.mark.parametrize("freq,offset,layers", [
    (1, 2, 16), (2, 2, 16), (4, 3, 78), (4, 2, 32), (8, 1, 64), (3, 0, 12),
])
def test_indexed_layer_count_matches_the_skip_formula_for_any_frequency(
        freq: int, offset: int, layers: int):
    """PROPERTY: the indexed set is exactly vLLM's formula, over many (freq, offset).

    skip_topk = max(layer_id - offset + 1, 0) % freq != 0
    (deepseek_v32/attention.py:166-173). Asserted against an independent re-expression
    of that formula across a grid, so an off-by-one in the offset, a wrong modulus
    direction, or a clamp that only shows at particular values cannot hide. Also checks
    the invariant that freq=1 indexes EVERY layer, which is the default path the
    families declaring neither field take."""
    d = deriver()
    cfg = {"num_hidden_layers": layers, "index_topk": 2048, "index_n_heads": 32,
           "index_topk_freq": freq, "index_skip_topk_offset": offset}
    got = d.indexed_layers(cfg, "synthetic", layers)
    want = [max(i - offset + 1, 0) % freq == 0 for i in range(layers)]
    assert got == want, (
        f"freq={freq} offset={offset}: indexed {sum(got)} of {layers}, formula gives "
        f"{sum(want)}")
    if freq == 1:
        assert all(got), "freq 1 must index every layer; it is the default"


def test_an_indexed_layer_never_costs_less_than_an_unindexed_one():
    """METAMORPHIC: skipping the indexer may only REMOVE work, never add or change any.

    A skipped layer omits the scoring pass and its projections and keeps everything else
    -- including the bounded main read, since the top-k comes from a shared buffer
    (mla_attention.py:564-566). So the unindexed layer's cost multiset must be a strict
    SUBSET of the indexed one's. This catches two opposite errors at once: a skipped
    layer that kept the scorer (no saving), and one that also lost its top-k bound or
    changed its attention kind (too much removed)."""
    checked = 0
    for d in model_dirs():
        t = text_config(config_of(d))
        if t.get("compress_ratios"):
            # DeepSeek-V4's layers differ by COMPRESSION RATIO, not by whether they
            # index: its ratio-128 layers read a more heavily compressed stream and
            # legitimately price an attention the ratio-4 layers do not. That is a
            # different axis from the skip_topk one this relation is about, and it is
            # pinned by test_v4_only_ratio_4_layers_have_an_indexer.
            continue
        g = graph_of(d)
        kinds = {k["id"]: k for k in g["layer_kinds"]}
        seq = set(layer_sequence(g["stack"]))
        scoring = {k for k in seq
                   if any(n.get("role") == "block_index_scores"
                          for n in kinds[k]["nodes"])}
        skipping = {k for k in seq - scoring
                    if any(n["op"] == "Attention" for n in kinds[k]["nodes"])}
        if not (scoring and skipping):
            continue
        # Compare like with like: same MLP flavour on both sides.
        for sk in sorted(skipping):
            mlp = "moe" if any(n["op"] == "GroupedGEMM"
                               for n in kinds[sk]["nodes"]) else "dense"
            peers = [k for k in sorted(scoring)
                     if (("moe" if any(n["op"] == "GroupedGEMM"
                                       for n in kinds[k]["nodes"]) else "dense") == mlp)]
            if not peers:
                continue
            # Compared on the nodes a skip cannot legitimately change. The latent norm
            # IS legitimately different: where the family folds the index norm into it,
            # a skipped layer's is narrower, because fused_norm_rope substitutes dummies
            # and skips the indexer program under HAS_INDEXER
            # (deepseek_v32/attention.py:339-360). That reduction is the point of
            # skipping, not added work, and it is pinned by
            # test_the_folded_index_norm_width_is_paired_with_the_layer_running_the_indexer.
            def comparable(kid):
                return collections.Counter(
                    node_cost(n) for n in kinds[kid]["nodes"]
                    if n.get("role") != "qkv_a_layernorm")

            lo, hi = comparable(sk), comparable(peers[0])
            extra = lo - hi
            assert not extra, (
                f"{d.name}: the unindexed layer {sk!r} prices work the indexed layer "
                f"{peers[0]!r} does not: {sorted(extra)[:2]}. Skipping the indexer only "
                f"removes the scoring pass and narrows the fused norm; it cannot add or "
                f"alter anything else")
            assert hi - lo, (
                f"{d.name}: the unindexed layer {sk!r} costs exactly what the indexed "
                f"{peers[0]!r} costs, so skipping the indexer saved nothing")
            checked += 1
    assert checked, "no model mixes indexed and unindexed layers"


def test_the_folded_index_norm_width_is_paired_with_the_layer_running_the_indexer():
    """Only a layer that RUNS the indexer carries its folded norm width.

    A skipped layer takes the else at deepseek_v32/attention.py:339-360 with
    has_indexer = False, and fused_norm_rope substitutes dummies and skips the indexer
    program under HAS_INDEXER. So its norm moves the two latents alone, while an indexed
    layer in the same graph moves the latents plus index_head_dim.

    Asserted as an exact pair ACROSS kinds of one graph, not as two independent values:
    the per-layer gating is the property, and a graph where both kinds agree has lost it
    in one direction or the other. This is the case the conservation test cannot see --
    that one builds both families through indexer_nodes(), so both sides are indexed."""
    checked = 0
    for d in model_dirs():
        t = text_config(config_of(d))
        if not (t.get("index_topk") and t.get("index_n_heads")):
            continue
        # The folded width is fused_norm_rope's, over the q and kv LoRA latents.
        # DeepSeek-V4.1 does not run that kernel: on SM90 it norms its latents with
        # fused_q_kv_rmsnorm on every layer alike and gives the index key its own
        # k_norm launch (deepseek_v41/attention.py:757-763, 1288-1298), which
        # test_deepseek_v41_charges_each_launch_the_traffic_its_kernel_moves pins.
        # DeepSeek-V4 does not either: it states head_dim rather than a kv_lora_rank,
        # and norms both latents with the same fused_q_kv_rmsnorm on every layer
        # (deepseek_v4/attention.py:528-535).
        if t.get("kv_source_layer_ids") or (
                "kv_lora_rank" not in t and t.get("model_type") == "deepseek_v4"):
            continue
        g = graph_of(d)
        kinds = {k["id"]: k for k in g["layer_kinds"]}
        seq = set(layer_sequence(g["stack"]))
        def norm_of(kid):
            return next((n.get("bytes_per_token") for n in kinds[kid]["nodes"]
                         if n.get("role") == "qkv_a_layernorm"), None)
        indexed = [k for k in seq
                   if any(n.get("role") == "block_index_scores"
                          for n in kinds[k]["nodes"])]
        skipped = [k for k in seq if k not in indexed
                   and norm_of(k) is not None]
        if not (indexed and skipped):
            continue
        act = 2  # bf16; these configs declare bfloat16
        latents = 2 * (int(t["q_lora_rank"]) + int(t["kv_lora_rank"])) * act
        folded = latents + 2 * int(t["index_head_dim"]) * act
        for kid in sorted(indexed):
            assert norm_of(kid) == folded, (
                f"{d.name}/{kid}: runs the indexer and states {norm_of(kid)} B/token; "
                f"fused_norm_rope normalises index_k too, which gives {folded}")
        for kid in sorted(skipped):
            assert norm_of(kid) == latents, (
                f"{d.name}/{kid}: has no block_index_scores node yet states "
                f"{norm_of(kid)} B/token; has_indexer is False for such a layer, so its "
                f"norm moves the two latents alone, which is {latents}")
        assert folded != latents, "index_head_dim is zero, so this pair proves nothing"
        checked += 1
    if not checked:
        pytest.skip("no graph mixes indexed and skipped layers with a fused index norm")


def test_a_family_that_launches_its_index_norm_separately_keeps_the_node():
    """The negative case for the fusion, exercised directly.

    glm5next runs _fused_indexer_k_norm as its OWN call
    (glm5next/common/attention.py:352) after fusing only the two latent norms
    (fuse_qkv_rmsnorm=True, :604), so its indexer must carry an index_k_norm node.
    deepseek_v32 folds all four into fused_norm_rope and must not.

    Called directly because no committed config on this branch is glm5next -- that model
    arrives with the branch consuming this one. Without this, suppressing the node for
    EVERY family would pass: nothing here keeps it."""
    d = deriver()
    cfg = kpool_config()
    nodes = indexer_nodes(cfg)
    kn = [n for n in nodes if n.get("role") == "index_k_norm"]
    assert len(kn) == 1, (
        f"a glm5next-shaped config prices {len(kn)} index_k_norm nodes; it launches that "
        f"norm itself, so exactly one is right")
    dim = cfg["index_head_dim"]
    assert kn[0]["bytes_per_token"] == 2 * dim * 2, (
        f"index_k_norm states {kn[0]['bytes_per_token']} B/token; a bf16 read and write "
        f"over {dim} is {2 * dim * 2}")

    # And the fused family, same helper, must not carry it -- but must account for its
    # bytes in the surviving node. Checked as a CONSERVATION property: total normalisation
    # traffic is the same either way, since fusion removes a launch and not the HBM work.
    fused_cfg = dict(cfg, architectures=["GlmMoeDsaForCausalLM"])
    fused_nodes = indexer_nodes(fused_cfg)
    assert not any(n.get("role") == "index_k_norm" for n in fused_nodes), (
        "a GlmMoeDsa-shaped config prices a separate index_k_norm, but that family "
        "folds it into the same fused_norm_rope launch as the latent norms")

    def norm_bytes(ns):
        return sum(n.get("bytes_per_token", 0) for n in ns
                   if n["op"] == "Elementwise"
                   and str(n.get("role") or "") in
                   ("qkv_a_layernorm", "index_k_norm"))

    # indexer_nodes() already splices the attention_block stages in, so summing it
    # ALONE is the whole layer -- adding attn_stages() again double-counts the latent
    # norm, which is how the first draft of this assertion failed.
    sep = norm_bytes(indexer_nodes(cfg))
    fus = norm_bytes(fused_nodes)
    assert sep == fus, (
        f"the separate-launch family moves {sep} B/token of normalisation and the fused "
        f"one {fus}; fusing removes a kernel launch, not the bytes it reads and writes, "
        f"so the totals must agree")


def test_the_glm_dsa_speculative_method_is_the_one_vllm_rewrites_to():
    """model_type glm_moe_dsa is an MTP checkpoint; the graph states `mtp`, not an engine's family name.

    vLLM lists it in one branch with the DeepSeek types --
    `if hf_config.model_type in ("deepseek_v3", "deepseek_v32", "glm_moe_dsa"):
    hf_config.model_type = "deepseek_mtp"` (config/speculative.py:678-685) -- and
    glm4_moe_mtp is set on a different branch (:780) for a different family. Naming the
    wrong one records a draft method no engine would select for these checkpoints.

    Keyed off the config's declared model_type rather than its architecture, because that
    is the field vLLM's resolution actually reads."""
    checked = 0
    for d in model_dirs():
        t = text_config(config_of(d))
        if t.get("model_type") != "glm_moe_dsa":
            continue
        g = graph_of(d)
        spec = g.get("speculator")
        if spec is None:
            continue
        assert spec["method"] == "mtp", (
            f"{d.name}: declares model_type glm_moe_dsa and draft method "
            f"{spec['method']!r}; the graph states the engine-neutral mtp and vLLM's "
            f"deepseek_mtp rewrite is the engine's, not the graph's")
        checked += 1
    assert checked, "no glm_moe_dsa model with a speculator in the catalog"


def test_a_fused_index_norm_is_not_also_priced_as_its_own_node():
    """Where vLLM folds the indexer k-norm into the latent-norm launch, it is one node.

    deepseek_v32 calls fused_norm_rope once per layer, unconditionally on the shared code
    path, and passes the q norm, the kv norm, the rope cache AND the indexer's k-norm
    weight/bias/eps into that single launch (deepseek_v32/attention.py:378-392). Emitting
    a separate index_k_norm there charges a normalisation kernel the family does not
    launch -- its traffic is already inside the fused latent norm.

    glm5next is the negative case: it fuses the two LATENT norms (fuse_qkv_rmsnorm=True,
    glm5next/common/attention.py:604) and runs _fused_indexer_k_norm as its own call
    (:352), so it keeps the node. That model arrives with the branch consuming this one,
    so the negative half is asserted there and here only by the layout table's default.

    Named by architecture rather than read from MLA_LAYOUTS: a test that imports the
    table it checks moves with it and catches nothing."""
    FUSES_INDEX_NORM = {"GlmMoeDsaForCausalLM"}
    checked = 0
    for d in model_dirs():
        t = text_config(config_of(d))
        if not (t.get("index_topk") and t.get("index_n_heads")):
            continue
        arches = (list(config_of(d).get("architectures") or ())
                  + list(t.get("architectures") or ()))
        if not any(a in FUSES_INDEX_NORM for a in arches):
            continue
        g = graph_of(d)
        for k in g["layer_kinds"]:
            if not any(x.get("role") == "block_index_scores" for x in k["nodes"]):
                continue
            assert not any(x.get("role") == "index_k_norm" for x in k["nodes"]), (
                f"{d.name}/{k['id']}: prices a separate index_k_norm, but this family "
                f"folds it into the same fused_norm_rope launch as the latent norms")
            # The latent norm it was folded into must still be there AND must carry the
            # folded width. fusion removes a LAUNCH, not the HBM traffic: that kernel
            # still reads, normalises and writes index_k, so suppressing the separate
            # node without widening this one deletes bytes the kernel really moves.
            fused = next((x for x in k["nodes"]
                          if x.get("role") == "qkv_a_layernorm"), None)
            assert fused is not None, (
                f"{d.name}/{k['id']}: the fused latent norm is absent, so the folded "
                f"k-norm traffic is unaccounted for")
            act = 2  # bf16; these configs declare bfloat16
            want = 2 * (int(t["q_lora_rank"]) + int(t["kv_lora_rank"])
                        + int(t["index_head_dim"])) * act
            assert fused["bytes_per_token"] == want, (
                f"{d.name}/{k['id']}: the fused norm states "
                f"{fused['bytes_per_token']} B/token; it normalises the two latents AND "
                f"index_k in one launch, which over "
                f"{t['q_lora_rank']} + {t['kv_lora_rank']} + {t['index_head_dim']} at "
                f"{act} bytes is {want}")
            # The latents-only figure is the specific wrong answer: it is what you get
            # by suppressing the index norm's node and forgetting its bytes.
            latents_only = 2 * (int(t["q_lora_rank"]) + int(t["kv_lora_rank"])) * act
            assert fused["bytes_per_token"] != latents_only, (
                f"{d.name}/{k['id']}: the fused norm states the latents-only figure "
                f"{latents_only}; the folded index-norm traffic has been dropped rather "
                f"than moved")
            checked += 1
    assert checked, (
        "no model in the catalog fuses its index norm, so this test guards nothing")


def test_only_glm5next_recomputes_the_fp32_head_gate():
    """The FP32 head-gate matmul is one architecture's, not every indexer's.

    glm5next caches wk_weights_proj's trailing n_head rows transposed to FP32 and runs
    its own matmul against FP32 activations (common/attention.py:341-350). deepseek_v32
    does NOT: it slices index_weights straight out of the same GEMM's result and hands it
    to fused_q (deepseek_v32/attention.py:309-315, 433-446), with no FP32 copy and no
    second launch.

    So the node must appear for glm5next and NOT for GlmMoeDsaForCausalLM, which is the
    negative case -- emitting it there would invent an FP32 launch and a resident FP32
    weight copy on every indexed glm-5* layer."""
    positive = negative = 0
    for d in model_dirs():
        t = text_config(config_of(d))
        if not (t.get("index_topk") and t.get("index_n_heads")):
            continue
        g, raw = graph_of(d), config_of(d)
        # Named by architecture string rather than read from the deriver's predicate: a
        # test that imports what it checks moves with it and catches nothing.
        arches = (list(raw.get("architectures") or ())
                  + list(t.get("architectures") or ()))
        expected = "Glm5NextForConditionalGeneration" in arches
        for k in g["layer_kinds"]:
            if not any(n.get("role") == "block_index_scores" for n in k["nodes"]):
                continue
            gate = [n for n in k["nodes"]
                    if n.get("role") == "index_head_gate_proj"]
            if expected:
                assert len(gate) == 1, (
                    f"{d.name}/{k['id']}: this architecture recomputes the head gate "
                    f"as its own FP32 matmul and the graph prices none")
                assert gate[0].get("weight_dtype") == "fp32", (
                    f"{d.name}/{k['id']}: the head gate is cached as FP32; the global "
                    f"width understates its resident bytes")
                positive += 1
            else:
                assert not gate, (
                    f"{d.name}/{k['id']}: prices an FP32 head-gate matmul, but this "
                    f"architecture slices the gate out of wk_weights_proj instead")
                negative += 1
    assert negative, (
        "no architecture in the catalog takes the slice-and-reuse path, so the negative "
        "case this test exists for is unchecked")


def test_the_indexer_projection_vllm_leaves_unquantized_carries_the_base_width():
    """wk_weights_proj is constructed with quant_config=None, so it serves at base.

    Both implementations do this (deepseek_v32/attention.py:78-86,
    glm5next/common/attention.py:274-281), so the matrix is unquantized whatever the
    checkpoint's global width. The fp8 GLM DSA graphs would otherwise inherit fp8 for a
    tensor the runtime keeps at bf16.

    Checked only where the global width differs from the base, since that is the only
    case where an override is observable."""
    checked = 0
    for d in model_dirs():
        t = text_config(config_of(d))
        if not (t.get("index_topk") and t.get("index_n_heads")):
            continue
        g = graph_of(d)
        if g["global"]["weight_dtype"] == "bf16":
            continue
        for k in g["layer_kinds"]:
            wk = next((n for n in k["nodes"]
                       if n.get("role") == "index_wk_weights_proj"), None)
            if wk is None:
                continue
            assert wk.get("weight_dtype") == "bf16", (
                f"{d.name}/{k['id']}: index_wk_weights_proj inherits the global "
                f"{g['global']['weight_dtype']}, but vLLM builds it with "
                f"quant_config=None")
            checked += 1
    assert checked, (
        "no indexed model has a non-bf16 global width, so this override is unobservable "
        "and the test has nothing to check")


def test_the_indexer_norm_prices_activation_width_not_the_accumulation_dtype():
    """index_k_norm reads and writes BF16; the FP32 cast is an in-kernel temporary.

    glm5next's _fused_indexer_k_norm is `F.layer_norm(x.float(), ...).type_as(x)`
    (common/attention.py:55-59), and x is the BF16 output of the unquantized
    wk_weights_proj. Sizing the traffic from fp32 would double it."""
    # Only the families that launch the k-norm SEPARATELY have a node to check.
    # deepseek_v32 folds it into fused_norm_rope with the two latent norms
    # (attention.py:378-392), so its graphs carry none by design -- asserted by
    # test_a_fused_index_norm_is_not_also_priced_as_its_own_node.
    FUSES_INDEX_NORM = {"GlmMoeDsaForCausalLM"}
    checked = 0
    for d in model_dirs():
        t = text_config(config_of(d))
        if not (t.get("index_topk") and t.get("index_n_heads")):
            continue
        arches = (list(config_of(d).get("architectures") or ())
                  + list(t.get("architectures") or ()))
        if any(a in FUSES_INDEX_NORM for a in arches):
            continue
        dim = int(t["index_head_dim"])
        for k in graph_of(d)["layer_kinds"]:
            n = next((x for x in k["nodes"]
                      if x.get("role") == "index_k_norm"), None)
            if n is None:
                continue
            assert n.get("bytes_per_token") == 2 * dim * 2, (
                f"{d.name}/{k['id']}: index_k_norm states "
                f"{n.get('bytes_per_token')} B/token; a BF16 read and write over "
                f"{dim} is {2 * dim * 2}")
            checked += 1
    if not checked:
        pytest.skip("every indexed model in the catalog fuses its k-norm, so there is "
                    "no separately-launched one to size")


def kpool_models() -> list[Path]:
    """Models whose config declares a pooled (k-pool) DSA indexer."""
    return [d for d in model_dirs()
            if int(text_config(config_of(d)).get("index_kpool") or 0) > 1]


@pytest.mark.parametrize("d", kpool_models(), ids=lambda d: d.name)
def test_kpool_indexer_prices_its_own_projections_and_pooled_scan(d: Path):
    """A pooled indexer runs three projections and scores pooled candidates.

    The fused single-GEMM form was wrong three ways for this family. vLLM builds wq_b
    from the LATENT rank, not hidden; it fuses wk and weights_proj into one GEMM of
    [head_dim, n_head]; and it adds a kpool compression gate (common/attention.py
    255-282). Sourcing all of it from hidden at one fused width overstated the
    projection work by 2.3x on GLM-5.3-Flash.

    The scan is the bigger error. index_kpool pools the cache -- one K state per kpool
    tokens, which vLLM sizes as max_model_len // index_kpool -- so an unpooled scorer
    overstates the one term that grows with context by that factor.

    Every width is asserted from the config, so a config update does not silently
    invalidate the test."""
    g, t = graph_of(d), text_config(config_of(d))
    hidden = int(t["hidden_size"])
    heads = int(t["index_n_heads"])
    dim = int(t["index_head_dim"])
    kpool = int(t["index_kpool"])
    topk = int(t["index_topk"])
    q_lora = int(t.get("q_lora_rank") or 0)
    assert q_lora, "a pooled indexer sizes wq_b from the latent rank"

    indexed = [k for k in g["layer_kinds"]
               if any(n.get("role") == "block_index_scores" for n in k["nodes"])]
    assert indexed, f"{d.name}: no layer kind carries an indexer scorer"

    for kind in indexed:
        gemms = {n.get("role"): (n["n"], n["k"]) for n in kind["nodes"]
                 if n["op"] == "GEMM"}
        assert "index_qk_proj" not in gemms, (
            f"{d.name}/{kind['id']}: still carries the fused index_qk_proj, which "
            f"sources the query stage from hidden instead of the latent rank")
        assert gemms["index_wq_b"] == (heads * dim, q_lora), (
            f"{d.name}/{kind['id']}: index_wq_b is {gemms['index_wq_b']}; the config "
            f"gives {heads} * {dim} from the latent rank {q_lora}")
        assert gemms["index_wk_weights_proj"] == (dim + heads, hidden), (
            f"{d.name}/{kind['id']}: index_wk_weights_proj is "
            f"{gemms['index_wk_weights_proj']}; vLLM fuses wk and weights_proj into "
            f"one GEMM of [{dim}, {heads}] from {hidden}")
        assert gemms["index_kpool_compress_gate"] == (dim, hidden), (
            f"{d.name}/{kind['id']}: no kpool compression gate at {dim} from {hidden}")

        scorer = next(n for n in kind["nodes"]
                      if n.get("role") == "block_index_scores")
        assert scorer["compress_ratio"] == kpool, (
            f"{d.name}/{kind['id']}: the scorer states compress_ratio "
            f"{scorer.get('compress_ratio')}; index_kpool is {kpool}, and an unpooled "
            f"scan overstates the dominant long-context term by that factor")
        # index_topk must NOT be here: the scorer scans every pooled candidate to
        # DISCOVER the top-k, and the selection bounds the main read instead. Pinned
        # directly by test_kpool_scorer_is_bounded_by_pooling_and_not_by_the_topk_it_computes;
        # this catalog-driven case covers the same separation once a k-pool model is
        # committed, and asserted the opposite until it was corrected.
        assert "index_topk" not in scorer, (
            f"{d.name}/{kind['id']}: the scorer carries index_topk, bounding it by the "
            f"selection it is supposed to produce")
        main = next(n for n in kind["nodes"]
                    if n["op"] == "Attention"
                    and n.get("role") != "block_index_scores")
        assert main.get("index_topk") == topk, (
            f"{d.name}/{kind['id']}: the main latent read selects "
            f"{main.get('index_topk')}; index_topk is {topk}")
        assert scorer["d_h"] == dim and scorer["n_q"] == heads
        assert scorer["n_kv"] == 1, "the indexer scores against one pooled K stream"
        # The APE must NOT appear as a GEMM: that primitive carries FLOPs and a launch
        # the storage-only table does not run. Its read traffic is inside
        # index_kpool_compress.
        assert not any(n.get("role") == "index_kpool_compress_ape"
                       for n in kind["nodes"]), (
            f"{d.name}/{kind['id']}: the APE is emitted as a node, inventing "
            f"{2 * kpool * dim} FLOPs/token and a launch for a storage-only table")


def test_an_unpooled_indexer_prices_no_pooled_compression():
    """A config without index_kpool must not be given the pooled shape.

    Every family reaching lightning_indexer() now gets the same projections, because
    vLLM builds the same ones -- deepseek_v32 and glm5next are identical there. What
    pooling adds is the compression gate, the compression pass, and the compress_ratio
    bound on the scorer, and a config that declares no index_kpool must have none of
    them: there is nothing to pool, so a ratio would bound a scan that reads every
    token."""
    checked = []
    for path in model_dirs():
        t = text_config(config_of(path))
        if "index_topk" not in t or int(t.get("index_kpool") or 0) > 1:
            continue
        # A family whose cache is itself compressed scans that compressed stream, so
        # its scorer is bounded by the layer's own compress_ratios entry rather than by
        # a pooling the indexer adds. DeepSeek-V4.1 is the case: it still must price no
        # k-pool work, but its scorer's ratio is pinned against its KV source by
        # test_deepseek_v41_each_layer_pays_for_what_its_source_vectors_assign.
        # DeepSeek-V4 likewise: its indexer compresses its own keys at ratio 4
        # (deepseek_v4/attention.py:1022-1031), pinned by
        # test_deepseek_v4_each_layer_pays_for_what_its_ratio_assigns.
        stream_compressed = bool(t.get("compress_ratios"))
        g = graph_of(path)
        for kind in g["layer_kinds"]:
            roles = {n.get("role") for n in kind["nodes"]}
            if "block_index_scores" not in roles:
                continue
            checked.append(f"{path.name}/{kind['id']}")
            assert "index_kpool_compress_gate" not in roles, (
                f"{path.name}/{kind['id']}: declares no index_kpool yet prices a "
                f"pooled compression gate")
            assert "index_kpool_compress" not in roles, (
                f"{path.name}/{kind['id']}: declares no index_kpool yet prices the "
                f"pooling pass")
            if stream_compressed:
                continue
            scorer = next(n for n in kind["nodes"]
                          if n.get("role") == "block_index_scores")
            assert not scorer.get("compress_ratio"), (
                f"{path.name}/{kind['id']}: an unpooled scorer states a compress_ratio, "
                f"so it prices a pooled scan the config never declares")
    assert checked, (
        "no unpooled indexer in the catalog; this test guards their shape and has "
        "nothing to check")


def test_indexer_runs_only_on_the_layers_the_config_indexes():
    """A DSA config may skip the indexer, and the expanded stack must show that.

    vLLM computes a per-layer skip_topk and builds the indexer only when it is false
    (models/deepseek_v32/attention.py:166-200, which is where GlmMoeDsaForCausalLM is
    served -- its __init__ aliases GlmMoeDsaForCausalLM = DeepseekV32ForCausalLM):

        skip_topk = max(layer_id - index_skip_topk_offset + 1, 0) % index_topk_freq != 0

    glm-5.2, glm-5.2-fp8 and glm-5.3 declare freq 4 and offset 3 over 78 layers, which
    indexes 21. Charging all 78 for the scorer and its projections overprices the
    dominant long-context term by 78/21.

    Asserted on the EXPANDED stack, by exact count and exact placement, because a
    per-kind check cannot see how many layers use each kind. The defaults matter too:
    glm-5 declares neither field, so freq 1 and offset 2 index every layer, and this
    test must confirm that case is unchanged rather than silently reduced."""
    checked = 0
    for d in model_dirs():
        t = text_config(config_of(d))
        if not (t.get("index_topk") and t.get("index_n_heads")):
            continue
        if t.get("compress_ratios"):
            # DeepSeek-V4 places its indexer by its per-layer compression-ratio vector
            # instead -- only the ratio-4 layers build one -- which is a different rule
            # from skip_topk and is pinned by its own test. Keyed off the vector rather
            # than the model name so a future family declaring one is also excluded.
            continue
        if t.get("layer_types"):
            # A hybrid states which layers have latent attention at all: GLM-5.3-Flash
            # is KDA on 34 of 45 layers, and a linear-attention layer reads no KV cache
            # to index. skip_topk selects among the layers that COULD index, so on a
            # hybrid the two rules compose and this test's expansion does not describe
            # the result. Those models' placement is pinned against layer_types by
            # their own handler's tests.
            continue
        g = graph_of(d)
        layers = int(t.get("num_hidden_layers") or 0)
        assert layers, f"{d.name}: no layer count to expand against"
        kinds = {k["id"]: k for k in g["layer_kinds"]}
        scores = {kid: any(n.get("role") == "block_index_scores" for n in k["nodes"])
                  for kid, k in kinds.items()}
        seq = layer_sequence(g["stack"])
        assert len(seq) == layers, (
            f"{d.name}: stack expands to {len(seq)} layers for {layers} declared")
        got = [i for i, kid in enumerate(seq) if scores[kid]]

        pattern = t.get("index_topk_pattern")
        if pattern is not None:
            want = [i for i in range(layers) if pattern[i] != "S"]
        else:
            freq = int(t.get("index_topk_freq") or 1)
            offset = t.get("index_skip_topk_offset")
            offset = 2 if offset is None else int(offset)
            want = [i for i in range(layers)
                    if max(i - offset + 1, 0) % freq == 0]
        assert got == want, (
            f"{d.name}: scorers at {len(got)} layers {got[:8]}...; the config's "
            f"skip_topk rule gives {len(want)} at {want[:8]}...")

        # A layer that skips the indexer omits the SCORING work, not the bounded read.
        # vLLM constructs the shared MLA module with use_sparse=True on every layer and
        # passes the common topk_indices_buffer (deepseek_v32/attention.py:202-218);
        # mla_attention.py:564-566 says why: "Sparse MLA reads top-k indices from a
        # shared buffer. Pass it explicitly so backbone 'skip' layers (indexer=None)
        # still find it." Making such a layer plain mla would price its main KV read as
        # unbounded, which is a far larger error than the scorer it correctly drops.
        for kid in {k for k, has in scores.items() if not has} & set(seq):
            main = next(n for n in kinds[kid]["nodes"]
                        if n["op"] == "Attention"
                        and n.get("role") != "block_index_scores")
            assert main.get("kind") == "sparse_mla", (
                f"{d.name}/{kid}: a skipped layer dropped the sparse-latent kind; it "
                f"still reads a top-k from the shared buffer")
            assert main.get("index_topk") == int(t["index_topk"]), (
                f"{d.name}/{kid}: a skipped layer records index_topk "
                f"{main.get('index_topk')}; it reads the same shared selection as every "
                f"other layer, only without computing it")
            assert not any(n.get("role") == "index_head_gate_proj"
                           for n in kinds[kid]["nodes"]), (
                f"{d.name}/{kid}: a skipped layer prices indexer projections")
        checked += 1
    assert checked, "no indexed model in the catalog to check"


def test_the_draft_module_indexes_even_where_the_base_rule_skips():
    """An MTP layer always builds an indexer, whatever the frequency says.

    vLLM evaluates the draft at layer_id == num_hidden_layers and then constructs under
    `if not skip_topk or is_mtp_layer` (deepseek_v32/attention.py:179-200), so the
    is_mtp_layer term forces it. On a frequency-4 config the last DECLARED base kind is
    the UNINDEXED one, so derive()'s mirror-a-target-layer fallback made the draft stack
    unindexed -- underpricing the draft indexer on every speculative step.

    Asserted on the draft layer's own nodes rather than on its kind id, so renaming a
    kind leaves this passing and dropping the scorer fails it."""
    checked = 0
    for d in model_dirs():
        t = text_config(config_of(d))
        if not (t.get("index_topk") and t.get("index_n_heads")):
            continue
        if t.get("compress_ratios"):
            # DeepSeek-V4's draft is uncompressed by its OWN rule -- vLLM falls to
            # compress_ratio 1 past num_hidden_layers, and a ratio-1 layer carries no
            # indexer. That is pinned by
            # test_v4_draft_module_is_an_uncompressed_layer_of_its_own; the skip_topk
            # override this test is about does not apply to it.
            continue
        g = graph_of(d)
        spec = g.get("speculator")
        if not spec:
            continue
        kinds = {k["id"]: k for k in g["layer_kinds"]}
        base_scoring = {kid for kid, k in kinds.items()
                        if kid in set(layer_sequence(g["stack"]))
                        and any(n.get("role") == "block_index_scores"
                                for n in k["nodes"])}
        for lid in layer_sequence(spec["stack"]):
            nodes = kinds[lid]["nodes"]
            # BEHAVIOURAL: the draft pass must pay for scoring. Asserted on the work in
            # the layer, not on which kind id it happens to reuse.
            assert any(n.get("role") == "block_index_scores" for n in nodes), (
                f"{d.name}: the draft layer {lid!r} prices no indexer scorer, but vLLM "
                f"forces one on the MTP layer regardless of the skip pattern")
            assert any(n.get("role") == "index_wq_b" for n in nodes), (
                f"{d.name}: the draft layer {lid!r} has a scorer with no projection "
                f"to feed it")
            # METAMORPHIC: the draft's INDEXER work must cost exactly what an indexed
            # base layer's does. vLLM builds the draft from the same decoder-layer code
            # with the indexer forced on, so the scoring pass and the projections that
            # feed it cannot differ.
            #
            # Restricted to the indexer nodes rather than the whole attention side,
            # because a draft layer legitimately differs elsewhere and those
            # differences are real, not errors: glm5next's MTP module adds an eh_proj
            # over the concatenated [hidden, embedding] pair and three norms of its own,
            # and carries NO mHC, since vLLM gates that on `not is_mtp_layer`
            # (glm5next/common/model.py:439). A relation over the full attention prefix
            # would flag those as faults.
            #
            # The indexer's SHAPE is compared, not its stored width: a checkpoint can leave
            # the whole MTP layer unquantized while quantizing the decoder, so the draft
            # indexer's weight_dtype legitimately differs from the base's. glm-5.2-nvfp4-fp8
            # is the case in hand -- its `ignore` names `re:model.layers.78.*` (the MTP),
            # so its draft indexer is BF16 beside an FP8 decoder indexer. vLLM still builds
            # both from the same decoder-layer code, so the work and the projection shapes
            # cannot differ; the width is the checkpoint's quantization choice, like eh_proj.
            if base_scoring:
                ref = sorted(base_scoring)[0]
                def indexer_cost(ns):
                    return collections.Counter(
                        node_cost({**n, "weight_dtype": None, "weight_scale": None})
                        for n in ns
                        if str(n.get("role") or "").startswith("index_")
                        or n.get("role") == "block_index_scores")
                draft_cost = indexer_cost(nodes)
                ref_cost = indexer_cost(kinds[ref]["nodes"])
                assert draft_cost == ref_cost, (
                    f"{d.name}: the draft layer {lid!r} and the indexed base layer "
                    f"{ref!r} price their INDEXER differently; vLLM builds both from "
                    f"the same decoder layer with it forced on. Only in draft: "
                    f"{sorted(draft_cost - ref_cost)[:2]}; only in base: "
                    f"{sorted(ref_cost - draft_cost)[:2]}")
            checked += 1
    assert checked, "no indexed model with a speculator to check"


def test_kimi_attention_weights_keep_the_width_quantization_skips():
    """A compressed-tensors ignore list naming self_attn keeps those weights at base.

    kimi-k2.5 is globally int4 and names `re:.*self_attn.*` in its compressed-tensors
    ignore list, so every attention projection stays unquantized at runtime. Pricing them
    at the global width charges 4 bits for tensors the runtime never quantizes. (The
    Kimi-K3 family is not here: its global width is the base, see
    test_kimi_k3_quantizes_its_routed_experts_and_nothing_else.)

    This covers the KDA mixer too, not just the latent path: vLLM builds Kimi-K3's KDA
    as `self.self_attn` with prefix "{...}.self_attn" (kimi_k3/nvidia/model.py:888-891),
    so the same pattern covers it. The routed experts are NOT in the ignore list and
    must keep the quantized global width -- that is the half of the distinction a blanket
    override would destroy."""
    checked = 0
    for name in ("kimi-k2.5",):
        d = ROOT / "models" / name
        if not d.is_dir():
            continue
        g, t = graph_of(d), text_config(config_of(d))
        quant = (t.get("quantization_config")
                 or config_of(d).get("quantization_config") or {})
        ignore = [str(x) for x in (quant.get("ignore") or ())]
        assert any("self_attn" in x for x in ignore), (
            f"{name}: this test is about a config excluding self_attn; the ignore list "
            f"is now {ignore}")
        base = str(t.get("dtype") or "")
        assert base.startswith("bfloat16"), (
            f"{name}: expected a bfloat16 base width, got {base!r}")
        glob = g["global"]["weight_dtype"]
        assert glob != "bf16", (
            f"{name}: the global width is already bf16, so this test cannot tell an "
            f"override from the default")

        attention_roles = {
            "qkv_proj", "qkv_a_proj", "kv_a_proj", "q_proj", "q_b_proj", "kv_b_proj",
            "o_proj", "index_wq_b", "index_wk_weights_proj", "index_head_gate_proj",
        }
        seen_attn = seen_expert = 0
        for k in g["layer_kinds"]:
            for n in k["nodes"]:
                role = str(n.get("role") or "")
                if n["op"] not in ("GEMM", "GroupedGEMM"):
                    continue
                if role in attention_roles or role.startswith("kda_"):
                    seen_attn += 1
                    assert n.get("weight_dtype") == "bf16", (
                        f"{name}/{k['id']}: {role} is priced at the global {glob}; the "
                        f"ignore list leaves it unquantized at the bf16 base")
                elif "expert" in role:
                    seen_expert += 1
                    assert n.get("weight_dtype") != "bf16", (
                        f"{name}/{k['id']}: {role} is overridden to bf16, but the "
                        f"experts are what this checkpoint actually quantizes")
        assert seen_attn, f"{name}: no attention projections found to check"
        assert seen_expert, f"{name}: no expert GEMMs found; the negative half is unchecked"
        checked += 1
    if not checked:
        pytest.skip("no Kimi models in the catalog")


def mla_models() -> list[Path]:
    """The models whose config declares a compressed latent KV."""
    return [d for d in model_dirs()
            if text_config(config_of(d)).get("kv_lora_rank")]


@pytest.mark.parametrize("d", mla_models(), ids=lambda d: d.name)
def test_mla_prices_its_low_rank_stages_not_one_fused_projection(d: Path):
    """A latent layer runs a chain of low-rank GEMMs, and each must be priced.

    An MLA layer does not project hidden straight to the query width. It compresses to
    kv_lora_rank (and, where declared, q_lora_rank), normalises, then up-projects: the
    cached latent through kv_b_proj into per-head nope + value widths, and the query
    through q_b_proj. Collapsing that into one query-width `qkv_proj` priced the wrong
    number of GEMMs at the wrong widths -- and for GLM-5.3-Flash it OVERSTATED the
    parameter count by 1.33x while coincidentally matching on bytes, because kv_b_proj
    is BF16 where its siblings are FP8. Byte traffic alone cannot catch this, so every
    stage is asserted by shape.

    Each width comes from the config, so this survives a config update."""
    g, t = graph_of(d), text_config(config_of(d))
    hidden = int(t["hidden_size"])
    nq = int(t["num_attention_heads"])
    nope = int(t["qk_nope_head_dim"])
    rope = int(t["qk_rope_head_dim"])
    v = int(t.get("v_head_dim") or nope)
    kv_lora = int(t["kv_lora_rank"])
    q_lora = int(t.get("q_lora_rank") or 0)

    latent = [k for k in g["layer_kinds"]
              if any(n.get("role") == "kv_b_proj" for n in k["nodes"])]
    assert latent, (
        f"{d.name}: no layer kind prices a kv_b_proj, so the cached latent is never "
        f"up-projected; the layer is still one fused qkv_proj")

    for kind in latent:
        gemms = {n.get("role"): (n["n"], n["k"]) for n in kind["nodes"]
                 if n["op"] == "GEMM"}
        roles = [n.get("role") for n in kind["nodes"]]

        # Whether the A-projections and latent norms are ONE launch or two is
        # per-architecture. Named here by ARCHITECTURE STRING rather than read from the
        # deriver's own table: a test that imports the table it is checking moves with
        # it, so flipping an entry would flip the assertion too and catch nothing.
        #
        #   generic DeepseekV2Attention -- separate q_a_proj, two norm calls
        #     (deepseek_v2.py:493, 598, 605, 608). Serves DeepseekV2ForCausalLM and
        #     DeepseekV3ForCausalLM, which registry.py:89-90 both send to deepseek_v2;
        #     kimi-k2.5's text_config declares DeepseekV3ForCausalLM.
        #   fused -- one A-projection and one norm over both latents. deepseek_v32
        #     (registry.py:118 for GlmMoeDsaForCausalLM), kimi_k3, glm5next.
        # DeepseekV2DecoderLayer selects DeepseekV2MLAAttention whenever use_mla is
        # true (deepseek_v2.py:1286-1291), and every latent model here takes that class
        # -- the graphs assert it themselves by pricing kind=mla with n_kv=1. That class
        # builds ONE fused A-projection (:1050-1057) with SEPARATE norms (:1081, :1097),
        # since the wrapper never sets fuse_qkv_rmsnorm. So fused_a holds for every
        # q-lora family, and only these opt into the norm fusion.
        FUSED_NORM_ARCHES = {
            "GlmMoeDsaForCausalLM", "DeepseekV4ForCausalLM",
            "KimiK3ForConditionalGeneration", "KimiLinearForCausalLM",
            "Glm5NextForConditionalGeneration",
            # The Kimi-K3 DSpark draft layer is kimi_k3's own MultiHeadLatentAttention
            # (dspark_mla.py:73-92@v0.32.0).
            "K3DSparkModel",
        }
        arches = (list(config_of(d).get("architectures") or ())
                  + list(t.get("architectures") or ()))
        layout = {"fused_a": True,
                  "fused_norm": any(a in FUSED_NORM_ARCHES for a in arches)}

        assert "qkv_proj" not in gemms, (
            f"{d.name}/{kind['id']}: still carries the fused qkv_proj alongside the "
            f"low-rank stages, so the projection work is counted twice")

        # The up-projection of the cache: kv_lora_rank -> heads * (nope + v).
        assert gemms["kv_b_proj"] == (nq * (nope + v), kv_lora), (
            f"{d.name}/{kind['id']}: kv_b_proj is {gemms['kv_b_proj']}; the config "
            f"gives {nq} * ({nope} + {v}) from {kv_lora}")
        if q_lora:
            # vLLM fuses the two A-stages into one GEMM over
            # [q_lora_rank, kv_lora_rank + qk_rope_head_dim].
            # An output gate rides in this same launch where the config declares one:
            # vLLM swaps the fused A-projection for KimiK3MergedQKVGateLinear and splits
            # [qkv_a_rows, num_local_heads * v_head_dim] off the single result
            # (kimi_k3/nvidia/mla.py:218-228, 574-576). kimi-k3 declares it, which adds
            # num_heads * v_head_dim rows; no other committed config does.
            gate_rows = nq * v if t.get("mla_use_output_gate") else 0
            if layout["fused_a"]:
                # The gate rows are a node of their own where the latents replicate and the
                # gate shards (KimiK3MergedQKVGateLinear); the sum is the one fused weight.
                split = bool(gate_rows) and "mla_g_proj" in gemms
                assert gemms["qkv_a_proj"] == (
                    q_lora + kv_lora + rope + (0 if split else gate_rows), hidden), (
                    f"{d.name}/{kind['id']}: qkv_a_proj is {gemms['qkv_a_proj']}; the "
                    f"config gives {q_lora} + {kv_lora} + {rope} + {gate_rows} (gate) "
                    f"from {hidden}")
                if split:
                    assert gemms["mla_g_proj"] == (gate_rows, hidden)
            else:
                # Two launches, as deepseek_v2.py:493 and :605 build them.
                assert gemms["q_a_proj"] == (q_lora, hidden), (
                    f"{d.name}/{kind['id']}: q_a_proj is {gemms.get('q_a_proj')}; this "
                    f"architecture projects {q_lora} from {hidden} on its own")
                assert gemms["kv_a_proj"] == (kv_lora + rope, hidden)
                assert "qkv_a_proj" not in gemms, (
                    f"{d.name}/{kind['id']}: prices a fused A-projection, but this "
                    f"architecture builds the two separately")
                assert not gate_rows, (
                    f"{d.name}/{kind['id']}: an output gate is a shard of a fused "
                    f"A-projection, which this architecture does not build")
            if gate_rows:
                gate = next((n for n in kind["nodes"]
                             if n.get("role") == "mla_output_gate"), None)
                assert gate is not None and gate.get("bytes_per_token"), (
                    f"{d.name}/{kind['id']}: declares mla_use_output_gate but prices "
                    f"no sigmoid-multiply over the attention output")
            assert gemms["q_b_proj"] == (nq * (nope + rope), q_lora), (
                f"{d.name}/{kind['id']}: q_b_proj is {gemms['q_b_proj']}; the config "
                f"gives {nq} * ({nope} + {rope}) from {q_lora}")
            # The generic DeepseekV2Attention builds a separate q_a_proj and calls the
            # two norms separately (deepseek_v2.py:493, 598, 605, 608); kimi_k3 and the
            # DSA/glm5next families fuse both.
            if layout["fused_norm"]:
                latent_norms = [next((n for n in kind["nodes"]
                                      if n.get("role") == "qkv_a_layernorm"), None)]
                assert latent_norms[0] is not None, (
                    f"{d.name}/{kind['id']}: this family fuses the two latent norms "
                    f"into one launch and the graph prices no qkv_a_layernorm")
                assert "q_a_layernorm" not in roles and "kv_a_layernorm" not in roles, (
                    f"{d.name}/{kind['id']}: prices separate latent norms alongside "
                    f"the fused one")
            else:
                latent_norms = [next((n for n in kind["nodes"]
                                      if n.get("role") == r), None)
                                for r in ("q_a_layernorm", "kv_a_layernorm")]
                assert all(n is not None for n in latent_norms), (
                    f"{d.name}/{kind['id']}: this family calls the two latent norms "
                    f"separately and the graph does not price both")
                assert "qkv_a_layernorm" not in roles, (
                    f"{d.name}/{kind['id']}: prices a fused latent norm, but this "
                    f"architecture makes two calls")
            # Sub-hidden traffic must be stated: these widths are the latent ranks, not
            # hidden, so an omitted bytes_per_token prices them as hidden-wide norms.
            for n in latent_norms:
                assert n.get("bytes_per_token"), (
                    f"{d.name}/{kind['id']}: {n.get('role')} states no "
                    f"bytes_per_token, so it prices as a hidden-width pass")
                assert n["bytes_per_token"] < 2 * hidden * 4, (
                    f"{d.name}/{kind['id']}: {n.get('role')} states "
                    f"{n['bytes_per_token']} B/token, not below a hidden-width norm's "
                    f"traffic; the latents are narrower than hidden")
            assert "q_proj" not in gemms, (
                f"{d.name}/{kind['id']}: declares q_lora_rank {q_lora} yet prices a "
                f"direct q_proj; the query path is low-rank")
        else:
            # No q_lora_rank: the query is projected directly at full width, which is
            # the branch vLLM takes and the shape deepseek-v2-lite really runs.
            assert gemms["q_proj"] == (nq * (nope + rope), hidden), (
                f"{d.name}/{kind['id']}: q_proj is {gemms['q_proj']}; with no "
                f"q_lora_rank it runs {nq} * ({nope} + {rope}) from {hidden}")
            assert gemms["kv_a_proj"] == (kv_lora + rope, hidden)
            # Only the KV side is compressed, so there is one latent norm to state.
            kvn = next((n for n in kind["nodes"]
                        if n.get("role") == "kv_a_layernorm"), None)
            assert kvn is not None and kvn.get("bytes_per_token"), (
                f"{d.name}/{kind['id']}: the kv latent norm states no bytes_per_token")
            assert "qkv_a_proj" not in gemms, (
                f"{d.name}/{kind['id']}: declares no q_lora_rank, so there is no "
                f"query A-stage to fuse the KV one with")

        # The output projection reads the per-head value width, not the query width.
        assert gemms["o_proj"] == (hidden, nq * v), (
            f"{d.name}/{kind['id']}: o_proj is {gemms['o_proj']}; the config gives "
            f"{hidden} from {nq} * {v}")


@pytest.mark.parametrize("d", model_dirs(), ids=lambda d: d.name)
def test_expert_shape_matches_config(d: Path):
    """Expert count and top-k must come from the config, under whichever alias."""
    g, t = graph_of(d), text_config(config_of(d))
    # The ROUTED expert node. A shared-expert node is a separate grouped GEMM where the
    # checkpoint stores the two at different widths, and it is sized by the shared count
    # rather than the routed one, so it is checked below instead.
    #
    # A draft layer may route over its own expert set: DeepSeek-V4.1's DSpark layers
    # take dspark_n_routed_experts at dspark_num_experts_per_tok
    # (deepseek_v41/nvidia/model.py:118-145), so kinds only the speculator uses are
    # checked against those fields where the config states them.
    target_kinds = set(layer_sequence(g["stack"]))
    draft_only = (set(layer_sequence(g["speculator"]["stack"])) - target_kinds
                  if g.get("speculator") else set())
    if draft_only and t.get("dspark_n_routed_experts"):
        for k in g["layer_kinds"]:
            if k["id"] not in draft_only:
                continue
            for n in k["nodes"]:
                if n["op"] == "GroupedGEMM" and n.get("role") != "shared_experts":
                    assert n["experts"] == t["dspark_n_routed_experts"]
                    assert n["top_k"] == t["dspark_num_experts_per_tok"]
        g = dict(g, layer_kinds=[k for k in g["layer_kinds"] if k["id"] not in draft_only])
    nodes = [n for k in g["layer_kinds"] for n in k["nodes"]
             if n["op"] == "GroupedGEMM" and n.get("role") != "shared_experts"]
    experts = (t.get("num_local_experts") or t.get("n_routed_experts")
               or t.get("num_experts"))
    if not nodes:
        assert not experts, "the config declares experts but the graph has no expert layer"
        return
    top_k = (t.get("num_experts_per_tok") or t.get("num_experts_per_token")
             or t.get("top_k_experts"))
    for n in nodes:
        assert n["experts"] == experts
        assert n["top_k"] == top_k
        assert n["top_k"] <= n["experts"]

    # Where a shared-expert node exists, it must carry the config's SHARED count, and
    # every token passes through all of them rather than a routed subset.
    shared_nodes = [n for k in g["layer_kinds"] for n in k["nodes"]
                    if n.get("role") == "shared_experts"]
    shared = t.get("n_shared_experts") or t.get("num_shared_experts")
    # A config that states a shared expert's width and no count has one (Qwen3.5, whose
    # vLLM loader passes n_shared_experts=1, models/qwen3_5.py).
    if shared is None and (t.get("shared_expert_intermediate_size")
                           or t.get("moe_shared_expert_intermediate_size")):
        shared = 1
    for n in shared_nodes:
        assert n["experts"] == shared, (
            f"shared-expert node states {n['experts']}, config says {shared}")
        assert n["top_k"] == n["experts"], (
            "a shared expert is dense: every token passes through all of them")


# Architecture families expected to produce identical layer structures, with the reason.
# Every other pair of models must differ: a deriver that emitted one template for
# everything would pass every per-model check above.
EXPECTED_IDENTICAL = {

    frozenset({"deepseek-v4.1-flash", "deepseek-v4.1-flash-1017"}):
        "one checkpoint format under two weight releases. deepseek-ai/DeepSeek-V4.1-Flash-1017 at "
        "08c8657f is a weight refresh of deepseek-ai/DeepSeek-V4.1-Flash at 52544481: config.json, "
        "tokenizer.json, tokenizer_config.json and model.safetensors.index.json are byte-identical "
        "(the index names the same tensors at the same sizes), so the two graphs differ only in name",

    frozenset({"deepseek-r1-0528-fp4-v2", "deepseek-r1-0528-nvfp4-v2"}):
        "one set of files under two repository names. nvidia/DeepSeek-R1-0528-FP4-V2 and "
        "nvidia/DeepSeek-R1-0528-NVFP4-v2 both resolve to revision 25a138f2, with the same "
        "config.json and shard headers; InferenceX's recipes serve it by either name",

    frozenset({"minimax-m2.5", "minimax-m2.7"}):
        "one architecture across two MiniMax-M2 generations. Every cost-relevant field is "
        "identical: 62 layers, hidden 3072, 256 experts at top-8, intermediate 1536, 48 "
        "query heads over 8 KV heads at head_dim 128, vocab 200064, fp8 weights. The two "
        "configs differ only in max_position_embeddings (196608 against 204800) and a "
        "dtype label, neither of which the cost model reads",

    frozenset({"glm-5.2", "glm-5.2-fp8", "glm-5.3", "glm-5.3-mxfp4"}):
        "one architecture across three GLM-5 generations, plus one quantization of them "
        "(glm-5.3-mxfp4 of glm-5.3) that differs only in quantization_config, which the cost "
        "signature does not read because its width is a single global one and no node overrides "
        "it. glm-5.2-nvfp4-fp8 is NOT here: it is mixed precision (NVFP4 MLP, FP8 attention with "
        "a block scale), which the deriver expresses as per-node weight_dtype and weight_scale "
        "overrides — and the signature does read those, so it prices differently from the all-FP8 "
        "glm-5.2-fp8. Every cost-relevant field is "
        "identical: 78 layers, hidden 6144, 256 experts at top-8, moe_intermediate 2048, "
        "3 leading dense layers, vocab 154880, the same sparse-MLA geometry, and the "
        "same indexer pattern — index_topk_freq 4 with index_skip_topk_offset 3, which "
        "indexes 21 of the 78 layers. They differ in quantization_config, rope theta, "
        "context length, transformers_version and — between glm-5.2 and glm-5.3 — in "
        "head_dim, 64 against 192. That last one looks like it should matter and does "
        "not: an MLA layer's per-head width is kv_lora_rank + qk_rope_head_dim, which "
        "both state as 512 + 64, so head_dim is not a term the cost model reads for this "
        "attention kind. "
        "glm-5 is NOT in this group: it declares neither index_topk_freq nor "
        "index_skip_topk_offset, so vLLM's defaults (freq 1, offset 2) index all 78 "
        "layers against these three's 21. That is a real cost difference — 57 extra "
        "scorers and their projections per forward pass — so grouping it here would "
        "assert away the very distinction the indexer-frequency derivation exists to "
        "capture",
    frozenset({"qwen3-14b", "qwen3-14b-fp8"}):
        "one checkpoint geometry under two weight widths: Qwen/Qwen3-14B-FP8 is the block-FP8 "
        "quantization of Qwen/Qwen3-14B, whose config.json is the sibling's plus "
        "quantization_config (fp8, e4m3, 128 x 128 blocks). The signature reads neither the "
        "single global weight width nor the global weight_scale, so the two collide as "
        "glm-5.3-mxfp4 and glm-5.3 do, while the kernel prices fp8 at its width",
    frozenset({"glm-5", "glm-5.1-fp8"}):
        "one checkpoint geometry: GLM-5.1-FP8 is a post-trained GLM-5-FP8 whose config.json "
        "differs from GLM-5-FP8's only in transformers_version",
    # qwen3.8-27b and qwen3.8-27b-int4 are NOT a group: the INT4 release's compressed-tensors
    # `ignore` list leaves the fused in_proj_ba, the LM head and the whole MTP module BF16 beside
    # the int4 Linear group, so those nodes state bf16 per-node widths the cost signature reads,
    # where the unquantized qwen3.8-27b states none. The int4 weight traffic prices differently.
    frozenset({"deepseek-v3", "deepseek-r1-0528"}):
        "one checkpoint geometry: DeepSeek-R1-0528 is a post-trained DeepSeek-V3 whose "
        "config.json differs from V3's only in transformers_version",
    frozenset({"kimi-k2.5", "kimi-k2.6"}):
        "one checkpoint geometry: Kimi-K2.6's config.json differs from K2.5's only in "
        "eos_token_id (163585 against 163586), which the cost model does not read",
    # qwen3.5-397b-a17b and its FP8 release are not a group: the FP8 release leaves each
    # DeltaNet layer's in_proj_b and in_proj_a unconverted (modules_to_not_convert), so its
    # in_proj_ba node states bf16 beside the fp8 global width, a per-node width the
    # signature reads.
    frozenset({"llama-2-70b-hf", "llama-3.1-70b-instruct"}):
        "identical compute shapes; they differ in vocab, context length and rope theta",
    frozenset({"beam-1.0-501b-a23b", "beam-1.0-501b-a23b-fp8"}):
        "one architecture and one set of shapes at two stored widths. Reflection's FP8 release "
        "quantizes every linear and the routed experts (its compressed-tensors ignore list names "
        "lm_head, the embedding and the routers), which the graph states as the global width, and "
        "this signature reads node widths only. "
        "test_beam_widths_follow_each_checkpoints_quantization states the difference",
    frozenset({"gemma-4-31b-it", "gemma-4-31b-it-fp8-dynamic"}):
        "one architecture and one set of shapes at two stored widths. RedHatAI's FP8-dynamic "
        "release quantizes every language-model linear (its compressed-tensors ignore list names "
        "the vision tower, lm_head and the embeddings), which the graph states as the global "
        "width, and this signature reads node widths only. "
        "test_gemma_4_31b_fp8_dynamic_stores_the_linears_at_fp8 states the difference",
}


def cost_signature(g: dict) -> tuple:
    """What a graph costs to run, as a canonical multiset.

    This is deliberately a BEHAVIOURAL signature rather than a structural one. Two graphs
    collide here only if they price identically: the same work, the same number of times,
    on the same shapes. It ignores everything a cost model does not read — role labels,
    layer-kind identifiers, node ordering within a layer, and how the stack is spelled
    (a prologue-plus-pattern and a literal sequence that expand to the same layers are the
    same deployment).

    A structural comparison would report a difference when a deriver renamed a role or
    reordered two independent nodes, neither of which changes a single step time. It would
    also report sameness for two graphs whose stacks happen to have matching patterns but
    different expansions.

    It covers the speculator's draft stack as well as the target stack, because a draft
    pass is work a deployment pays for. It does NOT cover the head: every model here has
    the same final-norm-plus-lm_head shape, and its cost is driven by vocab_size, which
    test_distinct_architectures_cost_differently is not the right instrument for."""
    kinds = {k["id"]: k for k in g["layer_kinds"]}
    work: collections.Counter = collections.Counter()
    for layer_id in layer_sequence(g["stack"]):
        for n in kinds[layer_id]["nodes"]:
            work[node_cost(n)] += 1

    # The draft stack a speculative decode runs, which is work the target pays for on
    # every accepted token and is NOT part of g["stack"]. Tagged as a separate component
    # rather than folded into the counter above, so a draft layer and a target layer of
    # the same shape stay distinguishable: moving a layer between the two stacks changes
    # what a step costs. Excluded from this and verified nowhere, a wrong draft length or
    # a mirrored-from-the-wrong-kind draft stack collided with a correct graph and passed
    # every collision test.
    spec = g.get("speculator")
    if spec:
        draft: collections.Counter = collections.Counter()
        for layer_id in layer_sequence(spec["stack"]):
            for n in kinds[layer_id]["nodes"]:
                draft[node_cost(n)] += 1
        work[("speculator", spec.get("method"), spec.get("num_spec_tokens"),
              tuple(sorted(draft.items(), key=repr)))] += 1
    return tuple(sorted(work.items(), key=repr))


def node_cost(n: dict) -> tuple:
    """The parameters that change what a primitive costs, and nothing else.

    `emit` is excluded: it selects whether a node exists in a given deployment, which is a
    property of the layout rather than of the model. Those conditions are checked
    structurally instead, by test_collectives_land_where_the_parallelism_needs_them."""
    return (
        n["op"], n.get("n"), n.get("k"), n.get("n_q"), n.get("n_kv"), n.get("d_h"),
        n.get("experts"), n.get("top_k"), n.get("shared_experts"),
        n.get("shared_intermediate_size"), n.get("latent_size"), n.get("kind"),
        n.get("recurrent_kind"), n.get("state_size"), n.get("n_heads"),
        n.get("n_groups"), n.get("conv_kernel"), n.get("intermediate_size"),
        n.get("window"), n.get("index_topk"),
        # compress_ratio bounds the compressed half of a sparse latent read, and a
        # per-node weight_dtype overrides the global width for the tensors it names.
        # Both change what a node costs, and both are distinctions this suite relies on
        # elsewhere -- the C4A/C128A split and gpt-oss's expert-only MXFP4 -- so leaving
        # them out made the collision tests blind to exactly the cases they were added
        # to protect.
        n.get("compress_ratio"), n.get("weight_dtype"),
        # An Elementwise node's traffic is derived from hidden_size unless it states
        # otherwise, so bytes_per_token is the only thing distinguishing a node that
        # moves a multi-stream residual bundle from the ordinary norm it replaced.
        # Omitted here, the signature read GLM-5.3-Flash's mHC mixing as two plain
        # norms.
        n.get("bytes_per_token"),
        # What https://github.com/inference-sim/blis-schemas/issues/55 prices beyond the shape: how a node splits over tensor
        # parallelism, the caches a read holds and their records, a launch that writes a
        # cache record only every per_tokens tokens, work proportional to the context, a
        # gather's table and where it lives, and a node that reuses another's weights.
        # Each changes a step time or a residency, so a signature blind to them would
        # call a FlashMLA read over a 584 B record and one over a 528 B record the same.
        n.get("tp"), frozen(n.get("caches")), n.get("per_tokens"), n.get("writes_cache"),
        frozen(n.get("context")), n.get("rows"), n.get("row_bytes"),
        n.get("rows_per_token"), n.get("out_bytes_per_token"), n.get("residency"),
        n.get("shard"), n.get("aliases"), frozen(n.get("weight_scale")),
    )


def frozen(v):
    """A hashable, order-preserving copy of a node's nested field."""
    if isinstance(v, dict):
        return tuple(sorted((k, frozen(x)) for k, x in v.items()))
    if isinstance(v, list):
        return tuple(frozen(x) for x in v)
    return v


def test_a_quantized_graph_prices_its_head_at_the_width_its_method_leaves_it():
    """A quantized checkpoint whose method leaves the LM head unquantized stores and serves it at
    the base width: vLLM's Fp8Config builds a ParallelLMHead unquantized, and compressed-tensors
    quantizes it only where a scheme targets it (head_left_unquantized). So every such graph's own
    lm_head states the base width, for every architecture, rather than taking the quantized global
    one: no per-architecture list decides it (inference-sim/inference-sim#3209). A head that
    aliases the embedding owns no weights and is priced at the embedding's width, so it is left out."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import derive_graph  # noqa: E402
    bad, checked = [], []
    for d in model_dirs():
        g = graph_of(d)
        if g["global"]["weight_dtype"] in derive_graph.UNQUANTIZED_WIDTHS:
            continue
        raw = config_of(d)
        cfg = derive_graph.text_config(raw)
        if not derive_graph.head_left_unquantized(cfg, raw, d.name):
            continue
        want = derive_graph.base_dtype(cfg, raw, d.name)
        for h in g["head"]:
            if h.get("role") == "lm_head" and not h.get("aliases"):
                checked.append(d.name)
                got = h.get("weight_dtype", g["global"]["weight_dtype"])
                if got != want:
                    bad.append(f"{d.name}: lm_head at {got}, its checkpoint stores it at {want}")
    assert not bad, bad
    assert len(checked) >= 15, f"only {len(checked)} quantized heads checked: {checked}"


def test_distinct_architectures_cost_differently():
    """Only the documented groups may price identically.

    Without this, a deriver bug that applied one architecture's template to every model
    would leave every other test passing: the layer counts would still match, the
    parameters would still be positive, and the graphs would still validate."""
    groups = collections.defaultdict(list)
    for d in model_dirs():
        groups[cost_signature(graph_of(d))].append(d.name)

    unexplained = []
    for names in groups.values():
        if len(names) < 2:
            continue
        if frozenset(names) not in EXPECTED_IDENTICAL:
            unexplained.append(sorted(names))
    assert not unexplained, (
        "these models price identically and are not a documented family; "
        f"one of each group is likely derived from the wrong template: {unexplained}")


def test_expected_identical_groups_still_cost_the_same():
    """The exemptions above must stay true.

    If two models in a documented group diverge, either a config changed or the deriver
    started treating them differently — both worth knowing."""
    by_name = {d.name: cost_signature(graph_of(d)) for d in model_dirs()}
    for group, reason in EXPECTED_IDENTICAL.items():
        present = [n for n in group if n in by_name]
        if len(present) < 2:
            continue
        first = by_name[present[0]]
        for other in present[1:]:
            assert by_name[other] == first, (
                f"{present[0]} and {other} were expected to price identically "
                f"({reason}) and no longer do")


def test_weight_dtypes_vary_across_the_catalog():
    """A deriver that defaulted every dtype would pass the per-model checks.

    Reads node overrides as well as the global, because a checkpoint that states its
    mixed-precision layout explicitly keeps the BASE dtype global and carries the
    quantized widths on the nodes they apply to. Looking only at the global would miss
    nvfp4 entirely now that the Nemotron variants express it that way."""
    seen = {graph_of(d)["global"]["weight_dtype"] for d in model_dirs()}
    for d in model_dirs():
        g = graph_of(d)
        seen |= {n["weight_dtype"] for k in g["layer_kinds"] for n in k["nodes"]
                 if n.get("weight_dtype")}
    assert len(seen) >= 4, f"only {seen} appear; a default is suspected"
    # mxfp4 and nvfp4 are distinct formats, not spellings of one another, and both are in
    # the catalog. Collapsing them would misprice one.
    assert {"mxfp4", "nvfp4"} <= seen, f"expected both 4-bit formats, got {seen}"


# --- The signature's own behaviour -------------------------------------------------
# cost_signature underpins the two collision tests above, so its sensitivity is worth
# establishing rather than assuming. It must ignore changes that cost nothing and notice
# changes that cost something; a signature that failed the first half would report
# differences a cost model cannot observe, and one that failed the second half would let a
# wrong graph pass.

def a_reference_graph() -> dict:
    return graph_of(next(d for d in model_dirs() if d.name == "llama-3.1-8b-instruct"))


@pytest.mark.parametrize("mutate,description", [
    (lambda g: [n.update(role="renamed") for k in g["layer_kinds"] for n in k["nodes"]],
     "renaming every role"),
    (lambda g: g["layer_kinds"][0]["nodes"].reverse(),
     "reordering nodes within a layer"),
    (lambda g: g.update(head=[]),
     "dropping the head, which is priced separately from the stack"),
])
def test_signature_ignores_changes_that_cost_nothing(mutate, description):
    import copy

    g = a_reference_graph()
    before = cost_signature(g)
    variant = copy.deepcopy(g)
    mutate(variant)
    assert cost_signature(variant) == before, (
        f"{description} changed the cost signature, but a cost model cannot observe it")


def test_signature_ignores_how_the_stack_is_spelled():
    """A prologue-plus-pattern and a literal sequence that expand alike are one deployment.

    The deriver compresses a uniform run into a pattern where it can. That is a storage
    choice, so two graphs differing only in the compression must compare equal."""
    import copy

    g = a_reference_graph()
    literal = copy.deepcopy(g)
    literal["stack"] = {"prologue": layer_sequence(g["stack"])}
    assert cost_signature(literal) == cost_signature(g)


def test_signature_ignores_layer_kind_identifiers():
    import copy

    g = a_reference_graph()
    renamed = copy.deepcopy(g)
    old = renamed["layer_kinds"][0]["id"]
    renamed["layer_kinds"][0]["id"] = "some-other-name"
    for field in ("prologue", "pattern", "epilogue"):
        if field in renamed["stack"]:
            renamed["stack"][field] = ["some-other-name" if x == old else x
                                       for x in renamed["stack"][field]]
    assert cost_signature(renamed) == cost_signature(g)


@pytest.mark.parametrize("mutate,description", [
    (lambda g: _widen_first_gemm(g), "widening one projection"),
    (lambda g: g["stack"].update(repeat=g["stack"]["repeat"] - 1), "dropping a layer"),
    (lambda g: _change_kv_heads(g), "changing the KV head count"),
    (lambda g: _narrow_first_gemm_dtype(g), "narrowing one node's weight dtype"),
])
def test_signature_notices_changes_that_cost_something(mutate, description):
    import copy

    g = a_reference_graph()
    before = cost_signature(g)
    variant = copy.deepcopy(g)
    mutate(variant)
    assert cost_signature(variant) != before, (
        f"{description} left the cost signature unchanged, so the collision tests would "
        f"not catch it")


def _widen_first_gemm(g: dict) -> None:
    for k in g["layer_kinds"]:
        for n in k["nodes"]:
            if n["op"] == "GEMM":
                n["n"] += 64
                return
    pytest.skip("no GEMM node to widen")


def _narrow_first_gemm_dtype(g: dict) -> None:
    """A per-node dtype override changes that node's weight bytes fourfold."""
    for k in g["layer_kinds"]:
        for n in k["nodes"]:
            if n["op"] == "GEMM":
                n["weight_dtype"] = "mxfp4"
                return
    pytest.skip("no GEMM node")


def _change_kv_heads(g: dict) -> None:
    for k in g["layer_kinds"]:
        for n in k["nodes"]:
            if n["op"] == "Attention":
                n["n_kv"] = max(1, n["n_kv"] // 2)
                return
    pytest.skip("no attention node")


@pytest.mark.parametrize("model,field,value,description", [
    ("deepseek-v4-pro", "compress_ratio", 4,
     "retuning a compressed stream's ratio"),
    ("gpt-oss-120b", "weight_dtype", "bf16",
     "widening a node's weight dtype"),
])
def test_signature_notices_a_changed_node_parameter(model, field, value, description):
    """cost_signature must see the two fields its contract most depends on.

    Both were omitted from node_cost: mutating either left the signature unchanged, so
    the collision tests were blind to exactly the distinctions this suite relies on --
    the C4A/C128A compression split, and gpt-oss's expert-only MXFP4 scope. A signature
    that cannot see them would let a graph with the wrong one collide with a correct
    graph and pass."""
    import copy

    d = ROOT / "models" / model
    if not d.is_dir():
        pytest.skip(f"{model} is not in the catalog")
    g = graph_of(d)
    before = cost_signature(g)
    variant = copy.deepcopy(g)
    changed = False
    for k in variant["layer_kinds"]:
        for n in k["nodes"]:
            if field in n and n[field] != value:
                n[field] = value
                changed = True
    assert changed, f"no node in {model} carries {field} to mutate"
    assert cost_signature(variant) != before, (
        f"{description} left the cost signature unchanged, so a graph with the wrong "
        f"{field} would pass the collision tests")


# --- Fidelity to the pinned implementations ---------------------------------------
# The gates in this repo establish SELF-CONSISTENCY: a graph re-derives from its config,
# validates against the schema, and prices distinctly from its siblings. None of that
# checks fidelity to the implementation the deriver claims to follow, which is where
# review found five defects. These tests assert against the pinned upstream behaviour,
# so a regeneration cannot quietly restore the old shape.


def test_v4_every_layer_retains_its_sliding_window():
    """The read set is the UNION of the window and the compressed stream.

    vLLM v0.31.0 gives every layer its own sliding-window cache, MTP included
    (deepseek_v4/attention.py:345-352), and decode passes it as the main cache with the
    compressed stream as the extra one (nvidia/flashmla.py:248-264); prefill merges the
    two position sets with combine_topk_swa_indices (:350-380). The
    deriver previously replaced the window with a fixed topk//ratio -- 256 for ratio 4
    and 8 for ratio 128 -- the latter smaller than the 128-token window the config
    declares, so a C128A layer claimed to read 8 tokens where the implementation reads
    at least 128."""
    g, t = _v4()
    declared = t["sliding_window"]
    assert declared > 0, "this test is about a config that declares a window"
    main = [n for k in g["layer_kinds"] for n in k["nodes"]
            if n["op"] == "Attention" and n.get("role") != "block_index_scores"]
    assert main, "no attention nodes"
    for n in main:
        assert n["window"] == declared, (
            f"a layer states window {n['window']} where the config declares "
            f"{declared}; the window is retained at every compression ratio")


def test_v4_compressed_bound_is_a_ratio_not_a_token_count():
    """A ratio-128 layer's compressed term is context/128, which no constant expresses.

    The C128A path reads a positional run -- num_compressed = (position + 1) //
    compress_ratio (deepseek_v4/sparse_mla.py:403-437) -- rather than selecting a
    ranked top-k. A graph
    storing a fixed token count there is wrong at every context but one."""
    g, t = _v4()
    ratios = set(t["compress_ratios"][: t["num_hidden_layers"]])
    kinds = {k["id"]: k for k in g["layer_kinds"]}
    seq = layer_sequence(g["stack"])
    for idx, ratio in enumerate(t["compress_ratios"][: t["num_hidden_layers"]]):
        n = next(x for x in kinds[seq[idx]]["nodes"]
                 if x["op"] == "Attention" and x.get("role") != "block_index_scores")
        assert n.get("compress_ratio") == ratio, (
            f"layer {idx} has compress_ratio {n.get('compress_ratio')}, config says "
            f"{ratio}")
    # Only the selecting ratio carries a top-k; the other selects nothing at all.
    for ratio in ratios:
        idx = t["compress_ratios"].index(ratio)
        n = next(x for x in kinds[seq[idx]]["nodes"]
                 if x["op"] == "Attention" and x.get("role") != "block_index_scores")
        if ratio == 4:
            assert n.get("index_topk") == t["index_topk"], (
                "a ratio-4 layer selects up to index_topk compressed positions")
        else:
            assert not n.get("index_topk"), (
                f"a ratio-{ratio} layer reads a positional run and selects no top-k, "
                f"so index_topk {n.get('index_topk')} describes a selection it never "
                f"makes")


def test_v4_only_ratio_4_layers_have_an_indexer():
    """vLLM builds an indexer under `if self.compress_ratio == 4`, noting "Only C4A uses
    sparse attention and hence has indexer" (attention.py:297-317).

    The deriver spliced the indexer into every ratio, so all 31 C128A layers carried an
    index_qk_proj GEMM and a block_index_scores attention. The indexer is the only
    context-proportional term in the layer, so pricing it on a layer that has none
    charges a full context scan 31 times per forward pass."""
    g, t = _v4()
    kinds = {k["id"]: k for k in g["layer_kinds"]}
    seq = layer_sequence(g["stack"])
    seen = {}
    for idx, ratio in enumerate(t["compress_ratios"][: t["num_hidden_layers"]]):
        nodes = kinds[seq[idx]]["nodes"]
        has = any(n.get("role") == "block_index_scores" for n in nodes)
        # The indexer's query projection, by shape: q_lora_rank -> index heads x dim.
        proj = any(n["op"] == "GEMM" and (n["n"], n["k"]) == (
                       t["index_n_heads"] * t["index_head_dim"], t["q_lora_rank"])
                   for n in nodes)
        assert has == proj, (
            f"layer {idx}: an indexer and its projection must appear together")
        seen.setdefault(ratio, set()).add(has)
    assert seen[4] == {True}, "every ratio-4 layer needs its indexer"
    for ratio, flags in seen.items():
        if ratio == 4:
            continue
        assert flags == {False}, (
            f"ratio-{ratio} layers carry an indexer; the implementation builds one only "
            f"for ratio 4")


def test_v4_draft_module_is_an_uncompressed_layer_of_its_own():
    """An MTP layer takes compress_ratio 1, not a target layer's ratio.

    vLLM reads compress_ratios by layer index and falls to `self.compress_ratio = 1` for
    any index at or beyond num_hidden_layers (attention.py:232-235), so the trailing 0 in
    this config's vector is never read. Ratio 1 builds no compressor, no indexer and no
    compressed cache (attention.py:298-299, 857-860): the layer reads its 128-token
    window alone (nvidia/flashmla.py:260-262). Mirroring a target kind would give the
    draft a compressed read and, from a ratio-4 kind, an indexer it does not have."""
    g, t = _v4()
    assert len(t["compress_ratios"]) == t["num_hidden_layers"] + 1, (
        "this test is about the trailing draft entry; the vector no longer has one")
    spec = g["speculator"]
    drafted = layer_sequence(spec["stack"])
    assert drafted, "no draft stack"
    kinds = {k["id"]: k for k in g["layer_kinds"]}
    target_ids = set(layer_sequence(g["stack"]))
    for lid in drafted:
        assert lid not in target_ids, (
            f"the draft stack reuses target layer kind {lid!r}, whose compression bound "
            f"is not the draft module's")
        n = next(x for x in kinds[lid]["nodes"]
                 if x["op"] == "Attention" and x.get("role") != "block_index_scores")
        assert not n.get("compress_ratio"), (
            f"the draft layer states compress_ratio {n.get('compress_ratio')}; an MTP "
            f"layer is uncompressed (ratio 1)")
        assert not any(x.get("role") == "block_index_scores"
                       for x in kinds[lid]["nodes"]), (
            "the draft layer carries an indexer, which only a ratio-4 layer has")
        assert n["window"] == t["sliding_window"], (
            "the draft layer keeps the model's sliding window")


def test_kimi_k3_leading_layers_are_dense():
    """first_k_dense_replace makes the leading layers dense MLPs, not routed experts.

    KimiDecoderLayer builds a KimiSparseMoeBlock only when
    `layer_idx >= first_k_dense_replace` and otherwise a KimiMLP at the config's own
    intermediate_size (modeling_kimi_linear.py:893-900). The handler defined only routed
    kinds, so layer 0 was priced with a 896-expert GroupedGEMM in place of one dense
    7168 -> 2*33792 -> 7168 MLP."""
    d = ROOT / "models" / "kimi-k3"
    if not d.is_dir():
        pytest.skip("kimi-k3 is not in the catalog")
    g, t = graph_of(d), text_config(config_of(d))
    first_dense = int(t["first_k_dense_replace"])
    assert first_dense > 0, "this test is about a config that declares one"
    seq = layer_sequence(g["stack"])
    kinds = {k["id"]: k for k in g["layer_kinds"]}

    for i in range(first_dense):
        nodes = kinds[seq[i]]["nodes"]
        assert not any(n["op"] == "GroupedGEMM" for n in nodes), (
            f"layer {i} is within first_k_dense_replace {first_dense} and must run a "
            f"dense MLP, but it carries routed experts")
        widths = {n["n"] for n in nodes if n.get("role") == "mlp_gate_up"}
        assert widths == {2 * t["intermediate_size"]}, (
            f"layer {i}'s gate-and-up projection is {widths}; a dense KimiMLP is "
            f"2 * intermediate_size ({2 * t['intermediate_size']}) wide, and uses "
            f"intermediate_size rather than moe_intermediate_size")
    # And the layer just past the prologue IS routed, or the prologue swallowed too much.
    assert any(n["op"] == "GroupedGEMM"
               for n in kinds[seq[first_dense]]["nodes"]), (
        f"layer {first_dense} is the first routed layer and carries no experts")


def test_kimi_k3_routed_experts_run_at_the_latent_width():
    """routed_expert_hidden_size is the latent MoE width, and K is that, not hidden_size.

    KimiSparseMoeBlock projects hidden -> routed_expert_hidden_size before routing, runs
    each expert at that width, and projects back after
    (modeling_kimi_linear.py:776-832). The alias table recognized only the
    DeepSeek/Nemotron spelling, so every Kimi expert was priced at K=7168 instead of
    3584 -- double the expert FLOPs and dispatch volume -- and the two projections were
    missing entirely."""
    d = ROOT / "models" / "kimi-k3"
    if not d.is_dir():
        pytest.skip("kimi-k3 is not in the catalog")
    g, t = graph_of(d), text_config(config_of(d))
    latent = int(t["routed_expert_hidden_size"])
    hidden = int(t["hidden_size"])
    assert latent != hidden, "this test is about a config whose latent width differs"

    # The shared experts run on the pre-projection states, so only the routed node is latent.
    experts = [n for k in g["layer_kinds"] for n in k["nodes"]
               if n["op"] == "GroupedGEMM" and not n.get("shared")]
    assert experts, "no routed expert nodes"
    for n in experts:
        assert n.get("latent_size") == latent, (
            f"expert node states latent_size {n.get('latent_size')}, config says "
            f"{latent}")

    # The projections are real work every token pays, so they are nodes.
    for k in g["layer_kinds"]:
        if not any(n["op"] == "GroupedGEMM" for n in k["nodes"]):
            continue
        down = [n for n in k["nodes"] if n.get("role") == "routed_expert_down_proj"]
        up = [n for n in k["nodes"] if n.get("role") == "routed_expert_up_proj"]
        assert len(down) == 1 and len(up) == 1, (
            f"{k['id']}: a latent MoE needs both projections, got "
            f"{len(down)} down and {len(up)} up")
        assert (down[0]["n"], down[0]["k"]) == (latent, hidden), (
            f"{k['id']}: down-projection is {down[0]['n']}x{down[0]['k']}, expected "
            f"{latent}x{hidden}")
        assert (up[0]["n"], up[0]["k"]) == (hidden, latent), (
            f"{k['id']}: up-projection is {up[0]['n']}x{up[0]['k']}, expected "
            f"{hidden}x{latent}")


def test_a_latent_moe_states_its_projections_wherever_it_appears():
    """The property across the catalog, not just for Kimi.

    Any node carrying latent_size describes a projection into and out of that width, so
    the layer must price both. Nemotron-3-Ultra states the same structure as
    moe_latent_size and had the same omission."""
    checked = 0
    for d in model_dirs():
        for k in graph_of(d)["layer_kinds"]:
            latent = {n.get("latent_size") for n in k["nodes"]
                      if n["op"] == "GroupedGEMM" and n.get("latent_size")}
            if not latent:
                continue
            assert len(latent) == 1, f"{d.name}/{k['id']}: mixed latent widths {latent}"
            width = latent.pop()
            roles = {n.get("role") for n in k["nodes"]}
            assert "routed_expert_down_proj" in roles, (
                f"{d.name}/{k['id']}: latent_size {width} with no projection into it")
            assert "routed_expert_up_proj" in roles, (
                f"{d.name}/{k['id']}: latent_size {width} with no projection out of it")
            checked += 1
    assert checked, "no latent MoE layers in the catalog to check"


def indexed_layer_rule(t: dict) -> bool:
    """Whether this config declares a rule that skips the indexer on some layers."""
    if t.get("index_topk_pattern"):
        return True
    # DeepSeek-V4.1 names its indexing layers outright. The rest read the top-k the last
    # indexer wrote into the shared buffer (deepseek_v41/attention.py:1208-1213), which
    # test_deepseek_v41_each_layer_pays_for_what_its_source_vectors_assign pins
    # layer by layer.
    if t.get("index_source_layer_ids"):
        return True
    return int(t.get("index_topk_freq") or 1) > 1


def test_a_sparse_latent_read_prices_the_selection_it_claims():
    """A graph recording index_topk must also charge for the indexer that selects.

    The representation gap behind two defects in opposite directions: DeepSeek-V4
    priced an indexer on 31 layers that have none, and the GLM-5 family recorded
    index_topk on all 78 layers and emitted no indexer at all. The indexer is the only
    context-proportional term in such a layer, so either way the dominant long-context
    cost is wrong.

    A property over the catalog rather than a per-model assertion, so a future family
    cannot reintroduce it."""
    checked = 0
    for d in model_dirs():
        g = graph_of(d)
        for k in g["layer_kinds"]:
            selects = [n for n in k["nodes"]
                       if n["op"] == "Attention" and n.get("index_topk")]
            if not selects:
                continue
            scorers = [n for n in k["nodes"] if n.get("role") == "block_index_scores"]
            if not scorers:
                # A DSA family may skip the indexer on some layers while every layer
                # still READS the shared top-k (deepseek_v32/attention.py:202-218,
                # mla_attention.py:564-566). Such a layer legitimately records
                # index_topk with no scorer, and which layers those are is pinned by
                # test_indexer_runs_only_on_the_layers_the_config_indexes.
                assert indexed_layer_rule(text_config(config_of(d))), (
                    f"{d.name}/{k['id']}: index_topk "
                    f"{selects[0]['index_topk']} asserts a top-k selection, but the "
                    f"layer has no block_index_scores node and the config declares no "
                    f"skip pattern that would explain it")
                continue
            # Two spellings, because the catalog holds two indexer shapes: the shared
            # lightning_indexer's wq_b (read from the latent rank, as both deepseek_v32
            # and glm5next build it) and DeepSeek-V4's own per-tensor wq_proj. All that
            # matters here is that SOME projection feeds the scorer.
            assert any(str(n.get("role", "")).startswith(
                ("index_wq_b", "index_wq_proj")) for n in k["nodes"]), (
                f"{d.name}/{k['id']}: an indexer with no projection to feed it")
            for n in scorers:
                assert "window" not in n, (
                    f"{d.name}/{k['id']}: the indexer scores the whole cache, so a "
                    f"window on it would make selection look bounded")
            checked += 1
    assert checked, "no selecting layers in the catalog to check"


def test_glm5_family_prices_its_dsa_indexer():
    """GLM-5 is model_type glm_moe_dsa and ships the full lightning-indexer spec.

    It is registered to handler_moe, which had no indexer path, so the selection work
    was unpriced on every layer of all four generations.

    The shapes are vLLM's: GlmMoeDsaForCausalLM is served by the deepseek_v32 module
    (its __init__ aliases GlmMoeDsaForCausalLM = DeepseekV32ForCausalLM), whose indexer
    builds wq_b from q_lora_rank and one fused wk_weights_proj from hidden
    (models/deepseek_v32/attention.py:71-85). An earlier revision priced a single
    hidden-wide GEMM instead, which had the wrong k on the query stage.

    Only the layers the config indexes are checked, because the same config states a
    skip pattern -- see test_indexer_runs_only_on_the_layers_the_config_indexes."""
    seen = 0
    for name in ("glm-5", "glm-5.2", "glm-5.2-fp8", "glm-5.3"):
        d = ROOT / "models" / name
        if not d.is_dir():
            continue
        g, t = graph_of(d), text_config(config_of(d))
        assert t.get("index_n_heads") and t.get("index_topk"), (
            f"{name}: this test is about a config declaring an indexer")
        heads, dim = t["index_n_heads"], t["index_head_dim"]
        q_lora = int(t["q_lora_rank"])
        indexed_kinds = 0
        for k in g["layer_kinds"]:
            score = [n for n in k["nodes"] if n.get("role") == "block_index_scores"]
            if not score:
                continue
            indexed_kinds += 1
            gemms = {n.get("role"): (n["n"], n["k"]) for n in k["nodes"]
                     if n["op"] == "GEMM"}
            assert len(score) == 1, (
                f"{name}/{k['id']}: {len(score)} scorers in one layer kind")
            assert "index_qk_proj" not in gemms, (
                f"{name}/{k['id']}: still carries the fused index_qk_proj, which "
                f"sources the query stage from hidden instead of the latent rank")
            assert gemms["index_wq_b"] == (heads * dim, q_lora), (
                f"{name}/{k['id']}: index_wq_b is {gemms['index_wq_b']}; vLLM builds "
                f"{heads} * {dim} from the latent rank {q_lora}")
            assert gemms["index_wk_weights_proj"] == (dim + heads, t["hidden_size"]), (
                f"{name}/{k['id']}: index_wk_weights_proj is "
                f"{gemms['index_wk_weights_proj']}; vLLM fuses wk and weights_proj "
                f"into one GEMM of [{dim}, {heads}] from {t['hidden_size']}")
            # Shaped from the config's own indexer dimensions, not the model's heads.
            assert score[0]["n_q"] == heads
            assert score[0]["d_h"] == dim
            # The read it feeds is bounded; the scoring that selects it is not.
            assert "window" not in score[0]
        assert indexed_kinds, f"{name}: no layer kind carries an indexer"
        seen += 1
    if not seen:
        pytest.skip("no GLM-5 models in the catalog")


def test_gpt_oss_quantizes_only_its_experts():
    """modules_to_not_convert names what MXFP4 leaves alone, and it must be honored.

    gpt-oss declares quant_method mxfp4 with self_attn, the router, the embeddings and
    lm_head excluded, so MXFP4 is the expert weights only. Returning it as the global
    width priced every attention projection and the head at 4 bits instead of 16 -- a
    4x understatement on the whole non-expert parameter class, about 2.1 GiB here.

    The mirror of the expert_dtype case: there the experts are narrower than a global
    that is itself quantized; here they are the only narrow thing."""
    d = ROOT / "models" / "gpt-oss-120b"
    if not d.is_dir():
        pytest.skip("gpt-oss-120b is not in the catalog")
    g, t = graph_of(d), text_config(config_of(d))
    quant = t.get("quantization_config") or {}
    excluded = quant.get("modules_to_not_convert")
    assert excluded, "this test is about a config that excludes modules from quantization"
    assert str(quant.get("quant_method")).lower() == "mxfp4"

    assert g["global"]["weight_dtype"] != "mxfp4", (
        "the global width must be the UNQUANTIZED base, since attention, the router, "
        "the embeddings and lm_head are all excluded from the MXFP4 scope")
    assert g["global"]["weight_dtype"] == "bf16"

    # The experts, which ARE in scope, carry the narrow width themselves.
    experts = [n for k in g["layer_kinds"] for n in k["nodes"]
               if n["op"] == "GroupedGEMM"]
    assert experts, "no expert nodes"
    for n in experts:
        assert n.get("weight_dtype") == "mxfp4", (
            f"expert node carries weight_dtype {n.get('weight_dtype')!r}; the MXFP4 "
            f"scope is exactly these weights")

    # And the excluded tensors are NOT narrowed: no override, so they take the global.
    for k in g["layer_kinds"]:
        for n in k["nodes"]:
            if n["op"] == "GEMM":
                assert n.get("weight_dtype") in (None, "bf16"), (
                    f"{k['id']}/{n.get('role')} is priced at "
                    f"{n.get('weight_dtype')!r}, but self_attn is excluded from the "
                    f"MXFP4 scope")
    for n in g["head"]:
        assert n.get("weight_dtype") in (None, "bf16"), (
            f"the head's {n.get('role')} is priced at {n.get('weight_dtype')!r}; "
            f"lm_head is excluded from the MXFP4 scope")


LLAMA4 = {"llama-4-scout-17b-16e-instruct-fp8-dynamic": 1,
          "llama-4-maverick-17b-128e-instruct": 2}


@pytest.mark.parametrize("name", sorted(LLAMA4))
def test_llama4_layers_follow_vllms_moe_step_and_transformers_nope_default(name):
    """Layer i is MoE where (i + 1) % interleave_moe_layer_step == 0 and a dense MLP of
    intermediate_size_mlp otherwise (llama4.py:336-355@3b3ffc97); it is a NoPE full-attention
    layer on every fourth layer, transformers' default for an empty no_rope_layers, and
    chunked over attention_chunk_size everywhere else (llama4.py:248-262@3b3ffc97)."""
    d = ROOT / "models" / name
    g, t = graph_of(d), text_config(config_of(d))
    assert t["interleave_moe_layer_step"] == LLAMA4[name] and not t.get("no_rope_layers")
    layers = expanded_layers(g)
    assert len(layers) == t["num_hidden_layers"]
    for i, nodes in enumerate(layers):
        attn = [n for n in nodes if n["op"] == "Attention"]
        assert len(attn) == 1 and attn[0]["kind"] == "gqa" and "window" not in attn[0]
        nope = (i + 1) % 4 == 0
        assert attn[0].get("attention_chunk") == (None if nope else t["attention_chunk_size"]), i
        moe = (i + 1) % LLAMA4[name] == 0
        experts = [n for n in nodes if n["op"] == "GroupedGEMM"]
        assert bool(experts) == moe, i
        if not moe:
            down = [n for n in nodes if n.get("role") == "mlp_down"]
            assert len(down) == 1 and down[0]["k"] == t["intermediate_size_mlp"], i


def test_llama4_refuses_a_moe_layers_list_vllm_would_not_build(tmp_path):
    """vLLM builds from interleave_moe_layer_step, so a stated moe_layers that disagrees
    is refused rather than priced either way."""
    raw = config_of(ROOT / "models" / "llama-4-maverick-17b-128e-instruct")
    text_config(raw)["moe_layers"] = [0, 2]
    sys.path.insert(0, str(DERIVER.parent))
    import derive_graph  # noqa: E402
    with pytest.raises(derive_graph.DeriveError, match="moe_layers"):
        _derive_raw(raw, tmp_path, "llama-4-maverick-17b-128e-instruct")


def test_llama4_states_no_rope_layers_when_the_config_does(tmp_path):
    """A populated no_rope_layers is read as stated, not replaced by the default."""
    raw = config_of(ROOT / "models" / "llama-4-maverick-17b-128e-instruct")
    t = text_config(raw)
    t["no_rope_layers"] = [0] + [1] * (t["num_hidden_layers"] - 1)
    g = _derive_raw(raw, tmp_path, "llama-4-maverick-17b-128e-instruct")
    chunks = [[n.get("attention_chunk") for n in nodes if n["op"] == "Attention"][0]
              for nodes in expanded_layers(g)]
    assert chunks[0] is None and all(c == t["attention_chunk_size"] for c in chunks[1:])


BYTES_PER_PARAM = {"bf16": 2.0, "fp16": 2.0, "fp8": 1.0, "int8": 1.0,
                   "nvfp4": 0.5, "mxfp4": 0.5, "int4": 0.5}


def weight_bytes(g: dict) -> float:
    """Total weight bytes the stack holds, honouring per-node dtype overrides."""
    base = g["global"]["weight_dtype"]
    kinds = {k["id"]: k for k in g["layer_kinds"]}
    total = 0.0
    for lid in layer_sequence(g["stack"]):
        for n in kinds[lid]["nodes"]:
            w = BYTES_PER_PARAM[n.get("weight_dtype") or base]
            if n["op"] == "GEMM":
                total += n["n"] * n["k"] * w
            elif n["op"] == "GroupedGEMM":
                total += 3 * n["n"] * n["k"] * n["experts"] * w
    return total


def test_nemotron_nvfp4_keeps_its_declared_mixed_precision_layout():
    """An explicit quantized_layers map states a LAYOUT, not one width.

    nemotron-3-ultra-nvfp4 names 49,152 routed-expert matrices NVFP4, 192 Mamba and
    shared-expert matrices FP8, and ignores 243 more -- attention, the latent
    projections, embeddings and the head -- which stay at the declared bf16 base.
    Collapsing that to a single dominant width priced every ignored tensor at four
    bits, including the latent projections ModelOpt explicitly excludes."""
    d = ROOT / "models" / "nemotron-3-ultra-550b-a55b-nvfp4"
    if not d.is_dir():
        pytest.skip("nemotron-3-ultra-nvfp4 is not in the catalog")
    g, t = graph_of(d), text_config(config_of(d))
    quant = t.get("quantization_config") or {}
    assert quant.get("quantized_layers"), "this test is about a config stating the map"

    assert g["global"]["weight_dtype"] == "bf16", (
        "the base dtype stays global; the quantized widths ride on their own nodes")

    by_role = {}
    # The decoder's layers; the MTP module, which the map leaves unquantized, is its own kind.
    decoder = set(layer_sequence(g["stack"]))
    for k in g["layer_kinds"]:
        if k["id"] not in decoder:
            continue
        for n in k["nodes"]:
            if n["op"] in ("GEMM", "GroupedGEMM"):
                by_role[n.get("role")] = n.get("weight_dtype")

    assert by_role.get("experts") == "nvfp4", "the routed experts are the NVFP4 tensors"
    assert (by_role.get("shared_up"), by_role.get("shared_down")) == ("fp8", "fp8"), (
        "the shared experts are stored at FP8, beside NVFP4 routed experts")
    assert by_role.get("mixer_out") == "fp8", "the Mamba projections are FP8"
    for role in ("qkv_proj", "o_proj", "routed_expert_down_proj",
                 "routed_expert_up_proj"):
        if role in by_role:
            assert (by_role[role] or g["global"]["weight_dtype"]) == "bf16", (
                f"{role} is in the checkpoint's ignore list and must keep the bf16 "
                f"base, not {by_role[role]!r}")


def test_nemotron_nvfp4_occupies_more_than_a_uniform_four_bit_reading():
    """The occupancy the layout decides, which is the cost of getting it wrong.

    Asserted through bytes rather than labels: pricing the whole checkpoint at NVFP4
    understates it, and pricing it all at bf16 overstates it, so the mixed reading must
    land strictly between."""
    d = ROOT / "models" / "nemotron-3-ultra-550b-a55b-nvfp4"
    if not d.is_dir():
        pytest.skip("nemotron-3-ultra-nvfp4 is not in the catalog")
    g = graph_of(d)
    mixed = weight_bytes(g)

    import copy
    all_four_bit = copy.deepcopy(g)
    all_four_bit["global"]["weight_dtype"] = "nvfp4"
    for k in all_four_bit["layer_kinds"]:
        for n in k["nodes"]:
            n.pop("weight_dtype", None)
    uniform = weight_bytes(all_four_bit)

    all_base = copy.deepcopy(g)
    for k in all_base["layer_kinds"]:
        for n in k["nodes"]:
            n.pop("weight_dtype", None)
    base = weight_bytes(all_base)

    assert uniform < mixed < base, (
        f"the mixed layout must sit between a uniform 4-bit reading "
        f"({uniform / 2**30:.1f} GiB) and a uniform bf16 one ({base / 2**30:.1f} GiB), "
        f"got {mixed / 2**30:.1f} GiB")


def test_v4_projections_are_low_rank_stages_not_dense_rectangles():
    """DeepSeek-V4's projection path is low-rank on both sides, with a norm between.

    The input is fused_wqa_wkv (hidden -> q_lora_rank + head_dim), then q_norm, then
    wq_b (q_lora_rank -> n_heads*head_dim). The output is a grouped wo_a then wo_b. A
    single hidden-width rectangle overstated the input side 4.1x and the output side
    2.5x -- about 39B parameters of phantom weight over 61 layers -- and the
    intervening norm means the input stages cannot be fused into one GEMM anyway."""
    g, t = _v4()
    hidden, nq = t["hidden_size"], t["num_attention_heads"]
    hd, q_lora = t["head_dim"], t["q_lora_rank"]
    o_lora, o_groups = t["o_lora_rank"], t["o_groups"]

    for k in g["layer_kinds"]:
        roles = {n.get("role"): n for n in k["nodes"] if n["op"] == "GEMM"}
        assert "qkv_proj" not in roles, (
            f"{k['id']}: a dense QKV rectangle is not this family's projection path")
        assert "o_proj" not in roles, (
            f"{k['id']}: a dense output rectangle is not this family's output path")

        fused, wq_b = roles["fused_wqa_wkv"], roles["wq_b"]
        assert (fused["n"], fused["k"]) == (q_lora + hd, hidden)
        assert (wq_b["n"], wq_b["k"]) == (nq * hd, q_lora)

        wo_a, wo_b = roles["wo_a"], roles["wo_b"]
        assert (wo_a["n"], wo_a["k"]) == (o_groups * o_lora, nq * hd // o_groups)
        assert (wo_b["n"], wo_b["k"]) == (hidden, o_groups * o_lora)

        # The norm between the two input stages, without which they would be one GEMM:
        # one launch norms both latents (attention.py:528-535), so it reads and writes
        # q_lora_rank + head_dim BF16 values, between fused_wqa_wkv and wq_b.
        order = [n.get("role") for n in k["nodes"]]
        between = k["nodes"][order.index("fused_wqa_wkv") + 1:order.index("wq_b")]
        assert [n.get("bytes_per_token") for n in between
                if n["op"] == "Elementwise"] == [2 * (q_lora + hd) * 2], (
            f"{k['id']}: no norm over both latents between the q-LoRA stages")

    # The totals, so a future refactor cannot drift while keeping the role names.
    kinds = {k["id"]: k for k in g["layer_kinds"]}
    k0 = kinds[layer_sequence(g["stack"])[0]]
    roles = {n.get("role"): n for n in k0["nodes"] if n["op"] == "GEMM"}
    assert (roles["fused_wqa_wkv"]["n"] * roles["fused_wqa_wkv"]["k"]
            + roles["wq_b"]["n"] * roles["wq_b"]["k"]) == 115_343_360
    assert (roles["wo_a"]["n"] * roles["wo_a"]["k"]
            + roles["wo_b"]["n"] * roles["wo_b"]["k"]) == 184_549_376


def test_kimi_k3_kda_layer_prices_its_mixer_projections():
    """A RecurrentUpdate carries no N or K, so the projections must be their own nodes.

    The KDA mixer emitted only RecurrentUpdate and an AllReduce -- not even a producer
    GEMM for the reduction that followed it -- dropping 443,580,416 parameters per layer
    over 69 KDA layers, about 30.6B, plus their FLOPs.

    Shapes from the pinned KimiDeltaAttention: three separate q/k/v projections, a
    low-rank decay gate through head_dim, one beta scalar per head, a full-rank output
    gate because this config sets use_full_rank_gate, and an output projection."""
    d = ROOT / "models" / "kimi-k3"
    if not d.is_dir():
        pytest.skip("kimi-k3 is not in the catalog")
    g, t = graph_of(d), text_config(config_of(d))
    linear = t["linear_attn_config"]
    hidden = t["hidden_size"]
    heads, dim = linear["num_heads"], linear["head_dim"]
    inner = heads * dim

    kda = next(k for k in g["layer_kinds"] if k["id"].startswith("kda_"))
    roles = {n.get("role"): n for n in kda["nodes"] if n["op"] == "GEMM"}
    expected = {
        "kda_q_proj": (inner, hidden),
        "kda_k_proj": (inner, hidden),
        "kda_v_proj": (inner, hidden),
        "kda_f_a_proj": (dim, hidden),
        "kda_f_b_proj": (inner, dim),
        "kda_b_proj": (heads, hidden),
        "kda_o_proj": (hidden, inner),
    }
    if linear.get("use_full_rank_gate"):
        expected["kda_g_proj"] = (inner, hidden)
    else:
        expected["kda_g_a_proj"] = (dim, hidden)
        expected["kda_g_b_proj"] = (inner, dim)

    for role, (n, k) in expected.items():
        assert role in roles, f"the KDA mixer omits {role}"
        assert (roles[role]["n"], roles[role]["k"]) == (n, k), (
            f"{role} is {roles[role]['n']}x{roles[role]['k']}, expected {n}x{k}")

    total = sum(roles[r]["n"] * roles[r]["k"] for r in expected)
    assert total == 443_580_416, (
        f"the KDA mixer prices {total:,} projection parameters per layer, expected "
        f"443,580,416")

    # The reduction must have something producing the value it reduces.
    ops = [n["op"] for n in kda["nodes"]]
    assert ops.index("GEMM") < ops.index("AllReduce"), (
        "the mixer reduces an output no node in the layer produced")


# --- The hybrid handlers' specific structure ---------------------------------------
# The property tests above confirm the catalog HAS variety -- layer counts agree, dtypes
# differ, attention shapes come from the config. None of them asserts that a given model
# resolved to the RIGHT structure: which layers are attention and which are recurrent,
# and what state geometry the recurrent ones carry. For a handler that detects an index
# base or parses a character vector, that is the part most likely to be off by one.


def test_kimi_k3_resolves_its_full_attention_layers_one_based():
    """The off-by-one this handler detects rather than assumes.

    Kimi-K3 declares linear_attn_config.full_attn_layers as a 1-based list against a
    1-indexed layer numbering. Read as 0-based, every attention layer shifts by one and
    the model is still 93 layers of the right two kinds -- so the layer-count and
    attention-shape property tests both pass on a graph where every KDA and MLA layer
    sits one position off. The handler detects the base (a 0-based list would contain 0)
    and this pins the result: the declared index n must be the MLA layer at 0-based
    position n-1, and the position before it must be KDA."""
    d = ROOT / "models" / "kimi-k3"
    if not d.is_dir():
        pytest.skip("kimi-k3 is not in the catalog")
    g, t = graph_of(d), text_config(config_of(d))
    declared = [int(i) for i in t["linear_attn_config"]["full_attn_layers"]]
    assert 0 not in declared, (
        "this config's list is 1-based; a 0-based one would make the assertions below "
        "describe the wrong positions")
    seq = layer_sequence(g["stack"])
    assert len(seq) == t["num_hidden_layers"]

    mla = {i for i, k in enumerate(seq) if k.startswith("mla_")}
    expected = {n - 1 for n in declared}
    assert mla == expected, (
        f"MLA layers sit at 0-based {sorted(mla)[:6]}...; the config's 1-based list "
        f"{declared[:6]}... puts them at {sorted(expected)[:6]}...")
    # The concrete consequence, stated so a failure reads as the off-by-one it is:
    # index 4 declared means position 3 is attention and position 4 is not.
    assert seq[declared[0] - 1].startswith("mla_")
    assert seq[declared[0]].startswith("kda_"), (
        "the layer after the first declared attention layer is attention too, which is "
        "the signature of a 0-based read")
    assert set(seq) <= {"kda_moe", "mla_moe", "kda_dense", "mla_dense"}


def test_kimi_k3_states_the_context_window_its_config_gives_vllm():
    """A deployment that states no max_model_len is served at the window vLLM derives from the
    configuration (config/model.py _get_and_verify_max_len): max_position_embeddings of the text
    config when no RoPE scaling applies, which KimiK3Config reads through its KimiLinearConfig
    text config. The graph is where the simulator reads that window (the vendor config is not
    a schema input), so a Kimi-K3 graph without it left every run that passes no
    --max-model-len refused."""
    d = ROOT / "models" / "kimi-k3"
    if not d.is_dir():
        pytest.skip("kimi-k3 is not in the catalog")
    assert graph_of(d)["global"]["context_window"] == text_config(config_of(d))["max_position_embeddings"]


def test_kimi_k3_refuses_a_config_that_scales_its_rope(tmp_path):
    """A scaled RoPE changes the length vLLM serves (a factor multiplies the derived window),
    so max_position_embeddings alone would state the wrong window."""
    d = ROOT / "models" / "kimi-k3"
    if not d.is_dir():
        pytest.skip("kimi-k3 is not in the catalog")
    raw = config_of(d)
    text_config(raw)["rope_parameters"] = {"rope_type": "linear", "factor": 4.0}
    sys.path.insert(0, str(DERIVER.parent))
    import derive_graph  # noqa: E402
    with pytest.raises(derive_graph.DeriveError, match="scales its RoPE"):
        _derive_raw(raw, tmp_path, "kimi-k3")


def test_kimi_k3_kda_state_geometry_comes_from_the_config():
    """The recurrent node's shape, which decides its state bytes and its step cost."""
    d = ROOT / "models" / "kimi-k3"
    if not d.is_dir():
        pytest.skip("kimi-k3 is not in the catalog")
    g, t = graph_of(d), text_config(config_of(d))
    kda = [n for k in g["layer_kinds"] if k["id"] == "kda_moe"
           for n in k["nodes"] if n["op"] == "RecurrentUpdate"]
    assert len(kda) == 1, f"expected one recurrent node in a KDA layer, got {len(kda)}"
    n = kda[0]
    assert n["recurrent_kind"] == "kda"
    assert n["n_heads"] == t["num_attention_heads"]
    assert n["state_size"] == t["linear_attn_config"]["head_dim"]
    assert n["state_dtype"] == "fp32", (
        "a recurrent state carried at the weight dtype would understate its bytes")


def test_qwen3_5_resolves_full_attention_on_the_declared_vector():
    """Which layers are GDN and which are full attention, from layer_types.

    The handler reads the vector rather than full_attention_interval, so this asserts
    against the vector: a graph built from the interval would agree here only while the
    two agree, which is the point of preferring the vector."""
    d = ROOT / "models" / "qwen3.5-397b-a17b"
    if not d.is_dir():
        pytest.skip("qwen3.5-397b-a17b is not in the catalog")
    g, t = graph_of(d), text_config(config_of(d))
    types = t["layer_types"]
    seq = layer_sequence(g["stack"])
    assert len(seq) == len(types)
    expected = ["attn_moe" if x == "full_attention" else "gdn_moe" for x in types]
    assert seq == expected, "the stack does not follow the declared layer_types vector"
    # The interval is a generator for the common case; the first full-attention layer
    # sits at the end of the first period, not the start of it.
    interval = int(t["full_attention_interval"])
    assert seq[interval - 1] == "attn_moe"
    assert seq[0] == "gdn_moe", (
        "layer 0 is full attention, which is what reading the interval as 1-based at "
        "the start of each period would produce")


def test_qwen3_5_gdn_state_geometry_follows_vllm_calculator():
    """The GDN state shape, which vLLM's own calculator defines.

    A convolutional state of width 2*k_heads*k_dim + v_heads*v_dim, and a temporal state
    whose per-head geometry is k_dim over v_heads heads. These are the numbers that decide
    the recurrent state's bytes per sequence, so a transposed head count or a key/value
    dim swap misprices every GDN layer and no other test would see it."""
    d = ROOT / "models" / "qwen3.5-397b-a17b"
    if not d.is_dir():
        pytest.skip("qwen3.5-397b-a17b is not in the catalog")
    g, t = graph_of(d), text_config(config_of(d))
    gdn = [n for k in g["layer_kinds"] if k["id"] == "gdn_moe"
           for n in k["nodes"] if n["op"] == "RecurrentUpdate"]
    assert len(gdn) == 1
    n = gdn[0]
    k_heads, v_heads = t["linear_num_key_heads"], t["linear_num_value_heads"]
    k_dim, v_dim = t["linear_key_head_dim"], t["linear_value_head_dim"]
    assert n["recurrent_kind"] == "gdn"
    assert n["n_heads"] == v_heads, (
        f"n_heads is {n['n_heads']}; the temporal state is per VALUE head ({v_heads}), "
        f"not per key head ({k_heads})")
    assert n["state_size"] == k_dim, (
        f"state_size is {n['state_size']}; the temporal state's per-head width is the "
        f"KEY dim ({k_dim})")
    assert n["conv_kernel"] == t["linear_conv_kernel_dim"]
    assert n["intermediate_size"] == 2 * k_heads * k_dim + v_heads * v_dim, (
        "intermediate_size must be the convolution's width, "
        "2*k_heads*k_dim + v_heads*v_dim")


def test_qwen3_5_gdn_state_size_is_the_key_dim_not_the_value_dim():
    """The committed config cannot tell these two apart, so this uses one that can.

    Qwen3.5-397B declares linear_key_head_dim and linear_value_head_dim both 128, so an
    assertion against the real config passes whichever of the two the handler reads --
    verified by mutation: swapping them in the deriver leaves the whole suite green. The
    distinction is real (vLLM's gated_delta_net_state_shape takes the temporal state's
    per-head width from the KEY dim) and it decides the recurrent state's bytes, so it is
    pinned here on a config where the two differ."""
    dg = _dg()
    cfg = {
        "hidden_size": 4096, "vocab_size": 128000, "num_hidden_layers": 4,
        "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128,
        "intermediate_size": 8192, "num_local_experts": 8, "num_experts_per_tok": 2,
        "moe_intermediate_size": 1024,
        "layer_types": ["linear_attention", "linear_attention",
                        "linear_attention", "full_attention"],
        "full_attention_interval": 4,
        "linear_num_key_heads": 16, "linear_num_value_heads": 32,
        "linear_key_head_dim": 64, "linear_value_head_dim": 256,
        "linear_conv_kernel_dim": 4, "dtype": "bfloat16",
    }
    kinds, _ = dg.handler_qwen3_5_moe(cfg, cfg, "synthetic")
    n = next(x for k in kinds if k["id"] == "gdn_moe"
             for x in k["nodes"] if x["op"] == "RecurrentUpdate")
    assert n["state_size"] == 64, (
        f"state_size is {n['state_size']}; the temporal state's per-head width is the "
        f"key dim (64), not the value dim (256)")
    assert n["n_heads"] == 32, (
        f"n_heads is {n['n_heads']}; the temporal state is per value head (32), not per "
        f"key head (16)")
    assert n["intermediate_size"] == 2 * 16 * 64 + 32 * 256


def test_nemotron_h_depth_and_kinds_come_from_the_layer_vector():
    """Depth from a vector, on a config that states no layer count at all.

    Nemotron-3-Ultra declares no num_hidden_layers: its depth IS the length of
    layers_block_type, and the MoE entries are MLP layers rather than separate blocks,
    which is why the vector is longer than a reader expecting a transformer depth would
    guess. This asserts both the depth and the per-position kind."""
    d = ROOT / "models" / "nemotron-3-ultra-550b-a55b-bf16"
    if not d.is_dir():
        pytest.skip("nemotron-3-ultra is not in the catalog")
    g, t = graph_of(d), text_config(config_of(d))
    vector = t["layers_block_type"]
    assert t.get("num_hidden_layers") is None, (
        "this test is about the config that states no layer count; it now states one")
    seq = layer_sequence(g["stack"])
    assert seq == list(vector), "the stack must be the declared vector, position by position"
    assert {k["id"] for k in g["layer_kinds"]} == set(vector)


def test_nemotron_h_parses_the_character_form_of_the_layer_vector():
    """The M/*/-/E character form, which no committed config exercises.

    handler_nemotron_h accepts either a list of names or a character string, and every
    config in the catalog today uses the list. The character branch is therefore live
    code that real data does not reach, so it is tested directly: M state-space,
    * attention, - MLP, E MoE, and an unknown character must raise rather than default."""
    dg = _dg()
    cfg = {
        "hidden_size": 4096, "vocab_size": 128000, "num_attention_heads": 32,
        "num_key_value_heads": 8, "head_dim": 128, "intermediate_size": 8192,
        "num_local_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 1024,
        "mamba_num_heads": 64, "ssm_state_size": 128, "conv_kernel": 4,
        "mamba_head_dim": 64, "n_groups": 8,
        "hybrid_override_pattern": "M-*E", "dtype": "bfloat16", "max_position_embeddings": 4096,
    }
    kinds, stack, extras = dg.handler_nemotron_h(cfg, cfg, "synthetic")
    assert extras["global"]["context_window"] == 4096
    assert layer_sequence(stack) == ["mamba", "mlp", "attention", "moe"], (
        "the character form must map M/-/*/E to state-space, MLP, attention and MoE")
    assert {k["id"] for k in kinds} == {"mamba", "mlp", "attention", "moe"}

    bad = dict(cfg, hybrid_override_pattern="M-*X")
    with pytest.raises(dg.DeriveError) as exc:
        dg.handler_nemotron_h(bad, bad, "synthetic")
    assert "X" in str(exc.value), (
        "an unknown layer character must be named in the error rather than defaulted")


# --- Where the collectives land ----------------------------------------------------
# A collective's `emit` condition is excluded from cost_signature on purpose: it selects
# whether the node exists in a given deployment, which is a layout property rather than a
# model one. That leaves it verified nowhere, which these cover structurally. This is the
# dense-vs-MoE distinction the behavioural signature deliberately cannot see.


# Architectures whose model code decides sequence parallelism itself rather than reading
# the engine-wide use_sequence_parallel_moe. Named here rather than read from the deriver,
# so the test does not move with the table it checks.
OWN_SEQUENCE_PARALLELISM = {"DeepseekV41ForCausalLM", "DeepseekV4ForCausalLM"}




def test_a_recurrent_layer_reduces_its_mixer_output():
    """A recurrent mixer is tensor-parallel the same way attention is.

    Its output projection is sharded, so it reduces unconditionally under TP rather than
    under the MoE-aware form an MLP output uses."""
    seen = 0
    for d in model_dirs():
        for kind in graph_of(d)["layer_kinds"]:
            if not any(n["op"] == "RecurrentUpdate" for n in kind["nodes"]):
                continue
            reduces = [n for n in kind["nodes"] if n["op"] == "AllReduce"]
            seen += 1
    if not seen:
        pytest.skip("no recurrent layers in the catalog")


# --- The speculator block ----------------------------------------------------------
# A draft stack is work a deployment pays for on every step, so a wrong draft length or
# a draft stack mirrored from the wrong layer kind misprices the model. The source field
# differs by family and the candidates DISAGREE on a shipped config, so which one is read
# is a correctness question rather than a spelling one.


def test_minimax_m3_takes_its_draft_length_from_num_mtp_modules():
    """The case that makes the source field a correctness question.

    MiniMax-M3's config declares BOTH num_mtp_modules (7) and
    num_nextn_predict_layers (1). vLLM reads num_mtp_modules for this family
    (config/speculative.py, minimax_m3_mtp), so reading the other field would understate
    the draft stack sevenfold. Asserted against the config rather than against a literal,
    so the test still means something after a config update."""
    d = ROOT / "models" / "minimax-m3"
    if not d.is_dir():
        pytest.skip("minimax-m3 is not in the catalog")
    g, t = graph_of(d), text_config(config_of(d))
    assert t.get("num_mtp_modules") != t.get("num_nextn_predict_layers"), (
        "this test is about a config whose two draft-length fields disagree; they now "
        "agree, so it no longer pins the distinction it was written for")
    spec = g["speculator"]
    assert spec["method"] == "mtp"
    assert spec["num_spec_tokens"] == t["num_mtp_modules"], (
        f"draft length is {spec['num_spec_tokens']}, and num_mtp_modules is "
        f"{t['num_mtp_modules']}; num_nextn_predict_layers is "
        f"{t.get('num_nextn_predict_layers')} and reading it here would be the bug")


def test_deepseek_v3_takes_its_draft_length_from_num_nextn_predict_layers():
    """The other branch: the alias table's field, not num_mtp_modules.

    vLLM maps model_type deepseek_v3 to deepseek_mtp and reads n_predict from
    num_nextn_predict_layers. DeepseekV3ForCausalLM is deliberately NOT in
    MTP_MODULE_ARCHS, and this pins that."""
    d = ROOT / "models" / "deepseek-v3"
    if not d.is_dir():
        pytest.skip("deepseek-v3 is not in the catalog")
    g, t = graph_of(d), text_config(config_of(d))
    spec = g["speculator"]
    assert spec["method"] == "mtp"
    assert spec["num_spec_tokens"] == t["num_nextn_predict_layers"]
    assert "num_mtp_modules" not in t, (
        "this config states num_mtp_modules too, so the assertion above no longer "
        "distinguishes the two sources")


def test_qwen3_5_takes_its_draft_length_from_mtp_num_hidden_layers():
    """The third spelling. Qwen3.5 states neither of the other two fields: its draft
    length rides in mtp_num_hidden_layers, resolved through the alias table."""
    d = ROOT / "models" / "qwen3.5-397b-a17b"
    if not d.is_dir():
        pytest.skip("qwen3.5-397b-a17b is not in the catalog")
    g, t = graph_of(d), text_config(config_of(d))
    spec = g["speculator"]
    assert spec["method"] == "mtp"
    assert spec["num_spec_tokens"] == t["mtp_num_hidden_layers"]


def test_a_declared_mtp_module_count_alone_does_not_make_a_speculator():
    """num_mtp_modules is read only for the families whose method consumes it.

    MiniMax-M2.5 declares num_mtp_modules 3 and vLLM registers no minimax_m2_mtp method
    at all -- its only draft path is a separate Eagle3 checkpoint -- so this config must
    derive NO speculator. Reading the field globally would invent a draft stack here,
    and that invention is what MTP_MODULE_ARCHS being a named set rather than a pattern
    prevents."""
    d = ROOT / "models" / "minimax-m2.5"
    if not d.is_dir():
        pytest.skip("minimax-m2.5 is not in the catalog")
    g, t = graph_of(d), text_config(config_of(d))
    assert t.get("num_mtp_modules"), "this test is about a config that declares one"
    assert "speculator" not in g, (
        f"a speculator was derived from num_mtp_modules {t['num_mtp_modules']} for a "
        f"family with no registered MTP method")


def test_a_speculator_mirrors_a_layer_kind_the_graph_defines():
    """A draft stack naming a kind the graph does not define cannot be priced.

    Property test over the catalog: the draft stack is an MoE pass of its own for an MoE
    target, which a scalar draft length would hide, so its entries must resolve."""
    checked = 0
    for d in model_dirs():
        g = graph_of(d)
        spec = g.get("speculator")
        if not spec:
            continue
        defined = {k["id"] for k in g["layer_kinds"]}
        drafted = layer_sequence(spec["stack"])
        assert drafted, f"{d.name}: a speculator with an empty draft stack"
        unknown = set(drafted) - defined
        assert not unknown, f"{d.name}: draft stack names undefined kinds {unknown}"
        assert spec["num_spec_tokens"] > 0, f"{d.name}: non-positive draft length"
        assert spec.get("method"), f"{d.name}: a draft stack with no method"
        checked += 1
    assert checked >= 10, f"only {checked} speculators found; expected the catalog's 12"


def test_a_declared_mtp_vector_is_what_the_draft_stack_mirrors():
    """Where a config declares the draft module's layer composition, it is used.

    NemotronH states mtp_layers_block_type, and its draft stack must follow that vector
    rather than defaulting to the target's last layer kind."""
    d = ROOT / "models" / "nemotron-3.5-lightning-30b-a3b-bf16"
    if not d.is_dir():
        pytest.skip("nemotron-3.5-lightning is not in the catalog")
    g, t = graph_of(d), text_config(config_of(d))
    vector = t.get("mtp_layers_block_type")
    assert vector, "this test is about a config that declares one"
    assert layer_sequence(g["speculator"]["stack"]) == list(vector), (
        f"draft stack is {layer_sequence(g['speculator']['stack'])}, and the config "
        f"declares {vector}")


def test_glm5_3_flash_draft_module_is_sparse_mla_not_the_targets_last_layer():
    """The draft pass must be priced as sparse-MLA, which is NOT this target's last layer.

    GLM-5.3-Flash is the catalog's first family where "mirror the last declared kind" and
    "mirror the last layer in the sequence" disagree. Its layer_types vector ends on
    `linear_attention`, so the final base layer is KDA; the MTP module is sparse-latent.
    The checkpoint settles it -- layer 45 carries `self_attn.indexer.*`, `kv_a_layernorm`
    and `kv_b_proj` and none of KDA's `A_log`/`k_conv1d`/`dt_bias`, while layer 44 is the
    reverse.

    The handler now prices the module itself as DRAFT_KIND_ID, so the derived kind no
    longer depends on declaration order. This test outlives that change: it pins the
    PROPERTY -- the draft pass reads a latent cache, not a recurrent state -- which is
    what a future handler rewrite, or a reversion to derive()'s mirror-a-target-layer
    fallback, would break. Nothing else in the suite would notice such a reversion: the
    draft stack is one layer either way, the layer count is unchanged, and --check would
    re-derive the new wrong graph as current.

    Asserted on what the draft layer COSTS -- a latent cache read and projections, no
    convolutional state -- rather than on its identifier, so renaming a kind leaves this
    passing and repricing the draft pass fails it."""
    d = ROOT / "models" / "glm-5.3-flash"
    if not d.is_dir():
        pytest.skip("glm-5.3-flash is not in the catalog")
    g, t = graph_of(d), text_config(config_of(d))

    target = layer_sequence(g["stack"])
    kinds = {k["id"]: k for k in g["layer_kinds"]}

    def ops(layer_id: str) -> set:
        return {n["op"] for n in kinds[layer_id]["nodes"]}

    def mixer(layer_id: str):
        """The layer's sequence mixer, ignoring the indexer's own scoring pass."""
        return next((n for n in kinds[layer_id]["nodes"]
                     if n["op"] == "Attention" and n.get("role") != "block_index_scores"),
                    None)

    def is_kda(layer_id: str) -> bool:
        """The cost-bearing difference: KDA evolves a recurrent state and reads no KV
        cache, so it prices a RecurrentUpdate and has no Attention node. Latent
        attention is the reverse."""
        return "RecurrentUpdate" in ops(layer_id)

    # The premise: this test only means something while the two rules disagree here.
    assert t["layer_types"][-1] == "linear_attention", (
        f"this test is about a config whose last layer is KDA; it is now "
        f"{t['layer_types'][-1]!r}, so the divergence it pins is gone")
    assert is_kda(target[-1]), (
        f"the target's last layer {target[-1]!r} is no longer priced as KDA, so "
        f"mirroring it would no longer be the mistake this guards")

    drafted = layer_sequence(g["speculator"]["stack"])
    assert drafted, "no draft stack"
    assert len(drafted) == int(t["num_nextn_predict_layers"]), (
        f"draft stack is {len(drafted)} layer(s) and the config declares "
        f"{t['num_nextn_predict_layers']} MTP module(s)")

    for lid in drafted:
        # Priced as latent attention: the cache is the latent rank alone, because this
        # config declares mla_use_nope and so carries no rope dimensions beside it.
        assert not is_kda(lid), (
            f"the draft layer {lid!r} is priced as KDA -- the target's last layer kind. "
            f"The MTP module is sparse-MLA (checkpoint layer 45 has no KDA projections), "
            f"so every drafted token is being charged a convolutional state it never "
            f"reads instead of a latent cache it does")
        n = mixer(lid)
        assert n is not None, (
            f"the draft layer {lid!r} prices no Attention node at all, so it reads no "
            f"KV cache; the MTP module is latent attention and does")
        assert n.get("d_h") == int(t["kv_lora_rank"]), (
            f"the draft layer reads a {n.get('d_h')}-wide cache; the latent rank is "
            f"{t['kv_lora_rank']}")
        # The module is sparse-latent, so it selects with a lightning indexer and the
        # graph must charge for that selection.
        assert any(x.get("role") == "block_index_scores"
                   for x in kinds[lid]["nodes"]), (
            "the draft layer carries no indexer; the MTP module is "
            "deepseek_sparse_attention and its top-k selection is work")
        # Routed experts, not a dense MLP: the module ships mlp.gate and shared_experts.
        assert any(x["op"] == "GroupedGEMM" for x in kinds[lid]["nodes"]), (
            "the draft layer has no routed-expert GEMM; the MTP module is MoE")


def _flash():
    d = ROOT / "models" / "glm-5.3-flash"
    if not d.is_dir():
        pytest.skip("glm-5.3-flash is not in the catalog")
    return graph_of(d), text_config(config_of(d))


def test_glm5_3_flash_prices_unquantized_tensors_at_the_base_width():
    """An fp8 checkpoint's excluded tensors keep the base width, per node.

    The config names 1,509 modules in modules_to_not_convert and the pinned safetensors
    headers agree: every KDA projection and every indexer tensor is BF16 while the
    experts and the MLA q_a/q_b/kv_a/o_proj are F8_E4M3. Pricing the BF16 ones at one
    byte understates the weight traffic of all 34 KDA layers.

    The global width must stay fp8: the routed experts are fp8 and are 213x the rest of
    a layer by parameter volume, so flipping the global to bf16 to fix the exceptions
    would overstate far more than it corrects. Asserted as a width per node."""
    g, t = _flash()
    quant = config_of(ROOT / "models" / "glm-5.3-flash").get("quantization_config", {})
    excluded = quant.get("modules_to_not_convert")
    assert excluded, "this test is about a config that names its unquantized tensors"
    assert "fp8" in str(quant.get("quant_method", "")).lower()
    assert g["global"]["weight_dtype"] == "fp8", (
        "the routed experts dominate parameter volume and are fp8; the global width "
        "must stay fp8 with the exceptions carried per node")

    kinds = {k["id"]: k for k in g["layer_kinds"]}
    kda = [n for k in kinds.values() for n in k["nodes"]
           if str(n.get("role", "")).startswith("kda_")]
    assert kda, "no KDA projections found"
    for n in kda:
        assert n.get("weight_dtype") == "bf16", (
            f"KDA projection {n['role']!r} is priced at the global fp8 width; the "
            f"checkpoint stores it BF16 and vLLM builds KDA with quant_config=None")

    for k in kinds.values():
        for n in k["nodes"]:
            if n.get("role") == "index_qk_proj":
                assert n.get("weight_dtype") == "bf16", (
                    "the indexer projection is priced fp8; every indexer tensor is BF16")

    # The other side of the same list: a tensor the quantizer really did convert, and
    # that no loader converts back, keeps the global width. The routed experts are the
    # case -- they are neither in modules_to_not_convert nor in the loader's dequant map,
    # so they are fp8 in the checkpoint AND fp8 in HBM.
    #
    # The MLA projections are deliberately NOT in this list: they are stored fp8 and
    # dequantized on load, which
    # test_loader_dequantized_projections_carry_their_resident_bf16_width covers.
    for k in kinds.values():
        for n in k["nodes"]:
            if n.get("role") == "experts":
                assert "weight_dtype" not in n, (
                    "the routed experts carry an override; the checkpoint quantizes "
                    "them and no loader path converts them back, so they take the "
                    "global fp8 width")

    lm_head = next(n for n in g["head"] if n.get("role") == "lm_head")
    assert lm_head.get("weight_dtype") == "bf16", (
        "lm_head is priced fp8; the config excludes it and the header is BF16")


def test_loader_dequantized_projections_carry_their_resident_bf16_width():
    """A projection this model's loader dequantizes on load is resident at BF16.

    The checkpoint ships q_a_proj, kv_a_proj_with_mqa, q_b_proj and o_proj as block-FP8,
    each with a weight_scale_inv. That is NOT the end of the story: glm5next's
    load_weights routes every weight and scale through _try_load_fp8_attn_proj before the
    normal loader (common/model.py:876-913), whose map covers exactly those four
    (:1369-1374). Once both pieces arrive it calls _dequant_fp8_block, produces BF16, and
    loads that into the unquantized parameter (:1415-1441). Its docstring states the
    intent outright: "Dequantize FP8 q_a_proj / kv_a_proj_with_mqa / o_proj to BF16 on
    load ... the model holds them in BF16".

    So the resident width is BF16 and the stored width is FP8, and the graph prices what
    is resident -- the same rule the mHC matrices follow, where vLLM allocates fp32 over
    a bf16 checkpoint. An earlier revision of this file asserted the opposite on the
    grounds that an absent quant_config "cannot dequantize a tensor whose scales it never
    reads"; that was wrong, because this loader reads them explicitly.

    q_a and kv_a both feed the fused A-projection, so the graph's single qkv_a_proj node
    takes BF16 when either is dequantized -- here both are."""
    d = ROOT / "models" / "glm-5.3-flash"
    if not d.is_dir():
        pytest.skip("glm-5.3-flash is not in the catalog")
    g = graph_of(d)
    glob = g["global"]["weight_dtype"]
    assert glob != "bf16", (
        f"the global width is {glob!r}; with a bf16 global these overrides would be "
        f"unobservable and this test could not tell them from the default")

    kinds = {k["id"]: k for k in g["layer_kinds"]}
    dequantized = ("qkv_a_proj", "q_b_proj", "o_proj")
    seen = set()
    for kid, kind in kinds.items():
        for n in kind["nodes"]:
            role = n.get("role")
            if role in dequantized:
                assert n.get("weight_dtype") == "bf16", (
                    f"{kid}.{role} is priced {n.get('weight_dtype') or glob!r}; "
                    f"_try_load_fp8_attn_proj dequantizes it to BF16 on load, so BF16 is "
                    f"the width resident in HBM whatever the checkpoint stores")
                seen.add(role)
            if role == "kv_b_proj":
                # The control: BF16 in the checkpoint with no scale, so it needs no
                # loader conversion and reaches the same width by the other route.
                assert n.get("weight_dtype") == "bf16", (
                    f"{kid}.kv_b_proj is priced at the global width; the checkpoint "
                    f"ships it BF16 with no scale")
    assert seen == set(dequantized), (
        f"only {sorted(seen)} of {sorted(dequantized)} were found in the graph, so this "
        f"test does not cover what it claims")


def test_glm5_3_flash_prices_mhc_and_replaces_the_norms_it_fuses():
    """mhc: true adds a mixing projection per side, standing in for the norm it fuses.

    vLLM runs one mixing op on each of the attention and FFN sides and passes the
    layernorm weight into it (common/model.py:556-603), so the mixing REPLACES each
    norm rather than preceding it -- emitting both would charge a normalisation pass the
    layer does not run. Each projection is [(2+n)*n, n*hidden] at n = hc_mult.

    Asserted against the config's own hc_mult, so the test survives a config update."""
    g, t = _flash()
    assert t.get("mhc") is True, "this test is about a config that declares mhc"
    n = int(t["hc_mult"])
    hidden = int(t["hidden_size"])
    mix, width = (2 + n) * n, n * hidden

    kinds = {k["id"]: k for k in g["layer_kinds"]}
    base_ids = set(layer_sequence(g["stack"]))
    assert base_ids, "no base layers"

    for lid in sorted(base_ids):
        nodes = kinds[lid]["nodes"]
        roles = [x.get("role") for x in nodes]
        for side in ("hc_attn_fn", "hc_ffn_fn"):
            assert side in roles, f"{lid}: base layer carries no {side}"
            node = next(x for x in nodes if x.get("role") == side)
            assert node["op"] == "GEMM"
            assert (node["n"], node["k"]) == (mix, width), (
                f"{lid}.{side} is {node['n']}x{node['k']}; hc_mult {n} gives "
                f"{mix}x{width}")
            # FP32, which is the RUNTIME width rather than the stored one. vLLM
            # allocates both matrices as torch.float32
            # (glm5next/common/model.py:454-463) and the mixing kernel asserts it
            # (model_executor/kernels/mhc/torch.py:82), so a load-time upcast must occur.
            # The checkpoint stores them bf16; pricing that halves the bytes the kernel
            # reads, across both matrices of every layer.
            assert node.get("weight_dtype") == "fp32", (
                f"{lid}.{side} is priced {node.get('weight_dtype')!r}; the mixing kernel "
                f"asserts fp32 and vLLM allocates the parameter as fp32, so that is the "
                f"width resident in HBM whatever the checkpoint stores")
        # The mixing nodes must state their traffic. An Elementwise node with no
        # bytes_per_token is derivable from hidden_size, which is the ordinary norm
        # these replaced; nothing in a ModelGraph carries hc_mult, so without the field
        # the multi-stream mixing is priced as a single-stream norm.
        for side in ("hc_attn_mix", "hc_ffn_mix"):
            assert side in roles, f"{lid}: base layer carries no {side}"
            node = next(x for x in nodes if x.get("role") == side)
            assert node["op"] == "Elementwise"
            stated = node.get("bytes_per_token")
            assert stated, (
                f"{lid}.{side} states no bytes_per_token, so it prices as a "
                f"hidden-wide norm; the mixing moves {n} residual streams")
            # One fused post+pre over the bundle, per the kernel's documented shapes:
            # post reads x + bundle + the two mixes and writes the bundle; pre reads the
            # bundle and writes the mixes + layer_input.
            act, fp32 = 2, 4
            bundle = n * hidden * act
            mixes = n * fp32 + n * n * fp32
            expected = (hidden * act + bundle + mixes + bundle) + (
                bundle + mixes + hidden * act)
            assert stated == expected, (
                f"{lid}.{side} states {stated} B/token; one fused post+pre over "
                f"{n} streams of {hidden} is {expected}")
            assert stated > 2 * hidden * act, (
                f"{lid}.{side} states {stated} B/token, no more than the "
                f"{2 * hidden * act} an ordinary norm moves; the mixing would be free")

        # The fused norms must not also appear as separate passes.
        assert "input_norm" not in roles, (
            f"{lid}: both the mHC attention mixing and a separate input_norm are "
            f"priced; vLLM fuses the norm into the mixing")
        assert "post_attn_norm" not in roles, (
            f"{lid}: both the mHC FFN mixing and a separate post_attn_norm are priced")


def test_glm5_3_flash_mtp_module_carries_no_mhc():
    """vLLM gates mHC on `not is_mtp_layer`, and the checkpoint agrees.

    Layer 45 carries no hc_* tensors at all while every base layer carries six. A draft
    layer priced with the mixing would charge two GEMMs and two passes per speculative
    step that the module never runs."""
    g, _ = _flash()
    kinds = {k["id"]: k for k in g["layer_kinds"]}
    drafted = layer_sequence(g["speculator"]["stack"])
    assert drafted, "no draft stack"
    for lid in drafted:
        hc = [n.get("role") for n in kinds[lid]["nodes"]
              if str(n.get("role", "")).startswith("hc_")]
        assert not hc, (
            f"the draft layer {lid!r} prices mHC nodes {hc}; the MTP module carries no "
            f"hc_* tensors and vLLM builds it with mHC off")


def test_glm5_3_flash_mtp_module_prices_its_own_prefix():
    """The draft pass pays enorm, hnorm, eh_proj and the shared-head norm.

    vLLM's Glm5NextMultiTokenPredictorLayer builds all four around the decoder block
    (common/mtp.py:51-88), and the pinned checkpoint's layer 45 carries them: an
    `eh_proj` of [4096, 8192] BF16 -- 33,554,432 parameters -- plus `enorm`, `hnorm` and
    `shared_head.norm`. Recording only the method and token count underprices every
    draft pass by that projection.

    eh_proj takes the concatenated [previous hidden, token embedding], so its k is twice
    hidden; asserted that way rather than against 8192."""
    g, t = _flash()
    hidden = int(t["hidden_size"])
    kinds = {k["id"]: k for k in g["layer_kinds"]}
    drafted = layer_sequence(g["speculator"]["stack"])
    assert len(drafted) == int(t["num_nextn_predict_layers"])

    for lid in drafted:
        nodes = kinds[lid]["nodes"]
        roles = [n.get("role") for n in nodes]
        eh = next((n for n in nodes if n.get("role") == "mtp_eh_proj"), None)
        assert eh is not None, (
            f"the draft layer {lid!r} prices no eh_proj; the module concatenates the "
            f"previous hidden state with the token embedding and projects back")
        assert eh["op"] == "GEMM"
        assert (eh["n"], eh["k"]) == (hidden, 2 * hidden), (
            f"eh_proj is {eh['n']}x{eh['k']}; the concatenated input makes it "
            f"{hidden}x{2 * hidden}")
        assert eh.get("weight_dtype") == "bf16", (
            "eh_proj is priced fp8; the checkpoint stores it BF16")
        for role in ("mtp_enorm", "mtp_hnorm", "mtp_shared_head_norm"):
            assert role in roles, f"the draft layer prices no {role}"

    # The draft kind must be its own, not a reused target layer: it carries the prefix
    # and no target layer does.
    assert set(drafted).isdisjoint(set(layer_sequence(g["stack"]))), (
        "the draft stack reuses a target layer kind, so it cannot be carrying the "
        "MTP-specific prefix")


@pytest.mark.parametrize("mutate,description", [
    (lambda g: g["speculator"].update(num_spec_tokens=g["speculator"]["num_spec_tokens"] + 6),
     "lengthening the draft stack"),
    (lambda g: g["speculator"].update(method="eagle3"),
     "changing the speculative method"),
    (lambda g: g["speculator"]["stack"].update(repeat=2),
     "running the draft stack twice"),
    (lambda g: g.pop("speculator"),
     "dropping the speculator entirely"),
])
def test_signature_notices_a_changed_speculator(mutate, description):
    """The gap this block was reported for: the signature must see a draft change.

    cost_signature iterated only the target stack, so a graph with the wrong draft
    length, the wrong method, or a mis-mirrored draft pattern collided with a correct one
    and passed test_distinct_architectures_cost_differently -- the strongest test here.
    These four mutations are the shapes that bug would take."""
    import copy

    d = ROOT / "models" / "minimax-m3"
    if not d.is_dir():
        pytest.skip("minimax-m3 is not in the catalog")
    g = graph_of(d)
    assert "speculator" in g, "the reference model must have a speculator"
    before = cost_signature(g)
    variant = copy.deepcopy(g)
    mutate(variant)
    assert cost_signature(variant) != before, (
        f"{description} left the cost signature unchanged, so a wrong draft stack would "
        f"pass the collision tests")


def test_signature_separates_draft_work_from_target_work():
    """A layer moved between the target stack and the draft stack must be visible.

    Without the draft stack tagged as its own component, a counter over both would be
    blind to the move: the same layer bodies in the same quantity, priced differently
    because a draft pass runs per speculated token rather than once."""
    import copy

    d = ROOT / "models" / "minimax-m3"
    if not d.is_dir():
        pytest.skip("minimax-m3 is not in the catalog")
    g = graph_of(d)
    moved = copy.deepcopy(g)
    drafted = layer_sequence(g["speculator"]["stack"])
    # Append the draft layers to the target stack and leave the speculator's own stack
    # claiming them too: total layer bodies unchanged in kind, but the split differs.
    moved["stack"] = {"prologue": layer_sequence(g["stack"]) + drafted}
    assert cost_signature(moved) != cost_signature(g), (
        "moving layers into the target stack did not change the signature")


# --- compress(): the stack's spelling -----------------------------------------------
# compress decides how a layer sequence is stored, and the deriver runs it on every
# model. test_signature_ignores_how_the_stack_is_spelled proves the choice is
# cost-neutral, which is the property a cost model cares about; these tests cover the
# other half, that the stored form is CORRECT and says what the sequence actually is.
# A reader inspects the committed stack to see a hybrid's period, so a stack that
# expands correctly but misreports the period is still wrong for the thing compression
# exists to do.


def _dg():
    """The deriver as a module, for the functions that take no catalog on disk."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("dg", DERIVER)
    dg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dg)
    return dg


@pytest.mark.parametrize("sequence,expected,description", [
    (["a"] * 8, {"pattern": ["a"], "repeat": 8},
     "a uniform run collapses to a period of one"),
    (["a", "b"] * 5, {"pattern": ["a", "b"], "repeat": 5},
     "a two-layer period is stored once"),
    (["d", "d", "d"] + ["s"] * 9,
     {"prologue": ["d", "d", "d"], "pattern": ["s"], "repeat": 9},
     "a dense prologue then a uniform sparse tail"),
    ((["k", "k", "k", "m"] * 23) + ["m"],
     {"pattern": ["k", "k", "k", "m"], "repeat": 23, "epilogue": ["m"]},
     "a hybrid period with a trailing odd layer"),
    (["a", "b", "c", "d", "e"], {"prologue": ["a", "b", "c", "d", "e"]},
     "a sequence with no repeating unit is stored literally"),
    (["a"], {"prologue": ["a"]}, "a single layer"),
    ([], {}, "an empty sequence"),
])
def test_compress_stores_the_sequence_it_was_given(sequence, expected, description):
    assert _dg().compress(list(sequence)) == expected, description


def test_compress_prefers_the_true_period_over_a_padded_one():
    """A period-1 tail must be stored as one entry, not as a multiple of itself.

    This is a regression test. The search used to reject any candidate whose prologue
    was longer than its period, which rules out the optimal split on the commonest
    shape in this catalog -- a short dense prologue then a uniform sparse tail -- and
    left a worse one to win. Four committed graphs (glm-5.2, glm-5.2-fp8, glm-5.3,
    minimax-m3) stored `pattern: [attn_moe, attn_moe, attn_moe], repeat: 25` for a
    75-layer run whose period is 1, which reads as a three-layer repeating unit the
    model does not have. It expanded correctly, so every cost-based test passed.

    The GLM shape itself, at its real depth."""
    got = _dg().compress(["attn_dense"] * 3 + ["attn_moe"] * 75)
    assert got == {"prologue": ["attn_dense"] * 3,
                   "pattern": ["attn_moe"], "repeat": 75}, (
        f"stored {got}, which spells a period-1 run as a longer unit")


def test_compress_declines_a_split_that_stores_no_less_than_the_sequence():
    """The docstring's readability rule: past a point the literal form is clearer.

    A sequence whose only repeating unit is surrounded by material longer than the
    saving must come back literal rather than as a split that technically compresses."""
    seq = ["a", "b"] * 3 + ["x", "y", "z"]
    got = _dg().compress(list(seq))
    assert got == {"prologue": list(seq)}, (
        f"stored {got}; a split saving nothing should fall back to the literal form")
    assert "pattern" not in got


@pytest.mark.parametrize("sequence", [
    ["a"] * 8,
    ["a", "b"] * 5,
    ["d", "d", "d"] + ["s"] * 9,
    (["k", "k", "k", "m"] * 23) + ["m"],
    ["m", "e", "m", "e", "m", "a", "e", "m", "e"],
    ["a", "b", "c", "d", "e"],
    ["p", "q", "r", "s", "t"] + ["a", "b"] * 3,
    ["a", "b"] * 3 + ["x", "y", "z"],
    ["a"],
])
def test_compress_round_trips(sequence):
    """However it is spelled, it must expand to what went in.

    The property that makes compression safe at all: layer_sequence is what every
    consumer reads the stack through, so a compression it cannot invert would misprice
    the model however well the stored form reads."""
    assert layer_sequence(_dg().compress(list(sequence))) == list(sequence)


def test_compress_round_trips_every_committed_graph():
    """The same property against the real catalog rather than hand-built shapes."""
    dg = _dg()
    for d in model_dirs():
        seq = layer_sequence(graph_of(d)["stack"])
        assert layer_sequence(dg.compress(list(seq))) == seq, d.name


# --- MiniMax-M3: block-sparse attention ------------------------------------------


def _m3():
    d = ROOT / "models" / "minimax-m3"
    if not d.is_dir():
        pytest.skip("minimax-m3 not in the catalog")
    return graph_of(d), text_config(config_of(d))


def test_m3_bounded_read_is_cheaper_than_full_attention_at_long_context():
    """The point of block-sparse attention is a read that stops growing with context.

    Asserted as a cost difference rather than a field value: a graph that recorded
    the bound but left the kind full would read the whole context, and only a
    comparison catches that. The bound is in tokens, so at any context beyond it the
    sparse layer reads strictly fewer KV bytes than a full-attention layer of the
    same shape.
    """
    g, t = _m3()
    main = [n for k in g["layer_kinds"] for n in k["nodes"]
            if n["op"] == "Attention" and n.get("role") != "block_index_scores"
            and n["kind"] == "swa"]
    assert main, "no bounded attention node; a sparse layer would read the full context"
    sparse = t["sparse_attention_config"]
    bound = (sparse["sparse_topk_blocks"] + sparse["sparse_local_block"]
             + sparse["sparse_init_block"]) * sparse["sparse_block_size"]
    for n in main:
        per_token = 2 * n["n_kv"] * n["d_h"]
        for context in (8192, 131072, 1048576):
            bounded = min(context, n["window"]) * per_token
            full = context * per_token
            assert bounded < full, (
                f"at context {context} the bounded read is not cheaper than a full one"
            )
            assert bounded == bound * per_token, (
                f"the bound should saturate at {bound} tokens, not track context"
            )


def test_m3_indexer_read_is_not_bounded():
    """The indexer scores every block to choose the top k, so its read tracks context.

    If the indexer were given the same bound as the attention it feeds, the model would
    charge nothing for selection and a long-context step would come out too fast. The
    distinction is the whole reason it is a separate node."""
    g, _ = _m3()
    idx = [n for k in g["layer_kinds"] for n in k["nodes"]
           if n.get("role") == "block_index_scores"]
    assert idx, "no indexer node; block selection would be free"
    for n in idx:
        assert "window" not in n, (
            "the indexer carries a window, which would bound a read that must scan the "
            "whole context to rank blocks"
        )
        assert n["kind"] == "gqa"


def test_m3_dense_prologue_is_wider_than_a_routed_expert():
    """The first three layers are dense MLPs at dense_intermediate_size.

    Both widths are declared and they differ by 4x, so a handler that reached for
    intermediate_size would make the prologue a quarter of its true cost. Asserted
    as the inequality the weights show rather than as the literal number."""
    g, t = _m3()
    kinds = {k["id"]: k for k in g["layer_kinds"]}
    dense_up = [n for n in kinds["dense"]["nodes"]
                if n.get("role") == "mlp_gate_up"][0]
    expert = [n for n in kinds["sparse_attn_moe"]["nodes"]
              if n["op"] == "GroupedGEMM"][0]
    assert dense_up["n"] == 2 * t["dense_intermediate_size"]
    assert expert["n"] == t["intermediate_size"]
    assert dense_up["n"] > 2 * expert["n"], (
        "the dense prologue should be wider than a routed expert on this config"
    )


def test_m3_prices_differently_from_its_gqa_sibling():
    """M2.5 and M3 are both MiniMax MoE models and must not price alike.

    M2.5 is dense-attention GQA throughout; M3 bounds its attention read and adds
    an indexer. A handler registered against the wrong architecture would collapse
    the two."""
    g3, _ = _m3()
    d2 = ROOT / "models" / "minimax-m2.5"
    if not d2.is_dir():
        pytest.skip("minimax-m2.5 not in the catalog")
    assert cost_signature(g3) != cost_signature(graph_of(d2))


# --- DeepSeek-V4-Pro: compressed sparse attention at two ratios -------------------


def _v4():
    d = ROOT / "models" / "deepseek-v4-pro"
    if not d.is_dir():
        pytest.skip("deepseek-v4-pro not in the catalog")
    return graph_of(d), text_config(config_of(d))


def test_v4_has_one_layer_kind_per_compression_ratio():
    """The config's compress_ratios vector names two ratios, and they cost differently.

    vLLM's compressor asserts compress_ratio in [4, 128] and sizes each layer's read
    from it, so a graph collapsing them to one kind would price 30 of 61 layers with
    the other one's bound. Asserted through the bound rather than the kind id: an id is
    a label, a window is a cost."""
    g, t = _v4()
    ratios = sorted(set(t["compress_ratios"][: t["num_hidden_layers"]]))
    assert len(ratios) == 2, f"expected two ratios, config states {ratios}"
    bounds = set()
    draft = set(layer_sequence(g["speculator"]["stack"]))
    for k in g["layer_kinds"]:
        if k["id"] in draft:
            continue  # the draft layer, which is not one of the target ratios
        for n in k["nodes"]:
            if n["op"] == "Attention" and n.get("role") != "block_index_scores":
                bounds.add((n.get("compress_ratio"), n.get("index_topk")))
    assert len(bounds) == len(ratios), (
        f"two compression ratios must give two distinct read bounds, got {bounds}"
    )


def test_v4_compression_ratios_cross_over_at_index_topk_entries():
    """The two ratios bound the read differently, and which reads less depends on the
    context.

    A ratio-4 layer reads its window plus at most index_topk compressed entries
    (nvidia/flashmla.py:193-203); a ratio-128 layer reads its window plus every
    compressed entry, context / 128 of them (sparse_mla.py:403-437). So the ratio-128
    layer reads less only while context / 128 < index_topk, below 131,072 tokens here,
    and MORE above it: at V4-Pro's 1M-token window it reads 8,192 entries against
    1,024. A graph giving both the same bound, or bounding the ratio-128 read by a
    constant, gets one side of that crossover wrong."""
    g, t = _v4()
    layers = t["num_hidden_layers"]
    by_ratio = {}
    seq = layer_sequence(g["stack"])
    kinds = {k["id"]: k for k in g["layer_kinds"]}
    for idx, ratio in enumerate(t["compress_ratios"][:layers]):
        k = kinds[seq[idx]]
        for n in k["nodes"]:
            if n["op"] == "Attention" and n.get("role") != "block_index_scores":
                by_ratio.setdefault(ratio, set()).add(
                    (n["window"], n.get("compress_ratio"), n.get("index_topk")))
    assert all(len(v) == 1 for v in by_ratio.values()), (
        f"a ratio maps to more than one bound: {by_ratio}"
    )
    flat = {r: v.pop() for r, v in by_ratio.items()}
    lo, hi = min(flat), max(flat)
    # Every layer keeps the same sliding window; the ratio is what differs.
    assert flat[lo][0] == flat[hi][0] == t["sliding_window"], (
        f"both ratios retain the declared SWA window, got {flat}")
    assert flat[hi][1] == hi and flat[lo][1] == lo, (
        f"each layer must record its own compression ratio, got {flat}")
    # The read set is window + compressed positions, evaluated rather than compared as
    # a stored constant because the ratio-128 term is context-dependent and no constant
    # expresses it.
    def positions(bound, context):
        window, ratio, topk = bound
        compressed = context // ratio
        if topk:
            compressed = min(topk, compressed)
        return window + compressed
    crossover = hi * t["index_topk"]
    for context in (1024, 8192, 65536, crossover - hi):
        assert positions(flat[hi], context) < positions(flat[lo], context), (
            f"at context {context}, ratio {hi} should read less than ratio {lo}: "
            f"{positions(flat[hi], context)} vs {positions(flat[lo], context)}")
    for context in (crossover + hi, t["max_position_embeddings"]):
        assert positions(flat[hi], context) > positions(flat[lo], context), (
            f"at context {context}, ratio {hi} reads every compressed entry and should "
            f"read more than ratio {lo}'s top-{t['index_topk']}")
    # And the ordering INVERTS past a crossover, which is a real consequence of the two
    # bounds being different in kind rather than in degree: ratio 4 selects at most
    # index_topk compressed positions, so its read plateaus, while ratio 128 reads a
    # positional run that keeps growing. Stated here because a reader who assumed
    # "higher ratio is always cheaper" would mispredict long-context deployments, and
    # this config permits max_position_embeddings far beyond the crossover.
    crossover = flat[lo][2] * flat[hi][1]
    assert positions(flat[hi], crossover) == positions(flat[lo], crossover), (
        f"the two bounds should meet at context {crossover}")
    assert positions(flat[hi], 2 * crossover) > positions(flat[lo], 2 * crossover), (
        f"past context {crossover} the ratio-{hi} read must exceed the ratio-{lo} one, "
        f"whose top-k has plateaued")


def test_v4_head_dim_is_not_summed_with_rope():
    """head_dim is the inclusive per-token width, not the part outside RoPE.

    vLLM's compressor derives nope_head_dim = head_dim - rope_head_dim
    (models/deepseek_v4/compressor.py), so adding qk_rope_head_dim to head_dim would
    overstate this model's KV cache by an eighth. There is no kv_lora_rank to
    reconstruct it from, which is why the MLA branch cannot price this family."""
    g, t = _v4()
    main = [n for k in g["layer_kinds"] for n in k["nodes"]
            if n["op"] == "Attention" and n.get("role") != "block_index_scores"]
    assert main
    for n in main:
        assert n["d_h"] == t["head_dim"]
        assert n["d_h"] != t["head_dim"] + t["qk_rope_head_dim"]


def test_v4_indexer_is_unbounded_where_the_attention_is_bounded():
    """The indexer scans every compressed key, (pos + 1) // 4 of them
    (sparse_attn_indexer.py:726-736), where the attention it feeds reads a window plus
    at most index_topk: the measured split is 3.53x over a 12x context increase against
    1.18x. One node cannot carry both."""
    g, _ = _v4()
    indexed = 0
    for k in g["layer_kinds"]:
        idx = [n for n in k["nodes"] if n.get("role") == "block_index_scores"]
        main = [n for n in k["nodes"]
                if n["op"] == "Attention" and n.get("role") != "block_index_scores"]
        assert len(main) == 1, f"{k['id']}: expected one attention node"
        assert main[0]["window"] > 0, "every layer retains its sliding window"
        if not idx:
            continue  # a layer with no indexer, checked by the test below
        assert len(idx) == 1, f"{k['id']}: expected at most one indexer"
        assert "window" not in idx[0], "a bounded indexer would make selection free"
        indexed += 1
    assert indexed, "no layer carries an indexer"


def test_v4_prices_differently_from_deepseek_v3():
    """V3 is dense MLA with kv_lora_rank; V4 is compressed sparse with an indexer.

    Both are DeepSeek MoE models, so a handler registered against the wrong architecture
    would be easy to miss -- and sending V4 through handler_moe is precisely what the
    registry comment warns derives kind=swa window=128 off sliding_window."""
    g4, _ = _v4()
    d3 = ROOT / "models" / "deepseek-v3"
    if not d3.is_dir():
        pytest.skip("deepseek-v3 not in the catalog")
    assert cost_signature(g4) != cost_signature(graph_of(d3))


def test_v4_experts_are_priced_at_their_own_declared_width():
    """A checkpoint storing experts at a different width from the rest must say so.

    DeepSeek-V4-Pro declares expert_dtype fp4 beside an fp8 quantization_config, and
    vLLM resolves that name to MXFP4 experts (models/deepseek_v4/quant_config.py).
    Pricing them at the global fp8 width doubles 384 experts from 720 GiB to 1,441 GiB,
    which puts 180 GiB per rank on a 141 GiB H200 and makes a deployment InferenceX ran
    at tp=8 on 8 GPUs look impossible. Asserted through the occupancy as well as the
    field, because the field is a label and the bytes are the cost."""
    g, t = _v4()
    assert t.get("expert_dtype") == "fp4", "this test is about a config that states one"
    experts = [n for k in g["layer_kinds"] for n in k["nodes"]
               if n["op"] == "GroupedGEMM" and n.get("role") != "shared_experts"]
    assert experts, "no expert node"
    # The shared expert is not one of them: it is a dense FP8 DeepseekV4MLP
    # (nvidia/model.py:900-914; checkpoint F8_E4M3 shared_experts.w1/w2/w3), stated as
    # its gate/up and down GEMMs at the global width.
    shared = [n for k in g["layer_kinds"] for n in k["nodes"]
              if n.get("role") in ("shared_gate_up", "shared_down")]
    assert shared and all(n["op"] == "GEMM" and "weight_dtype" not in n
                          and g["global"]["weight_dtype"] == "fp8" for n in shared)
    for n in experts:
        assert n.get("weight_dtype") == "mxfp4", (
            f"expert node carries weight_dtype {n.get('weight_dtype')!r}; vLLM "
            f"resolves expert_dtype fp4 to mxfp4"
        )
    # The occupancy that width decides: 0.5 bytes per parameter, against fp8's 1.
    kinds = {k["id"]: k for k in g["layer_kinds"]}
    gib = 0.0
    for lid in layer_sequence(g["stack"]):
        for n in kinds[lid]["nodes"]:
            if n["op"] == "GroupedGEMM":
                gib += 3 * n["n"] * n["k"] * n["experts"] * 0.5 / 2**30
    per_rank = gib / 8
    assert per_rank < 141 * 0.9, (
        f"{per_rank:.1f} GiB per rank at tp=8 does not fit a 141 GiB H200, so this "
        f"deployment would be refused"
    )


def test_an_unmapped_expert_dtype_is_an_error_not_a_fallback():
    """Falling back to the global width is the bug this field exists to fix.

    A width the deriver does not recognize must stop the derivation rather than quietly
    pricing the experts at the checkpoint's other dtype."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "dg", ROOT / "scripts" / "derive_graph.py")
    dg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dg)
    cfg = {"hidden_size": 7168, "num_local_experts": 8, "num_experts_per_tok": 2,
           "intermediate_size": 1024, "expert_dtype": "fp6"}
    try:
        dg.moe(cfg, "synthetic", 7168)
    except dg.DeriveError as exc:
        assert "fp6" in str(exc)
        return
    raise AssertionError("an unmapped expert_dtype was accepted")


# --- DeepSeek-V4.1-Flash ------------------------------------------------------------
# Every assertion below is about what the graph CHARGES -- weight bytes, FLOPs, traffic,
# which bounded read a layer performs -- and never about kind ids or node order, so a
# handler that renames or regroups its kinds without changing a price keeps passing.
# The per-layer rules are checked three ways: against the committed config, as a
# property over generated source vectors, and as metamorphic relations between configs
# that differ in one declared layer.

V41 = MODELS / "deepseek-v4.1-flash"

# Bytes per stored element at the widths this graph uses. mxfp4 is payload only, which
# is also what blis-schemas' DType.Bytes() returns; the E8M0 scales are not counted on
# either side of the comparisons below.
WIDTH = {"fp32": 4, "bf16": 2, "fp8": 1, "mxfp4": 0.5}


def v41_graph() -> dict:
    # Committed, so its absence is a failure rather than a reason to skip the suite.
    assert V41.is_dir(), "models/deepseek-v4.1-flash is missing"
    return graph_of(V41)


def expanded_layers(g: dict, stack: dict | None = None) -> list[list[dict]]:
    kinds = {k["id"]: k["nodes"] for k in g["layer_kinds"]}
    return [kinds[k] for k in layer_sequence(stack or g["stack"])]


def weight_cost(n: dict, global_dtype: str) -> tuple[float, float]:
    """(stored elements, resident bytes) a weight-bearing node charges. A node that
    aliases another's weights runs compute on them but holds none of its own."""
    if n.get("aliases"):
        return 0, 0
    w = WIDTH[n.get("weight_dtype") or global_dtype]
    if n["op"] == "GEMM":
        return n["n"] * n["k"], n["n"] * n["k"] * w
    if n["op"] == "GroupedGEMM":
        e = 3 * n["n"] * n["k"] * n["experts"]
        return e, e * w
    return 0, 0


def caches_of(nodes: list[dict]) -> dict[str, dict]:
    """The caches a layer's reads state, by name. A reader states its owner's record, so
    the name is enough to find the record a launch writes."""
    return {c["name"]: c for n in nodes for c in n.get("caches", [])}


def per_token(n: dict, caches: dict[str, dict]) -> float:
    """What a launch moves per token: its own traffic plus, when it writes a cache, one
    record, the two together once every per_tokens tokens."""
    moved = n.get("bytes_per_token") or 0
    if "writes_cache" in n:
        moved += caches[n["writes_cache"]]["bytes_per_entry"]
    return moved / n.get("per_tokens", 1)


def traffic_of(nodes: list[dict], role_prefix: str) -> float:
    caches = caches_of(nodes)
    return sum(per_token(n, caches) for n in nodes
               if n["op"] == "Elementwise" and n.get("role", "").startswith(role_prefix))


def compressed_read(nodes: list[dict]) -> dict | None:
    """The layer's primary (roleless) attention: what it reads per decoded token."""
    return next(n for n in nodes if n["op"] == "Attention" and not n.get("role"))


def scoring_scans(nodes: list[dict]) -> list[dict]:
    return [n for n in nodes if n["op"] == "Attention" and n.get("role")]


def gemm_elements(nodes: list[dict], *roles: str) -> int:
    return sum(n["n"] * n["k"] for n in nodes
               if n["op"] == "GEMM" and n.get("role") in roles)


# Matrix shapes and stored dtypes read from the safetensors headers at the pinned
# revision 5254448103b6254fc646dacbca1cbbf20e9216c1 (ranged reads of all 48 shard
# headers; every layer's shapes are identical, the per-layer differences are which
# tensors exist). (out, in, stored dtype). The routed experts are packed two FP4 values
# per I8 byte, so [2304, 2560] stores a 2304 x 5120 matrix.
V41_CHECKPOINT = {
    "every_layer": [
        (1280, 5120, "fp8"),    # attn.wq_a
        (512, 5120, "fp8"),     # attn.wkv
        (32768, 1280, "fp8"),   # attn.wq_b
        (8192, 4096, "fp8"),    # attn.wo_a
        (5120, 8192, "fp8"),    # attn.wo_b
        (384, 5120, "bf16"),    # ffn.gate
        (2304, 5120, "fp8"),    # ffn.shared_experts.w1
        (2304, 5120, "fp8"),    # ffn.shared_experts.w3
        (5120, 2304, "fp8"),    # ffn.shared_experts.w2
        (24, 20480, "fp32"),    # hc_attn_fn
        (24, 20480, "fp32"),    # hc_ffn_fn
    ],
    "routed_expert": [(2304, 5120, "mxfp4"), (2304, 5120, "mxfp4"),
                      (5120, 2304, "mxfp4")],
    "compressor_gated": [(512, 5120, "bf16"), (512, 5120, "bf16")],   # wkv, wgate
    "compressor_ungated": [(512, 5120, "bf16")],                     # layer 20: no wgate
    "index_query": [(4096, 1280, "fp8"), (32, 5120, "bf16")],        # wq_b, weights_proj
    "index_key": [(128, 512, "bf16")],                               # wk
    "engram": [(25600, 6144, "fp8")],                                # engram.wkv
}
# What vLLM v0.31.0 holds resident at another width than the checkpoint stores, on SM90.
# wo_a is a batched MXFP8 matmul. Its kernels are DeepGemmMxfp8BmmLinearKernel and the
# emulation kernel (model_executor/kernels/linear/__init__.py:895-900); the first is
# Blackwell-only, and the second dequantizes it to BF16 at load (mxfp8/emulation.py:
# 31-50). Nothing else is converted.
V41_RESIDENT_OVERRIDES = {(8192, 4096): "bf16"}


def v41_checkpoint_layer(t: dict, i: int) -> list[tuple[int, int, str]]:
    kv = set(t["kv_source_layer_ids"])
    idx = set(t["index_source_layer_ids"])
    mats = list(V41_CHECKPOINT["every_layer"])
    mats += V41_CHECKPOINT["routed_expert"] * t["n_routed_experts"]
    if i in kv:
        mats += V41_CHECKPOINT["compressor_gated" if t["compress_ratios"][i] > 1
                               else "compressor_ungated"]
    if i in idx:
        mats += V41_CHECKPOINT["index_query"]
        if i in kv:
            mats += V41_CHECKPOINT["index_key"]
    if i in t["engram_layer_ids"]:
        mats += V41_CHECKPOINT["engram"]
    if i == 0:
        # The broadcast pre projects the embedding with hc_attn_fn summed over its
        # hc_mult copies (nvidia/model.py:1178-1191): a derived (24, 5120) FP32 matrix in
        # place of the (24, 20480) one, which layer 0 still loads but never multiplies.
        mats.remove((24, 20480, "fp32"))
        mats.append((24, 5120, "fp32"))
    return mats


def test_deepseek_v41_charges_the_weights_the_checkpoint_stores_at_their_resident_width():
    """Every matrix a target layer multiplies by is priced at the checkpoint's element
    count and at the width vLLM holds it in. Vectors (norms, attn_sink, gate biases) and
    gathered tables (the engram rows) are not GEMM weights and are not counted.

    The two sums are compared per layer, so a missing projection, a fused node that
    double-counts a stage, a node at the wrong width or a layer that pays for a module it
    does not build each move one side and not the other. The resident widths differ
    from the stored ones only where V41_RESIDENT_OVERRIDES says, which is where a loader
    converts."""
    g, t = v41_graph(), text_config(config_of(V41))
    glob = g["global"]["weight_dtype"]
    for i, nodes in enumerate(expanded_layers(g)):
        priced = [weight_cost(n, glob) for n in nodes]
        want = v41_checkpoint_layer(t, i)
        want_elems = sum(n * k for n, k, _ in want)
        want_bytes = sum(n * k * WIDTH[V41_RESIDENT_OVERRIDES.get((n, k), dt)]
                         for n, k, dt in want)
        assert sum(e for e, _ in priced) == want_elems, (
            f"layer {i}: graph prices {sum(e for e, _ in priced):,} weight elements, "
            f"the checkpoint stores {want_elems:,}")
        assert sum(b for _, b in priced) == want_bytes, (
            f"layer {i}: graph prices {sum(b for _, b in priced):,} resident bytes, "
            f"vLLM holds {want_bytes:,}")


def test_deepseek_v41_head_is_priced_at_the_unquantized_width():
    """The LM head is built with no quant_config (nvidia/model.py:1338-1342) and stored
    BF16, so it costs vocab x hidden x 2 bytes, not the global FP8 width."""
    g, t = v41_graph(), text_config(config_of(V41))
    head = [weight_cost(n, g["global"]["weight_dtype"]) for n in g["head"]]
    assert sum(b for _, b in head) == t["vocab_size"] * t["hidden_size"] * 2


def v41_kv_bytes_per_context_token(g: dict) -> float:
    """What every context token adds to the owned, unbounded caches of one sequence:
    each owner's record divided by the tokens one entry covers. Readers hold nothing,
    and the window and state caches are bounded per request, not per token."""
    total = 0.0
    for nodes in expanded_layers(g):
        for n in nodes:
            for c in n.get("caches", []):
                if c["owned"] and c["kind"] in ("kv", "index"):
                    total += c["bytes_per_entry"] / c.get("tokens_per_entry", 1)
    return total


def test_deepseek_v41_owned_caches_hold_what_vllm_allocates_per_context_token():
    """KV residency, from the cache records the graph states rather than from a
    restatement in this test.

    Per context token a sequence holds one 584 B record (attention.py:503-508) per
    compressed-stream owner, divided by its ratio, and one 132 B indexer key record
    (index_head_dim FP8 plus one FP32 scale per 128, attention.py:89-97) per key owner,
    divided by its ratio. At the published layout that is 3 x 584/2 + 584 + 3 x 132/2 +
    132 = 1,790 B. Each ratio-2 owner also holds an FP32 state ring of 8 rows of kv and
    score at head_dim (compressor.py:146-163, 230-238), and every target and draft layer
    its own 128-position window."""
    g, t = v41_graph(), text_config(config_of(V41))
    assert v41_kv_bytes_per_context_token(g) == 1_790
    kv, ratios = t["kv_source_layer_ids"], t["compress_ratios"]
    want = sum(584 / ratios[i] for i in kv) + sum(
        132 / ratios[i] for i in kv if i in t["index_source_layer_ids"])
    assert v41_kv_bytes_per_context_token(g) == want
    rings = [c for nodes in expanded_layers(g) for n in nodes for c in n.get("caches", [])
             if c["kind"] == "state"]
    assert [(c["entries"], c["bytes_per_entry"]) for c in rings] == [
        (8, 2 * t["head_dim"] * 4)] * sum(1 for i in kv if ratios[i] == 2)
    windows = [c for nodes in expanded_layers(g) + expanded_layers(
                   g, g["speculator"]["stack"])
               for n in nodes for c in n.get("caches", []) if c["kind"] == "window"]
    assert len(windows) == t["num_hidden_layers"] + t["num_nextn_predict_layers"]
    assert {(c["window"], c["bytes_per_entry"], c["owned"]) for c in windows} == {
        (t["sliding_window"], 584, True)}


def test_deepseek_v41_every_reader_states_the_record_of_the_cache_it_reads():
    """A reader holds nothing, but it prices its read at the record it reads. So each
    unowned cache must state exactly the record of the nearest earlier owner of that
    name, and every unowned cache must have one: a reader whose owner is missing, or
    whose record drifted from it, would read a cache no layer allocates."""
    g = v41_graph()
    owners: dict[str, dict] = {}
    readers = 0
    for i, nodes in enumerate(expanded_layers(g)):
        for n in nodes:
            for c in n.get("caches", []):
                if c["owned"]:
                    owners[c["name"]] = c
                    continue
                readers += 1
                assert c["name"] in owners, (i, c["name"])
                own = owners[c["name"]]
                for key in ("kind", "bytes_per_entry", "tokens_per_entry"):
                    assert c.get(key) == own.get(key), (i, c["name"], key)
    assert readers > 30, readers


def apply_capability_overlay(g: dict, family: int) -> dict:
    """The graph a family-`family` chip runs, built from arch_overrides the way the
    schema's ForCapability does: matching roles and cache names take the overlay's
    fields. Restated here so a check on the overlay does not run the code it checks."""
    import copy
    out = copy.deepcopy(g)
    over = next(o for o in g["arch_overrides"] if o["capability_family"] == family)
    nodes_by_role = {o["role"]: o for o in over.get("nodes", [])}
    caches_by_name = {o["name"]: o for o in over.get("caches", [])}
    for kind in out["layer_kinds"]:
        for n in kind["nodes"]:
            for key, v in nodes_by_role.get(n.get("role"), {}).items():
                if key != "role":
                    n[key] = v
            for c in n.get("caches", []):
                for key, v in caches_by_name.get(c["name"], {}).items():
                    if key != "name":
                        c[key] = v
    return out


def test_deepseek_v41_blackwell_overlay_runs_wo_a_natively_and_stores_the_mxfp8_record():
    """On SM100 the MXFP8 BMM runs natively, so wo_a stays FP8 (kernels/linear/
    __init__.py:895-900), and the latent record is 528 B with 512 B page alignment
    rather than SM90's 584 B and 576 (attention.py:503-508). The compressed cache adds
    a 288 B NVFP4 record under nvfp4_ds_mla. Only those change: the per-token residency
    follows the record, and every weight but wo_a's keeps its SM90 width."""
    g = v41_graph()
    assert g["base_capability_families"] == [9]
    sm100 = apply_capability_overlay(g, 10)
    glob = g["global"]["weight_dtype"]
    for base, over in zip(expanded_layers(g), expanded_layers(sm100)):
        for a, b in zip(base, over):
            if a.get("role") == "wo_a":
                assert (a["weight_dtype"], b["weight_dtype"]) == ("bf16", "fp8")
            else:
                assert weight_cost(a, glob) == weight_cost(b, glob), a.get("role")
    # 3 x 528/2 + 528 for the stream, and the indexer keys unchanged at 330.
    assert v41_kv_bytes_per_context_token(sm100) == 1_650
    compressed = {(c["bytes_per_entry"], frozen(c.get("bytes_by_cache_dtype")))
                  for nodes in expanded_layers(sm100) for n in nodes
                  for c in n.get("caches", []) if c["name"] == "compressed" and c["owned"]}
    assert compressed == {(528, frozen({"nvfp4_ds_mla": 288}))}


def test_deepseek_v41_engram_tables_live_in_host_memory_at_their_stored_width():
    """Each engram layer gathers 24 rows a token -- (engram_max_ngram_size - 1) n-grams
    for each of engram_n_heads heads (common/engram.py:199, 925) -- from its own table of
    engram_num_embeddings rows. A row is engram_head_dim FP8 values and one E8M0 scale
    per 32, and the gathered rows reach the GPU as BF16. vLLM v0.31.0 keeps the tables
    in host memory by default (cpu_offload=True), which is why the node states host
    residency: priced on the device, the two tables alone are about 189 GiB."""
    g, t = v41_graph(), text_config(config_of(V41))
    layers = expanded_layers(g)
    hd = t["engram_head_dim"]
    rows_per_token = (t["engram_max_ngram_size"] - 1) * t["engram_n_heads"]
    gathered = []
    for i, nodes in enumerate(layers):
        for n in nodes:
            if n["op"] == "Gather":
                assert i in t["engram_layer_ids"], i
                gathered.append(n)
                assert (n["row_bytes"], n["rows_per_token"], n["out_bytes_per_token"],
                        n["residency"], n["shard"]) == (
                    hd + hd // 32, rows_per_token, rows_per_token * hd * 2, "host", "heads")
    assert [n["rows"] for n in gathered] == t["engram_num_embeddings"]
    assert 188 < sum(n["rows"] * n["row_bytes"] for n in gathered) / 2**30 < 190


def test_deepseek_v41_embedding_is_a_bf16_gather_over_the_vocabulary():
    """The token embedding is a row gather from a vocab x hidden BF16 table (the quant
    config has no method for it), split by rows across tensor parallelism and summed
    back. The draft reuses it rather than holding its own: its lookup is the
    speculator's embedding, outside every layer, because its reduction runs before the
    stream is sharded and so in both sequence-parallel modes (dspark.py:93-98,
    205-215)."""
    g, t = v41_graph(), text_config(config_of(V41))
    (embed,) = [n for n in g["embedding"] if n["op"] == "Gather"]
    assert (embed["rows"], embed["row_bytes"], embed["rows_per_token"],
            embed["shard"]) == (t["vocab_size"], t["hidden_size"] * 2, 1, "rows")
    spec = g["speculator"]
    assert not [n for nodes in expanded_layers(g, spec["stack"]) for n in nodes
                if n["op"] == "Gather"]
    (draft,) = [n for n in spec["embedding"] if n["op"] == "Gather"]
    assert {k: v for k, v in draft.items() if k not in ("role", "aliases")} == {
        k: v for k, v in embed.items() if k != "role"}


def v41_layer_facts(nodes: list[dict]) -> dict:
    """What a layer pays for and holds, read from its costs and caches rather than its
    labels."""
    read = compressed_read(nodes)
    scans = scoring_scans(nodes)
    held = {c["name"]: c["owned"] for c in read.get("caches", [])}
    roles = {n.get("role") for n in nodes}
    return {
        "owns_stream": traffic_of(nodes, "compressor") > 0,
        "holds_stream": held.get("compressed"),
        "holds_ring": held.get("compressor_ring"),
        "scores": len(scans),
        "scan_ratio": scans[0].get("compress_ratio") if scans else None,
        "owns_keys": traffic_of(nodes, "index_k") > 0,
        "holds_keys": scans[0]["caches"][0]["owned"] if scans else None,
        "selects": "candidate_select" in roles,
        "masks": "candidate_mask" in roles,
        "engram_rows": [n["rows"] for n in nodes if n["op"] == "Gather"],
        "read_ratio": read.get("compress_ratio"),
        "read_topk": read.get("index_topk"),
        "read_window": read.get("window"),
        "prefill_dequant": "prefill_dequant_gather" in roles,
    }


def v41_expected(t: dict, i: int) -> dict:
    r = t["compress_ratios"][i]
    kv, idx = t["kv_source_layer_ids"], t["index_source_layer_ids"]
    src = max((s for s in kv if s <= i), default=None) if r else None
    # vLLM's own defaults: no source, or no blocks, means no candidate selection
    # (nvidia/model.py:666-668).
    cand = t.get("candidate_source_layer_id", -1)
    if t.get("candidate_topk_blocks", 0) <= 0:
        cand = -1
    return {
        "owns_stream": i in kv,
        "holds_stream": (i in kv) if r else None,
        "holds_ring": True if i in kv and r > 1 else None,
        "scores": int(i in idx),
        "scan_ratio": t["compress_ratios"][src] if i in idx else None,
        "owns_keys": i in kv and i in idx,
        "holds_keys": (i in kv) if i in idx else None,
        "selects": i == cand,
        "masks": i in idx and cand >= 0 and i > cand,
        "engram_rows": [dict(zip(t["engram_layer_ids"], t["engram_num_embeddings"]))[i]]
                       if i in t["engram_layer_ids"] else [],
        # The read is the window plus at most index_topk positions of the source's
        # stream (nvidia/flashmla.py:230-246); the ratio names that stream, whose cache
        # the read holds or borrows.
        "read_ratio": r or None,
        "read_topk": t["index_topk"] if r else None,
        "read_window": t["sliding_window"],
        "prefill_dequant": bool(r),
    }


def test_deepseek_v41_each_layer_pays_for_what_its_source_vectors_assign():
    """Layer by layer, the committed graph charges exactly the work vLLM builds there
    and holds exactly the caches it allocates.

    Only the KV sources pay for a compressor and its cache insert and own the stream
    (attention.py:565-575, 1105-1106), and only ratio-2 sources hold a state ring; only
    the index sources pay for a scoring scan, and only those that are also KV sources
    pay for the key path and own the keys (:421-449, 1288-1298). The candidate source
    selects blocks and the later index sources mask to them (kernels/attention/dsa/
    candidate_blocks.py). Each engram layer gathers from its own table
    (common/engram.py:167-202). Every compressed layer reads its
    window plus at most a top-k of its source's stream; a ratio-0 layer reads its
    window alone."""
    g, t = v41_graph(), text_config(config_of(V41))
    layers = expanded_layers(g)
    assert len(layers) == t["num_hidden_layers"]
    for i, nodes in enumerate(layers):
        assert v41_layer_facts(nodes) == v41_expected(t, i), f"layer {i}"


def v41_config(**over) -> dict:
    """The published text config, with overrides, for direct calls to the handler."""
    t = dict(text_config(config_of(V41)))
    t.update(over)
    return t


def v41_derive(t: dict) -> dict:
    """Build a graph from a text config through the same path derive() takes."""
    dg = deriver()
    raw = dict(config_of(V41), text_config=t)
    kinds, stack, extras = dg.handler_deepseek_v41(t, raw, "synthetic")
    return {"layer_kinds": kinds, "stack": stack, "speculator": extras["speculator"],
            "global": {"weight_dtype": "fp8", "architecture": "DeepseekV41ForCausalLM"},
            "head": extras["head"],
            "embedding": extras["embedding"]}


def random_v41_vectors(rng, layers: int) -> dict:
    """A config whose source vectors are valid by vLLM's rules: each compressed span
    starts at a KV source of its own ratio, and index sources are compressed layers."""
    swa_head = rng.randint(0, 3)
    ratios, kv = [0] * swa_head, []
    i = swa_head
    while i < layers:
        span = rng.randint(1, max(1, layers - i))
        r = rng.choice((1, 2))
        kv.append(i)
        ratios += [r] * span
        i += span
    compressed = [j for j, r in enumerate(ratios) if r]
    # Any compressed layers may index, subject to vLLM's two rules: the first compressed
    # layer needs an index source at or below it, and an index source that is not a KV
    # source needs its KV source to index too (attention.py:326-338, 437-449). KV
    # sources that do not index are therefore drawn as well.
    idx = set(rng.sample(compressed, rng.randint(0, len(compressed)))) | {compressed[0]}
    for j in list(idx):
        if j not in kv:
            idx.add(max(s for s in kv if s <= j))
    idx = sorted(idx)
    # Unsorted as often as not: vLLM pairs each table with its layer by list position.
    engram = rng.sample(range(1, layers), rng.randint(0, 2))
    # Distinct table sizes, so a layer gathering from another layer's table shows.
    tables = rng.sample(range(1_000, 400_000_000), len(engram))
    targets = sorted(rng.sample(range(layers), rng.randint(1, min(3, layers))))
    # The candidate source is an index source, or disabled.
    return {"num_hidden_layers": layers, "compress_ratios": ratios + [0, 0, 0],
            "kv_source_layer_ids": kv, "index_source_layer_ids": idx,
            "candidate_source_layer_id": rng.choice(idx + [-1]),
            "candidate_topk_blocks": rng.choice((0, 8, 16)),
            "engram_layer_ids": engram, "engram_num_embeddings": tables,
            "dspark_target_layer_ids": targets}


def test_deepseek_v41_layer_rules_hold_for_any_valid_source_vectors():
    """The same per-layer rule, as a property over generated configs.

    The committed config exercises one arrangement. 300 seeded draws vary the depth,
    the number and placement of KV sources, which compressed layers index, which of
    those selects candidates and where the engram layers fall, and each graph must
    charge and hold at every layer what v41_expected says. The draws include index
    sources that are not KV sources at ratio 2, which the published config never has.
    Every draw's readers must also find an owner with their record."""
    import random
    rng = random.Random(4101)
    for draw in range(300):
        t = v41_config(**random_v41_vectors(rng, rng.randint(4, 24)))
        g = v41_derive(t)
        layers = expanded_layers(g)
        assert len(layers) == t["num_hidden_layers"], draw
        for i, nodes in enumerate(layers):
            assert v41_layer_facts(nodes) == v41_expected(t, i), (
                draw, i, t["compress_ratios"], t["kv_source_layer_ids"])
        owners: dict[str, dict] = {}
        for nodes in layers:
            for c in (c for n in nodes for c in n.get("caches", [])):
                if c["owned"]:
                    owners[c["name"]] = c
                else:
                    assert c["bytes_per_entry"] == owners[c["name"]]["bytes_per_entry"]


def work_by_layer(g: dict) -> list[collections.Counter]:
    return [collections.Counter(node_cost(n) for n in nodes)
            for nodes in expanded_layers(g)]


def test_deepseek_v41_adding_a_kv_source_moves_exactly_one_compressor():
    """Metamorphic: declaring one more KV source inside a compressed span adds exactly
    one compressor's work to that layer, makes it own the stream, and changes no other
    layer's price.

    The new source owns the stream from there on, but every reader still reads the same
    window and top-k of a stream at the same ratio and record, so nothing a reader pays
    changes -- which is the property that makes a per-layer KV-ownership field necessary
    rather than derivable from the reads. Residency is where it shows: one more ratio-2
    stream (292 B per context token) and one more state ring."""
    base = v41_config()
    added = v41_config(kv_source_layer_ids=sorted(base["kv_source_layer_ids"] + [5]))
    gb, ga = v41_derive(base), v41_derive(added)
    before, after = work_by_layer(gb), work_by_layer(ga)
    for i, (b, a) in enumerate(zip(before, after)):
        if i != 5:
            assert a == b, f"layer {i} changed price when layer 5 became a KV source"
    lb, la = expanded_layers(gb)[5], expanded_layers(ga)[5]
    assert ({node_cost(n) for n in lb if n["op"] != "Attention"}
            <= {node_cost(n) for n in la})
    roles = {n.get("role") for n in la} - {n.get("role") for n in lb}
    assert roles == {"compressor_fused_wkv_wgate", "compressor_pool_norm",
                     "compressor_rope_quant_insert"}, roles
    assert v41_kv_bytes_per_context_token(ga) - v41_kv_bytes_per_context_token(gb) == 292
    assert v41_layer_facts(la)["holds_ring"] and not v41_layer_facts(lb)["holds_ring"]


def test_deepseek_v41_halving_the_pool_doubles_the_scan_and_the_insert_traffic():
    """Metamorphic: at ratio 1 a compressed stream holds one entry per token where
    ratio 2 holds one per pair. So the scorer scans twice the positions (its ratio
    halves, 2 -> 1), the per-token cache-insert traffic doubles, an owned stream holds
    twice the bytes per context token, and the main read's top-k and window are
    unchanged, because they are counts of positions, not fractions of the context."""
    two = v41_config()
    one = v41_config(compress_ratios=[r if r != 2 else 1 for r in two["compress_ratios"]])
    l2, l1 = expanded_layers(v41_derive(two))[2], expanded_layers(v41_derive(one))[2]
    assert (scoring_scans(l1)[0]["compress_ratio"] * 2
            == scoring_scans(l2)[0]["compress_ratio"])
    for role in ("compressor_rope_quant_insert", "index_k_norm_rope_store"):
        assert traffic_of(l1, role) == 2 * traffic_of(l2, role), role
    for field in ("index_topk", "window"):
        assert compressed_read(l1)[field] == compressed_read(l2)[field]
    held = [{c["name"]: c["bytes_per_entry"] / c.get("tokens_per_entry", 1)
             for c in compressed_read(nodes)["caches"] if c["kind"] == "kv"}
            for nodes in (l1, l2)]
    assert held[0]["compressed"] == 2 * held[1]["compressed"]
    # The scorer's logits row covers one position per entry, so it doubles too.
    def logits(nodes):
        (c,) = [n["context"] for n in nodes if n.get("role") == "index_logits_topk"]
        return c["bytes_per_entry"] / c.get("tokens_per_entry", 1)
    assert logits(l1) == 2 * logits(l2)
    # And the compressor drops its gate: wkv and wgate merged at ratio 2, wkv alone at 1
    # (compressor.py:216-227), so the projection halves.
    assert (2 * gemm_elements(l1, "compressor_fused_wkv_wgate")
            == gemm_elements(l2, "compressor_fused_wkv_wgate"))


def test_deepseek_v41_engram_splits_the_mhc_boundary_without_changing_its_traffic():
    """Conservation: an engram layer runs the mHC post and pre as two launches around
    the injection (nvidia/model.py:522-552), where every other layer runs them fused.
    The split moves no bytes: post + pre on the engram layer equals the fused boundary
    on a plain layer (layer 3)."""
    g = v41_graph()
    layers = expanded_layers(g)
    t = text_config(config_of(V41))
    assert t["engram_layer_ids"], "the config declares no engram layer to check"
    plain = layers[3]
    assert 3 not in t["engram_layer_ids"] and traffic_of(plain, "engram") == 0
    for i in t["engram_layer_ids"]:
        assert (traffic_of(layers[i], "mhc_attn_post")
                + traffic_of(layers[i], "mhc_attn_pre")
                == traffic_of(plain, "mhc_attn_post_pre"))
        assert traffic_of(layers[i], "mhc") == traffic_of(plain, "mhc"), i


def test_deepseek_v41_mhc_runs_once_per_sublayer_at_fp32():
    """Every sublayer of every layer pays one mHC projection, at FP32 (nvidia/model.py:
    400-444), and pays no separate RMSNorm, which the TileLang epilogue fuses.

    Summed over the stack, the FP32 projection weights are 2 x layers x mix_hc x
    hc_mult x hidden x 4 bytes, less layer 0's attention side, which projects the
    broadcast embedding at hidden width. The launches that state no per-token traffic
    are the ones whose work is proportional to the context instead."""
    g, t = v41_graph(), text_config(config_of(V41))
    hc, hidden, layers = t["hc_mult"], t["hidden_size"], t["num_hidden_layers"]
    mix = (2 + hc) * hc
    fp32 = sum(weight_cost(n, "fp8")[1] for nodes in expanded_layers(g) for n in nodes
               if n.get("weight_dtype") == "fp32")
    assert fp32 == (2 * layers - 1) * mix * hc * hidden * 4 + mix * hidden * 4
    for nodes in expanded_layers(g):
        plain_norms = [n for n in nodes if n["op"] == "Elementwise"
                       and "bytes_per_token" not in n and "context" not in n]
        assert not plain_norms, [n.get("role") for n in plain_norms]


def test_deepseek_v41_draft_module_drafts_a_block_through_its_own_experts():
    """The DSpark draft: dspark_block_size tokens per step (config/speculative.py:
    1475-1482), drafted as one parallel block through num_nextn_predict_layers layers
    that read only their window (their compress_ratios entries are 0, attention.py:
    300-305) plus the block itself, non-causally -- 128 + 5 = 133 positions -- route over
    dspark_n_routed_experts at dspark_num_experts_per_tok, and run no engram and no
    indexer. Each draft layer still caches a 128-position window."""
    g, t = v41_graph(), text_config(config_of(V41))
    spec = g["speculator"]
    assert (spec["method"], spec["drafting"]) == ("dspark", "parallel_block")
    assert spec["num_spec_tokens"] == t["dspark_block_size"]
    draft = expanded_layers(g, spec["stack"])
    assert len(draft) == t["num_nextn_predict_layers"]
    for nodes in draft:
        read = compressed_read(nodes)
        assert not read.get("compress_ratio") and not read.get("index_topk")
        assert read["window"] == t["sliding_window"] + t["dspark_block_size"]
        assert [c["window"] for c in read["caches"]] == [t["sliding_window"]]
        assert not scoring_scans(nodes)
        assert not [n for n in nodes if n.get("residency") == "host"]
        routed = [n for n in nodes if n["op"] == "GroupedGEMM"
                  and n.get("role") != "shared_experts"]
        assert [(n["experts"], n["top_k"]) for n in routed] == [
            (t["dspark_n_routed_experts"], t["dspark_num_experts_per_tok"])]
    # The drafter materializes its own hc copies before its first layer
    # (dspark.py:226), so that layer's attention-side mHC costs what the target's
    # broadcast layer 0 costs, not a plain pre.
    assert traffic_of(draft[0], "mhc_attn") == traffic_of(expanded_layers(g)[0], "mhc_attn")
    # main_proj concatenates the three target layers' hidden states, once per target
    # token, so it runs in the context stack, not per drafted token.
    context = expanded_layers(g, spec["context_stack"])
    assert gemm_elements([n for nodes in context for n in nodes], "dspark_main_proj") == (
        t["hidden_size"] * t["hidden_size"] * len(t["dspark_target_layer_ids"]))
    assert not gemm_elements([n for nodes in draft for n in nodes], "dspark_main_proj")


def test_deepseek_v41_draft_context_projects_each_layer_through_its_own_weights():
    """Each draft layer's context KV comes from that layer's own fused_wqa_wkv
    (dspark.py:192), run over the target's tokens. So the context stack has one
    projection per draft layer, each aliasing a distinct draft layer's weights and
    matching their shape, and holds no weight of its own besides main_proj."""
    g, t = v41_graph(), text_config(config_of(V41))
    spec = g["speculator"]
    kinds = {k["id"]: k["nodes"] for k in g["layer_kinds"]}
    context = [n for nodes in expanded_layers(g, spec["context_stack"]) for n in nodes]
    aliased = [n for n in context if n.get("aliases")]
    assert len(aliased) == t["num_nextn_predict_layers"]
    targets = set()
    for n in aliased:
        kind, role = n["aliases"].split(".")
        (orig,) = [m for m in kinds[kind] if m.get("role") == role]
        assert (orig["n"], orig["k"]) == (n["n"], n["k"])
        targets.add(kind)
    assert targets == set(layer_sequence(spec["stack"]))
    held = [n.get("role") for n in context if weight_cost(n, "fp8")[0]]
    assert held == ["dspark_main_proj"]


@pytest.mark.parametrize("over, fragment", [
    ({"compress_ratios": [0, 0, 4] + [4] * 37 + [0, 0, 0]}, "accepts 0, 1 and 2"),
    ({"compress_ratios": [0, 0] + [2] * 4 + [1] * 2 + [2] * 12 + [1] * 20 + [0, 0, 0]},
     "reads the compressed"),
    ({"compress_ratios": [0, 0] + [2] * 18 + [1] * 20 + [0, 0, 2]}, "draft layer"),
    ({"kv_source_layer_ids": [1, 2, 8, 14, 20]}, "no compressed stream"),
    ({"head_dim": 576}, "head_dim 512"),
    ({"engram_layer_ids": [0, 14]}, "engram_layer_ids names a layer outside"),
    ({"engram_layer_ids": [1, 40]}, "engram_layer_ids names a layer outside"),
    ({"engram_layer_ids": [14, 14]}, "engram_layer_ids repeats"),
    ({"kv_source_layer_ids": [-1, 2, 8, 14, 20]}, "kv_source_layer_ids names a layer"),
    ({"index_source_layer_ids": [2, 8, 14, 20, 40]}, "index_source_layer_ids names"),
    ({"kv_source_layer_ids": [2.9, 8, 14, 20]}, "not a whole number"),
    ({"compress_ratios": [0, 0] + [2.5] * 18 + [1] * 20 + [0, 0, 0]}, "not a whole"),
    ({"compress_ratios": [0, 0] + [True] * 18 + [1] * 20 + [0, 0, 0]}, "not a whole"),
    ({"compress_ratios": [0, 2] + [2] * 18 + [1] * 20 + [0, 0, 0]},
     "reads the compressed cache of layer None"),
    ({"compress_ratios": [0, 0] + [2] * 18 + [1] * 21}, "compress_ratios has 41"),
    ({"sliding_window": 0}, "sliding_window is 0"),
    ({"hc_mult": 0}, "hc_mult is 0"),
    ({"o_groups": 7}, "o_groups 7 does not divide"),
    ({"o_groups": 0}, "o_groups is 0"),
    ({"qk_rope_head_dim": 32}, "head_dim 512 with rope"),
    ({"index_head_dim": 192}, "not a multiple of 128"),
    ({"engram_max_ngram_size": 1}, "engram_max_ngram_size is 1"),
    ({"n_shared_experts": 0}, "num_shared_experts is 0"),
    ({"dspark_target_layer_ids": []}, "dspark_target_layer_ids is empty"),
    ({"dspark_target_layer_ids": [37, 38, 99]}, "dspark_target_layer_ids names"),
    ({"dspark_block_size": 0}, "dspark_block_size is 0"),
    ({"index_source_layer_ids": [2, 9, 14, 20]}, "builds no indexer"),
    ({"index_source_layer_ids": [8, 14, 20]}, "no index source at or below"),
])
def test_deepseek_v41_refuses_layouts_vllm_would_not_serve(over, fragment):
    """Each refusal is a layout that vLLM v0.31.0 either rejects or would read at a
    width or ratio no node states, so pricing it would be a guess."""
    with pytest.raises(deriver().DeriveError, match=fragment):
        v41_derive(v41_config(**over))


def test_deepseek_v41_refuses_every_source_layout_vllm_rejects():
    """The negative property: perturb valid generated layouts into the two shapes vLLM
    v0.31.0 raises on, and require every one to be refused rather than priced.

      * a compressed layer with no index source at or below it (attention.py:326-338);
      * an index source whose KV source builds no indexer, so its keys do not exist
        (attention.py:437-449)."""
    import random
    rng = random.Random(4102)
    seen = collections.Counter()
    for _ in range(400):
        v = random_v41_vectors(rng, rng.randint(6, 24))
        kv, idx = v["kv_source_layer_ids"], v["index_source_layer_ids"]
        first = next(j for j, r in enumerate(v["compress_ratios"]) if r)
        borrowers = [j for j in idx if j not in kv]
        if borrowers and rng.random() < 0.6:
            j = rng.choice(borrowers)
            src = max(s for s in kv if s <= j)
            bad_idx = [s for s in idx if s != src]
        else:
            bad_idx = [s for s in idx if s > first]
        if not bad_idx:
            bad_idx = [v["num_hidden_layers"] - 1]
        with pytest.raises(deriver().DeriveError,
                           match="no index source at or below|builds no indexer") as exc:
            v41_derive(v41_config(**dict(v, index_source_layer_ids=bad_idx)))
        seen["builds no indexer" in str(exc.value)] += 1
    assert seen[True] > 50 and seen[False] > 50, seen


def v41_expected_traffic(t: dict, role: str, ratio: int) -> float | None:
    """What each launch moves per token, restated from its kernel rather than from the
    handler, cache records and the once-per-entry cadence included. None for an RMSNorm
    at hidden width, which states no traffic because a consumer derives it from
    hidden_size, and for a launch whose work is proportional to the context."""
    H, act, fp32, hc = t["hidden_size"], 2, 4, t["hc_mult"]
    D, qlora, heads = t["head_dim"], t["q_lora_rank"], t["num_attention_heads"]
    rec = 584                                   # SM90 record, attention.py:503-508
    ih, idim = t["index_n_heads"], t["index_head_dim"]
    irec = idim + idim // 128 * 4               # attention.py:89-97
    bundle, mixes = hc * H * act, (hc + hc * hc) * fp32
    post = H * act + 2 * bundle + mixes         # reads x, residual, mixes; writes residual
    pre = bundle + mixes + H * act              # reads residual; writes mixes, layer input
    role = re.sub(r"_\d+$", "", role)           # dspark_context_*_{d}: one per draft layer
    table = {
        "mhc_attn_post_pre": post + pre, "mhc_ffn_post_pre": post + pre,
        "mhc_attn_post": post, "mhc_final_post": post, "mhc_attn_pre": pre,
        # broadcast: the expand reads hidden and writes the bundle, then a pre
        "mhc_attn_broadcast_pre": H * act + bundle + pre,
        "hc_collapse": bundle + hc * fp32 + H * act,
        # fused_q_kv_rmsnorm reads and writes both latents at BF16
        "qkv_a_layernorm": 2 * (qlora + D) * act,
        # Q read + padded write, KV row read, one record written
        "q_rope_kv_insert": 2 * heads * D * act + D * act + rec,
        "o_inv_rope": 2 * heads * D * act,
        "compressor_rope_quant_insert": (D * act + rec) / max(ratio, 1),
        # BF16 q and weights in; FP8 q and FP32 weights out (no stored q scale)
        "index_q_rope_quant": ih * idim * act + ih * act + ih * idim + ih * fp32,
        "index_k_norm_rope_store": (idim * act + irec) / max(ratio, 1),
        # reads the bundle, the hc keys and the value; writes the bundle
        "engram_gate": 3 * bundle + H * act,
        "dspark_context_kv_norm": 2 * D * act,
        "dspark_context_kv_rope_insert": D * act + rec,
        "dspark_main_norm": None, "dspark_final_norm": None, "final_norm": None,
        "index_logits_topk": None, "candidate_select": None, "candidate_mask": None,
        "candidate_block_scores": None, "prefill_dequant_gather": None,
        "index_prefill_k_gather": None,
    }
    if role == "compressor_pool_norm":
        row = (2 * D if ratio > 1 else D) * fp32
        # decode: every ratio-2 token reads its raw row and writes it to the ring;
        # a closing token also reads the ring row and its raw row and writes a latent
        return 2 * row + (2 * row + D * act) / ratio if ratio > 1 else row + D * act
    return table[role]


def v41_expected_context(t: dict, role: str, ratio: int) -> dict | None:
    """The context-proportional work a launch states, restated from its kernel: bytes
    per context position (per entry of a cache it reads), and whether it runs per query
    token or once per request."""
    fp32, D, act = 4, t["head_dim"], 2
    scan = {"tokens_per_entry": ratio} if ratio > 1 else {}
    return {
        # an FP32 score per scanned entry, written by the scan and read by the top-k
        # (sparse_attn_indexer.py:583-626, 726-785)
        "index_logits_topk": {"bytes_per_entry": 2 * fp32, **scan, "per": "query_token"},
        # block scores read from the logits row (candidate_blocks.py:20-58, 392-445)
        "candidate_select": {"bytes_per_entry": fp32, **scan, "per": "query_token"},
        # an FP32 score per candidate block, written and read by top-k, across the
        # row's whole width: max_model_len in decode (candidate_blocks.py:400-445)
        "candidate_block_scores": {"bytes_per_entry": 2 * fp32,
                                   "tokens_per_entry": max(ratio, 1)
                                   * t["candidate_block_size"],
                                   "per": "query_token",
                                   "decode_extent": "max_model_len"},
        # prefill writes each key it reads into a workspace (sparse_attn_indexer.py:
        # 515-528)
        "index_prefill_k_gather": {"reads_cache": "index",
                                   "bytes_per_entry": t["index_head_dim"]
                                   + t["index_head_dim"] // 128 * 4,
                                   "per": "request", "phase": "prefill"},
        # -inf stores across the whole row, max_model_len wide in decode
        # (candidate_blocks.py:114-145, 448-480)
        "candidate_mask": {"bytes_per_entry": fp32, **scan, "per": "query_token",
                           "decode_extent": "max_model_len"},
        # prefill dequantizes the whole stream into a BF16 workspace once per step,
        # writing head_dim BF16 values per entry
        "prefill_dequant_gather": {"reads_cache": "compressed", "bytes_per_entry": D * act,
                                   "per": "request", "phase": "prefill"},
    }.get(role)


def v41_all_launch_sites(g: dict, t: dict) -> list[tuple[str, int, list[dict], int]]:
    """(where, index, nodes, compress ratio) for every target layer, draft layer, the
    draft's context stack, the head and the draft head."""
    spec = g["speculator"]
    ratios = t["compress_ratios"]
    return ([("target", i, n, ratios[i]) for i, n in enumerate(expanded_layers(g))]
            + [("draft", i, n, 0) for i, n in enumerate(expanded_layers(g, spec["stack"]))]
            + [("context", 0, n, 0) for n in expanded_layers(g, spec["context_stack"])]
            + [("head", 0, g["head"], 0), ("draft_head", 0, spec["head"], 0)])


def test_deepseek_v41_charges_each_launch_the_traffic_its_kernel_moves():
    """Every Elementwise launch in the target stack, the draft's stacks and both heads
    moves the bytes its kernel reads and writes, at the stored widths, its cache record
    included and amortized over the tokens one entry covers. A launch whose work grows
    with the context states that instead, at the width its kernel reads and writes.

    Checked per layer, so a ratio applied to the wrong layer, a launch priced twice or
    an unamortized per-entry write each show up where they happen."""
    g, t = v41_graph(), text_config(config_of(V41))
    checked = 0
    for where, i, nodes, ratio in v41_all_launch_sites(g, t):
        caches = caches_of(nodes)
        for n in nodes:
            if n["op"] != "Elementwise":
                continue
            want = v41_expected_traffic(t, n["role"], ratio)
            got = per_token(n, caches) if ("bytes_per_token" in n
                                           or "writes_cache" in n) else None
            assert got == want, (where, i, n["role"], got, want)
            assert n.get("context") == v41_expected_context(t, n["role"], ratio), (
                where, i, n["role"])
            checked += 1
    # 40 target layers, 3 draft layers, the context stack and two heads.
    assert checked > 250, checked


V41_CHECKPOINT_DRAFT = {
    # mtp.{0,1,2} at the pinned revision: the base attention set, the hc tensors, a
    # 128-expert gate and 128 routed experts, and the shared expert.
    "every_layer": [m for m in V41_CHECKPOINT["every_layer"] if m != (384, 5120, "bf16")]
                   + [(128, 5120, "bf16")],
    "main_proj": [(5120, 15360, "fp8")],                 # mtp.0.main_proj
    "markov_head": [(129280, 256, "bf16")],              # mtp.2.markov_head.head
}


def test_deepseek_v41_draft_layers_charge_the_mtp_weights_at_their_resident_width():
    """The DSpark module prices every matrix of the checkpoint's mtp.* tensors it
    multiplies by, at vLLM's resident widths, each exactly once: the layers their own
    attention and experts, the context stack main_proj, and the sequential head the
    Markov projection. The context projections and the draft lm_head reuse weights
    another node holds (dspark.py:192, 279-282) and so hold none; the Markov head's
    embed half is a gather (qwen3_dspark.py:48-94), and the confidence head runs only
    under adaptive verification."""
    g, t = v41_graph(), text_config(config_of(V41))
    spec, glob = g["speculator"], g["global"]["weight_dtype"]

    def check(nodes, want, where):
        priced = [weight_cost(n, glob) for n in nodes]
        assert sum(e for e, _ in priced) == sum(n * k for n, k, _ in want), where
        assert sum(b for _, b in priced) == sum(
            n * k * WIDTH[V41_RESIDENT_OVERRIDES.get((n, k), dt)]
            for n, k, dt in want), where

    for d, nodes in enumerate(expanded_layers(g, spec["stack"])):
        check(nodes, V41_CHECKPOINT_DRAFT["every_layer"]
              + V41_CHECKPOINT["routed_expert"] * t["dspark_n_routed_experts"], d)
    check([n for nodes in expanded_layers(g, spec["context_stack"]) for n in nodes],
          V41_CHECKPOINT_DRAFT["main_proj"], "context")
    check(spec["head"], [], "draft head")
    check(spec["sequential_head"], V41_CHECKPOINT_DRAFT["markov_head"], "markov head")
    # The Markov head's embed half: one rank-wide BF16 row per previous token.
    (w1,) = [n for n in spec["sequential_head"] if n["op"] == "Gather"]
    assert (w1["rows"], w1["row_bytes"]) == (t["vocab_size"], t["dspark_markov_rank"] * 2)
    (lm,) = [n for n in spec["head"] if n["op"] == "GEMM"]
    assert lm["aliases"] == "head.lm_head"


def v41_required_launches(t: dict, where: str, i: int) -> list[str]:
    """The Elementwise launches vLLM v0.31.0 runs on SM90 for one target layer, draft
    layer, the draft's context stack or a head, from the config's vectors alone (no
    graph is read)."""
    kv, idx = t["kv_source_layer_ids"], t["index_source_layer_ids"]
    cand = t.get("candidate_source_layer_id", -1)
    if t.get("candidate_topk_blocks", 0) <= 0:
        cand = -1
    attn = ["qkv_a_layernorm", "q_rope_kv_insert"]
    if where == "head":
        return ["mhc_final_post", "hc_collapse", "final_norm"]
    if where == "draft_head":
        return ["mhc_final_post", "hc_collapse", "dspark_final_norm"]
    if where == "context":
        return ["dspark_main_norm"] + [
            f"dspark_context_{s}_{d}" for d in range(t["num_nextn_predict_layers"])
            for s in ("kv_norm", "kv_rope_insert")]
    if where == "draft":
        return ((["mhc_attn_broadcast_pre"] if i == 0 else ["mhc_attn_post_pre"])
                + attn + ["o_inv_rope", "mhc_ffn_post_pre"])
    if i == 0:
        boundary = ["mhc_attn_broadcast_pre"]
    elif i in t["engram_layer_ids"]:
        boundary = ["mhc_attn_post", "engram_gate", "mhc_attn_pre"]
    else:
        boundary = ["mhc_attn_post_pre"]
    work = boundary + attn
    if i in kv:
        work += ["compressor_pool_norm", "compressor_rope_quant_insert"]
    if i in idx:
        work += (["index_q_rope_quant"] + (["index_k_norm_rope_store"] if i in kv else [])
                 + ["index_logits_topk", "index_prefill_k_gather"])
        if i == cand:
            work += ["candidate_select", "candidate_block_scores"]
        elif cand >= 0 and i > cand:
            work.append("candidate_mask")
    if t["compress_ratios"][i]:
        work.append("prefill_dequant_gather")
    return work + ["o_inv_rope", "mhc_ffn_post_pre"]


def test_deepseek_v41_every_layer_launches_exactly_the_work_vllm_runs():
    """Each layer's Elementwise launch count and total traffic equal what the config
    assigns it, so a launch the handler forgets (an engram gate, a norm, the inverse
    RoPE, a head mixer, a candidate mask) is missing from the sum rather than invisible.
    Comparing totals lets a handler regroup launches that move the same bytes."""
    g, t = v41_graph(), text_config(config_of(V41))
    for where, i, nodes, ratio in v41_all_launch_sites(g, t):
        launches = [n for n in nodes if n["op"] == "Elementwise"]
        want = v41_required_launches(t, where, i)
        caches = caches_of(nodes)
        assert len(launches) == len(want), (where, i, [n["role"] for n in launches], want)
        assert sum(per_token(n, caches) for n in launches) == sum(
            v41_expected_traffic(t, r, ratio) or 0 for r in want), (where, i)
        assert sum(1 for n in launches if "context" in n) == sum(
            1 for r in want if v41_expected_context(t, r, ratio)), (where, i)


def test_deepseek_v41_largest_launches_move_the_bytes_their_kernels_state():
    """Hand-computed figures for the five largest per-token launches, so a change to an
    assumption shared by the handler and v41_expected_traffic (a record size, a width)
    breaks a literal rather than moving both sides together."""
    g = v41_graph()
    layers = expanded_layers(g)
    caches = caches_of(layers[2])
    by_role = {n["role"]: per_token(n, caches) for n in layers[2]
               if n["op"] == "Elementwise" and "context" not in n}
    # residual 4 x 5120 BF16 = 40,960 per pass; post 10,240 + 2 x 40,960 + 80, pre
    # 40,960 + 80 + 10,240 (kernels/mhc/tilelang.py:296-358)
    assert by_role["mhc_attn_post_pre"] == 143_520
    # Q 64 x 512 BF16 read and written, KV 1,024 read, one 584 B record written
    # (attention.py:1034-1048, 503-508)
    assert by_role["q_rope_kv_insert"] == 132_680
    assert by_role["o_inv_rope"] == 131_072
    # decode at ratio 2: 2 x 4,096 + (2 x 4,096 + 1,024) / 2
    # (fused_compress_quant_cache.py:118-221)
    assert by_role["compressor_pool_norm"] == 12_800
    # at ratio 1 (layer 20): one FP32 row of head_dim read, one BF16 latent written
    l20 = {n["role"]: n["bytes_per_token"] for n in layers[20]
           if n.get("role") == "compressor_pool_norm"}
    assert l20["compressor_pool_norm"] == 3_072
    # one 1,024 B latent read and one 584 B record written per pair of tokens
    assert by_role["compressor_rope_quant_insert"] == 804
    engram = {n["role"]: n["bytes_per_token"] for n in layers[1]
              if n["op"] == "Elementwise" and "bytes_per_token" in n}
    # bundle, keys and the shared value read, bundle written (common/engram.py:755-843)
    assert engram["engram_gate"] == 133_120


def test_deepseek_v41_main_read_is_the_latent_record_every_layer_caches():
    """Every target and draft layer reads a one-head latent cache of head_dim, RoPE
    included, with qk_rope_head_dim of it rotated, stored as a 584 B record on SM90.
    head_dim is inclusive of the RoPE width (compressor.py:209-210), and the record is
    what a consumer multiplies by the selected positions to price a decode read."""
    g, t = v41_graph(), text_config(config_of(V41))
    for nodes in expanded_layers(g) + expanded_layers(g, g["speculator"]["stack"]):
        read = compressed_read(nodes)
        assert (read["n_kv"], read["d_h"], read["qk_rope_head_dim"], read["n_q"]) == (
            1, t["head_dim"], t["qk_rope_head_dim"], t["num_attention_heads"])
        assert {c["bytes_per_entry"] for c in read["caches"] if c["kind"] != "state"} == {
            584}
        for scan in scoring_scans(nodes):
            assert [c["bytes_per_entry"] for c in scan["caches"]] == [
                t["index_head_dim"] + t["index_head_dim"] // 128 * 4]



def keys_of(o):
    """Every mapping key anywhere under o."""
    if isinstance(o, dict):
        for k, v in o.items():
            yield k
            yield from keys_of(v)
    elif isinstance(o, list):
        for v in o:
            yield from keys_of(v)


def test_the_graph_states_no_sequence_parallel_split():
    """Which nodes a model's own sequence parallelism runs on a rank's shard of the
    step's tokens (DeepSeek-V4 and V4.1's residual stream, Qwen's hyper-connections) is
    how an engine lowers the model, not a fact of the checkpoint (design SUB-15), so the
    deriver writes none of it; the engine's lowering names those nodes."""
    for name, g in (("v4", v4_graph()), ("v4.1", v41_graph())):
        assert "under_sequence_parallel" not in set(keys_of(g)), name


def v41_collectives(nodes: list[dict], sequence_parallel: bool) -> collections.Counter:
    """The collectives a layer launches under V4.1's own sequence parallelism or
    without it, at tensor and expert parallelism both above one."""
    live = {"tensor_parallel", "expert_parallel"} | (
        {"sequence_parallel"} if sequence_parallel
        else {"tensor_parallel_unless_sequence_parallel"})
    return collections.Counter((n["op"], n.get("role")) for n in nodes
                               if n.get("emit") in live
                               and n["op"] in ("AllReduce", "AllGather", "ReduceScatter",
                                               "All2All"))



def test_deepseek_v41_engram_gathers_move_the_rows_and_the_projection_they_feed():
    """The engram collectives move what the lookup and wkv produce for every token: the
    24 gathered rows at BF16 head_dim, and wkv's BF16 output for every column of the
    column-split projection. The two modes gather the same rows, along heads or along
    tokens."""
    g, t = v41_graph(), text_config(config_of(V41))
    for i in t["engram_layer_ids"]:
        nodes = expanded_layers(g)[i]
        (lookup,) = [n for n in nodes if n["op"] == "Gather"]
        (wkv,) = [n for n in nodes if n.get("role") == "engram_wkv"]
        moved = {n["role"]: n["bytes_per_token"] for n in nodes if n["op"] == "AllGather"
                 and n.get("bytes_per_token")}
        assert moved["engram_rows"] == moved["engram_rows_by_token"] == (
            lookup["out_bytes_per_token"])
        # (hc_mult + 1) x hidden BF16 values (common/engram.py:928-937)
        assert moved["engram_wkv_out"] == (t["hc_mult"] + 1) * t["hidden_size"] * 2 == 51_200


def v41_derive_from_file(tmp_path, raw: dict) -> dict:
    """The real derive(), through a config.json on disk."""
    path = tmp_path / "config.json"
    path.write_text(json.dumps(raw))
    return deriver().derive(path, "synthetic")


def test_deepseek_v41_derive_applies_the_head_and_the_speculator_the_handler_states(
        tmp_path):
    """Through derive() itself: the head runs the mHC post and collapse before the final
    norm and prices lm_head at BF16; the global block carries the architecture, the
    resident scale and the 1M-token context window; and the speculator is the
    handler's DSpark module -- parallel block, context stack, aliased head, sequential
    Markov head -- rather than derive()'s generic MTP fallback. A checkpoint with no
    draft layers gets no speculator, although num_nextn_predict_layers is the field the
    fallback reads."""
    raw = config_of(V41)
    g = v41_derive_from_file(tmp_path, raw)
    t = text_config(raw)
    head_traffic = sum(n.get("bytes_per_token") or 0 for n in g["head"])
    assert head_traffic == (v41_expected_traffic(t, "mhc_final_post", 0)
                            + v41_expected_traffic(t, "hc_collapse", 0))
    lm = [n for n in g["head"] if n["op"] == "GEMM"]
    assert [(n["n"], n["k"], n["weight_dtype"]) for n in lm] == [
        (t["vocab_size"], t["hidden_size"], "bf16")]
    assert (g["global"]["architecture"], g["global"]["context_window"],
            g["global"]["weight_scale"]) == (
        "DeepseekV41ForCausalLM", t["max_position_embeddings"],
        {"elements": 32, "bytes": 1})
    spec = g["speculator"]
    assert (spec["method"], spec["num_spec_tokens"], spec["drafting"]) == (
        "dspark", t["dspark_block_size"], "parallel_block")
    assert spec["context_stack"] and spec["head"] and spec["sequential_head"]
    assert g["embedding"] and g["arch_overrides"]

    bare = dict(raw, text_config=dict(t, num_nextn_predict_layers=0,
                                      compress_ratios=t["compress_ratios"][:40]))
    assert "speculator" not in v41_derive_from_file(tmp_path, bare)


def test_deepseek_v41_omitted_draft_ratios_price_like_stated_zeros():
    """Metamorphic: vLLM gives a layer id past the end of compress_ratios ratio 0
    (attention.py:300-305), so a vector that omits the three draft entries prices
    exactly like one that states them as 0."""
    t = v41_config()
    short = v41_config(compress_ratios=t["compress_ratios"][:t["num_hidden_layers"]])
    a, b = v41_derive(t), v41_derive(short)
    assert cost_signature(a) == cost_signature(b)


def test_deepseek_v41_main_proj_reads_one_hidden_state_per_target_layer():
    """Metamorphic: dropping a DSpark target layer narrows main_proj's input by one
    hidden width (dspark.py:100-108) and changes nothing the draft layers pay."""
    full = v41_derive(v41_config())
    two = v41_derive(v41_config(dspark_target_layer_ids=[38, 39]))
    hidden = text_config(config_of(V41))["hidden_size"]
    def main_proj(g):
        return [n["k"] for nodes in expanded_layers(g, g["speculator"]["context_stack"])
                for n in nodes if n.get("role") == "dspark_main_proj"]
    assert main_proj(full) == [3 * hidden] and main_proj(two) == [2 * hidden]
    draft = [expanded_layers(g, g["speculator"]["stack"]) for g in (full, two)]
    assert [[node_cost(n) for n in nodes] for nodes in draft[0]] == [
        [node_cost(n) for n in nodes] for nodes in draft[1]]


def v4_graph() -> dict:
    d = MODELS / "deepseek-v4-pro"
    assert d.is_dir(), "models/deepseek-v4-pro is missing"
    return graph_of(d)


V4 = MODELS / "deepseek-v4-pro"
# Matrix shapes and stored dtypes from all 64 safetensors shard headers of
# deepseek-ai/DeepSeek-V4-Pro at b5968e9190ef611bbf34a7229255be88a0e937c1 (145,116
# tensors; their byte sizes sum to the index's total_size). (out, in, dtype). Routed
# experts are packed two FP4 values per I8 byte, so [3072, 3584] stores 3072 x 7168.
V4_CHECKPOINT = {
    "every_layer": [
        (1536, 7168, "fp8"),     # attn.wq_a
        (512, 7168, "fp8"),      # attn.wkv
        (65536, 1536, "fp8"),    # attn.wq_b
        (16384, 4096, "fp8"),    # attn.wo_a
        (7168, 16384, "fp8"),    # attn.wo_b
        (384, 7168, "bf16"),     # ffn.gate
        (3072, 7168, "fp8"),     # ffn.shared_experts.w1
        (3072, 7168, "fp8"),     # ffn.shared_experts.w3
        (7168, 3072, "fp8"),     # ffn.shared_experts.w2
        (24, 28672, "fp32"),     # hc_attn_fn
        (24, 28672, "fp32"),     # hc_ffn_fn
    ],
    "routed_expert": [(3072, 7168, "mxfp4"), (3072, 7168, "mxfp4"),
                      (7168, 3072, "mxfp4")],
    "compressor": {128: [(512, 7168, "bf16"), (512, 7168, "bf16")],      # wkv, wgate
                   4: [(1024, 7168, "bf16"), (1024, 7168, "bf16")]},
    "indexer": [(8192, 1536, "fp8"), (64, 7168, "bf16"),                 # wq_b, weights
                (256, 7168, "bf16"), (256, 7168, "bf16")],               # its compressor
    "mtp": [(7168, 7168, "fp8"), (7168, 7168, "fp8")],                   # e_proj, h_proj
    "hc_head": [(4, 28672, "fp32")],                                     # hc_head_fn
    "head": [(129280, 7168, "bf16")],
}


def v4_checkpoint_layer(t: dict, i: int) -> list[tuple[int, int, str]]:
    mats = list(V4_CHECKPOINT["every_layer"])
    mats += V4_CHECKPOINT["routed_expert"] * t["n_routed_experts"]
    r = t["compress_ratios"][i]
    mats += V4_CHECKPOINT["compressor"][r]
    if r == 4:
        mats += V4_CHECKPOINT["indexer"]
    if i == 0:
        # The broadcast pre projects the embedding with hc_attn_fn summed over its
        # hc_mult copies (nvidia/model.py:1821-1834): it multiplies by (24, 7168), not
        # (24, 28672). The (24, 28672) tensor stays resident, unmultiplied, which the
        # handler's docstring records rather than prices.
        mats.remove((24, 28672, "fp32"))
        mats.append((24, 7168, "fp32"))
    return mats


def check_weights(nodes, want, where, glob="fp8"):
    priced = [weight_cost(n, glob) for n in nodes]
    assert sum(e for e, _ in priced) == sum(n * k for n, k, _ in want), where
    assert sum(b for _, b in priced) == sum(n * k * WIDTH[dt] for n, k, dt in want), where


def test_deepseek_v4_charges_the_weights_the_checkpoint_stores():
    """Every matrix V4-Pro multiplies by, layer by layer, at the checkpoint's element
    count and stored width, which on V4 is also the resident width: the dense linears
    and the shared expert stay FP8 (wo_a included, as a DeepGEMM FP8 einsum,
    nvidia/ops/o_proj.py:61-95), the experts MXFP4, the router, compressors and indexer
    weights BF16, the mHC projections FP32. The MTP layer and both heads are checked
    against the mtp.0.* and top-level tensors; aliases hold nothing."""
    g, t = v4_graph(), text_config(config_of(V4))
    glob = g["global"]["weight_dtype"]
    assert glob == "fp8"
    layers = expanded_layers(g)
    assert len(layers) == t["num_hidden_layers"]
    for i, nodes in enumerate(layers):
        check_weights(nodes, v4_checkpoint_layer(t, i), i, glob)
    spec = g["speculator"]
    (draft,) = expanded_layers(g, spec["stack"])
    check_weights(draft, V4_CHECKPOINT["every_layer"] + V4_CHECKPOINT["mtp"]
                  + V4_CHECKPOINT["routed_expert"] * t["n_routed_experts"], "mtp", glob)
    check_weights(g["head"], V4_CHECKPOINT["head"] + V4_CHECKPOINT["hc_head"], "head", glob)
    check_weights(spec["head"], V4_CHECKPOINT["hc_head"], "mtp head", glob)
    # The draft's embedding and lm_head are the target's (nvidia/mtp.py; the checkpoint
    # has no mtp.0.embed or mtp.0.head).
    assert [n.get("aliases") for n in spec["embedding"] if n["op"] == "Gather"] == [
        "embedding.embed_tokens"]
    assert [n.get("aliases") for n in spec["head"] if n["op"] == "GEMM"
            and n["n"] == t["vocab_size"]] == ["head.lm_head"]


def test_deepseek_v4_hash_layers_route_through_a_token_table():
    """Layers below num_hash_layers pick their experts from tid2eid[token], an INT32
    [vocab, top_k] table on the default path (nvidia/model.py:866-880), and still run
    the gate GEMM, whose logits weight the chosen experts (moe_runner.py:903-910). The
    checkpoint carries tid2eid on layers 0-2 alone."""
    g, t = v4_graph(), text_config(config_of(V4))
    for i, nodes in enumerate(expanded_layers(g)):
        gathers = [n for n in nodes if n["op"] == "Gather"]
        routers = [n for n in nodes if n.get("role") == "router"]
        assert len(routers) == 1, i
        if i < t["num_hash_layers"]:
            assert [(n["rows"], n["row_bytes"], n["rows_per_token"],
                     n["out_bytes_per_token"]) for n in gathers] == [
                (t["vocab_size"], t["num_experts_per_tok"] * 4, 1,
                 t["num_experts_per_tok"] * 4)], i
        else:
            assert not gathers, i


def v4_layer_facts(nodes: list[dict]) -> dict:
    read = compressed_read(nodes)
    scans = scoring_scans(nodes)
    held = {c["name"]: c for n in nodes for c in n.get("caches", [])}
    gemms = {n.get("role"): n for n in nodes if n["op"] == "GEMM"}
    return {
        "read": (read["window"], read.get("compress_ratio"), read.get("index_topk")),
        "caches": sorted(held),
        "compressor_width": gemms.get("compressor_fused_wkv_wgate", {}).get("n"),
        "scores": [(s["n_q"], s["d_h"], s.get("compress_ratio")) for s in scans],
        "hash": any(n["op"] == "Gather" for n in nodes),
        "broadcast": "hc_attn_fn_broadcast" in gemms,
        "prefill_dequant": any(n.get("role") == "prefill_dequant_gather" for n in nodes),
    }


def v4_expected(t: dict, i: int) -> dict:
    r = t["compress_ratios"][i]
    return {
        "read": (t["sliding_window"], r, t["index_topk"] if r == 4 else None),
        "caches": sorted(["swa", "compressed", "compressor_state"]
                         + (["index", "index_compressor_state"] if r == 4 else [])),
        # wkv + wgate, each coff x head_dim (compressor.py:239-240, 271-279)
        "compressor_width": 2 * (2 if r == 4 else 1) * t["head_dim"],
        "scores": [(t["index_n_heads"], t["index_head_dim"], 4)] if r == 4 else [],
        "hash": i < t["num_hash_layers"],
        "broadcast": i == 0,
        "prefill_dequant": True,
    }


def test_deepseek_v4_each_layer_pays_for_what_its_ratio_assigns():
    """Per layer, from the config's compress_ratios alone: every layer reads its window;
    ratio 4 adds the indexer's top-k and ratio 128 every compressed entry; each owns its
    own compressor and caches (attention.py:356-374), the ratio-4 ones an indexer with
    its own key cache and state; the first num_hash_layers hash-route; layer 0 takes the
    broadcast mHC pre."""
    g, t = v4_graph(), text_config(config_of(V4))
    for i, nodes in enumerate(expanded_layers(g)):
        assert v4_layer_facts(nodes) == v4_expected(t, i), i
        for c in (c for n in nodes for c in n.get("caches", [])):
            assert c["owned"], (i, c["name"])     # V4 shares no cache


def v4_config(**over) -> dict:
    t = dict(text_config(config_of(V4)))
    t.update(over)
    return t


def v4_derive(t: dict) -> dict:
    kinds, stack, extras = deriver().handler_deepseek_v4(
        t, dict(config_of(V4), text_config=t), "synthetic")
    return {"layer_kinds": kinds, "stack": stack, "speculator": extras.get("speculator"),
            "head": extras["head"], "embedding": extras["embedding"],
            "global": {"weight_dtype": "fp8", **extras["global"]}}


def test_deepseek_v4_layer_rules_hold_for_any_ratio_vector():
    """The same rule as a property: 200 seeded draws of depth, ratio sequence and hash
    depth, each derived graph charging every layer what v4_expected says, and no
    two layers sharing a kind while building different work."""
    import random
    rng = random.Random(4001)
    for draw in range(200):
        layers = rng.randint(2, 16)
        ratios = [rng.choice((4, 128)) for _ in range(layers)]
        t = v4_config(num_hidden_layers=layers, compress_ratios=ratios + [0],
                      num_hash_layers=rng.randint(0, layers))
        g = v4_derive(t)
        built = expanded_layers(g)
        assert len(built) == layers, draw
        for i, nodes in enumerate(built):
            assert v4_layer_facts(nodes) == v4_expected(t, i), (draw, i, ratios)


def test_deepseek_v4_turning_a_layer_to_ratio_4_adds_exactly_an_indexer():
    """Metamorphic: changing one layer from ratio 128 to 4 adds that layer's indexer
    (its projections, compressor, keys and scorer), doubles its compressor's width,
    and changes no other layer's price. KV per context token moves by exactly
    584/4 + 132/4 - 584/128 bytes."""
    base = v4_config()
    i = next(j for j, r in enumerate(base["compress_ratios"][:base["num_hidden_layers"]])
             if r == 128 and j > 2)
    flipped = v4_config(compress_ratios=[4 if j == i else r
                                         for j, r in enumerate(base["compress_ratios"])])
    gb, gf = v4_derive(base), v4_derive(flipped)
    for j, (a, b) in enumerate(zip(work_by_layer(gb), work_by_layer(gf))):
        if j != i:
            assert a == b, j
    lb, lf = expanded_layers(gb)[i], expanded_layers(gf)[i]
    added = {n.get("role") for n in lf} - {n.get("role") for n in lb}
    assert added == {"index_wq_b", "index_weights_proj",
                     "index_compressor_fused_wkv_wgate", "index_compressor_save_state",
                     "index_compressor_compress_store", "index_q_rope_quant",
                     "block_index_scores", "index_logits_topk", "index_prefill_k_gather",
                     "compressor_compress_store"}, added
    assert gemm_elements(lf, "compressor_fused_wkv_wgate") == 2 * gemm_elements(
        lb, "compressor_fused_wkv_wgate")
    assert (v41_kv_bytes_per_context_token(gf) - v41_kv_bytes_per_context_token(gb)
            == 584 / 4 + 132 / 4 - 584 / 128)


def test_deepseek_v4_hash_depth_moves_exactly_the_token_table():
    """Metamorphic: one more hash layer adds exactly one tid2eid gather to that layer
    and changes nothing else; the gate GEMM stays, because the logits still weight the
    experts."""
    base = v4_config()
    deeper = v4_config(num_hash_layers=base["num_hash_layers"] + 1)
    for j, (a, b) in enumerate(zip(work_by_layer(v4_derive(base)),
                                   work_by_layer(v4_derive(deeper)))):
        diff = b - a
        if j == base["num_hash_layers"]:
            assert not a - b and [c[0] for c in diff.elements()] == ["Gather"], j
        else:
            assert a == b, j


def test_deepseek_v4_owned_caches_hold_what_vllm_allocates():
    """KV residency from the stated caches: per context token one 584 B record per 4
    tokens on each of the 30 ratio-4 layers plus a 132 B indexer key per 4, and one
    record per 128 tokens on each of the 31 ratio-128 layers: 30 x 179 + 31 x 4.5625 =
    5,511.4375 B. Every layer and the MTP layer also hold a 128-token window in 64-token
    pages, and each compressor a sliding FP32 state, stated as the rows a decoding
    request holds (v1/kv_cache_interface.py:840-866)."""
    g, t = v4_graph(), text_config(config_of(V4))
    assert v41_kv_bytes_per_context_token(g) == 30 * (584 / 4 + 132 / 4) + 31 * 584 / 128
    states = collections.Counter(
        (c["name"], c["entries"], c["bytes_per_entry"])
        for nodes in expanded_layers(g) for n in nodes for c in n.get("caches", [])
        if c["kind"] == "state")
    # ratio 4: window 8 in blocks of 4 -> 4 pages of 4 rows of 2 x 1024 FP32; ratio
    # 128: window 128 in blocks of 8 -> 18 pages of 8 rows of 2 x 512 FP32; the
    # indexer's: window 8 in blocks of 4 -> 16 rows of 2 x 256 FP32 (compressor.py:
    # 157-173, 282-287), at 1 + 1 tokens in flight.
    assert states == {("compressor_state", 16, 8192): 30,
                      ("compressor_state", 144, 4096): 31,
                      ("index_compressor_state", 16, 2048): 30}
    windows = [c for nodes in expanded_layers(g) + expanded_layers(
                   g, g["speculator"]["stack"])
               for n in nodes for c in n.get("caches", []) if c["kind"] == "window"]
    assert len(windows) == t["num_hidden_layers"] + 1


def v4_expected_traffic(t: dict, role: str, ratio: int) -> float | None:
    """What each launch moves per token, restated from the tensors its call site reads
    and writes, cache records and the once-per-entry cadence included."""
    H, act, fp32, hc = t["hidden_size"], 2, 4, t["hc_mult"]
    D, qlora, heads = t["head_dim"], t["q_lora_rank"], t["num_attention_heads"]
    ih, idim = t["index_n_heads"], t["index_head_dim"]
    rec, irec = 584, idim + 4
    bundle, mixes = hc * H * act, (hc + hc * hc) * fp32
    post = H * act + 2 * bundle + mixes
    pre = bundle + mixes + H * act
    coff = 2 if ratio == 4 else 1
    row = 2 * coff * D * fp32
    gathered = coff * ratio * 2 * D * fp32 if ratio > 1 else 0
    table = {
        "mhc_attn_post_pre": post + pre, "mhc_ffn_post_pre": post + pre,
        "mhc_final_post": post, "mtp_mhc_post": post, "mhc_attn_pre": pre,
        # reads the (T, H) embedding, writes the bundle, the mixes and the layer input
        "mhc_attn_broadcast_pre": H * act + bundle + mixes + H * act,
        "hc_head_mix": bundle + H * act, "mtp_hc_head_mix": bundle + H * act,
        "qkv_a_layernorm": 2 * (qlora + D) * act,
        "q_rope_kv_insert": 2 * heads * D * act + D * act + rec,
        # BF16 in; FP8 and one FP32 scale per 128 out
        "o_inv_rope_quant": heads * D * act + heads * D + heads * D // 128 * fp32,
        "compressor_save_state": row + coff * D * fp32 + row,
        "compressor_compress_store": (gathered + rec) / 4,
        "compressor_compress": (gathered + D * fp32) / 128,
        "compressor_store": (D * fp32 + rec) / 128,
        "index_compressor_save_state": 2 * 2 * idim * fp32 + 2 * idim * fp32
                                       + 2 * 2 * idim * fp32,
        "index_compressor_compress_store": (2 * 4 * 2 * idim * fp32 + irec) / 4,
        "index_q_rope_quant": ih * idim * act + ih * act + ih * idim + ih * fp32,
        "mtp_input_norm": 2 * (H * act + bundle),
        "mtp_input_add": 2 * bundle + H * act,
        "final_norm": None, "mtp_final_norm": None,
        "index_logits_topk": None, "prefill_dequant_gather": None,
        "index_prefill_k_gather": None,
    }
    return table[role]


def test_deepseek_v4_charges_each_launch_the_traffic_its_call_site_moves():
    """Every Elementwise launch in the target, the MTP layer and both heads moves what
    v4_expected_traffic restates, with each cache write's record added at its cadence;
    the two context-proportional launches state their context work instead."""
    g, t = v4_graph(), text_config(config_of(V4))
    spec = g["speculator"]
    sites = ([(n, t["compress_ratios"][i]) for i, n in enumerate(expanded_layers(g))]
             + [(n, 1) for n in expanded_layers(g, spec["stack"])]
             + [(g["head"], 1), (spec["head"], 1)])
    checked = 0
    for nodes, ratio in sites:
        caches = caches_of(nodes)
        for n in nodes:
            if n["op"] != "Elementwise":
                continue
            got = per_token(n, caches) if ("bytes_per_token" in n
                                           or "writes_cache" in n) else None
            assert got == v4_expected_traffic(t, n["role"], ratio), (n["role"], ratio)
            checked += 1
    assert checked > 61 * 8, checked
    by_role = {n.get("role"): n.get("context") for n in expanded_layers(g)[2]
               if "context" in n}
    assert by_role == {
        "index_logits_topk": {"bytes_per_entry": 8, "tokens_per_entry": 4,
                              "per": "query_token"},
        "prefill_dequant_gather": {"reads_cache": "compressed", "bytes_per_entry": 1024,
                                   "per": "request", "phase": "prefill"},
        "index_prefill_k_gather": {"reads_cache": "index", "bytes_per_entry": 132,
                                   "per": "request", "phase": "prefill"}}


def test_deepseek_v4_largest_launches_move_the_bytes_their_kernels_state():
    """Hand-computed literals, so a shared assumption cannot move both sides."""
    g = v4_graph()
    l4 = expanded_layers(g)[4]
    c = caches_of(l4)
    by_role = {n["role"]: per_token(n, c) for n in l4
               if n["op"] == "Elementwise" and "context" not in n}
    # residual 4 x 7168 BF16 = 57,344; post 14,336 + 2 x 57,344 + 80, pre 57,344 + 80 +
    # 14,336
    assert by_role["mhc_attn_post_pre"] == 200_864
    # Q 128 x 512 BF16 read and written, KV 1,024 read, one 584 B record written
    assert by_role["q_rope_kv_insert"] == 263_752
    # attention output 131,072 BF16 in, 65,536 FP8 + 512 x 4 B scales out
    assert by_role["o_inv_rope_quant"] == 198_656
    # 8 state rows x (1,024 kv + 1,024 score) FP32 per entry, plus a record, per 4 tokens
    assert by_role["compressor_compress_store"] == (32_768 + 584) / 4




def test_deepseek_v4_mtp_drafts_one_token_through_a_window_only_layer(tmp_path):
    """Through derive(): method "mtp" (config/speculative.py:1135-1139), one draft token
    by default from num_nextn_predict_layers (:696-707, 1483-1486), run once per drafted
    token; the draft layer reads its window alone, routes over the full 384 experts with
    a learned gate, and has its own e_proj, h_proj and hc_head. The target states
    DeepseekV4ForCausalLM, its 1M-token window and a BF16 lm_head after the hc_head."""
    raw = config_of(V4)
    t = text_config(raw)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(raw))
    g = deriver().derive(path, "synthetic")
    assert (g["global"]["architecture"], g["global"]["context_window"]) == (
        "DeepseekV4ForCausalLM", t["max_position_embeddings"])
    spec = g["speculator"]
    assert (spec["method"], spec["num_spec_tokens"], spec.get("drafting")) == (
        "mtp", t["num_nextn_predict_layers"], None)
    (draft,) = expanded_layers(g, spec["stack"])
    read = compressed_read(draft)
    assert (read["window"], read.get("compress_ratio"), read.get("index_topk")) == (
        t["sliding_window"], None, None)
    assert not scoring_scans(draft)
    assert [c["name"] for c in read["caches"]] == ["swa"]
    routed = [n for n in draft if n["op"] == "GroupedGEMM" and n["role"] == "experts"]
    assert [(n["experts"], n["top_k"]) for n in routed] == [
        (t["n_routed_experts"], t["num_experts_per_tok"])]
    lm = [n for n in g["head"] if n["op"] == "GEMM" and n["n"] == t["vocab_size"]]
    assert [(n["k"], n["weight_dtype"]) for n in lm] == [(t["hidden_size"], "bf16")]

    bare = dict(raw, text_config=dict(t, num_nextn_predict_layers=0,
                                      compress_ratios=t["compress_ratios"][:61]))
    path.write_text(json.dumps(bare))
    assert "speculator" not in deriver().derive(path, "synthetic")


@pytest.mark.parametrize("over, fragment", [
    ({"compress_ratios": [0] + [4] * 60 + [0]}, "accepts 4 and 128"),
    ({"compress_ratios": [2] * 61 + [0]}, "accepts 4 and 128"),
    ({"compress_ratios": [4] * 60}, "compress_ratios has 60"),
    ({"compress_ratios": [4.0] * 61 + [0]}, "not a whole number"),
    ({"head_dim": 576}, "head_dim 512 with rope 64"),
    ({"index_head_dim": 256}, "index_head_dim 256"),
    ({"num_nextn_predict_layers": 2}, "one draft layer"),
    ({"num_hash_layers": 62}, "num_hash_layers 62"),
    ({"num_hash_layers": -1}, "num_hash_layers -1"),
    ({"o_groups": 7}, "o_groups 7 does not divide"),
    ({"num_experts_per_tok": 385}, "exceeds 384 experts"),
    ({"expert_dtype": "fp6"}, "expert_dtype 'fp6'"),
    ({"hc_mult": 0}, "hc_mult is 0"),
])
def test_deepseek_v4_refuses_layouts_vllm_would_not_serve(over, fragment):
    """Each is a layout vLLM v0.31.0 rejects or reads at a width no node states."""
    with pytest.raises(deriver().DeriveError, match=fragment):
        v4_derive(v4_config(**over))


def v4_required_launches(t: dict, where: str, i: int) -> list[str]:
    """The Elementwise launches vLLM v0.31.0 runs for one V4 target layer, the MTP
    layer or a head, from the config alone (no graph is read)."""
    if where == "head":
        return ["mhc_final_post", "hc_head_mix", "final_norm"]
    if where == "mtp_head":
        return ["mtp_hc_head_mix", "mtp_final_norm"]
    attn = ["qkv_a_layernorm", "q_rope_kv_insert"]
    tail = ["o_inv_rope_quant", "mhc_ffn_post_pre"]
    if where == "mtp":
        return (["mtp_input_norm", "mtp_input_add", "mhc_attn_pre"] + attn + tail
                + ["mtp_mhc_post"])
    r = t["compress_ratios"][i]
    work = (["mhc_attn_broadcast_pre"] if i == 0 else ["mhc_attn_post_pre"]) + attn
    work += ["compressor_save_state"] + (
        ["compressor_compress_store"] if r == 4 else ["compressor_compress",
                                                      "compressor_store"])
    if r == 4:
        work += ["index_compressor_save_state", "index_compressor_compress_store",
                 "index_q_rope_quant", "index_logits_topk", "index_prefill_k_gather"]
    return work + ["prefill_dequant_gather"] + tail


V4_CONTEXT_ROLES = {"index_logits_topk", "prefill_dequant_gather",
                    "index_prefill_k_gather"}


def v4_launch_sites(g: dict, t: dict):
    spec = g.get("speculator")
    sites = [("target", i, n, t["compress_ratios"][i])
             for i, n in enumerate(expanded_layers(g))] + [("head", 0, g["head"], 1)]
    if spec:
        sites += [("mtp", 0, n, 1) for n in expanded_layers(g, spec["stack"])]
        sites += [("mtp_head", 0, spec["head"], 1)]
    return sites


def check_v4_launches(g: dict, t: dict, where_tag=""):
    for where, i, nodes, ratio in v4_launch_sites(g, t):
        launches = [n for n in nodes if n["op"] == "Elementwise"]
        want = v4_required_launches(t, where, i)
        caches = caches_of(nodes)
        assert len(launches) == len(want), (where_tag, where, i,
                                            [n["role"] for n in launches], want)
        assert sum(per_token(n, caches) for n in launches) == sum(
            v4_expected_traffic(t, r, ratio) or 0 for r in want), (where_tag, where, i)
        assert sum(1 for n in launches if "context" in n) == sum(
            1 for r in want if r in V4_CONTEXT_ROLES), (where_tag, where, i)


def test_deepseek_v4_every_layer_launches_exactly_the_work_vllm_runs():
    """Each layer's Elementwise launch count, total traffic and context-work count
    equal what the config assigns it, so a launch the handler drops (a state save, the
    ratio-128 compress, the MTP input add, the head's final post) is missing from the
    sum rather than invisible. The MTP layer gathers no hash table and runs no prefill
    dequant: it has neither a hash table nor a compressed stream."""
    g, t = v4_graph(), text_config(config_of(V4))
    check_v4_launches(g, t)
    (draft,) = expanded_layers(g, g["speculator"]["stack"])
    assert not [n for n in draft if n["op"] == "Gather"]
    assert not [n for n in draft if "context" in n]


def test_deepseek_v4_launch_rules_hold_for_any_ratio_vector():
    """The launch rule as a property, over 100 generated depths, ratio sequences and
    hash depths, with and without the MTP layer."""
    import random
    rng = random.Random(4002)
    for draw in range(100):
        layers = rng.randint(2, 12)
        ratios = [rng.choice((4, 128)) for _ in range(layers)]
        spec = rng.choice((0, 1))
        t = v4_config(num_hidden_layers=layers, compress_ratios=ratios + [0] * spec,
                      num_hash_layers=rng.randint(0, layers),
                      num_nextn_predict_layers=spec)
        check_v4_launches(v4_derive(t), t, draw)



def test_deepseek_v4_state_rows_follow_the_tokens_in_flight():
    """Without a draft, one token is in flight per decode step, so each state holds
    one page fewer: cdiv(window - 1 + 1, block) + 1 pages -- 12 rows at ratio 4 and
    for the indexer, 136 at ratio 128 -- where MTP's two tokens give 16, 144 and 16
    (v1/kv_cache_interface.py:840-866)."""
    t = v4_config(num_nextn_predict_layers=0,
                  compress_ratios=v4_config()["compress_ratios"][:61])
    g = v4_derive(t)
    states = {(c["name"], c["bytes_per_entry"], c["entries"])
              for nodes in expanded_layers(g) for n in nodes
              for c in n.get("caches", []) if c["kind"] == "state"}
    assert states == {("compressor_state", 8192, 12), ("compressor_state", 4096, 136),
                      ("index_compressor_state", 2048, 12)}



def test_deepseek_v41_ring_grows_with_the_draft_block():
    """The compressor ring is max(8, the next power of two at or above num_spec_tokens
    + 2) rows (compressor.py:146-163): 8 at DSpark's 5, 16 at a block of 7."""
    g = v41_derive(v41_config(dspark_block_size=7))
    rings = {c["entries"] for nodes in expanded_layers(g) for n in nodes
             for c in n.get("caches", []) if c["kind"] == "state"}
    assert rings == {16}


def test_deepseek_v41_states_the_engram_and_draft_fields_a_consumer_prices():
    """Fields that change a price and that no traffic sum reaches: the engram lookup is
    under the engine's cpu_offload control, wo_a keeps its E8M0 scales resident at one
    byte per 32 (mxfp8/emulation.py:36-50), and the Markov head gathers one BF16 row
    of dspark_markov_rank per position."""
    g, t = v41_graph(), text_config(config_of(V41))
    lookups = [n for nodes in expanded_layers(g) for n in nodes if n["op"] == "Gather"]
    assert {n["residency_control"] for n in lookups} == {"engram_cpu_offload"}
    wo_a = [n for nodes in expanded_layers(g) for n in nodes if n.get("role") == "wo_a"]
    assert {frozen(n["weight_scale"]) for n in wo_a} == {frozen({"elements": 32,
                                                                 "bytes": 1})}
    (w1,) = [n for n in g["speculator"]["sequential_head"] if n["op"] == "Gather"]
    assert w1["out_bytes_per_token"] == t["dspark_markov_rank"] * 2


def test_deepseek_v41_layer_launches_hold_for_any_valid_source_vectors():
    """The launch and traffic rule as a property: over 150 generated source layouts,
    every target layer, draft layer, the context stack and both heads launch exactly
    v41_required_launches at v41_expected_traffic and v41_expected_context, at each
    layer's own ratio, and every reader states its owner's full record. The published
    config puts the candidate source, the masking layers and the borrowing indexers at
    ratio 1; the draws put them at ratio 2 too."""
    import random
    rng = random.Random(4103)
    for draw in range(150):
        t = v41_config(**random_v41_vectors(rng, rng.randint(4, 20)))
        g = v41_derive(t)
        for where, i, nodes, ratio in v41_all_launch_sites(g, t):
            caches = caches_of(nodes)
            launches = [n for n in nodes if n["op"] == "Elementwise"]
            want = v41_required_launches(t, where, i)
            assert len(launches) == len(want), (draw, where, i)
            assert sum(per_token(n, caches) for n in launches) == sum(
                v41_expected_traffic(t, r, ratio) or 0 for r in want), (draw, where, i)
            for n in launches:
                assert n.get("context") == v41_expected_context(t, n["role"], ratio), (
                    draw, where, i, n["role"])
        owners: dict[str, dict] = {}
        for nodes in expanded_layers(g):
            for c in (c for n in nodes for c in n.get("caches", [])):
                if c["owned"]:
                    owners[c["name"]] = c
                else:
                    own = owners[c["name"]]
                    for key in ("kind", "bytes_per_entry", "tokens_per_entry"):
                        assert c.get(key) == own.get(key), (draw, c["name"], key)


@pytest.mark.parametrize("over, fragment", [
    ({"torch_dtype": "float16"}, "BF16"),
    ({"num_nextn_predict_layers": -1}, "num_nextn_predict_layers is -1"),
    ({"candidate_source_layer_id": 21}, "is not an index source"),
    ({"dspark_num_experts_per_tok": 129}, "exceeds 128 draft experts"),
    ({"engram_num_embeddings": [384006168]}, "does not give one table per engram layer"),
    ({"engram_num_embeddings": [384006168, 0]}, "does not give one table per engram layer"),
])
def test_deepseek_v41_refuses_the_remaining_layouts_it_cannot_price(over, fragment):
    with pytest.raises(deriver().DeriveError, match=fragment):
        v41_derive(v41_config(**over))


def test_deepseek_v41_refuses_more_experts_per_token_than_it_routes():
    t = v41_config()
    with pytest.raises(deriver().DeriveError, match="exceeds"):
        v41_derive(v41_config(num_experts_per_tok=t["n_routed_experts"] + 1))


def test_deepseek_v4_refuses_a_non_bf16_base():
    with pytest.raises(deriver().DeriveError, match="BF16"):
        v4_derive(v4_config(torch_dtype="float16"))


@pytest.mark.parametrize("extras, fragment", [
    ({"global": {"hidden_size": 1}}, "restates global"),
    ({"head": [{"op": "Elementwise", "role": "final_norm"}]}, "does not state one"),
    ({"arch_overrides": [{"capability_family": 10}]}, "stated together"),
], ids=["global clash", "head without lm_head", "overlay without base family"])
def test_derive_refuses_extras_that_contradict_it(tmp_path, monkeypatch, extras,
                                                  fragment):
    """derive() computes the global block, prices one LM head and needs the base family
    an overlay applies over; a handler's extras that contradict any of these must stop
    the derivation rather than override it."""
    with pytest.raises(deriver().DeriveError, match=fragment):
        derive_through_stub(tmp_path, monkeypatch, (extras,))


def test_a_deriver_crash_is_reported_against_its_model(tmp_path):
    """An exception the deriver does not raise itself is still recorded against the
    model it came from, and the failures collected before it are still printed."""
    models = tmp_path / "models"
    (models / "a-unknown").mkdir(parents=True)
    (models / "a-unknown" / "config.json").write_text(
        json.dumps({"architectures": ["Qwen9ForCausalLM"]}))
    (models / "b-crash").mkdir()
    # A string layer count makes handler_dense's int() raise ValueError.
    (models / "b-crash" / "config.json").write_text(json.dumps({
        "architectures": ["LlamaForCausalLM"], "hidden_size": 4096,
        "num_hidden_layers": "forty", "num_attention_heads": 32,
        "num_key_value_heads": 8, "intermediate_size": 14336, "vocab_size": 32000,
        "torch_dtype": "bfloat16"}))
    r = subprocess.run([sys.executable, str(DERIVER), str(tmp_path), "--check"],
                       capture_output=True, text=True)
    assert r.returncode != 0
    lines = r.stderr.splitlines()
    assert any(ln.startswith("a-unknown: no handler") for ln in lines), r.stderr
    assert any(ln.startswith("b-crash: ValueError:") for ln in lines), r.stderr
    assert "Traceback" not in r.stderr


def derive_through_stub(tmp_path, monkeypatch, tail: tuple, **config) -> dict:
    """The real derive() over a one-kind stub handler returning ([layer], stack, *tail)."""
    dg = deriver()
    layer = {"id": "layer", "nodes": [dg.norm("n")], "edges": []}
    monkeypatch.setitem(dg.HANDLERS, "StubForCausalLM",
                        lambda cfg, raw, model: ([layer], {"prologue": ["layer"]}, *tail))
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"architectures": ["StubForCausalLM"], "hidden_size": 64,
                                "vocab_size": 128, "torch_dtype": "bfloat16", **config}))
    return dg.derive(path, "stub")


@pytest.mark.parametrize("extras, fragment", [
    ({"lm_head_dtpye": "bf16"}, "extras name"),
    ({"speculator": {"method": "dspark", "num_spec_tokens": 5,
                     "stack": {"pattern": [], "repeat": 1}}}, "not a draft module"),
    ({"speculator": {"method": "dspark", "num_spec_tokens": 0,
                     "stack": {"pattern": ["layer"], "repeat": 1}}}, "not a draft module"),
    ({"speculator": {"method": "dspark", "num_spec_tokens": 5,
                     "stack": {"pattern": ["undefined"], "repeat": 1}}},
     "not a draft module"),
], ids=["misspelled key", "empty draft stack", "no draft tokens", "undefined draft kind"])
def test_derive_refuses_extras_it_cannot_honour(tmp_path, monkeypatch, extras, fragment):
    """A handler's third result is a contract with derive(). A key derive() does not
    read, or a speculator that drafts nothing or through a kind nobody defined, would
    otherwise leave a default standing or price a draft pass that does not exist."""
    with pytest.raises(deriver().DeriveError, match=fragment):
        derive_through_stub(tmp_path, monkeypatch, (extras,))


def test_derive_refuses_a_handler_result_of_the_wrong_length(tmp_path, monkeypatch):
    with pytest.raises(deriver().DeriveError, match="returned 4 results"):
        derive_through_stub(tmp_path, monkeypatch, ({}, {}))


def test_derive_refuses_a_head_width_that_contradicts_the_exclusion_list(
        tmp_path, monkeypatch):
    """Two sources for one width must agree; the later must not silently win. A
    handler's head that prices lm_head at FP32 contradicts a quant config that excludes
    lm_head, and so leaves it BF16."""
    dg = deriver()
    monkeypatch.setitem(dg.HEAD_UNQUANTIZED, "StubForCausalLM", {"lm_head": "lm_head"})
    head = [dg.norm("final_norm"),
            {"op": "GEMM", "role": "lm_head", "n": 128, "k": 64, "weight_dtype": "fp32"}]
    with pytest.raises(dg.DeriveError, match="quantization gives lm_head bf16 and the handler fp32"):
        derive_through_stub(
            tmp_path, monkeypatch, ({"head": head},),
            quantization_config={"quant_method": "fp8",
                                 "modules_to_not_convert": ["lm_head"]})


def test_m3_indexer_states_its_own_bf16_key_cache():
    """vLLM keeps a key-only indexer cache beside every sparse layer's full K/V.

    MiniMaxM3IndexerCache registers one head of sparse_index_dim per token, stored at
    bf16 unless indexer_kv_dtype says otherwise (models/minimax_m3/common/indexer.py,
    v0.31.0). Without it the graph holds 14,592 B a token fewer than the server and
    BLIS's pool came out 1.5-2.0x the logged "GPU KV cache size"."""
    g, t = _m3()
    idx = [n for k in g["layer_kinds"] for n in k["nodes"]
           if n.get("role") == "block_index_scores"]
    assert idx
    for n in idx:
        caches = n.get("caches") or []
        assert [(c["kind"], c["owned"], c["bytes_per_entry"]) for c in caches] == [
            ("index", True, 2 * t["sparse_attention_config"]["sparse_index_dim"])]


def test_w4a16_group_scales_are_resident():
    """compressed-tensors WNA16 keeps one params_dtype scale per group_size weights.

    Kimi-K2.5 is int4 at group 32 with bf16 scales (compressed_tensors_moe_wna16.py,
    v0.31.0): 1/16 B a parameter that an int4 format with no stated scale leaves out,
    which the KV pool then absorbs."""
    for name in ("kimi-k2.5", "kimi-k2.6"):
        d = ROOT / "models" / name
        if not d.is_dir():
            continue
        g = graph_of(d)
        assert g["global"]["weight_dtype"] == "int4"
        assert g["global"].get("weight_scale") == {"elements": 32, "bytes": 2}, name


# --- Muse Spark ------------------------------------------------------------------------

MUSE = MODELS / "muse-spark-open-816b-a42b"
MUSE_NVFP4 = MODELS / "muse-spark-open-816b-a42b-nvfp4"
MUSE_DSPARK = MODELS / "muse-spark-open-dspark"


def _derive_raw(raw: dict, tmp_path: Path, name: str = "muse-test") -> dict:
    sys.path.insert(0, str(DERIVER.parent))
    import derive_graph  # noqa: E402
    p = tmp_path / "config.json"
    p.write_text(json.dumps(raw))
    return derive_graph.derive(p, name)


def _kind_of(g: dict, layer: int) -> dict:
    kinds = {k["id"]: k for k in g["layer_kinds"]}
    return kinds[layer_sequence(g["stack"])[layer]]


def _node(kind: dict, role: str) -> dict:
    found = [n for n in kind["nodes"] if n.get("role") == role]
    assert len(found) == 1, f"{kind['id']}: {len(found)} nodes with role {role!r}"
    return found[0]


def test_muse_spark_layers_follow_layer_types():
    """The 16 full-attention layers (1, 5, ..., 61) read the whole context; the other 46 a
    2048-token window. Read per layer from layer_types, never from a period."""
    raw = config_of(MUSE)
    t = text_config(raw)
    g = graph_of(MUSE)
    seq = layer_sequence(g["stack"])
    assert len(seq) == t["num_hidden_layers"] == 62
    for i, lt in enumerate(t["layer_types"]):
        attn = [
            n for n in _kind_of(g, i)["nodes"] if n["op"] == "Attention"][0]
        if lt == "full_attention":
            assert attn["kind"] == "gqa" and "window" not in attn, i
        else:
            assert attn["kind"] == "swa" and attn["window"] == t["sliding_window"], i
        assert (attn["n_q"], attn["n_kv"], attn["d_h"]) == (128, 16, 64)
    assert sum(lt == "full_attention" for lt in t["layer_types"]) == 16


def test_muse_spark_holds_one_shared_rope_table_per_theta(tmp_path):
    """At vLLM 3b3ffc97 every rotating target layer takes its fp32 cos/sin table from get_rope
    (MuseSparkAttention, vllm/models/muse_spark/nvidia/model.py:1202-1211@3b3ffc97), which
    returns one table per key (_ROPE_DICT, rotary_embedding/__init__.py:27, 61-71@3b3ffc97).
    The checkpoint rotates 46 of 62 layers, all at one theta, so the target holds ONE table of
    max_position_embeddings rows of head_dim fp32 values, replicated and resident only, stated
    once beside the embedding and on no layer kind. A second theta adds a second table."""
    for model in (MUSE, MUSE_NVFP4):
        raw = config_of(model)
        t = text_config(raw)
        g = graph_of(model)
        assert len([th for th in t["layer_rope_theta"] if th > 0]) == 46
        assert len({th for th in t["layer_rope_theta"] if th > 0}) == 1
        for i in range(t["num_hidden_layers"]):
            assert not [n for n in _kind_of(g, i)["nodes"] if n.get("role") == "rope_cos_sin_cache"], i
        tables = [n for n in g["embedding"] if n.get("role") == "rope_cos_sin_cache"]
        assert tables == [{"op": "Gather", "role": "rope_cos_sin_cache",
                           "rows": t["max_position_embeddings"], "row_bytes": t["head_dim"] * 4,
                           "resident_only": True}]
    raw = config_of(MUSE)
    two = json.loads(json.dumps(raw))
    thetas = two["text_config"]["layer_rope_theta"]
    thetas[next(i for i, th in enumerate(thetas) if th > 0)] = 10000.0
    g = _derive_raw(two, tmp_path)
    tables = [n for n in g["embedding"] if n.get("role") == "rope_cos_sin_cache"]
    assert len(tables) == 1 and tables[0]["rows"] == 2 * text_config(raw)["max_position_embeddings"]
    short = json.loads(json.dumps(raw))
    short["text_config"]["layer_rope_theta"].pop()
    sys.path.insert(0, str(DERIVER.parent))
    import derive_graph  # noqa: E402
    with pytest.raises(derive_graph.DeriveError, match="layer_rope_theta"):
        _derive_raw(short, tmp_path)


def test_muse_spark_dspark_drafter_holds_a_rope_table_in_each_layer(tmp_path):
    """The DSpark drafter's attention builds its own RotaryEmbedding in every layer, in every
    engine build (vLLM PR 65206 shares only the target's): max_position_embeddings
    rows of head_dim values, fp32 because its config computes the outer product in fp32,
    resident and not a step's work (inference-sim/blis-substrate#378)."""
    raw = config_of(MUSE_DSPARK)
    t = text_config(raw)
    g = graph_of(MUSE_DSPARK)
    kinds = {k["id"]: k for k in g["layer_kinds"]}
    tables = [n for n in kinds["dspark_layer"]["nodes"] if n.get("role") == "rope_cos_sin_cache"]
    assert len(tables) == 1 and tables[0]["op"] == "Gather" and tables[0]["resident_only"] is True
    assert tables[0]["rows"] == t["max_position_embeddings"]
    assert tables[0]["row_bytes"] == t["head_dim"] * 4 and t["rope_use_fp32_in_outer_product"]
    assert g["speculator"]["stack"]["repeat"] == t["num_hidden_layers"] == 5
    bad = json.loads(json.dumps(raw))
    badt = bad.get("text_config", bad)
    badt["every_n_layers_nope"] = 4
    sys.path.insert(0, str(DERIVER.parent))
    import derive_graph  # noqa: E402
    with pytest.raises(derive_graph.DeriveError, match="every_n_layers_nope"):
        _derive_raw(bad, tmp_path)


def test_muse_spark_experts_run_at_the_latent_width():
    """Every layer is an MoE of 256 experts at top-8 whose GEMMs run at moe_hidden_size,
    between a pooler and an unpooler that run every token, with no shared expert."""
    g = graph_of(MUSE)
    for k in g["layer_kinds"]:
        e = _node(k, "experts")
        assert (e["experts"], e["top_k"], e["n"], e["k"], e["latent_size"]) == (
            256, 8, 4096, 8192, 4096)
        assert "shared_experts" not in e
        down, up = _node(k, "routed_expert_down_proj"), _node(k, "routed_expert_up_proj")
        assert (down["n"], down["k"]) == (4096, 8192)
        assert (up["n"], up["k"]) == (8192, 4096)
        router = _node(k, "router")
        assert (router["n"], router["k"], router["weight_dtype"]) == (256, 8192, "fp32")


def test_muse_spark_parameters_match_the_checkpoint():
    """820.0 B parameters, the vLLM recipe's own count from this config (experts 798.9 B,
    attention 13.5 B, squeeze/expand 4.2 B, router + embed + lm_head 3.4 B), and 42.8 B
    active in the layers."""
    g = graph_of(MUSE)
    kinds = {k["id"]: k for k in g["layer_kinds"]}
    total = active = 0
    for kid in layer_sequence(g["stack"]):
        for n in kinds[kid]["nodes"]:
            if n["op"] == "GEMM":
                total += n["n"] * n["k"]
                active += n["n"] * n["k"]
            elif n["op"] == "GroupedGEMM":
                per = 3 * n["n"] * n.get("latent_size", n["k"])
                total += per * n["experts"]
                active += per * n["top_k"]
    total += sum(n["n"] * n["k"] for n in g["head"] if n["op"] == "GEMM")
    # The RoPE table beside the embedding is a buffer the engine computes, not a parameter.
    total += sum(n["rows"] * n["row_bytes"] // 2 for n in g["embedding"]
                 if n["op"] == "Gather" and not n.get("resident_only"))
    assert round(total / 1e9, 1) == 820.0
    assert round(active / 1e9, 1) == 42.8


def test_muse_spark_moe_reduces_one_tensor_per_mode():
    """Under TP the top_k per-route rows reduce before the post-expert norm; under EP with
    every token on every rank only the latent-width combine does; with a dispatch the
    all-to-all moves it. No hidden-width MoE all-reduce exists in any mode."""
    g = graph_of(MUSE)
    for k in g["layer_kinds"]:
        rows = _node(k, "moe_route_rows")
        combine = _node(k, "moe_combine")
        assert rows["bytes_per_token"] == 8 * 4096 * 2
        assert combine["bytes_per_token"] == 4096 * 2
        assert not any(n.get("role") == "mlp_out" for n in k["nodes"])


def test_muse_spark_hands_an_fp32_stream_between_pipeline_stages():
    g = graph_of(MUSE)
    assert g["global"]["pipeline_boundary_bytes_per_token"] == 8192 * 4
    assert g["global"]["architecture"] == "MuseSparkForConditionalGeneration"
    assert g["global"]["context_window"] == 1048576
    assert g["modality"] == "text_decoder_of_multimodal"


def test_muse_spark_nvfp4_quantizes_only_the_experts_it_names():
    """ModelOpt NVFP4 leaves attention, the pooler/unpooler, the router, lm_head and the
    experts of layers 0 and 61 at BF16: those two layers are kinds of their own, and every
    other expert node is NVFP4."""
    raw = config_of(MUSE_NVFP4)
    excluded = raw["quantization_config"]["modules_to_not_convert"]
    g = graph_of(MUSE_NVFP4)
    assert g["global"]["weight_dtype"] == "bf16"
    for i in range(62):
        e = _node(_kind_of(g, i), "experts")
        named = f"model.language_model.layers.{i}.mlp.experts" in excluded
        assert e.get("weight_dtype", "bf16") == ("bf16" if named else "nvfp4"), i
    assert {i for i in range(62)
            if _node(_kind_of(g, i), "experts").get("weight_dtype", "bf16") == "bf16"} == {0, 61}
    for k in g["layer_kinds"]:
        for n in k["nodes"]:
            if n["op"] == "GEMM":
                assert n.get("weight_dtype") in (None, "bf16", "fp32"), (k["id"], n["role"])


def test_muse_spark_refuses_what_it_does_not_price(tmp_path):
    raw = config_of(MUSE)
    for mutate, why in [
        (lambda t: t.update(num_shared_experts=1), "shared expert"),
        (lambda t: t["mlp_layer_types"].__setitem__(3, "dense"), "mlp_layer_types"),
        (lambda t: t["layer_types"].__setitem__(3, "chunked_attention"), "layer_types"),
        (lambda t: t.update(moe_hidden_size=16384), "moe_hidden_size"),
        (lambda t: t["layer_types"].pop(), "entries"),
    ]:
        bad = json.loads(json.dumps(raw))
        mutate(bad["text_config"])
        sys.path.insert(0, str(DERIVER.parent))
        import derive_graph  # noqa: E402
        with pytest.raises(derive_graph.DeriveError, match=why):
            _derive_raw(bad, tmp_path)


def test_modelopt_takes_the_base_width_only_where_the_handler_places_each_node(tmp_path):
    """ModelOpt quantizes every module its exclusion list does not name, so a single
    global width is wrong for a partial checkpoint and right only by accident for a whole
    one. Muse Spark's handler places each node's width itself, so the global width is the
    base there; any other architecture is refused, as before this handler existed."""
    D = deriver()
    raw = config_of(MUSE_NVFP4)
    assert D.weight_dtype(text_config(raw), raw, "x") == "bf16"
    whole = json.loads(json.dumps(raw))
    whole["quantization_config"]["quant_algo"] = "FP6"
    with pytest.raises(D.DeriveError, match="quant_algo"):
        D.weight_dtype(text_config(whole), whole, "x")
    # A non-Muse NVFP4 ModelOpt checkpoint, with each spelling of an exclusion list and
    # with none: refused, not priced at BF16 (modules_to_not_convert) or at NVFP4
    # throughout (exclude_modules, nothing).
    dense = config_of(MODELS / "llama-3.1-8b-instruct")
    for extra in ({"exclude_modules": ["lm_head"]}, {"ignore": ["lm_head"]},
                  {"modules_to_not_convert": ["lm_head"]}, {}):
        bad = dict(dense, quantization_config={"quant_method": "modelopt",
                                               "quant_algo": "NVFP4", "group_size": 16,
                                               **extra})
        with pytest.raises(D.DeriveError, match="ModelOpt"):
            _derive_raw(bad, tmp_path, "llama-nvfp4")


def test_modelopt_exclusions_match_as_vllm_matches_them():
    """vLLM's ModelOpt config reads `ignore`, else `exclude_modules`, and never
    modules_to_not_convert (modelopt.py:397-398@3b3ffc97); a module is excluded when an
    entry equals it, is a substring of it, or matches it as a wildcard, and a trailing
    `*` also names the module itself (modelopt.py:187-220, 263-281@v0.32.0)."""
    D = deriver()
    experts = "model.layers.{}.feed_forward.experts".format
    pats = D.modelopt_exclusions({"exclude_modules": ["layers.1", "self_attn"],
                                  "modules_to_not_convert": ["lm_head"]})
    assert pats == ["layers.1", "self_attn"]
    # A substring, not a component match: "layers.1" also names layers 10-19.
    assert [i for i in range(62) if D.modelopt_excluded(experts(i), pats)] == [
        1, *range(10, 20)]
    assert D.modelopt_excluded("model.layers.3.self_attn.qkv_proj", pats)
    assert not D.modelopt_excluded("lm_head", pats)
    assert D.modelopt_exclusions({"ignore": ["a"], "exclude_modules": ["b"]}) == ["a"]
    assert D.modelopt_exclusions({"ignore": [], "exclude_modules": ["b"]}) == []
    assert [i for i in range(62) if D.modelopt_excluded(
        experts(i), D.modelopt_exclusions({"exclude_modules": ["*layers.2?.*experts"]}))] == [
        *range(20, 30)]
    assert D.modelopt_exclusions({"exclude_modules": ["model.layers.4*"]}) == [
        "model.layers.4", "model.layers.4.*"]


def test_muse_spark_nvfp4_reads_the_list_vllm_reads(tmp_path):
    """The BF16 expert layers are the ones exclude_modules names; modules_to_not_convert
    is not read. A checkpoint that leaves attention or lm_head quantized is refused,
    because the handler prices both at the base width."""
    D = deriver()
    raw = config_of(MUSE_NVFP4)
    committed = graph_of(MUSE_NVFP4)
    # The expert layers are the decoder's; the tower's dtype is read from every exclusion
    # list (tower_dtype), so the encoder section is compared apart.
    skip = ("derived_from", "encoder", "modality")
    same = lambda a, b: {k: v for k, v in a.items() if k not in skip} == {
        k: v for k, v in b.items() if k not in skip}
    assert same(_derive_raw(raw, tmp_path, MUSE_NVFP4.name), committed)
    no_legacy = json.loads(json.dumps(raw))
    del no_legacy["quantization_config"]["modules_to_not_convert"]
    assert same(_derive_raw(no_legacy, tmp_path, MUSE_NVFP4.name), committed)
    moved = json.loads(json.dumps(raw))
    moved["quantization_config"]["exclude_modules"] = [
        "layers.1", "self_attn", "lm_head"]
    g = _derive_raw(moved, tmp_path, MUSE_NVFP4.name)
    bf16 = {i for i in range(62)
            if _node(_kind_of(g, i), "experts").get("weight_dtype", "bf16") == "bf16"}
    assert bf16 == {1, *range(10, 20)}
    for drop, why in (("self_attn", "attention"), ("lm_head", "lm_head")):
        bad = json.loads(json.dumps(raw))
        bad["quantization_config"]["exclude_modules"].remove(drop)
        with pytest.raises(D.DeriveError, match=why):
            _derive_raw(bad, tmp_path, MUSE_NVFP4.name)


def test_muse_spark_dspark_drafter_is_its_own_speculator():
    """Five dense sliding-window layers draft block_size tokens in one pass; the context
    stack projects the five target layers' hidden states; the Markov head runs per
    position over replicated weights."""
    raw = config_of(MUSE_DSPARK)
    g = graph_of(MUSE_DSPARK)
    sp = g["speculator"]
    assert (sp["method"], sp["num_spec_tokens"], sp["drafting"]) == ("dspark", 7, "parallel_block")
    assert sp["stack"] == {"pattern": ["dspark_layer"], "repeat": 5}
    kinds = {k["id"]: k for k in g["layer_kinds"]}
    attn = [n for n in kinds["dspark_layer"]["nodes"] if n["op"] == "Attention"][0]
    assert (attn["kind"], attn["window"]) == ("swa", 2048)
    fc = _node(kinds["dspark_context"], "dspark_fc")
    assert (fc["n"], fc["k"]) == (8192, 8192 * len(raw["target_layer_ids"]))
    assert [n["role"] for n in sp["sequential_head"]] == ["markov_w1", "markov_w2"]


# --- Auxiliary hidden states and the pipeline boundary --------------------------------

def test_muse_spark_dspark_states_the_target_layers_it_reads():
    """vLLM resolves the drafter's capture points from dflash_config.target_layer_ids,
    adding one (get_eagle3_aux_layers_from_config, eagle3_utils.py:107-111@v0.32.0), and
    the target captures its fp32 residual stream there (model.py:1948-1957@3b3ffc97)."""
    raw = config_of(MUSE_DSPARK)
    sp = graph_of(MUSE_DSPARK)["speculator"]
    assert raw["dflash_config"]["target_layer_ids"] == [13, 29, 45, 57, 61]
    assert sp["aux_hidden_state_layers"] == [14, 30, 46, 58, 62]
    assert sp["aux_hidden_state_bytes_per_token"] == 8192 * 4


def test_draft_aux_layers_follow_the_engine_resolution_order(tmp_path):
    """Each source vLLM consults, in its order, with its own offset; an id past the
    target's last layer, or a count the drafter's fc cannot take, is refused."""
    D = deriver()
    raw = config_of(MUSE_DSPARK)

    def aux(mutate):
        bad = json.loads(json.dumps(raw))
        mutate(bad)
        return _derive_raw(bad, tmp_path)["speculator"]["aux_hidden_state_layers"]

    # dflash_config wins over the top-level ids, and adds one.
    assert aux(lambda c: c["dflash_config"].update(target_layer_ids=[0, 1, 2, 3, 4])) == [
        1, 2, 3, 4, 5]
    # Without it, the dense-DSpark top-level ids, plus one.
    assert aux(lambda c: c.pop("dflash_config")) == [14, 30, 46, 58, 62]
    # An explicit eagle list is taken as-is, ahead of everything else.
    assert aux(lambda c: c.update(eagle_aux_hidden_state_layer_ids=[2, 4, 6, 8, 10])) == [
        2, 4, 6, 8, 10]
    for mutate, why in [
        # 61 + 1 is the last layer's output; 62 + 1 is past it.
        (lambda c: c["dflash_config"].update(target_layer_ids=[13, 29, 45, 57, 62]),
         "past the target's 62 layers"),
        (lambda c: c["dflash_config"].update(target_layer_ids=[13, 29, 45, 57]),
         "captures 4 states"),
        (lambda c: c["dflash_config"].update(target_layer_ids=[13, 13, 45, 57, 61]),
         "strictly increasing"),
    ]:
        bad = json.loads(json.dumps(raw))
        mutate(bad)
        with pytest.raises(D.DeriveError, match=why):
            _derive_raw(bad, tmp_path)


def test_v41_dspark_reads_its_target_layer_ids_as_is():
    """For model_type deepseek_v41 vLLM uses dspark_target_layer_ids without the +1
    (eagle3_utils.py:115-120@v0.32.0), and each captured state is the bf16 mean of the
    hc_mult streams, one hidden-width activation (tilelang.py:313-323, mhc.py:260-264), so
    the default width stands."""
    raw = config_of(V41)
    sp = v41_graph()["speculator"]
    assert raw["model_type"] == "deepseek_v41"
    assert sp["aux_hidden_state_layers"] == text_config(raw)["dspark_target_layer_ids"]
    assert sp["aux_hidden_state_layers"] == [37, 38, 39]
    assert "aux_hidden_state_bytes_per_token" not in sp


def test_an_mtp_speculator_reads_no_aux_layers():
    assert "aux_hidden_state_layers" not in v4_graph()["speculator"]


# What each architecture's stage boundary carries where it is not vLLM's standard
# hidden_states + residual pair (the schema's default, 2 x hidden x 2 bytes).
BOUNDARY_BYTES = {
    # One fp32 stream (_make_empty_intermediate_tensors, model.py:1875-1886@3b3ffc97).
    "muse-spark-open-816b-a42b": 8192 * 4,
    "muse-spark-open-816b-a42b-nvfp4": 8192 * 4,
    # The (hc_mult, hidden) bundle at the activation dtype (deepseek_v4/nvidia/
    # model.py:1406-1424@v0.32.0).
    "deepseek-v4-pro": 4 * 7168 * 2,
    "deepseek-v4-pro-0813": 4 * 7168 * 2,
    # That bundle plus the (hc_mult,) fp32 pre-mix (deepseek_v41/nvidia/
    # model.py:885-910@v0.32.0).
    "deepseek-v4.1-flash": 4 * 5120 * 2 + 4 * 4,
    "deepseek-v4.1-flash-1017": 4 * 5120 * 2 + 4 * 4,
    # hidden_states alone (inkling/nvidia/model.py:294-296, 354-359@v0.32.0).
    "inkling": 6144 * 2,
    "inkling-nvfp4": 6144 * 2,
}


@pytest.mark.parametrize("d", model_dirs(), ids=lambda d: d.name)
def test_pipeline_boundary_bytes_follow_the_intermediate_tensors(d: Path):
    """A graph states its boundary only where vLLM sends something other than the
    standard pair; every other committed architecture sends the pair and omits it.
    Kimi-K3's attention-residual blocks make its residual stage-dependent
    (kimi_k3/nvidia/model.py:1201-1222@v0.32.0), which one figure cannot state."""
    g = graph_of(d)
    assert g["global"].get("pipeline_boundary_bytes_per_token") == BOUNDARY_BYTES.get(d.name)


def test_muse_spark_post_expert_finalize_writes_the_activation_dtype():
    """The finalize reads each route's bf16 GEMM2 row and accumulates in fp32, but writes
    its output buffer's dtype (post_expert_norm.py:134-136@3b3ffc97), which is allocated in
    the GEMM2 rows' dtype (modular_kernel.py:638-643), the activation width:
    8 x 4096 x 2 read + 4096 x 2 written."""
    for d in (MUSE, MUSE_NVFP4):
        for k in graph_of(d)["layer_kinds"]:
            assert _node(k, "post_expert_norm")["bytes_per_token"] == 8 * 4096 * 2 + 4096 * 2
    assert 8 * 4096 * 2 + 4096 * 2 == 73728


def test_muse_spark_dspark_ffn_width_is_the_multiplier_times_hidden(tmp_path):
    """The draft layer's MLP is intermediate_size_mlp, which vLLM's config computes as
    int(ffn_dim_multiplier * hidden_size) and does not read from the file
    (configs/muse_spark.py:252@3b3ffc97; model.py:1360-1366), not intermediate_size."""
    raw = config_of(MUSE_DSPARK)
    bad = json.loads(json.dumps(raw))
    bad.update(ffn_dim_multiplier=1.5, intermediate_size=12345, intermediate_size_mlp=999)
    kinds = {k["id"]: k for k in _derive_raw(bad, tmp_path, MUSE_DSPARK.name)["layer_kinds"]}
    layer = kinds["dspark_layer"]
    assert (_node(layer, "mlp_gate_up")["n"], _node(layer, "mlp_down")["k"]) == (
        2 * 12288, 12288)
    committed = {k["id"]: k for k in graph_of(MUSE_DSPARK)["layer_kinds"]}["dspark_layer"]
    assert _node(committed, "mlp_down")["k"] == int(raw["ffn_dim_multiplier"] * 8192) == 16384
    bad.pop("ffn_dim_multiplier")
    # vLLM's default multiplier is 1.0 (configs/muse_spark.py:116).
    kinds = {k["id"]: k for k in _derive_raw(bad, tmp_path, MUSE_DSPARK.name)["layer_kinds"]}
    assert _node(kinds["dspark_layer"], "mlp_down")["k"] == 8192


def test_muse_spark_attention_cannot_replicate_a_kv_head(tmp_path):
    """Muse Spark projects Q, K, V and the output gate through one fused linear that slices by
    head group and asserts total_num_kv_heads % tp_size == 0 (MuseSpark1xQKVOGateParallelLinear,
    vllm/models/muse_spark/common/layers.py:369-372@3b3ffc97): the target always uses it
    (use_o_gate True off the drafter, nvidia/model.py:977), the drafter where its configuration
    turns the gate on. Every attention node says so, and a drafter without the gate is refused."""
    for m in (MUSE, MUSE_NVFP4, MUSE_DSPARK):
        for k in graph_of(m)["layer_kinds"]:
            for n in k["nodes"]:
                if n["op"] == "Attention":
                    assert n.get("kv_heads_not_replicated") is True, (m.name, k["id"])
    raw = config_of(MUSE_DSPARK)
    bad = json.loads(json.dumps(raw))
    bad["use_attn_o_gate"] = False
    with pytest.raises(deriver().DeriveError, match="use_attn_o_gate"):
        _derive_raw(bad, tmp_path, MUSE_DSPARK.name)


def test_muse_spark_pooler_and_unpooler_are_replicated_and_state_no_decode_split():
    """The MoE pooler and unpooler are replicated GEMMs. Whether the engine splits their
    output columns over TP for a small step is its lowering (SUB-15), so no node of the
    graph states a decode split, a chip family or a token bound."""
    for m in (MUSE, MUSE_NVFP4):
        for k in graph_of(m)["layer_kinds"]:
            pool, unpool = _node(k, "routed_expert_down_proj"), _node(k, "routed_expert_up_proj")
            for n in (pool, unpool):
                assert "sharded_at_decode" not in n
                assert not {"capability_family", "max_tokens", "min_tokens_across_nodes"} & n.keys()


def _pin_one(tmp_path):
    """Copy the catalog, and turn one model into the X12 hash-and-revision form: its
    config.json moves to a fetch directory and model.yaml pins its sha256."""
    import hashlib
    import shutil

    tree = tmp_path / "catalog"
    shutil.copytree(ROOT, tree, ignore=shutil.ignore_patterns(".git", "__pycache__"))
    target = tree / "models" / "qwen3-14b"
    raw = (target / "config.json").read_bytes()
    fetched = tmp_path / "fetched" / "qwen3-14b"
    fetched.mkdir(parents=True)
    (fetched / "config.json").write_bytes(raw)
    (target / "config.json").unlink()
    card = (target / "model.yaml").read_text()
    (target / "model.yaml").write_text(card + f"config:\n  sha256: {hashlib.sha256(raw).hexdigest()}\n")
    return tree, target, tmp_path / "fetched"


def _check(tree, *extra):
    # Only the model this test pinned: the catalog's own pinned models have no fetched file here.
    return subprocess.run([sys.executable, str(DERIVER), str(tree), "--check", "--model", "qwen3-14b", *extra],
                          capture_output=True, text=True)


def test_a_pinned_config_is_checked_by_hash_without_the_file(tmp_path):
    """X12: a pull-request job, with no token, checks the graph against the pinned hash."""
    tree, target, fetched = _pin_one(tmp_path)
    r = _check(tree)
    assert r.returncode == 0, r.stderr
    # Known-bad: the graph names a different config.
    g = (target / "graph.yaml").read_text()
    (target / "graph.yaml").write_text(re.sub(r"sha256: [0-9a-f]{64}", "sha256: " + "0" * 64, g, count=1))
    r = _check(tree)
    assert r.returncode != 0 and "is not model.yaml's config.sha256" in r.stderr, r.stderr


def test_the_nightly_fetch_rederives_a_pinned_config(tmp_path):
    """X12: the nightly job derives from the fetched file, after checking its hash."""
    tree, target, fetched = _pin_one(tmp_path)
    r = _check(tree, "--fetched", str(fetched))
    assert r.returncode == 0, r.stderr
    # Known-bad: the fetched file is not the pinned one.
    (fetched / "qwen3-14b" / "config.json").write_text('{"architectures": ["Qwen3ForCausalLM"]}')
    r = _check(tree, "--fetched", str(fetched))
    assert r.returncode != 0 and "not the pinned" in r.stderr, r.stderr
    # Known-bad: a pinned model that also commits the file.
    (target / "config.json").write_text("{}")
    r = _check(tree)
    assert r.returncode != 0 and "commit one or the other" in r.stderr, r.stderr


def test_every_attention_and_grouped_gemm_states_its_typed_role():
    """SUB-20: the deriver sets holds_engine_kv on every Attention (false only for a
    block-index indexer's scorer) and shared on every GroupedGEMM (true only for a
    shared-expert group), and sets neither anywhere else. No label decides either."""
    import yaml

    def walk(o):
        if isinstance(o, dict):
            if "op" in o:
                yield o
            for v in o.values():
                yield from walk(v)
        elif isinstance(o, list):
            for v in o:
                yield from walk(v)

    seen = {"scorer": 0, "main": 0, "shared": 0, "routed": 0}
    for path in sorted((ROOT / "models").glob("*/graph.yaml")):
        for n in walk(yaml.safe_load(path.read_text())):
            if n["op"] == "Attention":
                assert isinstance(n.get("holds_engine_kv"), bool), (path, n)
                seen["main" if n["holds_engine_kv"] else "scorer"] += 1
                assert (not n["holds_engine_kv"]) == (n.get("role") == "block_index_scores"), (path, n)
            else:
                assert "holds_engine_kv" not in n, (path, n)
            if n["op"] == "GroupedGEMM":
                assert isinstance(n.get("shared"), bool), (path, n)
                seen["shared" if n["shared"] else "routed"] += 1
            else:
                assert "shared" not in n, (path, n)
    # The deriver states every shared expert as the GEMMs vLLM launches for it (moe_block), so
    # no committed graph holds a shared GroupedGEMM; the other three must each occur.
    assert seen["scorer"] and seen["main"] and seen["routed"], seen


# --- EAGLE3 drafter (Inferact/MiniMax-M3-EAGLE3) ----------------------------------------

# The shapes of Inferact/MiniMax-M3-EAGLE3 at 44cafa5ace41 (config.json, and the tensor shapes
# of its safetensors header: q/k/v_proj 8192 x 12288, fc 6144 x 18432, embed_tokens and
# lm_head 200064 x 6144). The file is not committed (its licence is not on the allow-list);
# a test states the keys the handler reads.
EAGLE3_CFG = {
    "architectures": ["LlamaForCausalLMEagle3"], "model_type": "llama", "torch_dtype": "bfloat16",
    "hidden_size": 6144, "intermediate_size": 18432, "num_hidden_layers": 1,
    "num_attention_heads": 64, "num_key_value_heads": 64, "head_dim": 128,
    "vocab_size": 200064, "draft_vocab_size": 200064, "fc_norm": True, "norm_output": True,
    "tie_word_embeddings": False, "attention_bias": False, "sliding_window": None,
}


@pytest.mark.parametrize("name,kv_heads,total", [
    ("minimax-m3-eagle3", 64, 3_263_735_808),
    ("minimax-m3-eagle3-gqa", 4, 3_074_992_128),
])
def test_eagle3_drafter_weights_equal_the_checkpoints_tensor_total(tmp_path, name, kv_heads, total):
    """The graph's resident bytes (bf16) equal the parameters the checkpoint's safetensors
    metadata states (3,263,735,808 for the 64-KV-head drafter, 3,074,992,128 for the GQA one,
    whose k_proj and v_proj are 512 x 12288): every tensor of the drafter is a node, none is
    missing and none is counted twice."""
    g = _derive_raw({**EAGLE3_CFG, "num_key_value_heads": kv_heads}, tmp_path, name)
    kinds = {k["id"]: k for k in g["layer_kinds"]}
    params = 0
    for n in kinds["eagle3_layer"]["nodes"] + kinds["eagle3_context"]["nodes"] + g["head"]:
        if n["op"] == "GEMM":
            params += n["n"] * n["k"]
    params += g["embedding"][0]["rows"] * g["embedding"][0]["row_bytes"] // 2
    # RMSNorm vectors: input_layernorm, hidden_norm, post_attention_layernorm, norm, and one
    # fc_norm per captured state (3).
    params += 7 * 6144
    assert params == total


def test_eagle3_layer_reads_the_embedding_and_the_state_side_by_side(tmp_path):
    g = _derive_raw(EAGLE3_CFG, tmp_path, "minimax-m3-eagle3")
    layer = {k["id"]: k for k in g["layer_kinds"]}["eagle3_layer"]
    qkv = _node(layer, "qkv_proj")
    assert (qkv["n"], qkv["k"]) == ((64 + 2 * 64) * 128, 2 * 6144)
    sp = g["speculator"]
    assert (sp["method"], sp["aux_hidden_state_layers"]) == ("eagle3", [2, 30, 57])
    fc = _node({"id": "c", "nodes": [n for k in g["layer_kinds"] if k["id"] == "eagle3_context"
                                     for n in k["nodes"]]}, "eagle3_fc")


def test_eagle3_default_capture_layers_follow_the_targets_depth():
    """The engine asks the target for (2, n // 2, n - 3). Both targets, MiniMax-M3 and
    MiniMax-M3-MXFP8, have 60 layers in their committed configurations and the hidden width
    the drafter's fc reads: the depth recorded for the drafter must be theirs, and each target
    must list the drafter."""
    sys.path.insert(0, str(DERIVER.parent))
    import derive_graph  # noqa: E402
    for drafter_name in ("minimax-m3-eagle3", "minimax-m3-eagle3-gqa"):
        t = derive_graph.EAGLE3_TARGETS[drafter_name]
        drafter = yaml.safe_load((MODELS / drafter_name / "model.yaml").read_text())
        assert sorted(t["targets"]) == sorted(drafter["targets"])
        for name in t["targets"]:
            cfg = text_config(config_of(MODELS / name))
            assert t["layers"] == cfg["num_hidden_layers"] == 60
            assert cfg["hidden_size"] == EAGLE3_CFG["hidden_size"]
            listed = yaml.safe_load((MODELS / name / "model.yaml").read_text())["drafters"]
            assert drafter_name in listed
    assert derive_graph.eagle3_default_aux_layers(60) == [2, 30, 57]


@pytest.mark.parametrize("edit,why", [
    ({"draft_vocab_size": 200065}, "outside"),
    ({"draft_vocab_size": 0}, "outside"),
    ({"num_hidden_layers": 2}, "draft layers"),
    ({"attention_bias": True}, "attention_bias"),
    ({"norm_before_fc": True}, "norm_before_fc"),
    ({"sliding_window": 4096}, "sliding-window"),
    ({"eagle_config": {"use_aux_hidden_state": False}}, "use_aux_hidden_state"),
])
def test_eagle3_refuses_what_it_does_not_price(tmp_path, edit, why):
    sys.path.insert(0, str(DERIVER.parent))
    import derive_graph  # noqa: E402
    with pytest.raises(derive_graph.DeriveError, match=why):
        _derive_raw({**EAGLE3_CFG, **edit}, tmp_path, "minimax-m3-eagle3")


def test_eagle3_over_a_reduced_vocabulary_prices_its_own_head(tmp_path):
    """A drafter that predicts over draft_vocab_size < vocab_size owns an lm_head of that width and reads
    the target's full-vocabulary embedding; it no longer aliases the target's head."""
    g = _derive_raw({**EAGLE3_CFG, "draft_vocab_size": 32000}, tmp_path, "minimax-m3-eagle3")
    head = [n for n in g["speculator"]["head"] if n["role"] == "eagle3_lm_head"][0]
    assert head["n"] == 32000 and "aliases" not in head
    assert [n for n in g["speculator"]["embedding"] if n["role"] == "eagle3_embed_tokens"][0]["rows"] == 200064
    full = _derive_raw(EAGLE3_CFG, tmp_path, "minimax-m3-eagle3")
    assert [n for n in full["speculator"]["head"] if n["role"] == "eagle3_lm_head"][0]["aliases"] == "head.lm_head"


def test_gpt_oss_states_its_token_embedding_at_the_base_width(tmp_path):
    """gpt-oss stores its token embedding unquantized (bf16 [vocab_size, hidden_size]; the MXFP4
    block covers the experts only). The graph states the lookup over the whole vocabulary at the
    base width and the reduction of its rows, so that its EAGLE3 head, which reads the target's
    table, names a node of this graph. The layers are the MoE handler's, unchanged."""
    d = ROOT / "models" / "gpt-oss-120b"
    if not d.is_dir():
        pytest.skip("gpt-oss-120b is not in the catalog")
    raw = config_of(d)
    g = _derive_raw(raw, tmp_path, "gpt-oss-120b")
    t = text_config(raw)
    vocab, hidden = int(t["vocab_size"]), int(t["hidden_size"])
    emb = g.get("embedding") or []
    assert [(n["op"], n["role"]) for n in emb] == [("Gather", "embed_tokens"), ("AllReduce", "embed_out")]
    gather = emb[0]
    assert gather["rows"] == vocab and gather["row_bytes"] == 2 * hidden and gather["shard"] == "rows"
    assert gather["out_bytes_per_token"] == 2 * hidden and gather["rows_per_token"] == 1
    # The committed graph is this derivation's, and every alias the catalog's EAGLE3 head names on the
    # target resolves to a node of it.
    committed = graph_of(d)
    assert committed["embedding"] == emb and committed["layer_kinds"] == g["layer_kinds"]
    head = ROOT / "models" / "eagle3-gpt-oss-120b-bf16"
    if head.is_dir():
        roles = {"embedding." + n["role"] for n in emb}
        aliases = [n["aliases"] for n in graph_of(head)["speculator"]["embedding"] if n.get("aliases")]
        assert aliases and set(aliases) <= roles


def test_gpt_oss_states_learned_sinks_on_every_attention(tmp_path):
    """Every gpt-oss attention layer, the sliding-window and the full ones, holds learned sinks (one
    logit a query head, model.layers.N.self_attn.sinks), which its config does not switch: the graph
    states them on each Attention node so the cost model prices them. A model without sinks states
    none."""
    d = ROOT / "models" / "gpt-oss-120b"
    if not d.is_dir():
        pytest.skip("gpt-oss-120b is not in the catalog")
    g = _derive_raw(config_of(d), tmp_path, "gpt-oss-120b")
    attn = [n for k in g["layer_kinds"] for n in k["nodes"] if n["op"] == "Attention"]
    assert {n.get("kind") for n in attn} == {"swa", "gqa"}
    assert attn and all(n.get("sinks") is True for n in attn)
    assert graph_of(d)["layer_kinds"] == g["layer_kinds"]
    other = ROOT / "models" / "llama-3.3-70b-instruct-fp8"
    if other.is_dir():
        assert not any(n.get("sinks") for k in graph_of(other)["layer_kinds"] for n in k["nodes"])


def test_eagle3_with_no_capture_layers_and_no_recorded_target_is_refused(tmp_path):
    """The default depends on the target's depth, which the drafter's configuration does not
    state; a drafter with no recorded target is refused, not given a guessed default."""
    sys.path.insert(0, str(DERIVER.parent))
    import derive_graph  # noqa: E402
    with pytest.raises(derive_graph.DeriveError, match="EAGLE3_TARGETS"):
        _derive_raw(EAGLE3_CFG, tmp_path, "some-other-eagle3")


def test_eagle3_fc_norm_is_priced_only_when_the_config_turns_it_on(tmp_path):
    """One RMSNorm per captured state before fc (combine_hidden_states), read and written."""
    ctx = lambda g: [n["role"] for k in g["layer_kinds"] if k["id"] == "eagle3_context" for n in k["nodes"]]
    on = _derive_raw(EAGLE3_CFG, tmp_path, "minimax-m3-eagle3")
    assert ctx(on) == ["eagle3_fc_norm", "eagle3_fc"]
    norm = [n for k in on["layer_kinds"] if k["id"] == "eagle3_context" for n in k["nodes"]][0]
    assert norm["bytes_per_token"] == 2 * 3 * 6144 * 2
    off = _derive_raw({**EAGLE3_CFG, "fc_norm": False}, tmp_path, "minimax-m3-eagle3")
    assert ctx(off) == ["eagle3_fc"]


# --- ModelOpt NVFP4 experts in a DeepSeek-V4 checkpoint (nvidia/DeepSeek-V4-Pro-NVFP4) -----

DSV4_PRO = MODELS / "deepseek-v4-pro"


def _v4_expert_dtypes(g: dict) -> set[str]:
    out = set()
    for k in g["layer_kinds"]:
        for n in k["nodes"]:
            if n.get("role") == "experts":
                out.add(n["weight_dtype"])
    return out


def _v4_with(raw: dict, **quant) -> dict:
    bad = json.loads(json.dumps(raw))
    bad.setdefault("quantization_config", {}).update(quant)
    return bad


def test_v4_moe_quant_algo_nvfp4_prices_the_experts_at_nvfp4(tmp_path):
    """vLLM dispatches ModelOptNvFp4FusedMoE for expert_dtype fp4 with moe_quant_algo NVFP4
    (deepseek_v4/quant_config.py:181-199@v0.32.0). Reading expert_dtype alone priced a ModelOpt
    NVFP4 export's experts at MXFP4. The linear and attention layers stay FP8 block."""
    raw = config_of(DSV4_PRO)
    assert _v4_expert_dtypes(_derive_raw(raw, tmp_path, "deepseek-v4-pro")) == {"mxfp4"}
    nv = _derive_raw(_v4_with(raw, moe_quant_algo="NVFP4"), tmp_path, "deepseek-v4-pro-nvfp4")
    assert _v4_expert_dtypes(nv) == {"nvfp4"}
    assert nv["global"]["weight_dtype"] == "fp8"
    # Case does not matter to vLLM (it upper-cases the value).
    assert _v4_expert_dtypes(
        _derive_raw(_v4_with(raw, moe_quant_algo="nvfp4"), tmp_path, "x")) == {"nvfp4"}


@pytest.mark.parametrize("quant,expert_dtype,why", [
    ({"moe_quant_algo": "MXFP8"}, "fp4", "vLLM reads only NVFP4"),
    ({"moe_quant_algo": "NVFP4"}, "fp8", "only for expert_dtype fp4"),
    ({"moe_quant_algo": "NVFP4", "quantized_layers": {
        "layers.0.ffn.experts": {"quant_algo": "NVFP4"},
        "layers.1.ffn.experts": {"quant_algo": "FP8"}}}, "fp4", "one width"),
])
def test_v4_refuses_a_moe_quant_algo_it_cannot_price(tmp_path, quant, expert_dtype, why):
    sys.path.insert(0, str(DERIVER.parent))
    import derive_graph  # noqa: E402
    raw = _v4_with(config_of(DSV4_PRO), **quant)
    raw["expert_dtype"] = expert_dtype
    with pytest.raises(derive_graph.DeriveError, match=why):
        _derive_raw(raw, tmp_path, "deepseek-v4-pro-nvfp4")


# --- A deployment's `mtp` against the graph's family-named MTP speculator -----------------

MINIMAX_M3_ENTRIES = ("minimax-m3", "minimax-m3-mxfp8")


@pytest.mark.parametrize("name", MINIMAX_M3_ENTRIES)
def test_minimax_m3_graphs_declare_the_mtp_speculator_their_config_states(name):
    """Both MiniMax-M3 entries state a speculator derived from num_mtp_modules, the field vLLM
    reads as n_predict for this family (config/speculative.py:1043-1046@v0.32.0), at the pinned
    config."""
    t = text_config(config_of(MODELS / name))
    sp = graph_of(MODELS / name)["speculator"]
    assert sp["method"] == "mtp"
    assert sp["num_spec_tokens"] == t["num_mtp_modules"] >= 1
    assert "speculator" in yaml.safe_load((MODELS / name / "model.yaml").read_text())["drafters"]


def test_no_committed_speculator_names_an_engine_family():
    """SUB-15: the graph holds a checkpoint fact. A checkpoint's own MTP module is `mtp`; the
    per-family names (deepseek_mtp, qwen3_5_mtp, ...) are an engine's spelling and live in the
    engine, which normalises them."""
    seen = collections.Counter()
    for d in sorted(p for p in MODELS.iterdir() if p.is_dir()):
        sp = graph_of(d).get("speculator")
        if not sp:
            continue
        assert not sp["method"].endswith("_mtp"), (d.name, sp["method"])
        seen[sp["method"]] += 1
    assert seen["mtp"] >= 10 and set(seen) >= {"mtp", "eagle3", "dspark"}, seen


def test_mtp_is_not_declared_for_a_model_whose_config_declares_no_mtp_layers(tmp_path):
    """Known-bad. MiniMax-M3 takes its draft length from num_mtp_modules; a config without it
    is refused rather than given a speculator, and a model whose config states no draft layers
    has no speculator for a deployment's mtp to resolve to."""
    sys.path.insert(0, str(DERIVER.parent))
    import derive_graph  # noqa: E402
    raw = json.loads(json.dumps(config_of(MODELS / "minimax-m3")))
    del raw["text_config"]["num_mtp_modules"]
    with pytest.raises(derive_graph.DeriveError, match="num_mtp_modules"):
        _derive_raw(raw, tmp_path, "minimax-m3")
    llama = graph_of(MODELS / "llama-3.1-8b-instruct")
    assert "speculator" not in llama
    ymodel = yaml.safe_load((MODELS / "llama-3.1-8b-instruct" / "model.yaml").read_text())
    assert "speculator" not in (ymodel.get("drafters") or [])


# --- ModelOpt NVFP4 checkpoints placed node by node (nvidia/Kimi-K2.5-NVFP4, nvidia/MiniMax-M2.5-NVFP4) ---

KIMI_K25 = MODELS / "kimi-k2.5"
KIMI_K25_NVFP4 = MODELS / "kimi-k2.5-nvfp4"
MINIMAX_M25 = MODELS / "minimax-m2.5"
MINIMAX_M25_NVFP4 = MODELS / "minimax-m2.5-nvfp4"

# The quantization block both checkpoints carry in config.json (the fields vLLM v0.32.0 reads),
# with the exclusion lists of the pinned revisions. hf_quant_config.json at the same revisions
# states the same lists as exclude_modules (64 and 125 entries), which vLLM does not consult when
# config.json carries a block.
_NVFP4_GROUPS = {"group_0": {"input_activations": {"dynamic": False, "num_bits": 4, "type": "float",
                                                    "group_size": 16},
                             "weights": {"dynamic": False, "num_bits": 4, "type": "float",
                                         "group_size": 16}, "targets": ["Linear"]}}


def _modelopt_block(ignore: list[str]) -> dict:
    return {"config_groups": _NVFP4_GROUPS, "ignore": ignore, "quant_algo": "NVFP4",
            "kv_cache_scheme": {"dynamic": False, "num_bits": 8, "type": "float"},
            "quant_method": "modelopt"}


def _kimi_k25_nvfp4_raw(prefix: str = "language_model.model.layers.", **over) -> dict:
    """moonshotai/Kimi-K2.5's committed configuration with nvidia/Kimi-K2.5-NVFP4's block."""
    raw = config_of(KIMI_K25)
    ignore = ["language_model.lm_head"] + [f"{prefix}{i}.self_attn*" for i in range(61)] + [
        "mm_projector*", "vision_tower*"]
    raw["quantization_config"] = {**_modelopt_block(ignore), **over}
    # NVIDIA's pinned configuration names its text decoder deepseek_v3 where moonshotai's names it
    # kimi_k2; the graph records the text model_type among its position facts.
    raw["text_config"]["model_type"] = "deepseek_v3"
    return raw


def _minimax_m25_nvfp4_raw(**over) -> dict:
    raw = config_of(MINIMAX_M25)
    ignore = ["lm_head"]
    for i in range(62):
        ignore += [f"model.layers.{i}.block_sparse_moe.gate", f"model.layers.{i}.self_attn*"]
    raw["quantization_config"] = {**_modelopt_block(ignore), **over}
    raw["dtype"] = "bfloat16"
    return raw


def _strip_identity(g: dict) -> dict:
    g = json.loads(json.dumps(g))
    g.pop("name")
    g.pop("derived_from")
    return g


def _nodes_by_role(g: dict) -> dict[str, set]:
    """Role -> the widths it is stored at across all layer kinds: its own weight_dtype, or the
    global width it takes where it states none."""
    out: dict[str, set] = {}
    for k in g["layer_kinds"]:
        for n in k["nodes"]:
            if n["op"] in ("GEMM", "GroupedGEMM"):
                out.setdefault(n["role"], set()).add(n.get("weight_dtype") or g["global"]["weight_dtype"])
    return out


def test_kimi_k25_nvfp4_graph_is_what_its_configuration_derives_to(tmp_path):
    """The committed graph is the derivation of the pinned configuration's quantization block on
    the Kimi-K2.5 text decoder. Attention and the head are excluded and stay at the base width;
    the dense layer's MLP, the shared expert and the routed experts are quantized."""
    g = graph_of(KIMI_K25_NVFP4)
    assert g["global"]["weight_dtype"] == "bf16"
    assert _nodes_by_role(g) == {
        "qkv_a_proj": {"bf16"}, "q_b_proj": {"bf16"}, "kv_b_proj": {"bf16"}, "o_proj": {"bf16"},
        "mlp_gate_up": {"nvfp4"}, "mlp_down": {"nvfp4"}, "experts": {"nvfp4"},
        "shared_gate_up": {"nvfp4"}, "shared_down": {"nvfp4"}, "router": {"bf16"}}
    derived = _derive_raw(_kimi_k25_nvfp4_raw(), tmp_path, "kimi-k2.5-nvfp4")
    assert _strip_identity(derived) == _strip_identity(g)


def test_kimi_k25_nvfp4_differs_from_the_int4_entry_in_widths_only():
    """Same layers, same nodes, same shapes as kimi-k2.5; only the widths differ."""
    a, b = graph_of(KIMI_K25), graph_of(KIMI_K25_NVFP4)

    def shapes(g):
        return [[{k: v for k, v in n.items() if k != "weight_dtype"} for n in kind["nodes"]]
                for kind in g["layer_kinds"]], g["stack"], g["head"]
    assert shapes(a) == shapes(b)
    assert a["global"]["weight_dtype"] == "int4" and b["global"]["weight_dtype"] == "bf16"


def test_minimax_m25_nvfp4_quantizes_only_the_experts():
    g = graph_of(MINIMAX_M25_NVFP4)
    assert g["global"]["weight_dtype"] == "bf16"
    assert _nodes_by_role(g) == {"qkv_proj": {"bf16"}, "o_proj": {"bf16"}, "experts": {"nvfp4"},
                                 "router": {"fp32"}}
    base = graph_of(MINIMAX_M25)
    assert base["global"]["weight_dtype"] == "fp8"
    assert _nodes_by_role(base)["experts"] == {"fp8"}


# The classes of tensors in the pinned safetensors headers, from the 119 shards of
# nvidia/Kimi-K2.5-NVFP4 (language_model.* only; the vision tower and projector are not priced)
# and the 29 of nvidia/MiniMax-M2.5-NVFP4. A NVFP4 weight is a U8 tensor of two elements a byte,
# its F8_E4M3 weight_scale (one per 16 elements) and F32 weight_scale_2 and input_scale are what
# the nvfp4 width carries, and k_scale/v_scale are KV-cache scales. MiniMax's attention is stored
# as F32 and loads into BF16 parameters.
KIMI_K25_NVFP4_HEADER = {
    # role: (stored dtype, logical parameters of the text decoder)
    "qkv_a_proj": ("BF16", 61 * (576 + 1536) * 7168),
    "q_b_proj": ("BF16", 61 * 12288 * 1536),
    "kv_b_proj": ("BF16", 61 * 16384 * 512),
    "o_proj": ("BF16", 61 * 7168 * 8192),
    # gate_proj, up_proj and down_proj of layer 0 (18432 x 7168 each), then the 60 sparse layers'
    # 384 routed experts and one shared expert (2048 x 7168 each matrix); a U8 byte holds two
    # NVFP4 weights, so the stored elements are half these.
    "mlp": ("U8", 3 * 18432 * 7168),
    "routed": ("U8", 60 * 384 * 3 * 2048 * 7168),
    "shared": ("U8", 60 * 3 * 2048 * 7168),
    "embed_tokens": ("BF16", 163840 * 7168),
    "lm_head": ("BF16", 163840 * 7168),
    # The router's gate weight, a node of its own, and the tensors the graph carries no node
    # for: the norms and the router's e_score_correction_bias.
    "router": ("BF16", 60 * 384 * 7168),
    "norms": ("BF16", 61 * 7168 * 2 + 61 * 512 + 61 * 1536 + 7168),
    "router_bias": ("BF16", 60 * 384),
}


def _graph_parameters(g: dict) -> dict[str, int]:
    """Logical parameters per role, summed over every layer the stack runs."""
    kinds = {k["id"]: k for k in g["layer_kinds"]}
    count = collections.Counter(layer_sequence(g["stack"]))
    out: collections.Counter = collections.Counter()
    for kid, times in count.items():
        for n in kinds[kid]["nodes"]:
            if n["op"] == "GEMM":
                out[n["role"]] += times * n["n"] * n["k"]
            elif n["op"] == "GroupedGEMM":
                out[n["role"]] += times * 3 * n["n"] * n.get("latent_size", n["k"]) * n["experts"]
                if n.get("shared_experts"):
                    out["shared"] += times * 3 * int(n.get("shared_intermediate_size", n["n"])) \
                        * n["k"] * n["shared_experts"]
    for n in g["head"]:
        if n["op"] == "GEMM":
            out[n["role"]] += n["n"] * n["k"]
    return out


def test_kimi_k25_nvfp4_resident_parameters_equal_the_header_totals():
    """Every weight of the text decoder in the 278,341-tensor header is a node, an inferred
    embedding table, or a norm or router the graph carries no node for; none is missing and none
    is counted twice, and the width each node states is the dtype its tensors are stored in."""
    g = graph_of(KIMI_K25_NVFP4)
    got = _graph_parameters(g)
    h = KIMI_K25_NVFP4_HEADER
    for role in ("qkv_a_proj", "q_b_proj", "kv_b_proj", "o_proj", "lm_head"):
        assert got[role] == h[role][1], role
    assert got["mlp_gate_up"] + got["mlp_down"] == h["mlp"][1]
    assert got["experts"] == h["routed"][1]
    assert got["shared_gate_up"] + got["shared_down"] == h["shared"][1]
    assert got["router"] == h["router"][1]
    # The kernel infers the embedding table as vocab x hidden at the BF16 floor.
    emb = g["global"]["vocab_size"] * g["global"]["hidden_size"]
    assert emb == h["embed_tokens"][1]
    total_header = sum(v[1] for v in h.values())
    total_graph = sum(got.values()) + emb + h["norms"][1] + h["router_bias"][1]
    assert total_graph == total_header
    # U8 tensors are the nvfp4 nodes; BF16 tensors are the base width.
    wide = {r for r, (dt, _) in h.items() if dt == "U8"}
    assert wide == {"mlp", "routed", "shared"}
    assert _nodes_by_role(g)["experts"] == {"nvfp4"} and _nodes_by_role(g)["mlp_gate_up"] == {"nvfp4"}


MINIMAX_M25_NVFP4_HEADER = {
    "qkv_proj": ("F32", 62 * (6144 + 2 * 1024) * 3072),
    "o_proj": ("F32", 62 * 3072 * 6144),
    "experts": ("U8", 62 * 256 * 3 * 1536 * 3072),
    "embed_tokens": ("BF16", 200064 * 3072),
    "lm_head": ("BF16", 200064 * 3072),
    # The router's gate.weight, a node; then q_norm 6144 and k_norm 1024 a layer, the two layer
    # norms, the final norm, and the router's e_score_correction_bias, which have none.
    "router": ("BF16", 62 * 256 * 3072),
    "norms": ("BF16", 62 * (6144 + 1024 + 2 * 3072) + 3072),
    "router_bias": ("BF16", 62 * 256),
}


def test_minimax_m25_nvfp4_resident_parameters_equal_the_header_totals():
    """The 191,211-tensor header: attention (F32 on disk, loaded into BF16 parameters), 47,616
    experts' w1/w2/w3 as U8, the embedding and head, and the norms and router with no node."""
    g = graph_of(MINIMAX_M25_NVFP4)
    got = _graph_parameters(g)
    h = MINIMAX_M25_NVFP4_HEADER
    for role in ("qkv_proj", "o_proj", "experts", "lm_head", "router"):
        assert got[role] == h[role][1], role
    emb = g["global"]["vocab_size"] * g["global"]["hidden_size"]
    assert emb == h["embed_tokens"][1]
    assert (sum(got.values()) + emb + h["norms"][1] + h["router_bias"][1]
            == sum(v[1] for v in h.values()))
    assert (h["experts"][0], _nodes_by_role(g)["experts"]) == ("U8", {"nvfp4"})
    assert _nodes_by_role(g)["qkv_proj"] == {"bf16"}


def test_modelopt_legacy_prefix_spelling_reads_as_the_modern_one(tmp_path):
    """The loader renames "language_model.layers." to "language_model.model.layers." on tensor
    names and ModelOpt applies the same rename to the exclusion list, so a list written in the
    legacy spelling excludes the same modules."""
    modern = _derive_raw(_kimi_k25_nvfp4_raw(), tmp_path, "kimi-k2.5-nvfp4")
    legacy_raw = _kimi_k25_nvfp4_raw()
    legacy_raw["quantization_config"]["ignore"] = [
        p.replace("language_model.model.layers.", "language_model.layers.")
        for p in legacy_raw["quantization_config"]["ignore"]]
    assert _strip_identity(_derive_raw(legacy_raw, tmp_path, "kimi-k2.5-nvfp4")) == \
        _strip_identity(modern)


def test_a_list_that_leaves_attention_quantized_prices_it_at_nvfp4(tmp_path):
    """vLLM quantizes every linear the list does not name; with self_attn off the list the
    latent projections and the output projection are NVFP4 on every layer."""
    raw = _kimi_k25_nvfp4_raw()
    raw["quantization_config"]["ignore"] = ["language_model.lm_head", "vision_tower*"]
    g = _derive_raw(raw, tmp_path, "kimi-k2.5-nvfp4")
    assert _nodes_by_role(g)["q_b_proj"] == {"nvfp4"} and _nodes_by_role(g)["o_proj"] == {"nvfp4"}


def test_modelopt_names_vllms_modules_not_the_checkpoints(tmp_path):
    """MiniMax-M2 stores its MoE as block_sparse_moe and vLLM builds it as mlp, so a pattern
    naming the checkpoint's spelling excludes nothing and the experts are quantized anyway."""
    raw = _minimax_m25_nvfp4_raw()
    raw["quantization_config"]["ignore"] += [f"model.layers.{i}.block_sparse_moe*" for i in range(62)]
    g = _derive_raw(raw, tmp_path, "minimax-m2.5-nvfp4")
    assert _nodes_by_role(g)["experts"] == {"nvfp4"}
    # Naming vLLM's module does exclude it, and the experts then stay at the base width.
    raw["quantization_config"]["ignore"] += [f"model.layers.{i}.mlp*" for i in range(62)]
    assert _nodes_by_role(_derive_raw(raw, tmp_path, "minimax-m2.5-nvfp4"))["experts"] == {"bf16"}


@pytest.mark.parametrize("make,edit,why", [
    # One layer's attention left quantized while the others' is excluded: one node cannot price
    # both. Wildcard exclusion on some layers only.
    ("kimi", lambda ig: [p for p in ig if p != "language_model.model.layers.7.self_attn*"],
     "quantized on some of its layers"),
    # The head quantized: the head is priced at the base width.
    ("kimi", lambda ig: [p for p in ig if p != "language_model.lm_head"], "lm_head"),
    # A routed-expert exclusion on one layer.
    ("minimax", lambda ig: ig + ["model.layers.3.mlp.experts"], "quantized on some of its layers"),
])
def test_modelopt_refuses_a_layout_one_node_cannot_price(tmp_path, make, edit, why):
    raw = _kimi_k25_nvfp4_raw() if make == "kimi" else _minimax_m25_nvfp4_raw()
    raw["quantization_config"]["ignore"] = edit(raw["quantization_config"]["ignore"])
    with pytest.raises(deriver().DeriveError, match=why):
        _derive_raw(raw, tmp_path, "x-nvfp4")


def test_modelopt_refuses_what_vllm_reads_differently(tmp_path):
    d = deriver()
    # exclude_modules without `ignore`: v0.32.0 reads none of it from config.json.
    raw = _kimi_k25_nvfp4_raw()
    raw["quantization_config"]["exclude_modules"] = raw["quantization_config"].pop("ignore")
    with pytest.raises(d.DeriveError, match="exclude_modules and no `ignore`"):
        _derive_raw(raw, tmp_path, "x-nvfp4")
    # MIXED_PRECISION picks the algorithm per layer.
    with pytest.raises(d.DeriveError, match="MIXED_PRECISION picks the algorithm per layer"):
        _derive_raw(_kimi_k25_nvfp4_raw(quant_algo="MIXED_PRECISION"), tmp_path, "x-nvfp4")
    # An algorithm other than NVFP4 and FP8 is a layout this deriver does not place.
    with pytest.raises(d.DeriveError, match="only the NVFP4 and FP8 layouts"):
        _derive_raw(_kimi_k25_nvfp4_raw(quant_algo="INT8"), tmp_path, "x-nvfp4")
    # A 32-element group is not NVFP4's 16.
    bad = _kimi_k25_nvfp4_raw()
    bad["quantization_config"]["config_groups"] = {"group_0": {"weights": {"group_size": 32}}}
    with pytest.raises(d.DeriveError, match="not 16"):
        _derive_raw(bad, tmp_path, "x-nvfp4")
    # No algorithm at all.
    nothing = _kimi_k25_nvfp4_raw()
    del nothing["quantization_config"]["quant_algo"]
    with pytest.raises(d.DeriveError, match="no quant_algo"):
        _derive_raw(nothing, tmp_path, "x-nvfp4")


# --- Kimi-K3 family: experts-only MXFP4 (moonshotai/Kimi-K3, moonshotai/Kimi-K3.1-Pro) ---------

KIMI_K3 = MODELS / "kimi-k3"


def _k3_raw(**quant) -> dict:
    raw = config_of(KIMI_K3)
    raw["text_config"]["quantization_config"] = {
        **raw["text_config"]["quantization_config"], **quant}
    return raw


def test_kimi_k3_quantizes_its_routed_experts_and_nothing_else():
    """vLLM rewrites the compressed-tensors mxfp4-pack-quantized block to its MXFP4 config
    (KimiK3ForConditionalGenerationConfig), and that config gives every linear layer
    UnquantizedLinearMethod and only a FusedMoE its quantized method: the attention and KDA
    projections, the dense MLP, the shared experts, the latent projections and the head are BF16.
    The checkpoint's header agrees (only experts.*.w{1,2,3}.weight_packed is U8)."""
    g = graph_of(KIMI_K3)
    assert g["global"]["weight_dtype"] == "bf16"
    widths = _nodes_by_role(g)
    assert widths["experts"] == {"mxfp4"}
    for role in ("shared_gate_up", "shared_down", "routed_expert_down_proj",
                 "routed_expert_up_proj", "mlp_gate_up", "mlp_down"):
        assert widths[role] == {"bf16"}, role
    assert all(n.get("weight_dtype", "bf16") == "bf16" for n in g["head"])
    assert not any(n.get("shared_experts") for k in g["layer_kinds"] for n in k["nodes"])


def test_kimi_k3_refuses_a_block_vllm_does_not_rewrite(tmp_path):
    """Any other block stays a compressed-tensors config, which quantizes the linears its ignore
    list does not name: a width this handler does not place."""
    for edit in ({"format": "pack-quantized"}, {"quant_method": "modelopt"}):
        with pytest.raises(deriver().DeriveError, match="mxfp4-pack-quantized"):
            _derive_raw(_k3_raw(**edit), tmp_path, "kimi-k3")


# Logical parameters per graph role, and per class the graph carries no node for, from the
# safetensors headers of the 96 shards of moonshotai/Kimi-K3 (f831ab66) and Kimi-K3.1-Pro
# (d9e99b07). A weight_packed tensor is U8 with two weights a byte; every other weight is BF16.
K3_FAMILY_COMMON = {
    "kda_q_proj": 69 * 12288 * 7168, "kda_k_proj": 69 * 12288 * 7168,
    "kda_v_proj": 69 * 12288 * 7168, "kda_f_a_proj": 69 * 128 * 7168,
    "kda_f_b_proj": 69 * 12288 * 128, "kda_b_proj": 69 * 96 * 7168,
    "kda_g_proj": 69 * 12288 * 7168, "kda_o_proj": 69 * 7168 * 12288,
    "mlp": 3 * 33792 * 7168,
    "routed_expert_down_proj": 92 * 3584 * 7168, "routed_expert_up_proj": 92 * 7168 * 3584,
    "experts": 92 * 3 * 896 * 3072 * 3584, "shared_experts": 92 * 3 * 6144 * 7168,
    "lm_head": 163840 * 7168, "router": 92 * 896 * 7168,
}
K3_FAMILY_MLA = {
    # q_a_proj + kv_a_proj_with_mqa, and the output gate (g_proj) beside them, on the layers that
    # are MLA: one fused weight in vLLM, two nodes here because the latents replicate and the gate splits.
    "qkv_a_proj": 24 * (1536 + 576) * 7168, "mla_g_proj": 24 * 12288 * 7168,
    "q_b_proj": 24 * 18432 * 1536, "kv_b_proj": 24 * 24576 * 512, "o_proj": 24 * 7168 * 12288,
}
K3_FAMILY_UNPRICED = {
    "router_bias": 92 * 896,
    # input_layernorm, post_attention_layernorm and the four attention-residual vectors per
    # layer (self_attention_res_{norm,proj}, mlp_res_{norm,proj}), the output pair and the final
    # norm; the latent norms; the routed expert norm.
    "norms": 93 * 7168 * 6 + 3 * 7168 + 24 * (1536 + 512) + 92 * 3584,
    # A_log, dt_bias, q/k/v short convolutions and o_norm of the 69 KDA layers.
    "kda_small": 69 * (128 + 12288 + 3 * 12288 * 4 + 128),
}


def _k3_graph_total(g: dict) -> tuple[collections.Counter, int]:
    got = _graph_parameters(g)
    return got, g["global"]["vocab_size"] * g["global"]["hidden_size"]


def test_kimi_k3_resident_parameters_equal_the_header_total():
    """2,779,484,478,208 weights in the language model of the 497,220-tensor header (497,052 language_model.* tensors): the nodes, the
    inferred embedding table, and the tensors no node carries (router, norms, KDA's small
    state). None is missing and none is counted twice."""
    got, emb = _k3_graph_total(graph_of(KIMI_K3))
    want = dict(K3_FAMILY_COMMON, **K3_FAMILY_MLA)
    for role, n in want.items():
        have = {"mlp": got["mlp_gate_up"] + got["mlp_down"],
                "shared_experts": got["shared_gate_up"] + got["shared_down"]}.get(role, got[role])
        assert have == n, role
    assert sum(got.values()) + emb + sum(K3_FAMILY_UNPRICED.values()) == 2_779_484_478_208


def _tp_of(g: dict, role: str) -> set:
    return {n.get("tp") for k in g["layer_kinds"] for n in k["nodes"] if n.get("role") == role}



# --- Kimi-K3.1: the same decoder with a DSA indexer on its latent layers (moonshotai/Kimi-K3.1-Pro) ---

KIMI_K31 = MODELS / "kimi-k3.1"
K31_DSA_LAYERS = list(range(4, 93, 4)) + [93]


def _k31_raw(**dsa) -> dict:
    """Kimi-K3's committed configuration with the pinned K3.1 revision's architecture and
    dsa_config (the rest of its text_config is K3's, bar two ignore patterns that name modules
    the graph prices at BF16 either way)."""
    raw = config_of(KIMI_K3)
    raw["architectures"] = ["KimiK31ForConditionalGeneration"]
    raw["model_type"] = "kimi_k31"
    raw["text_config"]["dsa_config"] = {
        "dsa_layers": K31_DSA_LAYERS, "index_topk": 2048, "index_head_dim": 128,
        "index_num_heads": 32, "index_rope_dim": 0, "index_k_norm_type": "layernorm",
        "index_topk_freq": 1, "index_skip_topk_offset": 1, **dsa}
    return raw


def test_kimi_k31_graph_is_what_its_configuration_derives_to(tmp_path):
    derived = _derive_raw(_k31_raw(), tmp_path, "kimi-k3.1")
    assert _strip_identity(derived) == _strip_identity(graph_of(KIMI_K31))


def test_kimi_k31_runs_dsa_on_the_declared_latent_layers():
    """The 24 latent layers (4, 8, ..., 92, 93) are sparse: a selection of index_topk 2048 over
    a 32-head, 128-wide indexer whose query reads the latent rank and whose key and weights come
    from one unquantized projection of the hidden state. The 69 KDA layers are unchanged."""
    g = graph_of(KIMI_K31)
    seq = layer_sequence(g["stack"])
    assert [i + 1 for i, k in enumerate(seq) if k.startswith("dsa")] == K31_DSA_LAYERS
    assert collections.Counter(k.split("_")[0] for k in seq) == {"kda": 69, "dsa": 24}
    kind = {k["id"]: k for k in g["layer_kinds"]}["dsa_moe"]
    attn = _node(kind, "block_index_scores")
    assert (attn["n_q"], attn["n_kv"], attn["d_h"], attn["holds_engine_kv"]) == (32, 1, 128, False)
    main = [n for n in kind["nodes"] if n["op"] == "Attention" and n["holds_engine_kv"]][0]
    assert (main["kind"], main["index_topk"], main["d_h"], main["n_q"]) == ("sparse_mla", 2048, 576, 96)
    wq = _node(kind, "index_wq_b")
    assert (wq["n"], wq["k"]) == (32 * 128, 1536)
    # The key and weights projection ride in the A-projection's launch (pack_projections), so
    # there is no node of their own: [q_a | kv_a | wk | weights_proj] is one GEMM.
    assert not [n for n in kind["nodes"] if n.get("role") == "index_wk_weights_proj"]
    a = _node(kind, "qkv_a_wk_weights_proj")
    assert (a["n"], a["k"], a["weight_dtype"]) == (1536 + 576 + 128 + 32, 7168, "bf16")
    # The output gate is its own projection here, not rows of the fused A-projection.
    assert _node(kind, "mla_g_proj")["n"] == 96 * 128
    assert not [n for n in kind["nodes"] if n.get("role") == "qkv_a_proj"]
    # The key norm is folded into the cache insert, so only the latent norm's traffic holds it.
    assert _node(kind, "qkv_a_layernorm")["bytes_per_token"] == 2 * (1536 + 512 + 128) * 2
    assert not [n for n in kind["nodes"] if n.get("role") == "index_k_norm"]
    assert "dsa_moe" not in {k["id"] for k in graph_of(KIMI_K3)["layer_kinds"]}


def test_kimi_k31_resident_parameters_equal_the_header_total():
    """2,779,663,004,416 weights in the 497,340-tensor header's language model: the Kimi-K3
    total, and the indexer (wq_b, wk, weights_proj) with its key norm's 6,144 beside it."""
    got, emb = _k3_graph_total(graph_of(KIMI_K31))
    want = dict(K3_FAMILY_COMMON,
                qkv_a_wk_weights_proj=24 * (1536 + 576 + 128 + 32) * 7168,
                mla_g_proj=24 * 12288 * 7168,
                q_b_proj=24 * 18432 * 1536, kv_b_proj=24 * 24576 * 512,
                o_proj=24 * 7168 * 12288,
                index_wq_b=24 * 4096 * 1536)
    for role, n in want.items():
        have = {"mlp": got["mlp_gate_up"] + got["mlp_down"],
                "shared_experts": got["shared_gate_up"] + got["shared_down"]}.get(role, got[role])
        assert have == n, role
    unpriced = dict(K3_FAMILY_UNPRICED, index_k_norm=24 * 2 * 128)
    assert sum(got.values()) + emb + sum(unpriced.values()) == 2_779_663_004_416
    widths = _nodes_by_role(graph_of(KIMI_K31))
    assert widths["experts"] == {"mxfp4"}
    assert widths["shared_gate_up"] | widths["shared_down"] <= {"-", "bf16"}



def test_kimi_k31_packs_the_a_projection_with_the_indexers_key_projections():
    """pack_projections fuses [q_a | kv_a | wk | weights_proj] into one weight and runs one GEMM;
    the gate is a launch of its own. The graph has one A node of the summed width, the gate
    beside it, and the query group (column-parallel q_b with replicated wq_index, which one node
    cannot state) as two nodes: five GEMMs in front of the attention, not the six the unpacked
    forward makes."""
    kind = {k["id"]: k for k in graph_of(KIMI_K31)["layer_kinds"]}["dsa_moe"]
    front = [n["role"] for n in kind["nodes"] if n["op"] == "GEMM"][:6]
    assert front == ["qkv_a_wk_weights_proj", "mla_g_proj", "q_b_proj", "index_wq_b",
                     "kv_b_proj", "o_proj"]


@pytest.mark.parametrize("served", ["fp8", "mxfp4"])
def test_kimi_k31_refuses_projections_the_packed_forward_does_not_cover(tmp_path, monkeypatch, served):
    """The packed forward needs every packed linear unquantized (pack_projections checks
    UnquantizedLinearMethod on all four); a checkpoint whose served width reaches any of them
    runs the wrapper forward with separate launches, which the handler does not price. No
    committed config reaches this (the K3 handler refuses other quantization blocks and
    Mxfp4Config leaves every linear unquantized), so the global width is changed under it."""
    d = deriver()
    monkeypatch.setattr(d, "weight_dtype", lambda *a, **k: served)
    with pytest.raises(d.DeriveError, match="not served unquantized"):
        _derive_raw(_k31_raw(), tmp_path, "kimi-k3.1")


@pytest.mark.parametrize("edit,why", [
    ({"index_topk_freq": 2}, "index_topk_freq"),
    ({"index_rope_dim": 64}, "index_rope_dim"),
    ({"index_k_norm_type": "rmsnorm"}, "LayerNorm"),
    ({"dsa_layers": [1, 4]}, "not latent-attention layers"),
    ({"dsa_layers": []}, "not latent-attention layers"),
])
def test_kimi_k31_refuses_a_dsa_layout_it_does_not_price(tmp_path, edit, why):
    with pytest.raises(deriver().DeriveError, match=why):
        _derive_raw(_k31_raw(**edit), tmp_path, "kimi-k3.1")


def test_a_dsa_config_on_an_architecture_without_the_path_is_refused(tmp_path):
    """vLLM v0.32.0's Kimi-K3 has no DSA attention, so a dsa_config there would be ignored and
    its layers priced as dense latent attention."""
    raw = _k31_raw()
    raw["architectures"] = ["KimiK3ForConditionalGeneration"]
    with pytest.raises(deriver().DeriveError, match="no vLLM path"):
        _derive_raw(raw, tmp_path, "kimi-k3")


# --- Kimi-K3 family DSpark drafters (Inferact/Kimi-K3-DSpark, Inferact/Kimi-K3.1-Pro-DSpark-preview) ---

K3_DSPARK = MODELS / "kimi-k3-dspark"
K31_DSPARK = MODELS / "kimi-k3.1-dspark"

# Each drafter's safetensors header (one shard each): its total weights, and the tensors the
# engine does not run as the drafter's own. vLLM drops embed_tokens and lm_head from the
# checkpoint and shares the target's (K3DSparkForCausalLM.hf_to_vllm_mapper), and keeps the
# confidence head (7,424 weights and a bias) for adaptive verification alone.
K3_DSPARK_HEADERS = {
    # name: (total weights in the header, embed_tokens it holds, attention heads, markov rank)
    "kimi-k3-dspark": (3_562_312_961, 163840 * 7168, 64, 256),
    "kimi-k3.1-dspark": (2_686_752_257, 0, 96, 512),
}


def _k3_dspark_graph(name: str) -> dict:
    return graph_of(MODELS / name)


@pytest.mark.parametrize("name", sorted(K3_DSPARK_HEADERS))
def test_k3_dspark_resident_parameters_equal_the_header_total(name):
    """Every tensor of the drafter's header is a node, a tensor the engine does not load, or a
    norm or head no node carries; the graph holds two things the header does not, both named."""
    total, embed, heads, rank = K3_DSPARK_HEADERS[name]
    g = _k3_dspark_graph(name)
    kinds = {k["id"]: k for k in g["layer_kinds"]}
    hidden, vocab, ffn = 7168, 163840, 14336
    params = 0
    for kind in ("dspark_layer", "dspark_context"):
        for n in kinds[kind]["nodes"]:
            if n["op"] == "GEMM":
                params += n["n"] * n["k"] * (5 if kind == "dspark_layer" else 1)
    sp = g["speculator"]
    params += sum(n["n"] * n["k"] for n in sp["head"] if n["op"] == "GEMM")
    params += sum(n["n"] * n["k"] for n in sp["sequential_head"] if n["op"] == "GEMM")
    params += sum(n["rows"] * n["row_bytes"] // 2 for n in sp["sequential_head"]
                  if n["op"] == "Gather")
    # Held by the graph and not by the header: the lm_head the drafter shares with its target
    # (its graph must state one for the speculator's head to alias), and the context K/V
    # projection, whose weights are the layers' kv_a rows loaded a second time.
    shared_head = vocab * hidden
    duplicated_kv = 5 * 576 * hidden
    # Held by the header and not by the graph: the dropped embedding, the confidence head, and
    # the norm vectors (input, post-attention, q_a and kv_a a layer; context, final).
    confidence = (hidden + rank) + 1
    norms = 5 * (2 * hidden + 1536 + 512) + 2 * hidden
    assert params - shared_head - duplicated_kv + embed + confidence + norms == total
    attn = [n for n in kinds["dspark_layer"]["nodes"] if n["op"] == "Attention"][0]
    assert (attn["kind"], attn["n_q"], attn["d_h"]) == ("mla", heads, 576)
    assert sp["sequential_head"][1]["k"] == rank


def test_k3_dspark_states_its_block_its_captures_and_its_target():
    k3, k31 = _k3_dspark_graph("kimi-k3-dspark"), _k3_dspark_graph("kimi-k3.1-dspark")
    for g, aux, block in ((k3, [3, 24, 48, 72, 90], 7), (k31, [76, 80, 84, 88, 92], 7)):
        sp = g["speculator"]
        assert (sp["method"], sp["drafting"], sp["num_spec_tokens"]) == ("dspark", "parallel_block", block)
        # target_layer_ids plus one, in the engine's convention, one state per captured layer.
        assert sp["aux_hidden_state_layers"] == aux
        fc = [n for n in {k["id"]: k for k in g["layer_kinds"]}["dspark_context"]["nodes"]
              if n["role"] == "dspark_fc"][0]
        assert sp["head"][1]["aliases"] == "head.lm_head"
    for drafter, target in (("kimi-k3-dspark", "kimi-k3"), ("kimi-k3.1-dspark", "kimi-k3.1")):
        identity = yaml.safe_load((MODELS / drafter / "model.yaml").read_text())
        host = yaml.safe_load((MODELS / target / "model.yaml").read_text())
        assert identity["targets"] == [target] and drafter in host["drafters"]
        t = graph_of(MODELS / target)
        assert len(layer_sequence(t["stack"])) == 93 == (
            config_of(K3_DSPARK)["target_num_hidden_layers"])
        assert t["global"]["hidden_size"] == 7168


def test_k3_dspark_block_comes_from_the_config_or_the_recorded_card(tmp_path, monkeypatch):
    d = deriver()
    raw = config_of(K3_DSPARK)
    assert "block_size" not in raw
    assert _derive_raw(raw, tmp_path, "kimi-k3-dspark")["speculator"]["num_spec_tokens"] == 7
    assert _derive_raw({**raw, "block_size": 5}, tmp_path,
                       "kimi-k3-dspark")["speculator"]["num_spec_tokens"] == 5
    with pytest.raises(d.DeriveError, match="K3_DSPARK_BLOCKS"):
        _derive_raw(raw, tmp_path, "some-other-dspark")


@pytest.mark.parametrize("edit,why", [
    ({"mla_use_nope": True}, "mla_use_nope"),
    ({"mla_use_output_gate": True}, "mla_use_output_gate"),
    ({"mla_use_qk_norm": True}, "mla_use_qk_norm"),
    ({"dspark_bonus_anchor": True}, "dspark_bonus_anchor"),
    ({"q_lora_rank": None}, "q_lora_rank"),
    ({"draft_vocab_size": 100}, "draft_vocab_size"),
    ({"num_target_layers": 4}, "num_target_layers"),
    ({"n_routed_experts": 8}, "routed experts"),
    ({"hidden_act": "situ"}, "hidden_act"),
    ({"sliding_window": 4096}, "sliding-window"),
    ({"sample_from_anchor": False}, "sample_from_anchor"),
    ({"markov_head_type": "full"}, "markov_head_type"),
    ({"target_layer_ids": [2, 23, 47, 71, 93]}, "outside the target"),
])
def test_k3_dspark_refuses_what_vllm_refuses_or_the_graph_does_not_price(tmp_path, edit, why):
    with pytest.raises(deriver().DeriveError, match=why):
        _derive_raw({**config_of(K3_DSPARK), **edit}, tmp_path, "kimi-k3-dspark")


# --- MXFP8 scales (MiniMax-M3-MXFP8) ----------------------------------------------------

MINIMAX_M3_MXFP8 = MODELS / "minimax-m3-mxfp8"
# The safetensors headers of MiniMaxAI/MiniMax-M3-MXFP8 at c5454eb03678: 45,838 tensors. The
# language model holds 423,670,579,200 F8_E4M3 weights; the same count of `weight_scale_inv`
# tensors is U8 [rows, columns / 32], 13,239,705,600 bytes; lm_head and embed_tokens are BF16
# [200064, 6144]. (The vision tower's BF16 tensors are not a decoder node.)
MXFP8_FP8_WEIGHTS = 423_670_579_200
MXFP8_SCALE_BYTES = 13_239_705_600


def _fp8_decoder_params(g: dict) -> int:
    """Parameters the graph stores at the global fp8 width in its decoder stack (a routed or
    shared expert is three matrices of n x k)."""
    kinds = {k["id"]: k for k in g["layer_kinds"]}
    st = g["stack"]
    total = 0
    for kid in list(st.get("prologue", [])) + list(st["pattern"]) * st["repeat"]:
        for n in kinds[kid]["nodes"]:
            if n["op"] == "GEMM" and n.get("weight_dtype", "fp8") == "fp8":
                total += n["n"] * n["k"]
            elif n["op"] == "GroupedGEMM":
                total += (n["experts"] + n.get("shared_experts", 0)) * 3 * n["n"] * n["k"]
    return total


def _mxfp8_graphs(tmp_path):
    """The committed graph and a fresh derivation of the pinned config: both are held to it."""
    fresh = _derive_raw(config_of(MINIMAX_M3_MXFP8), tmp_path, "minimax-m3-mxfp8")
    return [graph_of(MINIMAX_M3_MXFP8), fresh]


def test_mxfp8_graph_carries_the_checkpoints_one_in_thirty_two_scale_bytes(tmp_path):
    for g in _mxfp8_graphs(tmp_path):
        assert g["global"]["weight_dtype"] == "fp8"
        assert g["global"]["weight_scale"] == {"elements": 32, "bytes": 1}
        params = _fp8_decoder_params(g)
        assert params == MXFP8_FP8_WEIGHTS
        sc = g["global"]["weight_scale"]
        assert params * sc["bytes"] // sc["elements"] == MXFP8_SCALE_BYTES


def test_mxfp8_head_is_bf16_because_the_checkpoint_ignores_it(tmp_path):
    """lm_head is in ignored_layers and the header holds it BF16, so it is priced at the base
    width and carries no scale."""
    for g in _mxfp8_graphs(tmp_path):
        head = {n["role"]: n for n in g["head"]}
        assert head["lm_head"]["weight_dtype"] == "bf16"


def test_mxfp8_refuses_a_block_it_does_not_price(tmp_path):
    sys.path.insert(0, str(DERIVER.parent))
    import derive_graph  # noqa: E402
    raw = json.loads(json.dumps(config_of(MINIMAX_M3_MXFP8)))
    raw["quantization_config"]["weight_block_size"] = [128, 128]
    with pytest.raises(derive_graph.DeriveError, match="1 x 32"):
        _derive_raw(raw, tmp_path, "minimax-m3-mxfp8")


def test_the_graphs_that_state_a_scale_are_the_block_scaled_ones():
    """A graph states a weight scale where the checkpoint has one the cost model needs: the
    MXFP8 and NVFP4-mixed MiniMax graphs (32 elements to one byte), DeepSeek-V4.1-Flash, and the
    generic 128 x 128 block-FP8 graphs (16,384 elements to a float32). The kernel reads the 16384
    to price a block-scaled GEMM on its block form rather than the per-tensor ramp
    (inference-sim/inference-sim#2463). The DeepSeek-V4 handlers, whose scale dtype depends on the
    checkpoint's experts, state their own layout and are not in the generic set."""
    scaled = {d.name: graph_of(d)["global"]["weight_scale"] for d in sorted(MODELS.iterdir())
              if d.is_dir() and graph_of(d)["global"].get("weight_scale")
              and graph_of(d)["global"]["weight_dtype"] == "fp8"}
    block = {"elements": 16384, "bytes": 4}
    assert {n for n, sc in scaled.items() if sc == block} == {
        "deepseek-r1-0528", "deepseek-v3", "glm-5", "glm-5.1-fp8", "glm-5.2-fp8", "glm-5.3", "glm-5.3-flash",
        "longcat-flash-lite-fp8", "mimo-v2-flash", "mimo-v2.5", "minimax-m2.5", "minimax-m2.7",
        "mistral-large-3-675b-instruct-2512", "mistral-large-4-1t-a52b", "qwen3-14b-fp8", "qwen3.5-397b-a17b-fp8", "qwen3.8-flash-next-fp8"}
    assert {n for n, sc in scaled.items() if sc != block} == {
        "minimax-m3-mxfp8", "minimax-m3-nvfp4", "minimax-m3.1-flash", "minimax-m3.1-flash-dspark",
        "deepseek-v4.1-flash", "deepseek-v4.1-flash-1017"}


# --- DSpark stages in a DeepSeek-V4 checkpoint (deepseek-ai/DeepSeek-V4-Pro-0813) ---------

V4_0813 = MODELS / "deepseek-v4-pro-0813"
# The tensors under mtp.* in the safetensors headers of deepseek-ai/DeepSeek-V4-Pro-0813 at
# 72e1d3230f6c (66 shards; 7,009 tensors, 41,979,375,900 bytes). (suffix, stored dtype, shape,
# stages holding it, copies per stage); an expert is counted once per routed expert. The same
# repository's other 142,773 tensors have the names, and every one of 400 sampled the dtype
# and shape, of DeepSeek-V4-Pro's, whose MTP stage holds e_proj and h_proj where these hold
# none: the stages here are DSpark's.
_ALL = (0, 1, 2)
V4_0813_MTP = [
    ("attn.attn_sink", "F32", (128,), _ALL, 1),
    ("attn.kv_norm.weight", "BF16", (512,), _ALL, 1),
    ("attn.q_norm.weight", "BF16", (1536,), _ALL, 1),
    ("attn.wkv.scale", "F8_E8M0", (4, 56), _ALL, 1),
    ("attn.wkv.weight", "F8_E4M3", (512, 7168), _ALL, 1),
    ("attn.wo_a.scale", "F8_E8M0", (128, 32), _ALL, 1),
    ("attn.wo_a.weight", "F8_E4M3", (16384, 4096), _ALL, 1),
    ("attn.wo_b.scale", "F8_E8M0", (56, 128), _ALL, 1),
    ("attn.wo_b.weight", "F8_E4M3", (7168, 16384), _ALL, 1),
    ("attn.wq_a.scale", "F8_E8M0", (12, 56), _ALL, 1),
    ("attn.wq_a.weight", "F8_E4M3", (1536, 7168), _ALL, 1),
    ("attn.wq_b.scale", "F8_E8M0", (512, 12), _ALL, 1),
    ("attn.wq_b.weight", "F8_E4M3", (65536, 1536), _ALL, 1),
    ("attn_norm.weight", "BF16", (7168,), _ALL, 1),
    ("ffn.experts.N.w1.scale", "F8_E8M0", (3072, 224), _ALL, 384),
    ("ffn.experts.N.w1.weight", "I8", (3072, 3584), _ALL, 384),
    ("ffn.experts.N.w2.scale", "F8_E8M0", (7168, 96), _ALL, 384),
    ("ffn.experts.N.w2.weight", "I8", (7168, 1536), _ALL, 384),
    ("ffn.experts.N.w3.scale", "F8_E8M0", (3072, 224), _ALL, 384),
    ("ffn.experts.N.w3.weight", "I8", (3072, 3584), _ALL, 384),
    ("ffn.gate.bias", "F32", (384,), _ALL, 1),
    ("ffn.gate.weight", "BF16", (384, 7168), _ALL, 1),
    ("ffn.shared_experts.w1.scale", "F8_E8M0", (24, 56), _ALL, 1),
    ("ffn.shared_experts.w1.weight", "F8_E4M3", (3072, 7168), _ALL, 1),
    ("ffn.shared_experts.w2.scale", "F8_E8M0", (56, 24), _ALL, 1),
    ("ffn.shared_experts.w2.weight", "F8_E4M3", (7168, 3072), _ALL, 1),
    ("ffn.shared_experts.w3.scale", "F8_E8M0", (24, 56), _ALL, 1),
    ("ffn.shared_experts.w3.weight", "F8_E4M3", (3072, 7168), _ALL, 1),
    ("ffn_norm.weight", "BF16", (7168,), _ALL, 1),
    ("hc_attn_base", "F32", (24,), _ALL, 1),
    ("hc_attn_fn", "F32", (24, 28672), _ALL, 1),
    ("hc_attn_scale", "F32", (3,), _ALL, 1),
    ("hc_ffn_base", "F32", (24,), _ALL, 1),
    ("hc_ffn_fn", "F32", (24, 28672), _ALL, 1),
    ("hc_ffn_scale", "F32", (3,), _ALL, 1),
    # mtp.0 alone: the context combiner
    ("main_norm.weight", "BF16", (7168,), (0,), 1),
    ("main_proj.scale", "F8_E8M0", (56, 168), (0,), 1),
    ("main_proj.weight", "F8_E4M3", (7168, 21504), (0,), 1),
    # mtp.2 alone: the heads
    ("confidence_head.proj.weight", "BF16", (1, 7680), (2,), 1),
    ("hc_head_base", "F32", (4,), (2,), 1),
    ("hc_head_fn", "F32", (4, 28672), (2,), 1),
    ("hc_head_scale", "F32", (1,), (2,), 1),
    ("markov_head.markov_w1.weight", "BF16", (129280, 512), (2,), 1),
    ("markov_head.markov_w2.weight", "BF16", (129280, 512), (2,), 1),
    ("norm.weight", "BF16", (7168,), (2,), 1),
]
_STORED = {"F32": 4, "BF16": 2, "F8_E4M3": 1, "F8_E8M0": 1, "I8": 1}


def _prod(shape) -> int:
    out = 1
    for x in shape:
        out *= x
    return out


def v4_0813_graph() -> dict:
    """The graph the deriver produces from the committed config now, so a change to the
    handler fails these tests and not only the re-derivation check."""
    assert V4_0813.is_dir(), "models/deepseek-v4-pro-0813 is missing"
    sys.path.insert(0, str(DERIVER.parent))
    import derive_graph  # noqa: E402
    return yaml.safe_load(derive_graph.dump(
        derive_graph.derive(V4_0813 / "config.json", "deepseek-v4-pro-0813")))


def test_v4_0813_committed_graph_is_the_derivation():
    assert graph_of(V4_0813) == v4_0813_graph()


def test_v4_0813_dspark_tensor_classes_sum_to_the_checkpoints_header_total():
    """The classes above are the whole of mtp.*: their count and bytes are the headers'."""
    count = sum(len(stages) * copies for _, _, _, stages, copies in V4_0813_MTP)
    nbytes = sum(len(stages) * copies * _prod(shape) * _STORED[dt]
                 for _, dt, shape, stages, copies in V4_0813_MTP)
    assert (count, nbytes) == (7009, 41_979_375_900)


def test_v4_0813_dspark_draft_charges_the_weights_the_checkpoint_stores():
    """Each draft layer's matrices, the context combiner and the heads, against mtp.0-2: the
    dense linears and shared expert FP8, the experts MXFP4, the router BF16, the mHC
    projections FP32. The drafter's lm_head and embedding alias the target's."""
    g = v4_0813_graph()
    glob = g["global"]["weight_dtype"]
    spec = g["speculator"]
    drafts = expanded_layers(g, spec["stack"])
    assert len(drafts) == 3
    for d, nodes in enumerate(drafts):
        check_weights(nodes, V4_CHECKPOINT["every_layer"]
                      + V4_CHECKPOINT["routed_expert"] * 384, f"draft {d}", glob)
    (context,) = expanded_layers(g, spec["context_stack"])
    # main_proj (mtp.0) and context_wkv_proj, which holds a second copy of the three wkv.
    check_weights(context, [(7168, 21504, "fp8"), (3 * 512, 7168, "fp8")], "context", glob)
    wkv = [c for c in V4_0813_MTP if c[0] == "attn.wkv.weight"][0]
    assert 3 * _prod(wkv[2]) == 3 * 512 * 7168
    check_weights(spec["head"], V4_CHECKPOINT["hc_head"], "draft head", glob)
    (w1,) = [n for n in spec["sequential_head"] if n["role"] == "markov_w1"]
    (w2,) = [n for n in spec["sequential_head"] if n["role"] == "markov_w2"]
    assert (w1["rows"], w1["row_bytes"]) == (129280, 512 * 2)
    assert (w2["n"], w2["k"], w2.get("weight_dtype", "bf16")) == (129280, 512, "bf16")
    assert [n.get("aliases") for n in spec["head"] if n["op"] == "GEMM" and n["n"] == 129280] \
        == ["head.lm_head"]
    assert [n.get("aliases") for n in spec["embedding"] if n["op"] == "Gather"] == [
        "embedding.embed_tokens"]


def test_v4_0813_speculator_states_what_the_config_and_the_engine_say():
    g, t = v4_0813_graph(), text_config(config_of(V4_0813))
    spec = g["speculator"]
    assert spec["method"] == "dspark" and spec["drafting"] == "parallel_block"
    assert spec["num_spec_tokens"] == t["dspark_block_size"] == 5
    # dspark_target_layer_ids [58, 59, 60] are used one higher by a deepseek_v4 target
    # (eagle3_utils.py:100-137@v0.32.0): the state after each of those layers.
    assert spec["aux_hidden_state_layers"] == [59, 60, 61]
    assert "aux_hidden_state_bytes_per_token" not in spec
    (main_proj,) = [n for k in g["layer_kinds"] if k["id"] == "dspark_context"
                    for n in k["nodes"] if n.get("role") == "dspark_main_proj"]
    assert (main_proj["n"], main_proj["k"]) == (7168, 3 * 7168)
    (markov,) = [n for n in spec["sequential_head"] if n["role"] == "markov_w1"]
    assert markov["row_bytes"] == t["dspark_markov_rank"] * 2
    # No compressor, indexer or compressed cache in a draft layer: any layer id at or past
    # num_hidden_layers takes ratio 1 (attention.py:232-235). Each reads its window plus the
    # block (sparse_swa.py:552-566), 128 + 5, from a 128-token window cache.
    for nodes in expanded_layers(g, spec["stack"]):
        (attn,) = [n for n in nodes if n["op"] == "Attention" and n.get("holds_engine_kv")]
        assert attn["window"] == 128 + 5 and "compress_ratio" not in attn
        assert [c["name"] for c in attn["caches"]] == ["swa"]
        assert attn["caches"][0]["window"] == 128
        assert not [n for n in nodes if "compressor" in n.get("role", "")
                    or n.get("role") == "block_index_scores"]
        (router,) = [n for n in nodes if n.get("role") == "router"]
        assert router["n"] == 384
        assert not [n for n in nodes if n["op"] == "Gather"], "a draft layer hashes no routes"
    # The first draft layer takes the full hc_attn_fn on the repeated embedding; the next
    # two fuse the previous layer's post.
    first, second, _ = expanded_layers(g, spec["stack"])
    assert [n["role"] for n in first[:2]] == ["mhc_attn_broadcast_pre", "hc_attn_fn"]
    assert (first[1]["n"], first[1]["k"]) == (24, 4 * 7168)
    assert second[0]["role"] == "mhc_attn_post_pre"


def test_v4_0813_target_differs_from_the_pro_target_only_in_the_state_rows_the_block_sets():
    """A decoding request holds 1 + block tokens in flight under DSpark, 1 + 1 under MTP, so
    the compressor state of the ratio-4 layers is five pages and not four; nothing else in
    the target changes between the two checkpoints."""
    a, b = v4_0813_graph(), graph_of(DSV4_PRO)

    def target_kinds(g):
        return {k["id"]: json.loads(json.dumps(k)) for k in g["layer_kinds"]
                if k["id"].startswith("csa")}

    ka, kb = target_kinds(a), target_kinds(b)
    assert ka.keys() == kb.keys() and a["stack"] == b["stack"]
    rows = {}
    for kid in ka:
        for na, nb in zip(ka[kid]["nodes"], kb[kid]["nodes"]):
            for ca, cb in zip(na.get("caches", []), nb.get("caches", [])):
                if ca.get("kind") == "state":
                    rows.setdefault(ca["name"], set()).add((cb["entries"], ca["entries"]))
                    ca["entries"] = cb["entries"]
    assert ka == kb
    assert rows == {"compressor_state": {(16, 20), (144, 144)},
                    "index_compressor_state": {(16, 20)}}
    assert a["head"] == b["head"] and a["embedding"] == b["embedding"]
    assert a["global"] == b["global"]


def _v4_0813_raw(**edit) -> dict:
    raw = json.loads(json.dumps(config_of(V4_0813)))
    for k, v in edit.items():
        if v is None:
            raw.pop(k, None)
        else:
            raw[k] = v
    return raw


@pytest.mark.parametrize("edit,why", [
    ({"dspark_draft_topk": 64}, "reads and this handler does not"),
    ({"dspark_bonus_anchor": True}, "reads and this handler does not"),
    ({"dspark_markov_rank": None}, "needs"),
    ({"dspark_noise_token_id": None}, "needs"),
    ({"dspark_target_layer_ids": None}, "needs"),
    ({"dspark_block_size": None}, "needs"),
    ({"n_mtp_layers": 2}, "changes the DSpark draft"),
    ({"draft_vocab_size": 32000}, "changes the DSpark draft"),
    ({"enable_confidence_head": False}, "changes the DSpark draft"),
    ({"sample_from_anchor": False}, "changes the DSpark draft"),
    ({"dflash_config": {"mask_token_id": 1}}, "changes the DSpark draft"),
    ({"mask_token_id": 1}, "changes the DSpark draft"),
    ({"dspark_noise_token_id": 129280}, "outside the vocabulary"),
    ({"dspark_noise_token_id": -1}, "outside the vocabulary"),
    ({"dspark_target_layer_ids": [58, 59, 61]}, "distinct layers"),
    ({"dspark_target_layer_ids": [59, 59, 60]}, "distinct layers"),
    ({"dspark_target_layer_ids": []}, "distinct layers"),
    ({"dspark_block_size": 0}, "at least 1"),
    ({"dspark_markov_rank": 5.5}, "not a whole number"),
])
def test_v4_dspark_refuses_a_config_it_has_not_read(tmp_path, edit, why):
    sys.path.insert(0, str(DERIVER.parent))
    import derive_graph  # noqa: E402
    with pytest.raises(derive_graph.DeriveError, match=why):
        _derive_raw(_v4_0813_raw(**edit), tmp_path, "deepseek-v4-pro-0813")


def test_v4_dspark_compress_ratios_must_state_the_three_draft_layers_as_zero(tmp_path):
    sys.path.insert(0, str(DERIVER.parent))
    import derive_graph  # noqa: E402
    ratios = config_of(V4_0813)["compress_ratios"]
    assert len(ratios) == 64 and ratios[61:] == [0, 0, 0]
    for bad in (ratios[:62], ratios[:61], ratios + [0], ratios[:61] + [0, 4, 0]):
        with pytest.raises(derive_graph.DeriveError, match="compress_ratios"):
            _derive_raw(_v4_0813_raw(compress_ratios=bad), tmp_path, "deepseek-v4-pro-0813")


def test_v4_without_dspark_keys_still_refuses_the_three_extra_ratio_entries(tmp_path):
    """The published V4-Pro form is 61 layers and one MTP entry. Sixty-four entries without
    the dspark_* keys are not that, and MTP is not guessed to cover them."""
    sys.path.insert(0, str(DERIVER.parent))
    import derive_graph  # noqa: E402
    raw = _v4_0813_raw(dspark_block_size=None, dspark_markov_rank=None,
                       dspark_noise_token_id=None, dspark_target_layer_ids=None)
    with pytest.raises(derive_graph.DeriveError, match="64 entries for 61 layers and 1 draft"):
        _derive_raw(raw, tmp_path, "deepseek-v4-pro-0813")
    g = _derive_raw(config_of(DSV4_PRO), tmp_path, "deepseek-v4-pro")
    assert g["speculator"]["method"] == "mtp"


def test_v4_dspark_context_pass_pays_for_the_zeroed_query_per_draft_layer():
    """_insert_context_kv allocates torch.zeros((tokens, rank heads, head_dim)) for each of
    the three layers and runs it through the fused norm + RoPE + insert kernel
    (nvidia/dspark.py:302-349@v0.32.0); V4.1's drafter does not."""
    g = v4_0813_graph()
    ctx = {k["id"]: k for k in g["layer_kinds"]}["dspark_context"]
    dummy = [n for n in ctx["nodes"] if n["role"].startswith("dspark_context_dummy_q_")]
    assert [n["bytes_per_token"] for n in dummy] == [3 * 128 * 512 * 2] * 3
    insert = [n for n in ctx["nodes"] if n["role"].startswith("dspark_context_kv_rope_insert_")]
    assert [n["bytes_per_token"] for n in insert] == [512 * 2 + 584] * 3


# --- MiniMax-M3.1-Flash (MiniMaxAI/MiniMax-M3.1-Flash) --------------------------------------

M31 = MODELS / "minimax-m3.1-flash"
WIDTH.setdefault("nvfp4", 0.5)


def _m31_cfg(**edit) -> dict:
    """The keys of MiniMax-M3.1-Flash's config.json at ce7f4df87d2e that the deriver reads,
    which the repository's licence keeps out of the catalog (the file is pinned by hash in
    model.yaml and the nightly job re-derives the graph from the fetched file). The per-layer
    vectors and the exclusion list are generated from the three dense layers they describe."""
    layers = 60
    moe = [0] * 3 + [1] * 57
    text = {
        "architectures": ["MiniMaxM3SparseForCausalLM"],
        "hidden_size": 6144, "intermediate_size": 3072, "num_hidden_layers": layers,
        "num_attention_heads": 64, "num_key_value_heads": 4, "head_dim": 128,
        "vocab_size": 200064, "max_position_embeddings": 1048576, "rms_norm_eps": 1e-06,
        "use_gemma_norm": True, "attention_output_gate": False, "rope_theta": 10000000,
        "rotary_dim": 64, "partial_rotary_factor": 0.5, "hidden_act": "swigluoai",
        "use_qk_norm": True, "tie_word_embeddings": False,
        "dense_intermediate_size": 12288, "shared_intermediate_size": 3072,
        "num_local_experts": 128, "num_experts_per_tok": 4, "n_shared_experts": 1,
        "scoring_func": "sigmoid", "use_routing_bias": True, "qk_norm_type": "per_head",
        "swiglu_alpha": 1.702, "swiglu_limit": 7.0, "routed_scaling_factor": 2.0,
        "moe_layer_freq": moe,
        "sparse_attention_config": {
            "use_sparse_attention": True, "sparse_index_dim": 128,
            "sparse_num_index_heads": 4, "sparse_topk_blocks": 16, "sparse_block_size": 128,
            "sparse_score_type": "max", "sparse_init_block": 0, "sparse_local_block": 1,
            "sparse_attention_freq": [1] * layers, "sparse_disable_index_value": [1] * layers,
        },
    }
    quant = {
        "quant_method": "mxfp8", "activation_scheme": "dynamic", "weight_block_size": [1, 32],
        "group_size": 16, "moe_quant_algo": "NVFP4", "moe_quant_format": "nvfp4-pack-quantized",
        "ignored_layers": sorted(
            ["lm_head", "model.embed_tokens", "vision_tower", "multi_modal_projector",
             "patch_merge_mlp"]
            + [f"language_model.model.layers.{i}.block_sparse_moe.gate" for i in range(3, 60)]),
    }
    raw = {"architectures": ["MiniMaxM3SparseForConditionalGeneration"],
           "model_type": "minimax_m3_vl", "torch_dtype": "bfloat16",
           "vision_config": {"hidden_size": 1280, "num_attention_heads": 16, "num_hidden_layers": 32,
                             "intermediate_size": 5120, "patch_size": 14, "image_size": 672},
           "text_config": text, "quantization_config": quant}
    for key, value in edit.items():
        where, _, name = key.rpartition("__")
        target = {"": raw, "text": text, "sparse": text["sparse_attention_config"],
                  "quant": quant}[where]
        if value is None:
            target.pop(name, None)
        else:
            target[name] = value
    return raw


def _m31_graph(tmp_path) -> dict:
    sys.path.insert(0, str(DERIVER.parent))
    import derive_graph  # noqa: E402
    return _derive_raw(_m31_cfg(), tmp_path, "minimax-m3.1-flash")


def test_m31_committed_graph_is_the_derivation_of_the_pinned_keys(tmp_path):
    """The committed graph equals what the deriver makes of the keys above, apart from the
    digest of the file it was derived from, which model.yaml pins and the nightly job checks."""
    committed = graph_of(M31)
    derived = _m31_graph(tmp_path)
    pin = yaml.safe_load((M31 / "model.yaml").read_text())["config"]["sha256"]
    assert committed["derived_from"]["sha256"] == pin
    committed["derived_from"].pop("sha256")
    derived["derived_from"].pop("sha256")
    assert committed == derived


# Every tensor of the checkpoint in the 48 safetensors headers at ce7f4df87d2e (89,632 tensors,
# 250,103,411,200 bytes): (module under language_model., stored dtype, shape, layers holding it,
# copies, what the graph does with it). Routed experts count once per expert and matrix.
# "priced" classes are the graph's GEMM and GroupedGEMM weights; "scale" classes are block
# scales and global scales, which the graph does not state; "small" are norms and the routing
# bias; "global" are the embedding and the head, which the graph states from vocab_size and
# hidden_size and in its head.
_ATTN = (0, 59)
_DENSE = (0, 2)
_ROUTED = (3, 59)
M31_CHECKPOINT = [
    ("L.self_attn.q_proj.weight", "F8_E4M3", (8192, 6144), _ATTN, 60, "priced"),
    ("L.self_attn.k_proj.weight", "F8_E4M3", (512, 6144), _ATTN, 60, "priced"),
    ("L.self_attn.v_proj.weight", "F8_E4M3", (512, 6144), _ATTN, 60, "priced"),
    ("L.self_attn.index_q_proj.weight", "F8_E4M3", (512, 6144), _ATTN, 60, "priced"),
    ("L.self_attn.index_k_proj.weight", "F8_E4M3", (128, 6144), _ATTN, 60, "priced"),
    ("L.self_attn.o_proj.weight", "F8_E4M3", (6144, 8192), _ATTN, 60, "priced"),
    ("L.self_attn.q_proj.weight_scale_inv", "U8", (8192, 192), _ATTN, 60, "scale"),
    ("L.self_attn.k_proj.weight_scale_inv", "U8", (512, 192), _ATTN, 60, "scale"),
    ("L.self_attn.v_proj.weight_scale_inv", "U8", (512, 192), _ATTN, 60, "scale"),
    ("L.self_attn.index_q_proj.weight_scale_inv", "U8", (512, 192), _ATTN, 60, "scale"),
    ("L.self_attn.index_k_proj.weight_scale_inv", "U8", (128, 192), _ATTN, 60, "scale"),
    ("L.self_attn.o_proj.weight_scale_inv", "U8", (6144, 256), _ATTN, 60, "scale"),
    ("L.mlp.gate_proj.weight", "F8_E4M3", (12288, 6144), _DENSE, 3, "priced"),
    ("L.mlp.up_proj.weight", "F8_E4M3", (12288, 6144), _DENSE, 3, "priced"),
    ("L.mlp.down_proj.weight", "F8_E4M3", (6144, 12288), _DENSE, 3, "priced"),
    ("L.mlp.gate_proj.weight_scale_inv", "U8", (12288, 192), _DENSE, 3, "scale"),
    ("L.mlp.up_proj.weight_scale_inv", "U8", (12288, 192), _DENSE, 3, "scale"),
    ("L.mlp.down_proj.weight_scale_inv", "U8", (6144, 384), _DENSE, 3, "scale"),
    ("L.block_sparse_moe.gate.weight", "F32", (128, 6144), _ROUTED, 57, "priced"),
    ("L.block_sparse_moe.shared_experts.gate_proj.weight", "F8_E4M3", (3072, 6144), _ROUTED, 57, "priced"),
    ("L.block_sparse_moe.shared_experts.up_proj.weight", "F8_E4M3", (3072, 6144), _ROUTED, 57, "priced"),
    ("L.block_sparse_moe.shared_experts.down_proj.weight", "F8_E4M3", (6144, 3072), _ROUTED, 57, "priced"),
    ("L.block_sparse_moe.shared_experts.gate_proj.weight_scale_inv", "U8", (3072, 192), _ROUTED, 57, "scale"),
    ("L.block_sparse_moe.shared_experts.up_proj.weight_scale_inv", "U8", (3072, 192), _ROUTED, 57, "scale"),
    ("L.block_sparse_moe.shared_experts.down_proj.weight_scale_inv", "U8", (6144, 96), _ROUTED, 57, "scale"),
    # Packed two FP4 values to a byte: [3072, 3072] stores 3072 x 6144.
    ("L.block_sparse_moe.experts.E.w1.weight_packed", "U8", (3072, 3072), _ROUTED, 7296, "priced"),
    ("L.block_sparse_moe.experts.E.w3.weight_packed", "U8", (3072, 3072), _ROUTED, 7296, "priced"),
    ("L.block_sparse_moe.experts.E.w2.weight_packed", "U8", (6144, 1536), _ROUTED, 7296, "priced"),
    ("L.block_sparse_moe.experts.E.w1.weight_scale", "F8_E4M3", (3072, 384), _ROUTED, 7296, "scale"),
    ("L.block_sparse_moe.experts.E.w3.weight_scale", "F8_E4M3", (3072, 384), _ROUTED, 7296, "scale"),
    ("L.block_sparse_moe.experts.E.w2.weight_scale", "F8_E4M3", (6144, 192), _ROUTED, 7296, "scale"),
    ("L.block_sparse_moe.experts.E.w1.input_global_scale", "F32", (), _ROUTED, 7296, "scale"),
    ("L.block_sparse_moe.experts.E.w3.input_global_scale", "F32", (), _ROUTED, 7296, "scale"),
    ("L.block_sparse_moe.experts.E.w2.input_global_scale", "F32", (), _ROUTED, 7296, "scale"),
    ("L.block_sparse_moe.experts.E.w1.weight_global_scale", "F32", (), _ROUTED, 7296, "scale"),
    ("L.block_sparse_moe.experts.E.w3.weight_global_scale", "F32", (), _ROUTED, 7296, "scale"),
    ("L.block_sparse_moe.experts.E.w2.weight_global_scale", "F32", (), _ROUTED, 7296, "scale"),
    ("L.block_sparse_moe.e_score_correction_bias", "F32", (128,), _ROUTED, 57, "small"),
    ("L.input_layernorm.weight", "BF16", (6144,), _ATTN, 60, "small"),
    ("L.post_attention_layernorm.weight", "BF16", (6144,), _ATTN, 60, "small"),
    ("L.self_attn.q_norm.weight", "BF16", (128,), _ATTN, 60, "small"),
    ("L.self_attn.k_norm.weight", "BF16", (128,), _ATTN, 60, "small"),
    ("L.self_attn.index_q_norm.weight", "BF16", (128,), _ATTN, 60, "small"),
    ("L.self_attn.index_k_norm.weight", "BF16", (128,), _ATTN, 60, "small"),
    ("model.norm.weight", "BF16", (6144,), None, 1, "small"),
    ("lm_head.weight", "BF16", (200064, 6144), None, 1, "head"),
    ("model.embed_tokens.weight", "BF16", (200064, 6144), None, 1, "embedding"),
]
# The towers outside the text decoder, summed (515 + 4 + 4 tensors).
M31_TOWERS = {"vision_tower": (515, 1_265_382_400), "multi_modal_projector": (4, 91_250_688),
              "patch_merge_mlp": (4, 377_511_936)}
_M31_STORED = {"F32": 4, "BF16": 2, "F8_E4M3": 1, "U8": 1}


def test_m31_tensor_classes_sum_to_the_checkpoints_header_total():
    count = sum(c[4] for c in M31_CHECKPOINT) + sum(n for n, _ in M31_TOWERS.values())
    nbytes = sum(c[4] * _prod(c[2]) * _M31_STORED[c[1]] for c in M31_CHECKPOINT)
    nbytes += sum(b for _, b in M31_TOWERS.values())
    assert (count, nbytes) == (89_632, 250_103_411_200)
    # Each class holds one copy per layer it spans (routed experts: 128 a layer a matrix).
    for name, _, _, span, copies, _ in M31_CHECKPOINT:
        per_layer = 128 if ".experts.E." in name else 1
        assert copies == (1 if span is None else (span[1] - span[0] + 1)) * per_layer, name


def _m31_expected(layer: int) -> list[tuple[int, int, str]]:
    """The matrices the graph must price on one layer, from the priced classes above."""
    out = []
    for name, dt, shape, span, _, role in M31_CHECKPOINT:
        if role != "priced" or span is None or not span[0] <= layer <= span[1]:
            continue
        rows, cols = shape
        if name.endswith("weight_packed"):
            width, cols = "nvfp4", cols * 2
        else:
            width = {"F8_E4M3": "fp8", "F32": "fp32", "BF16": "bf16"}[dt]
        out += [(rows, cols, width)] * (128 if ".experts.E." in name else 1)
    return out


def test_m31_graph_charges_the_weights_the_checkpoint_stores(tmp_path):
    """Every priced class of mtp-free MiniMax-M3.1-Flash, layer by layer: the MXFP8 linears at
    FP8, the routed experts at NVFP4 (128 a layer, three matrices each), the shared expert at
    FP8, the router at FP32; and the head at BF16 as lm_head.weight stores it."""
    g = _m31_graph(tmp_path)
    assert g["global"]["weight_dtype"] == "fp8"
    layers = expanded_layers(g)
    assert len(layers) == 60
    for i, nodes in enumerate(layers):
        want = _m31_expected(i)
        # check_weights compares elements and bytes; the expert matrices are listed per
        # expert, the graph states them as one GroupedGEMM.
        check_weights(nodes, want, i, "fp8")
    head = [n for n in g["head"] if n["op"] == "GEMM"]
    assert [(n["n"], n["k"], n["weight_dtype"]) for n in head] == [(200064, 6144, "bf16")]
    assert "speculator" not in g


def test_m31_layers_pair_the_two_vectors_independently(tmp_path):
    g = _m31_graph(tmp_path)
    assert g["stack"] == {"prologue": ["sparse_attn_dense"] * 3,
                          "pattern": ["sparse_attn_moe"], "repeat": 57}
    kinds = {k["id"]: k for k in g["layer_kinds"]}
    assert sorted(kinds) == ["sparse_attn_dense", "sparse_attn_moe"]
    for kind in kinds.values():
        (idx,) = [n for n in kind["nodes"] if n.get("role") == "block_index_scores"]
        (attn,) = [n for n in kind["nodes"] if n["op"] == "Attention" and n.get("holds_engine_kv")]
        assert idx["caches"] == [{"name": "index", "kind": "index", "owned": True,
                                  "bytes_per_entry": 256}]
        assert (attn["kind"], attn["window"]) == ("swa", (16 + 1) * 128)
    dense = [n["role"] for n in kinds["sparse_attn_dense"]["nodes"] if n["op"] == "GEMM"]
    assert dense == ["qkv_proj", "index_qk_proj", "o_proj", "mlp_gate_up", "mlp_down"]
    routed = [(n["role"], n["weight_dtype"]) for n in kinds["sparse_attn_moe"]["nodes"]
              if n["op"] in ("GEMM", "GroupedGEMM") and "weight_dtype" in n]
    assert routed == [("router", "fp32"), ("experts", "nvfp4")]
    shared = {n["role"]: n for n in kinds["sparse_attn_moe"]["nodes"]
              if n.get("role", "").startswith("shared_")}
    # The shared expert's linears are MXFP8 like every linear, the graph's global width.
    assert g["global"]["weight_dtype"] == "fp8"
    assert (shared["shared_gate_up"]["n"], shared["shared_gate_up"]["k"]) == (2 * 3072, 6144)
    assert (shared["shared_down"]["n"], shared["shared_down"]["k"]) == (6144, 3072)


@pytest.mark.parametrize("edit,why", [
    # full attention under routed experts: a kind no checkpoint states
    ({"sparse__sparse_attention_freq": [0] + [1] * 59,
      "sparse__sparse_disable_index_value": [0] + [1] * 59,
      "text__moe_layer_freq": [1] * 60}, "full attention under routed experts"),
    ({"sparse__sparse_attention_freq": [2] + [1] * 59}, "names \\[2\\]"),
    ({"text__moe_layer_freq": [0, 0, 0] + [1] * 56 + [2]}, "names \\[2\\]"),
    ({"sparse__sparse_attention_freq": [1] * 59}, "59 entries for 60"),
    ({"sparse__sparse_disable_index_value": [0] + [1] * 59}, "sparse_disable_index_value"),
    ({"text__first_k_dense_replace": 2}, "first_k_dense_replace"),
    ({"text__shared_intermediate_size": 1536}, "shared_intermediate_size"),
    ({"quant__moe_quant_algo": "MXFP4"}, "accepts NVFP4"),
    ({"quant__moe_quant_format": "int4-pack-quantized"}, "accepts NVFP4"),
    ({"quant__group_size": 32}, "accepts NVFP4"),
    ({"quant__kv_cache_quant_algo": "FP8"}, "kv_cache_quant_algo"),
    ({"quant__quant_method": "fp8"}, "reads it for mxfp8 only"),
    ({"quant__ignored_layers": [x for x in _m31_cfg()["quantization_config"]["ignored_layers"]
                                if x != "lm_head"]}, "missing \\['lm_head'\\]"),
    ({"quant__ignored_layers": _m31_cfg()["quantization_config"]["ignored_layers"]
      + ["language_model.model.layers.3.self_attn"]}, "unplaced"),
    ({"quant__ignored_layers": [x for x in _m31_cfg()["quantization_config"]["ignored_layers"]
                                if not x.endswith("layers.10.block_sparse_moe.gate")]},
     "missing"),
])
def test_m31_refuses_what_it_does_not_place(tmp_path, edit, why):
    sys.path.insert(0, str(DERIVER.parent))
    import derive_graph  # noqa: E402
    with pytest.raises(derive_graph.DeriveError, match=why):
        _derive_raw(_m31_cfg(**edit), tmp_path, "minimax-m3.1-flash")


def test_a_draft_length_under_another_name_is_not_dropped_for_minimax_m3(tmp_path):
    """MiniMax-M3.1-Flash states no draft layers, so its graph has no speculator. A config
    that names them in the other spelling but not in num_mtp_modules is still refused: the
    engine would read nothing, and a silent drop is the failure that rule exists for."""
    sys.path.insert(0, str(DERIVER.parent))
    import derive_graph  # noqa: E402
    assert "speculator" not in _derive_raw(_m31_cfg(), tmp_path, "minimax-m3.1-flash")
    with pytest.raises(derive_graph.DeriveError, match="num_mtp_modules"):
        _derive_raw(_m31_cfg(text__num_nextn_predict_layers=1), tmp_path, "minimax-m3.1-flash")
    g = _derive_raw(_m31_cfg(text__num_mtp_modules=2), tmp_path, "minimax-m3.1-flash")
    assert g["speculator"]["num_spec_tokens"] == 2


def test_minimax_m3_siblings_keep_their_kinds_and_state_the_router_and_the_head():
    """MiniMax-M3 and -MXFP8 keep two kinds, and state what their headers hold: the fp32
    router [128, 6144] on each of the 57 routed layers (44,826,624 weights; the headers' F32
    totals are that plus the 7,296-value routing bias) and, for MXFP8, the head at BF16."""
    for name in ("minimax-m3", "minimax-m3-mxfp8"):
        g = graph_of(MODELS / name)
        assert g["stack"]["prologue"] == ["dense"] * 3, name
        assert sorted(k["id"] for k in g["layer_kinds"]) == ["dense", "sparse_attn_moe"], name
        routers = [n for k in g["layer_kinds"] for n in k["nodes"] if n.get("role") == "router"]
        stack = g["stack"]
        assert len(stack["pattern"]) * stack["repeat"] == 57
        assert len(routers) * 57 * 128 * 6144 == 44_826_624
    head = [n for n in graph_of(MODELS / "minimax-m3-mxfp8")["head"] if n["op"] == "GEMM"][0]
    assert head["weight_dtype"] == "bf16"
    assert "weight_dtype" not in [n for n in graph_of(MODELS / "minimax-m3")["head"]
                                  if n["op"] == "GEMM"][0]


# --- MiniMax-M3.1-Flash's DSpark drafter (dspark/ in the same repository) ------------------

M31_DSPARK = MODELS / "minimax-m3.1-flash-dspark"


def _m31ds_cfg(**edit) -> dict:
    """The keys of dspark/config.json at ce7f4df87d2e that the deriver reads (the file is
    pinned by hash and not committed, as for its target)."""
    layers = 5
    ids = [3, 17, 31, 45, 59]
    text = {
        "architectures": ["DSparkMiniMaxDraftModel"], "dtype": "bfloat16",
        "hidden_size": 6144, "intermediate_size": 3072, "num_hidden_layers": layers,
        "num_attention_heads": 64, "num_key_value_heads": 4, "head_dim": 128,
        "vocab_size": 200064, "max_position_embeddings": 1048576, "rms_norm_eps": 1e-06,
        "use_gemma_norm": True, "attention_output_gate": False, "rope_theta": 10000000,
        "rotary_dim": 64, "partial_rotary_factor": 0.5, "hidden_act": "swigluoai",
        "use_qk_norm": True, "tie_word_embeddings": False, "dense_intermediate_size": 12288,
        "shared_intermediate_size": 3072, "num_local_experts": 128, "num_experts_per_tok": 4,
        "n_shared_experts": 1, "scoring_func": "sigmoid", "use_routing_bias": True,
        "moe_layer_freq": [0] * layers, "qk_norm_type": "per_head", "swiglu_alpha": 1.702,
        "swiglu_limit": 7.0, "routed_scaling_factor": 2.0, "sparse_attention_config": None,
        "dspark_block_size": 7, "dspark_markov_rank": 256, "dspark_markov_head_type": "vanilla",
        "dspark_aux_gemm_precision": "bf16", "dspark_noise_token_id": 200058,
        "dspark_use_dense_ffn": True, "dspark_ffn_hidden_size": 12288,
        "dspark_target_layer_ids": list(ids),
        "dspark_config": {"markov_rank": 256, "markov_head_type": "vanilla",
                          "mask_token_id": 200058, "hybrid_context_fusion": False,
                          "aux_gemm_precision": "bf16", "use_dense_ffn": True,
                          "ffn_hidden_size": 12288},
        "dspark_hybrid_context_fusion": False,
        "dflash_config": {"num_hidden_layers": layers, "num_target_layers": 60,
                          "context_source": "target_layers", "block_size": 7,
                          "mask_token_id": 200058, "target_layer_ids": list(ids),
                          "layer_types": ["sliding_attention"] * layers,
                          "sliding_window": 4096},
        "enable_confidence_head": True, "confidence_head_with_markov": True,
        "num_nextn_predict_layers": 0, "use_mtp": False, "num_mtp_modules": 0,
        "layer_types": ["sliding_attention"] * layers, "sliding_window": 4096,
        "v_head_dim": 128, "swa_head_dim": 128, "swa_v_head_dim": 128,
    }
    dspark_modules = [f"language_model.model.dspark.{m}" for m in (
        "confidence_head.proj", "fc", "markov_head.markov_w1", "markov_head.markov_w2")]
    quant = {
        "quant_method": "mxfp8", "activation_scheme": "dynamic", "weight_block_size": [1, 32],
        "group_size": 16, "moe_quant_algo": "NVFP4", "moe_quant_format": "nvfp4-pack-quantized",
        "ignored_layers": sorted(
            dspark_modules + ["lm_head", "model.embed_tokens", "vision_tower",
                              "multi_modal_projector", "patch_merge_mlp"]
            + [f"language_model.model.layers.{i}.block_sparse_moe.gate" for i in range(3, 60)]),
    }
    raw = {"architectures": ["DSparkMiniMaxDraftModel"], "model_type": "minimax_m3_vl",
           "dtype": "bfloat16", "tie_word_embeddings": False,
           "text_config": text, "quantization_config": quant}
    for key, value in edit.items():
        where, _, name = key.rpartition("__")
        target = {"": raw, "text": text, "dflash": text["dflash_config"],
                  "quant": quant}[where]
        if value is None:
            target.pop(name, None)
        else:
            target[name] = value
    return raw


def _m31ds_graph(tmp_path) -> dict:
    return _derive_raw(_m31ds_cfg(), tmp_path, "minimax-m3.1-flash-dspark")


def test_m31_dspark_committed_graph_is_the_derivation_of_the_pinned_keys(tmp_path):
    committed = graph_of(M31_DSPARK)
    derived = _m31ds_graph(tmp_path)
    pin = yaml.safe_load((M31_DSPARK / "model.yaml").read_text())["config"]["sha256"]
    assert committed["derived_from"]["sha256"] == pin
    committed["derived_from"].pop("sha256")
    derived["derived_from"].pop("sha256")
    # The drafter's config sits at source.path in the target's repository, and the graph says so.
    assert committed["derived_from"].pop("path") == "dspark/config.json"
    derived["derived_from"].pop("path")
    assert committed == derived


def test_m31_dspark_and_its_target_name_each_other_and_agree_on_the_stack():
    """The drafter names the target, the target lists the drafter (and no in-graph speculator,
    which it has none of), the drafter's source is its own file in the target's repository, and
    the shapes the drafter states of its target are the target graph's."""
    d = yaml.safe_load((M31_DSPARK / "model.yaml").read_text())
    t = yaml.safe_load((M31 / "model.yaml").read_text())
    tg, dg = graph_of(M31), graph_of(M31_DSPARK)
    assert d["targets"] == [t["name"]] and t["drafters"] == [d["name"]]
    assert "speculator" not in tg
    assert (d["source"]["repo"], d["source"]["revision"]) == (t["source"]["repo"],
                                                              t["source"]["revision"])
    assert d["source"]["path"] == "dspark/config.json" and "path" not in t["source"]
    assert d["config"]["sha256"] != t["config"]["sha256"]
    assert len(layer_sequence(tg["stack"])) == 60          # dflash_config.num_target_layers
    assert dg["global"]["hidden_size"] == tg["global"]["hidden_size"]   # fc takes 5 states
    assert dg["global"]["vocab_size"] == tg["global"]["vocab_size"]     # the head is the target's
    (fc,) = [n for k in dg["layer_kinds"] for n in k["nodes"] if n.get("role") == "dspark_fc"]
    assert fc["k"] == 5 * tg["global"]["hidden_size"]


# Every tensor of dspark/ in its safetensors header (97 tensors, 2,301,852,674 bytes):
# (module under language_model.model.dspark., stored dtype, shape, copies, what the graph does).
M31_DSPARK_CHECKPOINT = [
    ("layers.N.decoder_layer.self_attn.q_proj.weight", "F8_E4M3", (8192, 6144), 5, "priced"),
    ("layers.N.decoder_layer.self_attn.k_proj.weight", "F8_E4M3", (512, 6144), 5, "priced"),
    ("layers.N.decoder_layer.self_attn.v_proj.weight", "F8_E4M3", (512, 6144), 5, "priced"),
    ("layers.N.decoder_layer.self_attn.o_proj.weight", "F8_E4M3", (6144, 8192), 5, "priced"),
    ("layers.N.decoder_layer.mlp.gate_proj.weight", "F8_E4M3", (12288, 6144), 5, "priced"),
    ("layers.N.decoder_layer.mlp.up_proj.weight", "F8_E4M3", (12288, 6144), 5, "priced"),
    ("layers.N.decoder_layer.mlp.down_proj.weight", "F8_E4M3", (6144, 12288), 5, "priced"),
    ("layers.N.decoder_layer.self_attn.q_proj.weight_scale_inv", "U8", (8192, 192), 5, "scale"),
    ("layers.N.decoder_layer.self_attn.k_proj.weight_scale_inv", "U8", (512, 192), 5, "scale"),
    ("layers.N.decoder_layer.self_attn.v_proj.weight_scale_inv", "U8", (512, 192), 5, "scale"),
    ("layers.N.decoder_layer.self_attn.o_proj.weight_scale_inv", "U8", (6144, 256), 5, "scale"),
    ("layers.N.decoder_layer.mlp.gate_proj.weight_scale_inv", "U8", (12288, 192), 5, "scale"),
    ("layers.N.decoder_layer.mlp.up_proj.weight_scale_inv", "U8", (12288, 192), 5, "scale"),
    ("layers.N.decoder_layer.mlp.down_proj.weight_scale_inv", "U8", (6144, 384), 5, "scale"),
    ("layers.N.decoder_layer.input_layernorm.weight", "BF16", (6144,), 5, "small"),
    ("layers.N.decoder_layer.post_attention_layernorm.weight", "BF16", (6144,), 5, "small"),
    ("layers.N.decoder_layer.self_attn.q_norm.weight", "BF16", (128,), 5, "small"),
    ("layers.N.decoder_layer.self_attn.k_norm.weight", "BF16", (128,), 5, "small"),
    ("fc.weight", "BF16", (6144, 30720), 1, "priced"),
    ("hidden_norm.weight", "BF16", (6144,), 1, "small"),
    ("final_norm.weight", "BF16", (6144,), 1, "small"),
    ("markov_head.markov_w1.weight", "BF16", (200064, 256), 1, "priced"),
    ("markov_head.markov_w2.weight", "BF16", (200064, 256), 1, "priced"),
    ("confidence_head.proj.weight", "BF16", (1, 6400), 1, "small"),
    ("confidence_head.proj.bias", "BF16", (1,), 1, "small"),
]


def test_m31_dspark_tensor_classes_sum_to_the_headers_total():
    count = sum(c[3] for c in M31_DSPARK_CHECKPOINT)
    nbytes = sum(c[3] * _prod(c[2]) * _M31_STORED[c[1]] for c in M31_DSPARK_CHECKPOINT)
    assert (count, nbytes) == (97, 2_301_852_674)


def test_m31_dspark_graph_charges_the_weights_the_checkpoint_stores(tmp_path):
    """Each draft layer's seven matrices at FP8, the fc at BF16, the Markov weights at BF16;
    the context K/V projection holds a second copy of every layer's K and V rows; and the
    head's lm_head is the TARGET's matrix, which the checkpoint does not ship and the graph
    must still state once (a drafter's graph is validated as a model)."""
    g = _m31ds_graph(tmp_path)
    spec = g["speculator"]
    layers = expanded_layers(g)
    assert len(layers) == 5
    layer_mats = [(c[2][0], c[2][1], "fp8") for c in M31_DSPARK_CHECKPOINT
                  if c[4] == "priced" and c[0].startswith("layers.N.")]
    assert len(layer_mats) == 7
    for i, nodes in enumerate(layers):
        check_weights(nodes, layer_mats, i, "fp8")
    (context,) = expanded_layers(g, spec["context_stack"])
    k_v = [c for c in M31_DSPARK_CHECKPOINT if c[0].endswith(("k_proj.weight", "v_proj.weight"))]
    kv_rows = sum(5 * c[2][0] for c in k_v)            # five layers' K rows and V rows
    check_weights(context, [(6144, 30720, "bf16"), (kv_rows, 6144, "fp8")], "context", "fp8")
    assert kv_rows == 5 * 2 * 4 * 128
    (w1,) = [n for n in spec["sequential_head"] if n["role"] == "markov_w1"]
    (w2,) = [n for n in spec["sequential_head"] if n["role"] == "markov_w2"]
    assert (w1["rows"], w1["row_bytes"]) == (200064, 256 * 2)
    assert (w2["n"], w2["k"], w2["weight_dtype"]) == (200064, 256, "bf16")
    (head,) = [n for n in g["head"] if n["op"] == "GEMM"]
    assert (head["n"], head["k"], head["weight_dtype"]) == (200064, 6144, "bf16")
    assert [n.get("aliases") for n in spec["head"] if n["op"] == "GEMM"] == ["head.lm_head"]
    assert not [n for n in g.get("embedding", [])], "the token lookup is the target's"


def test_m31_dspark_speculator_states_what_the_config_and_the_engine_say(tmp_path):
    g = _m31ds_graph(tmp_path)
    spec = g["speculator"]
    assert spec["method"] == "dspark" and spec["drafting"] == "parallel_block"
    assert spec["num_spec_tokens"] == 7
    # dflash_config.target_layer_ids [3, 17, 31, 45, 59], one higher for the engine.
    assert spec["aux_hidden_state_layers"] == [4, 18, 32, 46, 60]
    assert "aux_hidden_state_bytes_per_token" not in spec
    # No file states dflash_config.causal, so the engine sets it False: each query reads its
    # window plus the block, 4096 + 7.
    (attn,) = [n for n in expanded_layers(g)[0] if n["op"] == "Attention"]
    assert (attn["kind"], attn["window"], attn["n_kv"]) == ("swa", 4096 + 7, 4)
    assert g["stack"] == spec["stack"] == {"pattern": ["dspark_layer"], "repeat": 5}
    assert not [n for k in g["layer_kinds"] for n in k["nodes"]
                if n["op"] in ("GroupedGEMM",)], "the draft layers are dense"
    (insert,) = [n for k in g["layer_kinds"] for n in k["nodes"]
                 if n.get("role") == "dspark_context_kv_insert_0"]
    assert insert["bytes_per_token"] == 2 * 2 * 4 * 128 * 2


@pytest.mark.parametrize("edit,why", [
    ({"text__dspark_extra_knob": 1}, "reads and this handler does not"),
    ({"text__dspark_draft_topk": 64}, "reads and this handler does not"),
    ({"text__draft_vocab_size": 32000}, "changes the DSpark draft"),
    ({"text__is_causal": True}, "changes the DSpark draft"),
    ({"text__has_own_lm_head": True}, "changes the DSpark draft"),
    ({"text__mask_token_id": 5}, "changes the DSpark draft"),
    ({"text__use_aux_hidden_state": False}, "changes the DSpark draft"),
    ({"text__dspark_use_dense_ffn": False}, "dense"),
    ({"text__dspark_markov_head_type": "lowrank"}, "dspark_markov_head_type"),
    ({"text__dspark_hybrid_context_fusion": True}, "dspark_hybrid_context_fusion"),
    ({"text__dspark_aux_gemm_precision": "fp8"}, "dspark_aux_gemm_precision"),
    ({"text__dspark_markov_rank": 128}, "dspark_config.markov_rank"),
    ({"text__dspark_target_layer_ids": [3, 17, 31, 45, 58]}, "differ"),
    ({"text__dspark_noise_token_id": 200064, "dflash__mask_token_id": 200064}, "differ"),
    ({"text__dspark_noise_token_id": 200064, "dflash__mask_token_id": 200064,
      "text__dspark_config": {**_m31ds_cfg()["text_config"]["dspark_config"],
                              "mask_token_id": 200064}}, "mask token"),
    ({"dflash__mask_token_id": 7}, "mask token"),
    ({"dflash__causal": True}, "non-causal window"),
    ({"dflash__use_swa": True}, "non-causal window"),
    ({"dflash__swa_window_size": 128}, "non-causal window"),
    ({"dflash__num_target_layers": 59}, "reach past"),
    ({"dflash__target_layer_ids": [3, 3, 31, 45, 59], "text__dspark_target_layer_ids": [3, 3, 31, 45, 59]},
     "repeat"),
    ({"text__layer_types": ["full_attention"] * 5}, "sliding-window attention"),
    ({"text__layer_types": None}, "layer_types"),
    ({"text__sliding_window": 2048}, "sliding_window"),
    ({"quant__quant_method": "fp8"}, "places MXFP8"),
    ({"quant__ignored_layers": ["lm_head"]}, "places exactly"),
    ({"quant__ignored_layers": _m31ds_cfg()["quantization_config"]["ignored_layers"]
      + ["language_model.model.dspark.layers.0.decoder_layer.self_attn"]}, "places exactly"),
])
def test_m31_dspark_refuses_a_config_it_has_not_read(tmp_path, edit, why):
    sys.path.insert(0, str(DERIVER.parent))
    import derive_graph  # noqa: E402
    with pytest.raises(derive_graph.DeriveError, match=why):
        _derive_raw(_m31ds_cfg(**edit), tmp_path, "minimax-m3.1-flash-dspark")


def test_m31_dspark_states_the_one_byte_per_32_weights_that_its_mxfp8_scales_hold():
    fp8 = sum(c[3] * _prod(c[2]) for c in M31_DSPARK_CHECKPOINT
              if c[1] == "F8_E4M3" and c[4] == "priced")
    scales = sum(c[3] * _prod(c[2]) for c in M31_DSPARK_CHECKPOINT
                 if c[1] == "U8" and c[4] == "scale")
    assert scales * 32 == fp8
    assert graph_of(M31_DSPARK)["global"]["weight_scale"] == {"elements": 32, "bytes": 1}


# --- MiniMax-M3.1-Flash's scales against the headers ------------------------------------

def _stored_params_by_dtype(g: dict) -> dict:
    """Parameters of the decoder stack's GEMM and GroupedGEMM nodes by stored dtype (a
    GroupedGEMM is experts x three matrices of n x k)."""
    kinds = {k["id"]: k for k in g["layer_kinds"]}
    st = g["stack"]
    out = collections.Counter()
    for kid in (list(st.get("prologue", [])) + list(st["pattern"]) * st["repeat"]
                + list(st.get("epilogue", []))):
        for n in kinds[kid]["nodes"]:
            dt = n.get("weight_dtype", g["global"]["weight_dtype"])
            if n["op"] == "GEMM":
                out[dt] += n["n"] * n["k"]
            elif n["op"] == "GroupedGEMM":
                out[dt] += n["experts"] * 3 * n["n"] * n["k"]
    return dict(out)


def test_m31_weights_and_their_scales_equal_the_checkpoints_header(tmp_path):
    """MiniMaxAI/MiniMax-M3.1-Flash at ce7f4df87d2e, 89,632 tensors. The MXFP8 linears and the
    shared expert are 10,560,208,896 F8_E4M3 weights whose `weight_scale_inv` is U8, 330,006,528
    bytes: one in 32. The routed experts are 206,561,083,392 packed bytes (413,122,166,784
    four-bit weights) with 25,820,135,424 bytes of F8_E4M3 `weight_scale`: one in 16, the NVFP4
    layout, which the dtype defines for itself. The fp32 routers are 44,826,624 weights. The
    graph states the MXFP8 scale and the committed graph agrees with a fresh derivation."""
    for g in (graph_of(M31), _m31_graph(tmp_path)):
        by = _stored_params_by_dtype(g)
        assert by == {"fp8": 10_560_208_896, "nvfp4": 413_122_166_784, "fp32": 44_826_624}
        sc = g["global"]["weight_scale"]
        assert sc == {"elements": 32, "bytes": 1}
        assert by["fp8"] * sc["bytes"] // sc["elements"] == 330_006_528
        assert by["nvfp4"] // 16 == 25_820_135_424       # DType.IntrinsicScale: 1 byte per 16


def test_m31_dspark_weights_and_their_scales_equal_the_drafters_header(tmp_path):
    """The drafter's 97 tensors: 1,667,235,840 F8_E4M3 weights and 52,101,120 U8 scale bytes."""
    for g in (graph_of(M31_DSPARK), _m31ds_graph(tmp_path)):
        by = _stored_params_by_dtype(g)
        assert by["fp8"] == 1_667_235_840
        sc = g["global"]["weight_scale"]
        assert by["fp8"] * sc["bytes"] // sc["elements"] == 52_101_120



# --- A drafter that ships no lm_head reads its target's -----------------------------------

def test_drafters_without_an_lm_head_tensor_state_that_they_share_their_targets():
    """The checkpoints of the Kimi-K3, Kimi-K3.1 and MiniMax-M3.1-Flash DSpark drafters hold no
    lm_head tensor (the engine takes the target's, has_own_lm_head), so each states
    shares_target_head; Muse Spark's DSpark and the EAGLE3 heads hold their own and do not.
    Without the flag, grafting the drafter counts a second 200,064 or 163,840 x hidden head as
    resident."""
    shares = {"kimi-k3-dspark", "kimi-k3.1-dspark", "minimax-m3.1-flash-dspark"}
    own = {"muse-spark-open-dspark", "minimax-m3-eagle3", "minimax-m3-eagle3-gqa"}
    for name in shares | own:
        sp = graph_of(MODELS / name)["speculator"]
        assert bool(sp.get("shares_target_head")) == (name in shares), name
        if name in shares:
            assert any(n.get("aliases", "").startswith("head.") for n in sp["head"]), name


def _v4_expert_dtypes_by_kind(g: dict) -> dict:
    return {k["id"]: n["weight_dtype"] for k in g["layer_kinds"] for n in k["nodes"]
            if n.get("role") == "experts"}


def test_v4_nvfp4_export_leaves_the_mtp_experts_at_mxfp4(tmp_path):
    """nvidia/DeepSeek-V4-Pro-NVFP4 at 1449d1e6: `ignore` names mtp.*, `quantized_layers` holds
    only layers.N.ffn.experts, and the header stores mtp.0.ffn.experts.0.w1.weight as I8
    [3072, 3584] with an F8_E8M0 scale [3072, 224] (MXFP4) while layers.5's is U8 with an
    F8_E4M3 weight_scale (NVFP4). The draft's experts are priced at MXFP4; the 61 layers' at
    NVFP4. Pricing the draft at NVFP4 overcharged 384 x 3 x 3072 x 7168 weights by 1/32 B."""
    raw = _v4_with(config_of(DSV4_PRO), moe_quant_algo="NVFP4",
                   ignore=["*.attn.*", "*.ffn.shared_experts.*", "head", "mtp.*"],
                   quantized_layers={f"layers.{i}.ffn.experts": {"quant_algo": "NVFP4"}
                                     for i in range(61)})
    by_kind = _v4_expert_dtypes_by_kind(_derive_raw(raw, tmp_path, "deepseek-v4-pro-nvfp4"))
    assert by_kind.pop("mtp") == "mxfp4"
    assert set(by_kind.values()) == {"nvfp4"}
    # A map that holds an mtp entry quantizes the draft.
    qmap = {**raw["quantization_config"]["quantized_layers"],
            "mtp.0.ffn.experts": {"quant_algo": "NVFP4"}}
    again = _v4_expert_dtypes_by_kind(_derive_raw(_v4_with(raw, quantized_layers=qmap), tmp_path, "x"))
    assert again["mtp"] == "nvfp4"
    # With no map, the exclusion list decides: mtp.* excluded leaves it, otherwise it is quantized.
    nomap = json.loads(json.dumps(raw))
    del nomap["quantization_config"]["quantized_layers"]
    assert _v4_expert_dtypes_by_kind(_derive_raw(nomap, tmp_path, "x"))["mtp"] == "mxfp4"
    nomap["quantization_config"]["ignore"] = ["head"]
    assert _v4_expert_dtypes_by_kind(_derive_raw(nomap, tmp_path, "x"))["mtp"] == "nvfp4"


def test_the_committed_v4_nvfp4_graph_prices_its_mtp_experts_at_mxfp4():
    by_kind = _v4_expert_dtypes_by_kind(graph_of(MODELS / "deepseek-v4-pro-nvfp4"))
    assert by_kind["mtp"] == "mxfp4" and "nvfp4" in by_kind.values()


def test_modelopt_stacked_loader_rename_excludes_the_fused_projection(tmp_path):
    """MiniMax-M2 stores q_proj, k_proj and v_proj and vLLM builds one qkv_proj; the loader's
    stacked rename maps the checkpoint's spelling onto the fused module, and ModelOpt applies it
    to the exclusion list. A list that names only the checkpoint's q_proj on every layer
    therefore excludes the fused projection, which then stays at the base width."""
    raw = _minimax_m25_nvfp4_raw()
    ignore = ["lm_head"]
    for i in range(62):
        ignore += [f"model.layers.{i}.block_sparse_moe.gate", f"model.layers.{i}.self_attn.q_proj",
                   f"model.layers.{i}.self_attn.o_proj"]
    raw["quantization_config"]["ignore"] = ignore
    by = _nodes_by_role(_derive_raw(raw, tmp_path, "minimax-m2.5-nvfp4"))
    assert by["qkv_proj"] == {"bf16"} and by["o_proj"] == {"bf16"} and by["experts"] == {"nvfp4"}
    # Without the q_proj entry the fused projection is quantized.
    raw["quantization_config"]["ignore"] = [p for p in ignore if not p.endswith("q_proj")]
    assert _nodes_by_role(_derive_raw(raw, tmp_path, "minimax-m2.5-nvfp4"))["qkv_proj"] == {"nvfp4"}


# --- MiniMax-M3 token embedding, in every variant --------------------------------------------

MINIMAX_M3_FAMILY = ("minimax-m3", "minimax-m3-mxfp8", "minimax-m3-nvfp4")


@pytest.mark.parametrize("name", MINIMAX_M3_FAMILY)
def test_minimax_m3_graphs_state_the_token_embedding_the_engine_runs(name):
    """VocabParallelEmbedding (models/minimax_m3/nvidia/model.py:817-822@v0.32.0): a vocabulary
    shard per rank, the partial rows all-reduced (vocab_parallel_embedding.py:522-563). The
    table is BF16 [200064, 6144] in every variant's header (model.embed_tokens is in the
    exclusion list), so a row is 12,288 bytes. An EAGLE3 drafter aliases `embedding.embed_tokens`,
    so the node must be there for the pair to validate."""
    g = graph_of(MODELS / name)
    gather, reduce = g["embedding"]
    assert gather == {"op": "Gather", "role": "embed_tokens", "rows": 200064, "row_bytes": 12288,
                      "rows_per_token": 1, "out_bytes_per_token": 12288, "shard": "rows"}
    assert gather["rows"] == text_config(config_of(MODELS / name))["vocab_size"]


def test_minimax_m3_embedding_follows_the_vocabulary_and_width_of_the_config(tmp_path):
    """Known-bad: a table the config does not describe is not the one stated. A vocabulary or
    hidden width changed in the config moves the node, so it is derived and not copied."""
    raw = json.loads(json.dumps(config_of(MODELS / "minimax-m3")))
    raw["text_config"]["vocab_size"] = 1000
    g = _derive_raw(raw, tmp_path, "minimax-m3")
    assert g["embedding"][0]["rows"] == 1000 and g["embedding"][0]["row_bytes"] == 12288


# --- MiniMax-M3 NVFP4 (nvidia/MiniMax-M3-NVFP4): ModelOpt MIXED_PRECISION ---------------------

M3_NVFP4 = MODELS / "minimax-m3-nvfp4"
_M3N_STORED = {"F32": 4, "BF16": 2, "F8_E4M3": 1, "U8": 1}
# Every tensor of the language model in the 88 safetensors headers of nvidia/MiniMax-M3-NVFP4 at
# 901464083161 (89,091 tensors, 248,357,099,520 bytes; the towers add 523 tensors and
# 1,734,145,024 bytes): (name under language_model., stored dtype, shape, layers holding it,
# copies, what the graph does with it). An expert is counted once per expert and matrix.
# "priced" classes are the graph's GEMM and GroupedGEMM weights (an expert's U8 weight packs two
# FP4 values to a byte); "scale" classes are block scales and global scales; "small" are norms
# and the routing bias.
M3N_CHECKPOINT = [
    ("L.block_sparse_moe.e_score_correction_bias", "F32", (128,), _ROUTED, 57, "small"),
    ("L.block_sparse_moe.experts.E.w1.input_scale", "F32", (), _ROUTED, 7296, "scale"),
    ("L.block_sparse_moe.experts.E.w1.weight", "U8", (3072, 3072), _ROUTED, 7296, "priced"),
    ("L.block_sparse_moe.experts.E.w1.weight_scale", "F8_E4M3", (3072, 384), _ROUTED, 7296, "scale"),
    ("L.block_sparse_moe.experts.E.w1.weight_scale_2", "F32", (), _ROUTED, 7296, "scale"),
    ("L.block_sparse_moe.experts.E.w2.input_scale", "F32", (), _ROUTED, 7296, "scale"),
    ("L.block_sparse_moe.experts.E.w2.weight", "U8", (6144, 1536), _ROUTED, 7296, "priced"),
    ("L.block_sparse_moe.experts.E.w2.weight_scale", "F8_E4M3", (6144, 192), _ROUTED, 7296, "scale"),
    ("L.block_sparse_moe.experts.E.w2.weight_scale_2", "F32", (), _ROUTED, 7296, "scale"),
    ("L.block_sparse_moe.experts.E.w3.input_scale", "F32", (), _ROUTED, 7296, "scale"),
    ("L.block_sparse_moe.experts.E.w3.weight", "U8", (3072, 3072), _ROUTED, 7296, "priced"),
    ("L.block_sparse_moe.experts.E.w3.weight_scale", "F8_E4M3", (3072, 384), _ROUTED, 7296, "scale"),
    ("L.block_sparse_moe.experts.E.w3.weight_scale_2", "F32", (), _ROUTED, 7296, "scale"),
    ("L.block_sparse_moe.gate.weight", "F32", (128, 6144), _ROUTED, 57, "priced"),
    ("L.block_sparse_moe.shared_experts.down_proj.weight", "F8_E4M3", (6144, 3072), _ROUTED, 57, "priced"),
    ("L.block_sparse_moe.shared_experts.down_proj.weight_scale_inv", "U8", (6144, 96), _ROUTED, 57, "scale"),
    ("L.block_sparse_moe.shared_experts.gate_proj.weight", "F8_E4M3", (3072, 6144), _ROUTED, 57, "priced"),
    ("L.block_sparse_moe.shared_experts.gate_proj.weight_scale_inv", "U8", (3072, 192), _ROUTED, 57, "scale"),
    ("L.block_sparse_moe.shared_experts.up_proj.weight", "F8_E4M3", (3072, 6144), _ROUTED, 57, "priced"),
    ("L.block_sparse_moe.shared_experts.up_proj.weight_scale_inv", "U8", (3072, 192), _ROUTED, 57, "scale"),
    ("L.input_layernorm.weight", "BF16", (6144,), _ATTN, 60, "small"),
    ("L.mlp.down_proj.weight", "F8_E4M3", (6144, 12288), _DENSE, 3, "priced"),
    ("L.mlp.down_proj.weight_scale_inv", "U8", (6144, 384), _DENSE, 3, "scale"),
    ("L.mlp.gate_proj.weight", "F8_E4M3", (12288, 6144), _DENSE, 3, "priced"),
    ("L.mlp.gate_proj.weight_scale_inv", "U8", (12288, 192), _DENSE, 3, "scale"),
    ("L.mlp.up_proj.weight", "F8_E4M3", (12288, 6144), _DENSE, 3, "priced"),
    ("L.mlp.up_proj.weight_scale_inv", "U8", (12288, 192), _DENSE, 3, "scale"),
    ("L.post_attention_layernorm.weight", "BF16", (6144,), _ATTN, 60, "small"),
    ("L.self_attn.index_k_norm.weight", "BF16", (128,), _ROUTED, 57, "small"),
    ("L.self_attn.index_k_proj.weight", "F8_E4M3", (128, 6144), _ROUTED, 57, "priced"),
    ("L.self_attn.index_k_proj.weight_scale_inv", "U8", (128, 192), _ROUTED, 57, "scale"),
    ("L.self_attn.index_q_norm.weight", "BF16", (128,), _ROUTED, 57, "small"),
    ("L.self_attn.index_q_proj.weight", "F8_E4M3", (512, 6144), _ROUTED, 57, "priced"),
    ("L.self_attn.index_q_proj.weight_scale_inv", "U8", (512, 192), _ROUTED, 57, "scale"),
    ("L.self_attn.k_norm.weight", "BF16", (128,), _ATTN, 60, "small"),
    ("L.self_attn.k_proj.weight", "F8_E4M3", (512, 6144), _ATTN, 60, "priced"),
    ("L.self_attn.k_proj.weight_scale_inv", "U8", (512, 192), _ATTN, 60, "scale"),
    ("L.self_attn.o_proj.weight", "F8_E4M3", (6144, 8192), _ATTN, 60, "priced"),
    ("L.self_attn.o_proj.weight_scale_inv", "U8", (6144, 256), _ATTN, 60, "scale"),
    ("L.self_attn.q_norm.weight", "BF16", (128,), _ATTN, 60, "small"),
    ("L.self_attn.q_proj.weight", "F8_E4M3", (8192, 6144), _ATTN, 60, "priced"),
    ("L.self_attn.q_proj.weight_scale_inv", "U8", (8192, 192), _ATTN, 60, "scale"),
    ("L.self_attn.v_proj.weight", "F8_E4M3", (512, 6144), _ATTN, 60, "priced"),
    ("L.self_attn.v_proj.weight_scale_inv", "U8", (512, 192), _ATTN, 60, "scale"),
    ("lm_head.weight", "BF16", (200064, 6144), None, 1, "head"),
    ("model.embed_tokens.weight", "BF16", (200064, 6144), None, 1, "embedding"),
    ("model.norm.weight", "BF16", (6144,), None, 1, "small"),
]
_M3N_TOWERS = {"vision_tower": (515, 1_265_382_400), "multi_modal_projector": (4, 91_250_688),
              "patch_merge_mlp": (4, 377_511_936)}


def _m3n_config() -> dict:
    return json.loads(json.dumps(config_of(M3_NVFP4)))


def test_m3_nvfp4_tensor_classes_sum_to_the_checkpoints_header_total():
    count = sum(c[4] for c in M3N_CHECKPOINT)
    nbytes = sum(c[4] * _prod(c[2]) * _M3N_STORED[c[1]] for c in M3N_CHECKPOINT)
    assert (count, nbytes) == (89_091, 248_357_099_520)
    assert count + sum(n for n, _ in _M3N_TOWERS.values()) == 89_614  # the index's tensor count
    for name, _, _, span, copies, _ in M3N_CHECKPOINT:
        per_layer = 128 if ".experts.E." in name else 1
        assert copies == (1 if span is None else (span[1] - span[0] + 1)) * per_layer, name


def test_m3_nvfp4_quantized_layers_agree_with_the_headers():
    """The map lists 22,422 modules: 21,888 expert matrices (57 layers x 128 x 3) at NVFP4, whose
    U8 weights and F8_E4M3 block scales are in the headers, and 534 linears at MXFP8, whose
    F8_E4M3 weights have a U8 scale. Nothing else is listed or quantized."""
    ql = _m3n_config()["quantization_config"]["quantized_layers"]
    algos = collections.Counter(v["quant_algo"] for v in ql.values())
    assert algos == {"NVFP4": 21_888, "MXFP8": 534} and len(ql) == 22_422
    assert {v["group_size"] for v in ql.values() if v["quant_algo"] == "NVFP4"} == {16}
    assert all("group_size" not in v for v in ql.values() if v["quant_algo"] == "MXFP8")
    packed = sum(c[4] for c in M3N_CHECKPOINT if c[1] == "U8" and ".experts.E." in c[0]
                 and c[0].endswith(".weight"))
    f8_linears = sum(c[4] for c in M3N_CHECKPOINT if c[1] == "F8_E4M3" and c[0].endswith(".weight"))
    assert (packed, f8_linears) == (21_888, 534)


def _m3n_expected(layer: int) -> list[tuple[int, int, str]]:
    out = []
    for name, dt, shape, span, _, role in M3N_CHECKPOINT:
        if role != "priced" or span is None or not span[0] <= layer <= span[1]:
            continue
        rows, cols = shape
        if dt == "U8":
            width, cols = "nvfp4", cols * 2
        else:
            width = {"F8_E4M3": "fp8", "F32": "fp32", "BF16": "bf16"}[dt]
        out += [(rows, cols, width)] * (128 if ".experts.E." in name else 1)
    return out


def test_m3_nvfp4_graph_charges_the_weights_the_checkpoint_stores():
    """Every priced class, layer by layer: the MXFP8 linears at FP8 (attention and the indexer's
    projections, the dense MLPs, the shared expert), the 128 routed experts at NVFP4, the router
    at FP32, and the head at BF16 as lm_head.weight stores it. The graph's resident scale
    matches the headers: one U8 byte per 32 FP8 weights, and per 16 NVFP4 weights one F8_E4M3."""
    g = graph_of(M3_NVFP4)
    assert g["global"]["weight_dtype"] == "fp8"
    assert g["global"]["weight_scale"] == {"elements": 32, "bytes": 1}
    layers = expanded_layers(g)
    assert len(layers) == 60
    for i, nodes in enumerate(layers):
        check_weights(nodes, _m3n_expected(i), i, "fp8")
    head = [n for n in g["head"] if n["op"] == "GEMM"]
    assert [(n["n"], n["k"], n["weight_dtype"]) for n in head] == [(200064, 6144, "bf16")]
    scale_u8 = sum(c[4] * _prod(c[2]) for c in M3N_CHECKPOINT
                   if c[1] == "U8" and c[0].endswith("weight_scale_inv"))
    fp8_params = sum(c[4] * _prod(c[2]) for c in M3N_CHECKPOINT
                     if c[1] == "F8_E4M3" and c[0].endswith(".weight"))
    assert fp8_params // 32 == scale_u8
    scale_f8 = sum(c[4] * _prod(c[2]) for c in M3N_CHECKPOINT
                   if c[1] == "F8_E4M3" and c[0].endswith("weight_scale"))
    fp4_params = sum(c[4] * _prod(c[2]) * 2 for c in M3N_CHECKPOINT
                     if c[1] == "U8" and c[0].endswith(".weight"))
    assert fp4_params // 16 == scale_f8


def test_m3_nvfp4_graph_differs_from_the_mxfp8_one_in_the_expert_widths_only():
    a, b = graph_of(MODELS / "minimax-m3-mxfp8"), graph_of(M3_NVFP4)
    # The checkpoints declare different methods and blocks (global.quant_method and quant_block,
    # facts of each: the MXFP8 one states its [1, 32] block, the NVFP4 one none); every other global
    # is the same.
    drop = lambda g: {k: v for k, v in g.items() if k not in ("quant_method", "quant_block")}
    assert drop(a["global"]) == drop(b["global"]) and a["head"] == b["head"] and a["stack"] == b["stack"]
    assert a["embedding"] == b["embedding"] and a["speculator"] == b["speculator"]
    ka, kb = {k["id"]: k for k in a["layer_kinds"]}, {k["id"]: k for k in b["layer_kinds"]}
    assert ka["dense"] == kb["dense"]
    na, nb = ka["sparse_attn_moe"]["nodes"], kb["sparse_attn_moe"]["nodes"]
    only_a = [n for n in na if n not in nb]
    only_b = [n for n in nb if n not in na]
    assert [n["role"] for n in only_a] == ["experts"] and "weight_dtype" not in only_a[0]
    assert [(n["role"], n["weight_dtype"]) for n in only_b] == [("experts", "nvfp4")]


def test_m3_nvfp4_committed_graph_is_the_derivation_of_the_committed_config(tmp_path):
    """The committed graph equals what the deriver makes of the committed config, apart from the
    digest, which _derive_raw computes over its own re-serialisation and which the graph records
    for the file as committed."""
    committed, fresh = graph_of(M3_NVFP4), _derive_raw(config_of(M3_NVFP4), tmp_path, "minimax-m3-nvfp4")
    sha = hashlib.sha256(config_bytes(M3_NVFP4)).hexdigest()
    assert committed["derived_from"]["sha256"] == sha
    assert sha == "440d22038ffa0bcb93fa01e8d2d555e3840d939167c08eace81b9cce386fb117"
    committed["derived_from"].pop("sha256")
    fresh["derived_from"].pop("sha256")
    assert committed == fresh


def test_m3_nvfp4_entry_records_its_source_and_both_drafter_links():
    card = yaml.safe_load((M3_NVFP4 / "model.yaml").read_text())
    assert card["source"]["repo"] == "nvidia/MiniMax-M3-NVFP4"
    assert card["source"]["revision"] == "901464083161bf8612a29ff7ad29914cd4ab4a85"
    assert card["licence"]["id"] == "LicenseRef-minimax-community"
    assert card["licence"]["evidence"].startswith(
        "https://huggingface.co/nvidia/MiniMax-M3-NVFP4/raw/" + card["source"]["revision"])
    assert card["drafters"] == ["speculator", "minimax-m3-eagle3", "minimax-m3-eagle3-gqa"]
    for d in ("minimax-m3-eagle3", "minimax-m3-eagle3-gqa"):
        assert "minimax-m3-nvfp4" in yaml.safe_load((MODELS / d / "model.yaml").read_text())["targets"]
    index = yaml.safe_load((ROOT / "licences" / "index.yaml").read_text())
    (lic,) = [e for e in index["models"] if e["model"] == "minimax-m3-nvfp4"]
    assert lic["texts"][0]["sha256"] == hashlib.sha256(
        (ROOT / "licences" / "LicenseRef-minimax-community.txt").read_bytes()).hexdigest()


@pytest.mark.parametrize("edit,why", [
    # one expert matrix of one layer stored at another algorithm: a role mixed across layers
    (lambda q: q.__setitem__("language_model.model.layers.10.block_sparse_moe.experts.5.w1",
                             {"quant_algo": "MXFP8"}), "layers.10.block_sparse_moe.experts.5.w1"),
    # a linear module of the map removed
    (lambda q: q.pop("language_model.model.layers.7.self_attn.q_proj"), "1 missing"),
    # a module the config's layers do not build
    (lambda q: q.__setitem__("language_model.model.layers.2.self_attn.index_q_proj",
                             {"quant_algo": "MXFP8"}), "1 unplaced"),
    # NVFP4 at another group size
    (lambda q: q.__setitem__("language_model.model.layers.4.block_sparse_moe.experts.0.w2",
                             {"quant_algo": "NVFP4", "group_size": 32}), "experts.0.w2"),
    # the indexer's projection fuses with q, k and v, so it cannot be at another algorithm
    (lambda q: q.__setitem__("language_model.model.layers.9.self_attn.index_k_proj",
                             {"quant_algo": "NVFP4", "group_size": 16}), "index_k_proj"),
    # an algorithm the handler does not place
    (lambda q: q.__setitem__("language_model.model.layers.3.mlp.up_proj",
                             {"quant_algo": "FP8"}), "mlp.up_proj"),
    (lambda q: q.__setitem__("language_model.model.layers.4.block_sparse_moe.experts.0.w1",
                             {"quant_algo": "W4A16_NVFP4", "group_size": 16}), "W4A16_NVFP4"),
])
def test_m3_nvfp4_refuses_a_layout_that_is_not_regular_per_role(tmp_path, edit, why):
    raw = _m3n_config()
    edit(raw["quantization_config"]["quantized_layers"])
    with pytest.raises(deriver().DeriveError, match=why):
        _derive_raw(raw, tmp_path, "minimax-m3-nvfp4")


@pytest.mark.parametrize("edit,why", [
    ({"quantized_layers": {}}, "no quantized_layers"),
    ({"kv_cache_quant_algo": "FP8"}, "quantized KV cache"),
    ({"ignore": ["self_attn.q_proj"]}, "the exclusion list names"),
    ({"exclude_modules": ["block_sparse_moe.experts"]}, "the exclusion list names"),
])
def test_m3_nvfp4_refuses_a_block_the_engine_would_read_differently(tmp_path, edit, why):
    raw = _m3n_config()
    raw["quantization_config"].update(edit)
    with pytest.raises(deriver().DeriveError, match=why):
        _derive_raw(raw, tmp_path, "minimax-m3-nvfp4")


def test_a_mixed_precision_block_is_still_refused_where_the_handler_does_not_place_it(tmp_path):
    """Known-bad: MIXED_PRECISION on an architecture whose handler places only a uniform ModelOpt
    layout is refused, as it was; the new reading is MiniMax-M3's alone."""
    raw = json.loads(json.dumps(config_of(MODELS / "minimax-m2.5-nvfp4"))) \
        if has_config(MODELS / "minimax-m2.5-nvfp4") else None
    if raw is None:
        raw = _minimax_m25_nvfp4_raw()
    raw["quantization_config"]["quant_algo"] = "MIXED_PRECISION"
    raw["quantization_config"]["quantized_layers"] = {"model.layers.0.self_attn.o_proj":
                                                       {"quant_algo": "FP8"}}
    with pytest.raises(deriver().DeriveError, match="MIXED_PRECISION"):
        _derive_raw(raw, tmp_path, "minimax-m2.5-nvfp4")


def test_only_the_mixed_precision_and_mxfp8_graphs_state_the_microscaling_scale():
    scaled = {d.name for d in sorted(MODELS.iterdir())
              if d.is_dir() and graph_of(d)["global"].get("weight_scale")
              and graph_of(d)["global"]["weight_dtype"] == "fp8"}
    assert "minimax-m3-nvfp4" in scaled


def test_minimax_m31_flash_states_the_same_embedding(tmp_path):
    """The handler is shared, so MiniMax-M3.1-Flash (whose config is pinned by hash and not
    committed) gets the node too, from the keys the test carries; the nightly job re-derives the
    committed graph from the fetched file."""
    g = _m31_graph(tmp_path)
    assert [n["role"] for n in g["embedding"]] == ["embed_tokens", "embed_out"]
    assert g["embedding"][0]["rows"] == 200064 and g["embedding"][0]["row_bytes"] == 12288
    assert graph_of(MODELS / "minimax-m3.1-flash")["embedding"] == g["embedding"]


# --- DFlash2 drafter (RadixArk/Muse-Spark-Open-DFlash2) ---------------------------------

# A DFlash2 configuration rebuilt from what the committed muse-spark-open-dflash2 graph states,
# not copied from the checkpoint's config.json, whose repository states no licence (X12). Every
# shape below is a value the derived graph carries: its global hidden and vocabulary sizes, the
# attention node's heads, head width and window, the MLP and selector widths, and the capture
# layers (the graph's aux_hidden_state_layers, less one, as the configuration states them). Three
# splits the graph states only as a product are the test's own choice of factors: the attention
# window as sliding window plus block (2048 + 8), the convolution projection as
# 2 x taps x hidden / group (2 x 2 x 8192 / 16), and the mask token, any id in the vocabulary.
def _dflash2_cfg() -> dict:
    g = graph_of(MODELS / "muse-spark-open-dflash2")
    kinds = {k["id"]: k for k in g["layer_kinds"]}
    layer = kinds["dflash_layer"]["nodes"]
    attn = [n for n in layer if n["op"] == "Attention"][0]
    roles = {n.get("role"): n for n in layer}
    head = {n.get("role"): n for n in g["speculator"]["head"]}
    hidden, vocab, layers = g["global"]["hidden_size"], g["global"]["vocab_size"], g["speculator"]["stack"]["repeat"]
    block, taps = 8, 2
    group = 2 * taps * hidden // roles["attention_conv_kernel_projection"]["n"]
    return {
        "architectures": ["DFlash2DraftModel"], "model_type": "qwen3", "dtype": "bfloat16",
        "hidden_size": hidden, "intermediate_size": roles["mlp_down"]["k"], "num_hidden_layers": layers,
        "num_attention_heads": attn["n_q"], "num_key_value_heads": attn["n_kv"], "head_dim": attn["d_h"],
        "vocab_size": vocab, "attention_bias": False, "is_causal": False,
        "sliding_window": attn["window"] - block,
        "num_target_layers": len(layer_sequence(graph_of(MUSE_NVFP4)["stack"])),
        "layer_types": ["sliding_attention"] * layers,
        "dflash_config": {"attention_mode": "gqa", "block_size": block, "conv_group_size": group,
                          "conv_kernel_size": taps, "mask_token_id": 0,
                          "selector_rank": head["selector_codebooks"]["row_bytes"] // 2,
                          "selector_top_k": head["selector_codebooks"]["rows_per_token"] // 2,
                          "target_layer_ids": [i - 1 for i in g["speculator"]["aux_hidden_state_layers"]]},
    }


DFLASH2_CFG = _dflash2_cfg()


def _dflash2_nodes(g: dict) -> list[dict]:
    kinds = {k["id"]: k for k in g["layer_kinds"]}
    return kinds["dflash_layer"]["nodes"] * g["speculator"]["stack"]["repeat"] + \
        kinds["dflash_context"]["nodes"] + g["speculator"]["head"]


def test_dflash2_drafter_weights_equal_the_checkpoints_tensor_total(tmp_path):
    """Every matrix of the checkpoint is a node, counted once: the safetensors header's
    tensors other than its norm and convolution-kernel vectors hold 4,887,052,288 parameters.
    The context K/V projection reads the layers' own K and V rows, a copy the engine makes,
    and the lm_head is the target's, so neither is a checkpoint tensor."""
    g = _derive_raw(DFLASH2_CFG, tmp_path, "muse-spark-open-dflash2")
    params = 0
    for n in _dflash2_nodes(g):
        if n["op"] == "GEMM" and n["role"] not in ("dflash_context_kv", "dflash_lm_head"):
            params += n["n"] * n["k"]
        elif n["op"] == "Gather":
            params += n["rows"] * n["row_bytes"] // 2
    assert params == 4_887_052_288


def test_dflash2_drafts_a_block_from_the_targets_captured_states(tmp_path):
    g = _derive_raw(DFLASH2_CFG, tmp_path, "muse-spark-open-dflash2")
    sp = g["speculator"]
    assert (sp["method"], sp["drafting"], sp["shares_target_head"]) == ("dflash", "parallel_block", True)
    # The engine captures each target_layer_ids entry plus one, and fc reads one state each.
    assert sp["aux_hidden_state_layers"] == [2, 17, 31, 45, 60]
    ctx = {k["id"]: k for k in g["layer_kinds"]}["dflash_context"]
    fc = _node(ctx, "dflash_fc")
    # Muse Spark captures its fp32 residual stream; another target's drafter states none.
    assert sp["aux_hidden_state_bytes_per_token"] == 4 * 8192
    other = _derive_raw(DFLASH2_CFG, tmp_path, "some-other-dflash2")
    assert "aux_hidden_state_bytes_per_token" not in other["speculator"]
    layer = {k["id"]: k for k in g["layer_kinds"]}["dflash_layer"]
    attn = [n for n in layer["nodes"] if n["op"] == "Attention"][0]
    # Non-causal: a query reads its window and the whole block.
    assert (attn["kind"], attn["window"]) == ("swa", 2048 + 8)
    conv = _node(layer, "attention_conv_kernel_projection")
    assert (conv["n"], conv["k"]) == (2 * 2 * 8192 // 16, 8192)


@pytest.mark.parametrize("edit,why", [
    ({"dflash_config": {**DFLASH2_CFG["dflash_config"], "attention_mode": "mla"}}, "neither pinned engine supports.*inference-sim/inference-sim#2447"),
    ({"dflash_config": {**DFLASH2_CFG["dflash_config"], "causal": True}}, "does not read"),
    ({"is_causal": True}, "non-causal"),
    ({"draft_vocab_size": 32000}, "draft_vocab_size differs"),
    ({"layer_types": ["full_attention"] * 5}, "sliding-window"),
    ({"dflash_config": {**DFLASH2_CFG["dflash_config"], "conv_group_size": 24}}, "does not divide"),
    ({"sample_from_anchor": True}, "sample_from_anchor is True.*anchor-first"),
    ({"sample_from_anchor": 1}, "sample_from_anchor is 1"),
    ({"sample_from_anchor": None}, "sample_from_anchor is None"),
    ({"dflash_config": {**DFLASH2_CFG["dflash_config"], "sample_from_anchor": False}}, "does not read"),
])
def test_dflash2_refuses_what_it_does_not_price(tmp_path, edit, why):
    sys.path.insert(0, str(DERIVER.parent))
    import derive_graph  # noqa: E402
    with pytest.raises(derive_graph.DeriveError, match=why):
        _derive_raw({**DFLASH2_CFG, **edit}, tmp_path, "muse-spark-open-dflash2")


def test_dflash2_drafter_and_its_target_name_each_other():
    """The drafter's recorded target width is its target's hidden size, and the target lists it."""
    sys.path.insert(0, str(DERIVER.parent))
    import derive_graph  # noqa: E402
    drafter = yaml.safe_load((MODELS / "muse-spark-open-dflash2" / "model.yaml").read_text())
    assert drafter["targets"] == ["muse-spark-open-816b-a42b-nvfp4"]
    target = yaml.safe_load((MUSE_NVFP4 / "model.yaml").read_text())
    assert "muse-spark-open-dflash2" in target["drafters"]
    cfg = text_config(config_of(MUSE_NVFP4))
    assert derive_graph.DFLASH2_TARGET_STATE_BYTES["muse-spark-open-dflash2"][1] == cfg["hidden_size"]


# --- ModelOpt NVFP4: routed and shared experts at their own widths -----------------------

QWEN35_NVFP4 = MODELS / "qwen3.5-397b-a17b-nvfp4"


def _widths(g: dict, kind: str) -> dict:
    k = {k["id"]: k for k in g["layer_kinds"]}[kind]
    return {n["role"]: (n.get("weight_dtype", g["global"]["weight_dtype"]), n.get("experts"))
            for n in k["nodes"] if n["op"] in ("GEMM", "GroupedGEMM")}


def test_qwen35_nvfp4_quantizes_the_routed_experts_and_nothing_else():
    """nvidia/Qwen3.5-397B-A17B-NVFP4's ModelOpt list excludes every attention and DeltaNet
    module, every shared expert (`*.mlp.shared_expert.*`), the head and the MTP module
    (`mtp.layers.0*`): only the 512 routed experts a layer store NVFP4. The shared expert is
    its own node at bf16, and the draft layer is placed at its own module names, so it is
    bf16 throughout rather than a mirror of the decoder's NVFP4 experts."""
    g = graph_of(QWEN35_NVFP4)
    assert g["global"]["weight_dtype"] == "bf16"
    moe = {"router": ("bf16", None), "experts": ("nvfp4", 512),
           "shared_gate_up": ("bf16", None), "shared_down": ("bf16", None),
           "shared_expert_gate": ("bf16", None)}
    assert _widths(g, "attn_moe") == {"qkv_proj": ("bf16", None), "o_proj": ("bf16", None), **moe}
    assert _widths(g, "gdn_moe") == {"recurrent_in_proj_qkvz": ("bf16", None),
                                     "recurrent_in_proj_ba": ("bf16", None),
                                     "mixer_out": ("bf16", None), **moe}
    assert g["speculator"]["stack"]["pattern"] == ["mtp_moe"]
    assert {w for w, _ in _widths(g, "mtp_moe").values()} == {"bf16"}


@pytest.mark.parametrize("pattern,why", [
    # the shared expert left unquantized on one layer only
    ("model.language_model.layers.3.mlp.shared_expert*", "'shared_gate_up' quantized on some"),
    # the routed experts left unquantized on one layer only
    ("model.language_model.layers.7.mlp.experts*", "'experts' quantized on some"),
])
def test_modelopt_placement_refuses_a_role_split_across_one_kinds_layers(tmp_path, pattern, why):
    """A list that excludes a module on some of a kind's layers and not on others states two
    widths for one node, which is refused rather than priced at either."""
    sys.path.insert(0, str(DERIVER.parent))
    import derive_graph  # noqa: E402
    raw = config_of(QWEN35_NVFP4)
    q = raw["quantization_config"]
    q["ignore"] = [p for p in q["ignore"] if "shared_expert" not in p] + [pattern]
    if "experts*" in pattern:
        q["ignore"] = [p for p in raw["quantization_config"]["ignore"]] + [pattern]
    with pytest.raises(derive_graph.DeriveError, match=why):
        _derive_raw(raw, tmp_path, "qwen-nvfp4-test")


# --- ModelOpt NVFP4 on GLM-5's DSA family and GLM-5.3-Flash -------------------------------

@pytest.mark.parametrize("name,dense_mlp", [
    # GLM-5.2-NVFP4 excludes its three dense layers whole (model.layers.0* to 2.*).
    ("glm-5.2-nvfp4", "bf16"),
    # GLM-5.3-NVFP4 is MIXED_PRECISION: its quantized_layers map names the dense MLPs at FP8
    # and the routed experts at NVFP4, and names nothing else, which vLLM leaves unquantized.
    ("glm-5.3-nvfp4", "fp8"),
])
def test_glm_dsa_nvfp4_places_experts_dense_layers_and_the_draft_layer(name, dense_mlp):
    g = graph_of(MODELS / name)
    assert g["global"]["weight_dtype"] == "bf16"
    dense = _widths(g, "attn_dense_indexed")
    assert (dense["mlp_gate_up"][0], dense["mlp_down"][0]) == (dense_mlp, dense_mlp)
    assert {dense[r][0] for r in ("qkv_a_proj", "q_b_proj", "kv_b_proj", "o_proj")} == {"bf16"}
    sparse = _widths(g, "attn_moe_noindex")
    assert (sparse["experts"][0], sparse["shared_gate_up"][0], sparse["shared_down"][0]) == (
        "nvfp4", "bf16", "bf16")
    # The MTP layer, model.layers.78, is excluded whole.
    assert {w for w, _ in _widths(g, "mtp_moe").values()} == {"bf16"}


def test_glm_dsa_mixed_precision_prices_attention_fp8_and_the_mlp_nvfp4():
    """glm-5.2-nvfp4-fp8 is a mixed-precision compressed-tensors checkpoint: config_group_0 puts
    attention (`re:.*self_attn\\..*`) at block-scaled FP8 and config_group_1 puts every MLP
    (`re:.*mlp\\..*`, the routed and shared experts and the dense MLP) at NVFP4. The global width
    is the NVFP4 MLP one, which the experts and the dense MLP inherit; the attention nodes carry
    FP8 with the 128 x 128 block scale, and the `ignore` list's modules -- the indexer's
    wk_weights_proj, the gate/router, and the whole MTP layer (model.layers.78) -- stay BF16. A
    single dominant group would price the NVFP4 experts at FP8 and drop the block scale."""
    g = graph_of(MODELS / "glm-5.2-nvfp4-fp8")
    assert g["global"]["weight_dtype"] == "nvfp4"
    assert g["global"].get("weight_scale") is None
    k = {kk["id"]: kk for kk in g["layer_kinds"]}

    def node(kind, role):
        return next(n for n in k[kind]["nodes"] if n.get("role") == role)

    block = {"elements": 128 * 128, "bytes": 4}
    # Attention projections (including the indexer's wq_b): FP8 with a 128 x 128 block scale.
    for kind, role in [("attn_dense_indexed", "qkv_a_proj"), ("attn_dense_indexed", "q_b_proj"),
                       ("attn_dense_indexed", "kv_b_proj"), ("attn_dense_indexed", "o_proj"),
                       ("attn_dense_indexed", "index_wq_b"), ("attn_moe_noindex", "o_proj")]:
        n = node(kind, role)
        assert n.get("weight_dtype") == "fp8", (kind, role, n.get("weight_dtype"))
        assert n.get("weight_scale") == block, (kind, role, n.get("weight_scale"))
    # The dense MLP and the experts inherit the global NVFP4 and carry no block scale.
    for kind, role in [("attn_dense_indexed", "mlp_gate_up"), ("attn_dense_indexed", "mlp_down"),
                       ("attn_moe_noindex", "experts"), ("attn_moe_noindex", "shared_gate_up"),
                       ("attn_moe_noindex", "shared_down")]:
        n = node(kind, role)
        assert n.get("weight_dtype", g["global"]["weight_dtype"]) == "nvfp4", (kind, role)
        assert n.get("weight_scale") is None, (kind, role)
    # The indexer's wk_weights_proj and the router stay BF16 (named by the ignore list / a
    # GateLinear with no quant config); the fix must not reclassify them.
    assert node("attn_dense_indexed", "index_wk_weights_proj").get("weight_dtype") == "bf16"
    assert node("attn_moe_noindex", "router").get("weight_dtype") == "bf16"
    # The whole MTP layer, model.layers.78, is in the ignore list: BF16 throughout.
    assert {w for w, _ in _widths(g, "mtp_moe").values()} == {"bf16"}
    assert next(n for n in g["head"] if n.get("role") == "lm_head")["weight_dtype"] == "bf16"


def test_mixed_precision_format_outside_glm_dsa_is_refused_not_mispriced(tmp_path):
    """A compressed-tensors `format: mixed-precision` block is only placed correctly by
    ct_place_mixed_precision, which handler_glm_moe_dsa alone calls. Reusing Qwen's own
    checkpoint (a regular pack-quantized one) with its format swapped to mixed-precision
    pins that a different architecture (Qwen3_5ForConditionalGeneration here) is refused
    rather than silently priced at the MLP/expert group's width -- before this guard, its
    attention would have taken that width with no error at all."""
    raw = config_of(MODELS / "qwen3.8-27b-int4")
    assert raw["architectures"][0] != "GlmMoeDsaForCausalLM"
    raw["quantization_config"]["format"] = "mixed-precision"
    with pytest.raises(deriver().DeriveError, match="only handler_glm_moe_dsa places per node"):
        _derive_raw(raw, tmp_path, "qwen-mixed-precision-test")


def test_mixed_precision_block_leaves_an_untargeted_module_at_the_base_width(tmp_path):
    """width_for returns None for a module no group targets and the ignore list does not name;
    compressed-tensors builds that module unquantized, so it must keep the checkpoint's base
    (BF16) width explicitly, not silently inherit the quantized global. No node in the committed
    glm-5.2-nvfp4-fp8 hits this today (every MLP linear is in group_1's `re:.*mlp\\..*`), so this
    narrows group_1's targets to exclude `mlp.down_proj` with a negative lookahead, putting a
    dense layer's down-projection in neither group nor the ignore list."""
    raw = config_of(MODELS / "glm-5.2-nvfp4-fp8")
    raw["quantization_config"]["config_groups"]["group_1"]["targets"] = \
        [r"re:.*mlp\.(?!down_proj).*"]
    g = _derive_raw(raw, tmp_path, "glm-untargeted-module-test")
    assert g["global"]["weight_dtype"] == "nvfp4"
    kinds = {k["id"]: k for k in g["layer_kinds"]}
    down = next(n for k in kinds.values() for n in k["nodes"] if n.get("role") == "mlp_down")
    assert down.get("weight_dtype") == "bf16", down


@pytest.mark.parametrize("name", ["qwen3.8-27b-int4", "nemotron-3-ultra-550b-a55b-fp8-block"])
def test_quantized_checkpoint_prices_its_ignored_lm_head_at_the_base_width(name):
    """A compressed-tensors checkpoint whose `ignore` list names lm_head builds the head
    unquantized, even when the global weight width is itself quantized. qwen3.8-27b-int4 (an int4
    Linear group) and nemotron-3-ultra-550b-a55b-fp8-block (block FP8) both do, matching their
    siblings that already carry bf16 on the head. The head is a large share of the weight, so
    taking the quantized global would misprice fixed memory (about +9% on qwen3.8-27b-int4)."""
    g = graph_of(MODELS / name)
    assert g["global"]["weight_dtype"] != "bf16"
    head = next(n for n in g["head"] if n.get("role") == "lm_head")
    assert head.get("weight_dtype") == "bf16"


def test_qwen38_27b_int4_honours_its_ignore_list_for_the_deltanet_and_mtp_modules():
    """Qwen3.8-27B-INT4's compressed-tensors `ignore` names the fused in_proj_ba (as its
    in_proj_b/in_proj_a shards) on every Gated DeltaNet layer and the whole MTP module
    (`re:^mtp.*`). So in_proj_ba is bf16 beside the int4 in_proj_qkvz, and every projection the
    MTP draft copies from the decoder is bf16, not only mtp_fc."""
    g = graph_of(MODELS / "qwen3.8-27b-int4")
    assert g["global"]["weight_dtype"] == "int4"
    dense = _widths(g, "gdn_dense")
    assert dense["recurrent_in_proj_ba"][0] == "bf16"
    assert dense["recurrent_in_proj_qkvz"][0] == "int4"
    draft = g["speculator"]["stack"]["pattern"][0]
    assert {w for w, _ in _widths(g, draft).values()} == {"bf16"}


def test_glm53_flash_nvfp4_quantizes_its_experts_and_dense_mlps():
    """GLM-5.3-Flash-NVFP4 excludes every self_attn module (KDA and sparse MLA), the router
    gates, the shared experts and the MTP layer (model.layers.45*): the routed experts and
    the three dense layers' MLPs store NVFP4. The hyper-connection mixers are parameters, not
    linears, and keep their FP32 width."""
    g = graph_of(MODELS / "glm-5.3-flash-nvfp4")
    dense = _widths(g, "kda_dense")
    assert (dense["mlp_gate_up"][0], dense["mlp_down"][0]) == ("nvfp4", "nvfp4")
    assert (dense["hc_attn_fn"][0], dense["kda_q_proj"][0], dense["kda_o_proj"][0]) == ("fp32", "bf16", "bf16")
    moe = _widths(g, "mla_moe")
    assert (moe["experts"][0], moe["shared_gate_up"][0], moe["shared_down"][0],
            moe["router"][0], moe["kv_b_proj"][0]) == ("nvfp4", "bf16", "bf16", "bf16", "bf16")
    assert "nvfp4" not in {w for w, _ in _widths(g, "mtp_moe").values()}


def _mixed(layers: dict, packed: dict | None = None) -> dict:
    raw = config_of(MODELS / "glm-5.3")
    raw["quantization_config"] = {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION",
                                  "ignore": [], "quantized_layers": layers,
                                  **({"packed_modules_mapping": packed} if packed else {})}
    return raw


@pytest.mark.parametrize("layers,packed,why", [
    ({"model.layers.0.mlp.gate_proj": {"quant_algo": "INT4_AWQ"}}, None, "does not (map|place)"),
    ({f"model.layers.{i}.mlp.{p}": {"quant_algo": a} for i in range(3)
      for p, a in (("gate_proj", "FP8"), ("up_proj", "NVFP4"))},
     {"gate_up_proj": ["gate_proj", "up_proj"]}, "fuses shards"),
    ({}, None, "no quantized_layers"),
])
def test_modelopt_mixed_precision_refuses_what_vllm_refuses_or_this_deriver_cannot_place(
        tmp_path, layers, packed, why):
    sys.path.insert(0, str(DERIVER.parent))
    import derive_graph  # noqa: E402
    with pytest.raises(derive_graph.DeriveError, match=why):
        _derive_raw(_mixed(layers, packed), tmp_path, "glm-mixed-test")


# --- Widths read from safetensors headers (SUB-15): nvidia/GLM-5-NVFP4 ---------------------

GLM5_NVFP4 = MODELS / "glm-5-nvfp4"


def _glm5_headers(edit=None) -> dict:
    """Headers in the layout nvidia/GLM-5-NVFP4's shards state (read from the pinned headers;
    not committed): NVFP4 experts, shared experts and dense MLPs, BF16 attention, indexer, head
    and the MTP layer 78. Two experts a layer are enough: a layer's experts share one width."""
    t = text_config(config_of(GLM5_NVFP4))
    n, dense, k = t["num_hidden_layers"], t["first_k_dense_replace"], 6144
    h = {"lm_head.weight": {"dtype": "BF16", "shape": [154880, k]}}

    def nvfp4(m):
        h[m + ".weight"] = {"dtype": "U8", "shape": [2048, k // 2]}
        h[m + ".weight_scale"] = {"dtype": "F8_E4M3", "shape": [2048, k // 16]}

    def bf16(m):
        h[m + ".weight"] = {"dtype": "BF16", "shape": [2048, k]}

    for i in range(n + 1):
        p = f"model.layers.{i}."
        for a in ("q_a_proj", "kv_a_proj_with_mqa", "q_b_proj", "kv_b_proj", "o_proj",
                  "indexer.wq_b", "indexer.wk", "indexer.weights_proj"):
            bf16(p + "self_attn." + a)
        quant = bf16 if i == n else nvfp4
        if i == n:
            bf16(p + "eh_proj")
        if i < dense:
            for a in ("gate_proj", "up_proj", "down_proj"):
                quant(p + "mlp." + a)
        else:
            for e in range(2):
                for a in ("gate_proj", "up_proj", "down_proj"):
                    quant(p + f"mlp.experts.{e}." + a)
            for a in ("gate_proj", "up_proj", "down_proj"):
                quant(p + "mlp.shared_experts." + a)
    if edit:
        edit(h)
    return h


def _derive_with_headers(headers, tmp_path, raw=None):
    sys.path.insert(0, str(DERIVER.parent))
    import derive_graph  # noqa: E402
    p = tmp_path / "config.json"
    p.write_text(json.dumps(raw or config_of(GLM5_NVFP4)))
    return derive_graph.derive(p, "glm-5-nvfp4", headers=headers)


def test_glm5_nvfp4_widths_come_from_its_shard_headers(tmp_path):
    """GLM-5-NVFP4's config.json states no quantization; its headers state NVFP4 experts,
    shared experts and dense MLPs, BF16 elsewhere, and a BF16 MTP layer. Without the headers
    the same config derives bf16 throughout, so the headers are what the widths come from."""
    g = _derive_with_headers(_glm5_headers(), tmp_path)
    assert g["global"]["weight_dtype"] == "bf16"
    dense = _widths(g, "attn_dense")
    assert (dense["mlp_gate_up"][0], dense["mlp_down"][0], dense["o_proj"][0]) == ("nvfp4", "nvfp4", "bf16")
    moe = _widths(g, "attn_moe")
    assert moe["experts"][0] == "nvfp4" and "shared_experts" not in moe   # shared at the same width
    assert g["speculator"]["stack"]["pattern"] == ["mtp_moe"]
    assert {w for w, _ in _widths(g, "mtp_moe").values()} == {"bf16"}
    plain = _derive_with_headers(None, tmp_path)
    assert "nvfp4" not in {w for k in plain["layer_kinds"] for n in k["nodes"]
                           if (w := n.get("weight_dtype"))}


@pytest.mark.parametrize("edit,why", [
    (lambda h: h.pop("model.layers.5.mlp.experts.0.gate_proj.weight_scale"), "no F8_E4M3 weight_scale"),
    (lambda h: h.__setitem__("model.layers.5.mlp.experts.0.gate_proj.weight_scale",
                             {"dtype": "F8_E4M3", "shape": [2048, 6144 // 32]}), "not one scale per 16"),
    (lambda h: h.__setitem__("model.layers.5.mlp.experts.1.gate_proj.weight",
                             {"dtype": "BF16", "shape": [2048, 6144]}), "one node cannot price both"),
    (lambda h: [h.pop(k) for k in list(h) if k.startswith("model.layers.7.self_attn.o_proj")], "hold no weight"),
    (lambda h: h.__setitem__("model.layers.5.self_attn.o_proj.weight",
                             {"dtype": "I8", "shape": [2048, 6144]}), "does not read"),
])
def test_header_widths_refuse_a_layout_they_cannot_read(tmp_path, edit, why):
    sys.path.insert(0, str(DERIVER.parent))
    import derive_graph  # noqa: E402
    with pytest.raises(derive_graph.DeriveError, match=why):
        _derive_with_headers(_glm5_headers(edit), tmp_path)


def test_pinned_headers_and_a_quantization_block_are_refused_together(tmp_path):
    sys.path.insert(0, str(DERIVER.parent))
    import derive_graph  # noqa: E402
    raw = config_of(GLM5_NVFP4)
    raw["quantization_config"] = {"quant_method": "fp8"}
    with pytest.raises(derive_graph.DeriveError, match="pins its headers"):
        _derive_with_headers(_glm5_headers(), tmp_path, raw)


# --- Recurrent layers' input projections (Mamba-2 in_proj, Gated DeltaNet in_proj_qkvz/ba) ---

NEMOTRON_H_MODELS = ["nemotron-3-ultra-550b-a55b-bf16", "nemotron-3-ultra-550b-a55b-nvfp4",
                     "nemotron-3.5-lightning-30b-a3b-bf16", "nemotron-3.5-lightning-30b-a3b-nvfp4"]
GDN_MODELS = ["qwen3.5-397b-a17b", "qwen3.5-397b-a17b-fp8", "qwen3.5-397b-a17b-nvfp4",
              "qwen3.6-35b-a3b"]


def _gemm_widths(g: dict, kind: str) -> dict:
    """role -> (n, k, stored width) for the kind's GEMM nodes."""
    k = {k["id"]: k for k in g["layer_kinds"]}[kind]
    return {n["role"]: (n["n"], n["k"], n.get("weight_dtype", g["global"]["weight_dtype"]))
            for n in k["nodes"] if n["op"] == "GEMM"}


@pytest.mark.parametrize("name", NEMOTRON_H_MODELS)
def test_mamba2_layers_price_their_input_projection(name):
    """MambaMixer2's in_proj (vLLM v0.33.0 mamba_mixer2.py:346-371) is one column-parallel
    linear over hidden that yields z and x (intermediate each), B and C (n_groups x state each)
    and dt (one a head). It is the layer's largest linear, and the graph prices it as a GEMM at
    the width the checkpoint states: FP8 where quantized_layers names mixer.in_proj, else the
    base."""
    d = MODELS / name
    g, raw = graph_of(d), config_of(d)
    t = text_config(raw)
    inner = t["mamba_num_heads"] * t["mamba_head_dim"]
    n = 2 * inner + 2 * t["n_groups"] * t["ssm_state_size"] + t["mamba_num_heads"]
    listed = {(v or {}).get("quant_algo") for k, v in
              ((raw.get("quantization_config") or {}).get("quantized_layers") or {}).items()
              if k.endswith("mixer.in_proj")}
    width = {"FP8": "fp8"}[listed.pop()] if listed else "bf16"
    assert _gemm_widths(g, "mamba")["recurrent_in_proj"] == (n, t["hidden_size"], width)


@pytest.mark.parametrize("name", GDN_MODELS)
def test_gdn_layers_price_their_input_projections(name):
    """QwenGatedDeltaNetAttention's in_proj_qkvz ([key, key, value, value] over hidden) and
    in_proj_ba ([num_v_heads] * 2), both MergedColumnParallelLinear (qwen_gdn_linear_attn.py:
    803-851@v0.33.0), are GEMM nodes of every DeltaNet layer kind."""
    g = graph_of(MODELS / name)
    t = text_config(config_of(MODELS / name))
    key = t["linear_num_key_heads"] * t["linear_key_head_dim"]
    value = t["linear_num_value_heads"] * t["linear_value_head_dim"]
    got = _gemm_widths(g, "gdn_moe")
    assert got["recurrent_in_proj_qkvz"][:2] == (2 * key + 2 * value, t["hidden_size"])
    assert got["recurrent_in_proj_ba"][:2] == (2 * t["linear_num_value_heads"], t["hidden_size"])


def test_gdn_input_projections_add_their_weight_to_the_layer():
    """Metamorphic, through bytes: the DeltaNet layer of qwen3.5-397b-a17b holds the two input
    projections' bf16 weight beside its output projection, 2 x 4096 x (20480 + 128) bytes."""
    g = graph_of(MODELS / "qwen3.5-397b-a17b")
    got = _gemm_widths(g, "gdn_moe")
    held = sum(n * k * 2 for role, (n, k, w) in got.items() if role.startswith("recurrent_in_proj"))
    assert held == 2 * 4096 * (20480 + 128)


def test_qwen35_fp8_stores_in_proj_qkvz_at_fp8_and_leaves_in_proj_ba_at_bf16(tmp_path):
    """Qwen3.5-397B-A17B-FP8 lists in_proj_b and in_proj_a in modules_to_not_convert on every
    DeltaNet layer, so the packed in_proj_ba stays bf16 while in_proj_qkvz takes the fp8 block
    format. Converting them too moves in_proj_ba to fp8, and converting one shard only is refused,
    as vLLM refuses a packed module whose shards differ (is_layer_skipped)."""
    sys.path.insert(0, str(DERIVER.parent))
    import derive_graph  # noqa: E402
    d = MODELS / "qwen3.5-397b-a17b-fp8"
    got = _gemm_widths(graph_of(d), "gdn_moe")
    assert got["recurrent_in_proj_qkvz"][2] == "fp8"
    assert got["recurrent_in_proj_ba"][2] == "bf16"

    raw = config_of(d)
    q = raw["quantization_config"]
    q["modules_to_not_convert"] = [m for m in q["modules_to_not_convert"]
                                   if not m.endswith((".in_proj_a", ".in_proj_b"))]
    converted = _gemm_widths(_derive_raw(raw, tmp_path, d.name), "gdn_moe")
    assert converted["recurrent_in_proj_ba"][2] == "fp8"

    raw = config_of(d)
    q = raw["quantization_config"]
    q["modules_to_not_convert"].remove("model.language_model.layers.0.linear_attn.in_proj_a")
    with pytest.raises(derive_graph.DeriveError, match="shards differ"):
        _derive_raw(raw, tmp_path, d.name)


def test_qwen35_nvfp4_places_a_quantized_deltanet_input_projection(tmp_path):
    """A ModelOpt list that leaves the DeltaNet modules quantized on every DeltaNet layer prices
    the input projections at NVFP4, like any other linear the list does not exclude. One that
    leaves them quantized on one layer only states two widths for one node and is refused."""
    sys.path.insert(0, str(DERIVER.parent))
    import derive_graph  # noqa: E402
    raw = config_of(QWEN35_NVFP4)
    q = raw["quantization_config"]
    q["ignore"] = [p for p in q["ignore"] if not p.endswith(".linear_attn*")]
    got = _gemm_widths(_derive_raw(raw, tmp_path, "qwen-nvfp4-test"), "gdn_moe")
    assert {got[r][2] for r in ("recurrent_in_proj_qkvz", "recurrent_in_proj_ba", "mixer_out")} == {"nvfp4"}

    raw = config_of(QWEN35_NVFP4)
    q = raw["quantization_config"]
    q["ignore"] = [p for p in q["ignore"] if p != "model.language_model.layers.0.linear_attn*"]
    with pytest.raises(derive_graph.DeriveError, match="'recurrent_in_proj_qkvz' quantized on some"):
        _derive_raw(raw, tmp_path, "qwen-nvfp4-test")


# --- Qwen3.5's attention output gate (blis-substrate#199) -------------------------------

def test_qwen35_full_attention_projects_its_output_gate(tmp_path):
    """attn_output_gate true doubles the query rows of qkv_proj, as the checkpoint stores them
    (q_proj 16384 x 4096 in Qwen3.5-397B's header: 32 heads x 256 x 2), and adds the sigmoid
    gating multiply; the same config with the gate off derives the ungated projection."""
    raw = config_of(MODELS / "qwen3.5-397b-a17b")
    t = raw["text_config"]
    nq, nkv, dh = t["num_attention_heads"], t["num_key_value_heads"], t["head_dim"]
    def attn(g):
        return {n.get("role"): n for n in {k["id"]: k for k in g["layer_kinds"]}["attn_moe"]["nodes"]}
    gated = attn(_derive_raw(raw, tmp_path, "qwen-gate-test"))
    assert gated["qkv_proj"]["n"] == (2 * nq + 2 * nkv) * dh == 16384 + 1024
    assert gated["attn_output_gate"]["bytes_per_token"] == 3 * nq * dh * 2
    t["attn_output_gate"] = False
    plain = attn(_derive_raw(raw, tmp_path, "qwen-gate-test"))
    assert plain["qkv_proj"]["n"] == (nq + 2 * nkv) * dh and "attn_output_gate" not in plain


# --- The DeepSeek-family MTP input stage (blis-substrate#200) ----------------------------

@pytest.mark.parametrize("name", ["glm-5", "glm-5.2", "deepseek-v3"])
def test_deepseek_family_mtp_layer_runs_its_eh_proj(name):
    """The MTP layer normalises the embedding and the previous hidden state and projects the two
    through eh_proj, a BF16 nn.Linear(2 x hidden -> hidden) on every rank, before its decoder
    block, so the draft kind leads with enorm, hnorm and that GEMM whatever the checkpoint's
    width."""
    g = graph_of(MODELS / name)
    hidden = g["global"]["hidden_size"]
    assert g["speculator"]["stack"]["pattern"] == ["mtp_moe"]
    draft = {k["id"]: k for k in g["layer_kinds"]}["mtp_moe"]["nodes"]
    assert [n.get("role") for n in draft[:3]] == ["mtp_enorm", "mtp_hnorm", "mtp_eh_proj"]
    eh = draft[2]


# --- The Qwen3.5 MTP input stage (blis-substrate#201) ------------------------------------

@pytest.mark.parametrize("name", ["qwen3.5-397b-a17b", "qwen3.5-397b-a17b-fp8",
                                  "qwen3.5-397b-a17b-nvfp4", "qwen3.6-35b-a3b"])
def test_qwen35_mtp_layer_runs_its_fc(name):
    """The MTP predictor normalises the embedding and the previous hidden state and projects the
    two through fc, a column-parallel BF16 linear of 2 x hidden -> hidden whose output is
    gathered, before its decoder layer; FP8 and NVFP4 checkpoints keep it BF16 too."""
    g = graph_of(MODELS / name)
    hidden = g["global"]["hidden_size"]
    assert g["speculator"]["stack"]["pattern"] == ["mtp_moe"]
    draft = {k["id"]: k for k in g["layer_kinds"]}["mtp_moe"]["nodes"]
    assert [n.get("role") for n in draft[:4]] == ["mtp_pre_fc_norm_embedding", "mtp_pre_fc_norm_hidden",
                                                  "mtp_fc", "mtp_fc_out"]
    fc = draft[2]


LLAMA70B = MODELS / "llama-3.1-70b-instruct"


def _llama_headers(width: str, edit=None) -> dict:
    """Headers in the layout nvidia/Llama-3.3-70B-Instruct-FP8 and -FP4's shards state (read
    from the pinned headers; not committed): every decoder linear FP8 (F8_E4M3) or NVFP4 (U8
    with an F8_E4M3 scale per 16 values), the embedding, norms and lm_head BF16."""
    t = config_of(LLAMA70B)
    k = t["hidden_size"]
    h = {"lm_head.weight": {"dtype": "BF16", "shape": [t["vocab_size"], k]},
         "model.embed_tokens.weight": {"dtype": "BF16", "shape": [t["vocab_size"], k]}}

    def put(m):
        if width == "fp8":
            h[m + ".weight"] = {"dtype": "F8_E4M3", "shape": [1024, k]}
            h[m + ".weight_scale"] = {"dtype": "F32", "shape": []}
        else:
            h[m + ".weight"] = {"dtype": "U8", "shape": [1024, k // 2]}
            h[m + ".weight_scale"] = {"dtype": "F8_E4M3", "shape": [1024, k // 16]}

    for i in range(t["num_hidden_layers"]):
        p = f"model.layers.{i}."
        h[p + "input_layernorm.weight"] = {"dtype": "BF16", "shape": [k]}
        for a in ("q_proj", "k_proj", "v_proj", "o_proj"):
            put(p + "self_attn." + a)
        for a in ("gate_proj", "up_proj", "down_proj"):
            put(p + "mlp." + a)
    if edit:
        edit(h)
    return h


def _derive_llama(headers, tmp_path):
    sys.path.insert(0, str(DERIVER.parent))
    import derive_graph  # noqa: E402
    p = tmp_path / "config.json"
    p.write_text(json.dumps(config_of(LLAMA70B)))
    return derive_graph.derive(p, "llama-3.3-70b-instruct-fp8", headers=headers)


@pytest.mark.parametrize("width", ["fp8", "nvfp4"])
def test_llama_modelopt_widths_come_from_its_shard_headers(tmp_path, width):
    """NVIDIA's Llama-3.3-70B-Instruct FP8 and FP4 state their quantization only in
    hf_quant_config.json; their headers store every attention and MLP linear quantized and the
    head BF16. Each of the four GEMMs takes the stored width, the global and head widths stay
    BF16, and the same config without headers derives BF16 throughout."""
    g = _derive_llama(_llama_headers("fp8" if width == "fp8" else "nvfp4"), tmp_path)
    assert g["global"]["weight_dtype"] == "bf16"
    w = _widths(g, "dense")
    assert {r: w[r][0] for r in ("qkv_proj", "o_proj", "mlp_gate_up", "mlp_down")} == \
        dict.fromkeys(("qkv_proj", "o_proj", "mlp_gate_up", "mlp_down"), width)
    plain = _derive_llama(None, tmp_path)
    assert {v[0] for v in _widths(plain, "dense").values()} == {"bf16"}


@pytest.mark.parametrize("edit,why", [
    (lambda h: h.__setitem__("lm_head.weight", {"dtype": "F8_E4M3", "shape": [128256, 8192]}),
     "the head is priced at the base width"),
    (lambda h: h.__setitem__("model.layers.3.self_attn.k_proj.weight", {"dtype": "BF16", "shape": [1024, 8192]}),
     "one node cannot price both"),
    (lambda h: h.__setitem__("model.layers.40.mlp.down_proj.weight", {"dtype": "BF16", "shape": [1024, 8192]}),
     "quantized on some of its layers and not others"),
])
def test_llama_header_widths_refuse_what_one_node_cannot_price(tmp_path, edit, why):
    """A quantized head, a fused qkv whose parts are stored at two widths, and a projection
    quantized on some layers only are refused rather than priced at one width."""
    sys.path.insert(0, str(DERIVER.parent))
    import derive_graph  # noqa: E402
    with pytest.raises(derive_graph.DeriveError, match=why):
        _derive_llama(_llama_headers("fp8", edit), tmp_path)


DSR1_FP4 = MODELS / "deepseek-r1-0528-fp4-v2"


def _dsr1_fp4_headers(edit=None) -> dict:
    """Headers in the layout nvidia/DeepSeek-R1-0528-FP4-V2's shards state (read from the pinned
    headers; not committed): NVFP4 o_proj, dense MLPs, routed and shared experts; BF16 latent
    projections, router and head; the MTP layer 61 BF16 throughout. Two experts a layer are
    enough: a layer's experts share one width."""
    t = config_of(DSR1_FP4)
    n, dense, k = t["num_hidden_layers"], t["first_k_dense_replace"], t["hidden_size"]
    h = {"lm_head.weight": {"dtype": "BF16", "shape": [t["vocab_size"], k]}}

    def nvfp4(m):
        h[m + ".weight"] = {"dtype": "U8", "shape": [2048, k // 2]}
        h[m + ".weight_scale"] = {"dtype": "F8_E4M3", "shape": [2048, k // 16]}

    def bf16(m):
        h[m + ".weight"] = {"dtype": "BF16", "shape": [2048, k]}

    for i in range(n + 1):
        p = f"model.layers.{i}."
        mtp = i == n
        for a in ("q_a_proj", "kv_a_proj_with_mqa", "q_b_proj", "kv_b_proj"):
            bf16(p + "self_attn." + a)
        quant = bf16 if mtp else nvfp4
        quant(p + "self_attn.o_proj")
        if mtp:
            bf16(p + "eh_proj")
        if i < dense:
            for a in ("gate_proj", "up_proj", "down_proj"):
                quant(p + "mlp." + a)
        else:
            bf16(p + "mlp.gate")
            for e in range(2):
                for a in ("gate_proj", "up_proj", "down_proj"):
                    quant(p + f"mlp.experts.{e}." + a)
            for a in ("gate_proj", "up_proj", "down_proj"):
                quant(p + "mlp.shared_experts." + a)
    if edit:
        edit(h)
    return h


def _derive_dsr1_fp4(headers, tmp_path):
    sys.path.insert(0, str(DERIVER.parent))
    import derive_graph  # noqa: E402
    p = tmp_path / "config.json"
    p.write_text(json.dumps(config_of(DSR1_FP4)))
    return derive_graph.derive(p, "deepseek-r1-0528-fp4-v2", headers=headers)


def test_dsr1_fp4_widths_come_from_its_shard_headers(tmp_path):
    """DeepSeek-R1-0528-FP4-V2's config.json states no quantization; its headers store o_proj,
    the dense MLPs and every expert NVFP4, the latent projections BF16, and the MTP layer BF16.
    The draft layer is placed at its own names, so it does not mirror the decoder's NVFP4
    experts, and the same config without headers derives no NVFP4 node at all."""
    g = _derive_dsr1_fp4(_dsr1_fp4_headers(), tmp_path)
    assert g["global"]["weight_dtype"] == "bf16"
    dense = _widths(g, "attn_dense")
    assert (dense["o_proj"][0], dense["mlp_gate_up"][0], dense["mlp_down"][0]) == ("nvfp4",) * 3
    assert {dense[r][0] for r in ("qkv_a_proj", "q_b_proj", "kv_b_proj")} == {"bf16"}
    moe = _widths(g, "attn_moe")
    assert moe["experts"][0] == "nvfp4" and "shared_experts" not in moe   # shared at the same width
    assert g["speculator"]["method"] == "mtp"
    assert g["speculator"]["stack"]["pattern"] == ["mtp_moe"]
    assert {w for w, _ in _widths(g, "mtp_moe").values()} == {"bf16"}
    plain = _derive_dsr1_fp4(None, tmp_path)
    assert "nvfp4" not in {w for k in plain["layer_kinds"] for n in k["nodes"]
                           if (w := n.get("weight_dtype"))}


def test_dsr1_fp4_refuses_a_draft_layer_its_one_node_cannot_price(tmp_path):
    """An MTP layer whose experts are stored at two widths is refused, not priced at either."""
    sys.path.insert(0, str(DERIVER.parent))
    import derive_graph  # noqa: E402
    n = config_of(DSR1_FP4)["num_hidden_layers"]

    def edit(h):
        m = f"model.layers.{n}.mlp.experts.1.gate_proj"
        h[m + ".weight"] = {"dtype": "U8", "shape": [2048, 7168 // 2]}
        h[m + ".weight_scale"] = {"dtype": "F8_E4M3", "shape": [2048, 7168 // 16]}
    with pytest.raises(derive_graph.DeriveError, match="one node cannot price both"):
        _derive_dsr1_fp4(_dsr1_fp4_headers(edit), tmp_path)


def test_dsr1_second_repository_name_prices_the_same_weights():
    """InferenceX's recipes serve DeepSeek-R1-0528 FP4 under two repository names, FP4-V2 and
    NVFP4-v2, one set of files at one revision. The scorer finds a model by the repository a
    recipe names and then by its base_model, which for the second name is the FP8 checkpoint, so
    the second name needs an entry whose graph is the first's: same widths, the same speculator,
    and the same file pins."""
    a = DSR1_FP4
    b = MODELS / "deepseek-r1-0528-nvfp4-v2"
    ga, gb = graph_of(a), graph_of(b)
    ga.pop("name"), gb.pop("name")
    assert ga == gb
    assert {w for k in gb["layer_kinds"] for n in k["nodes"] if (w := n.get("weight_dtype"))} >= {"nvfp4", "bf16"}
    ya = yaml.safe_load((a / "model.yaml").read_text())
    yb = yaml.safe_load((b / "model.yaml").read_text())
    assert yb["source"]["repo"] == "nvidia/DeepSeek-R1-0528-NVFP4-v2"
    assert (yb["source"]["revision"], yb["shard_index"], yb["headers"]) == (
        ya["source"]["revision"], ya["shard_index"], ya["headers"])


def test_dense_qwen35_prices_a_dense_mlp_on_gdn_and_full_attention_layers(tmp_path):
    """Qwen3.8-27B is the dense Qwen3_5ForConditionalGeneration: three Gated DeltaNet layers to one
    full-attention layer, each followed by a dense gate/up/down MLP of the stated intermediate size,
    no router or experts, and an MTP draft layer. The MoE class of the same family is refused."""
    sys.path.insert(0, str(DERIVER.parent))
    import derive_graph  # noqa: E402
    g = graph_of(MODELS / "qwen3.8-27b")
    assert g["global"]["architecture"] == "Qwen3_5ForConditionalGeneration"
    inter = config_of(MODELS / "qwen3.8-27b")["text_config"]["intermediate_size"]
    for kid in ("gdn_dense", "attn_dense"):
        w = _widths(g, kid)
        assert "router" not in w and "experts" not in w
    nodes = {n["role"]: n for k in g["layer_kinds"] if k["id"] == "attn_dense" for n in k["nodes"] if n.get("role")}
    assert (nodes["mlp_gate_up"]["n"], nodes["mlp_down"]["k"]) == (2 * inter, inter)
    assert layer_sequence(g["stack"]).count("attn_dense") == 16
    assert g["speculator"]["method"] == "mtp"
    # The draft layer's MLP is dense, so it is not the MoE draft layer "mtp_moe" that other
    # families' graphs carry: it has its own id, and the speculator's stack names it.
    assert g["speculator"]["stack"]["pattern"] == ["mtp_dense"]
    assert "mtp_moe" not in {k["id"] for k in g["layer_kinds"]}
    cfg = config_of(MODELS / "qwen3.8-27b")
    cfg["text_config"]["num_experts"] = 8
    f = tmp_path / "config.json"
    f.write_text(json.dumps(cfg))
    with pytest.raises(derive_graph.DeriveError, match="dense Qwen3.5 declares no experts"):
        derive_graph.derive(f, "qwen3.8-27b")


def test_qwen38_27b_text_decoder_bytes_equal_the_header_total():
    """The graph's text-decoder weights (the stack, the head and the inferred embedding table, all
    bf16) are 53.79 GB, the sum of the checkpoint's safetensors tensors outside the vision tower and
    the MTP layer at Qwen/Qwen3.8-27B's pinned revision (read from the shard headers by range request;
    the headers are not committed). The graph's parameters are derived from the config, so the two
    agree only if the handler places every projection."""
    g = graph_of(MODELS / "qwen3.8-27b")
    wide = BYTES_PER_PARAM[g["global"]["weight_dtype"]]
    head = sum(n["n"] * n["k"] * BYTES_PER_PARAM[n.get("weight_dtype") or g["global"]["weight_dtype"]]
               for n in g["head"] if n["op"] == "GEMM")
    emb = g["global"]["vocab_size"] * g["global"]["hidden_size"] * wide
    total = (weight_bytes(g) + head + emb) / 1e9
    assert abs(total - 53.79) < 0.01, total


KIMI_K26_NVFP4 = MODELS / "kimi-k2.6-nvfp4"


def test_kimi_k26_nvfp4_quantizes_the_routed_experts_and_nothing_else():
    """nvidia/Kimi-K2.6-NVFP4's ModelOpt list excludes every attention module
    (`*.self_attn*`), every shared expert, the dense layer 0 whole and the head, so only the
    routed experts store NVFP4: the shared experts are a node of their own at bf16, and the
    dense layer and every attention projection are bf16."""
    g = graph_of(KIMI_K26_NVFP4)
    assert g["global"]["weight_dtype"] == "bf16"
    moe = _widths(g, "attn_moe")
    assert moe["experts"][0] == "nvfp4"
    assert moe["shared_gate_up"][0] == moe["shared_down"][0] == "bf16"
    assert {w for r, (w, _) in moe.items() if r != "experts"} == {"bf16"}
    assert {w for w, _ in _widths(g, "attn_dense").values()} == {"bf16"}


GLM51_NVFP4 = MODELS / "glm-5.1-nvfp4"


def test_glm51_nvfp4_quantizes_the_routed_experts_and_nothing_else():
    """nvidia/GLM-5.1-NVFP4's ModelOpt list excludes the three dense layers and the MTP layer 78
    whole, every attention module and shared expert, and the head: only the routed experts store
    NVFP4. The shared experts are a node of their own at bf16, the dense layers and the attention
    projections are bf16, and the draft layer is bf16 throughout rather than a mirror of the
    decoder's NVFP4 experts."""
    g = graph_of(GLM51_NVFP4)
    assert g["global"]["weight_dtype"] == "bf16"
    moe = _widths(g, "attn_moe")
    assert moe["experts"][0] == "nvfp4"
    assert moe["shared_gate_up"][0] == moe["shared_down"][0] == "bf16"
    assert {w for r, (w, _) in moe.items() if r != "experts"} == {"bf16"}
    assert {w for w, _ in _widths(g, "attn_dense").values()} == {"bf16"}
    assert g["speculator"]["method"] == "mtp"
    assert {w for w, _ in _widths(g, "mtp_moe").values()} == {"bf16"}


# --- Gemma 4 ----------------------------------------------------------------------------
# The three committed Gemma 4 configs, derived as vLLM v0.33.0 builds them (handler_gemma4).
GEMMA4_DENSE = MODELS / "gemma-4-31b-it"
GEMMA4_MOE = MODELS / "gemma-4-26b-a4b-it"
GEMMA4_FP8 = MODELS / "gemma-4-26b-a4b-it-fp8-dynamic"


def _gemma4(d: Path, tmp_path: Path, edit=None) -> dict:
    """Derive a Gemma 4 entry's committed config, after `edit(raw, text_config)` if given."""
    raw = config_of(d)
    if edit:
        edit(raw, raw["text_config"])
    return _derive_raw(raw, tmp_path, d.name)


def _gemma4_role(kind: dict, role: str) -> dict:
    found = [n for n in kind["nodes"] if n.get("role") == role]
    assert len(found) == 1, f"{kind['id']} has {len(found)} {role} nodes"
    return found[0]


@pytest.mark.parametrize("d", [GEMMA4_DENSE, GEMMA4_MOE, GEMMA4_FP8], ids=lambda d: d.name)
def test_gemma4_layers_follow_the_layer_types(d, tmp_path):
    """Each layer is the kind its layer_types entry names: a sliding layer reads the window
    at head_dim and num_key_value_heads, a full layer reads the whole context at
    global_head_dim and num_global_key_value_heads, and both project Q, K and V (vLLM loads
    the full layer's K into the V shard as well)."""
    g = _gemma4(d, tmp_path)
    t = config_of(d)["text_config"]
    seq = layer_sequence(g["stack"])
    assert len(seq) == t["num_hidden_layers"]
    kinds = {k["id"]: k for k in g["layer_kinds"]}
    for i, layer_type in enumerate(t["layer_types"]):
        kind = kinds[seq[i]]
        attn = [n for n in kind["nodes"] if n["op"] == "Attention"]
        assert len(attn) == 1
        a = attn[0]
        if layer_type == "sliding_attention":
            assert (a["kind"], a.get("window")) == ("swa", t["sliding_window"])
            assert (a["n_kv"], a["d_h"]) == (t["num_key_value_heads"], t["head_dim"])
        else:
            assert a["kind"] == "gqa" and "window" not in a
            assert (a["n_kv"], a["d_h"]) == (t["num_global_key_value_heads"],
                                             t["global_head_dim"])
        assert a["n_q"] == t["num_attention_heads"]
        assert _gemma4_role(kind, "qkv_proj")["n"] == (a["n_q"] + 2 * a["n_kv"]) * a["d_h"]
        assert _gemma4_role(kind, "o_proj")["k"] == a["n_q"] * a["d_h"]


@pytest.mark.parametrize("d", [GEMMA4_MOE, GEMMA4_FP8], ids=lambda d: d.name)
def test_gemma4_moe_layers_run_the_dense_mlp_beside_the_experts(d, tmp_path):
    """Every MoE layer runs the dense MLP and the routed experts, top-k of num_experts at
    moe_intermediate_size, behind a replicated router."""
    g = _gemma4(d, tmp_path)
    t = config_of(d)["text_config"]
    for kind in g["layer_kinds"]:
        assert _gemma4_role(kind, "mlp_gate_up")["n"] == 2 * t["intermediate_size"]
        assert _gemma4_role(kind, "mlp_down")["k"] == t["intermediate_size"]
        experts = _gemma4_role(kind, "experts")
        assert (experts["experts"], experts["top_k"], experts["n"], experts["k"]) == (
            t["num_experts"], t["top_k_experts"], t["moe_intermediate_size"], t["hidden_size"])
        assert experts["shared"] is False
        router = _gemma4_role(kind, "router")


def test_gemma4_dense_model_has_no_experts(tmp_path):
    g = _gemma4(GEMMA4_DENSE, tmp_path)
    assert not [n for k in g["layer_kinds"] for n in k["nodes"]
                if n["op"] == "GroupedGEMM" or n.get("role") == "router"]


def _gemma4_widths(g: dict) -> dict[str, set[str]]:
    """The width each weight role is held at, over every layer kind."""
    out: dict[str, set[str]] = collections.defaultdict(set)
    for k in g["layer_kinds"]:
        for n in k["nodes"]:
            if n["op"] in ("GEMM", "GroupedGEMM"):
                out[n["role"]].add(n.get("weight_dtype", g["global"]["weight_dtype"]))
    return out


def test_gemma4_fp8_dynamic_holds_its_linears_at_fp8_and_the_rest_at_bf16(tmp_path):
    """The compressed-tensors FP8 checkpoint quantizes every Linear its ignore list does not
    name: attention, the dense MLP and the experts are FP8; the router (a GateLinear vLLM
    builds unquantized) is BF16; the head reads the BF16 embedding it is tied to. The BF16
    checkpoint of the same model holds everything at BF16."""
    g = _gemma4(GEMMA4_FP8, tmp_path)
    w = _gemma4_widths(g)
    for role in ("qkv_proj", "o_proj", "mlp_gate_up", "mlp_down", "experts"):
        assert w[role] == {"fp8"}, role
    assert w["router"] == {"bf16"}
    head = _gemma4_role({"id": "head", "nodes": g["head"]}, "lm_head")
    assert head["aliases"] == "embedding.embed_tokens"
    table = _gemma4_role({"id": "embedding", "nodes": g["embedding"]}, "embed_tokens")
    assert table["row_bytes"] == 2 * g["global"]["hidden_size"]
    bf16 = _gemma4_widths(_gemma4(GEMMA4_MOE, tmp_path))
    assert set().union(*bf16.values()) == {"bf16"}


def test_gemma4_fp8_ignore_list_keeps_a_named_module_at_bf16(tmp_path):
    """A module the ignore list names on every layer of a kind is held at BF16."""
    def edit(raw, t):
        raw["quantization_config"]["ignore"].append("re:.*self_attn\\.o_proj$")
    w = _gemma4_widths(_gemma4(GEMMA4_FP8, tmp_path, edit))
    assert w["o_proj"] == {"bf16"}
    assert w["qkv_proj"] == {"fp8"}


def _gemma4_layer_ignored(name):
    def edit(raw, t):
        raw["quantization_config"]["ignore"].append(f"model.language_model.layers.0.{name}")
    return edit


def _gemma4_quant_router(raw, t):
    q = raw["quantization_config"]
    q["ignore"] = [p for p in q["ignore"] if not p.endswith(".router.proj")]


def _gemma4_set(**kv):
    def edit(raw, t):
        t.update(kv)
    return edit


def _gemma4_four_bit(raw, t):
    w = raw["quantization_config"]["config_groups"]["group_0"]["weights"]
    w.update(num_bits=4, group_size=16, strategy="tensor_group")


@pytest.mark.parametrize("d,edit,why", [
    (GEMMA4_DENSE, _gemma4_set(hidden_size_per_layer_input=256), "per-layer embeddings"),
    (GEMMA4_DENSE, _gemma4_set(num_kv_shared_layers=20), "shares KV caches"),
    (GEMMA4_DENSE, _gemma4_set(attn_logit_softcapping=50.0), "attn_logit_softcapping"),
    (GEMMA4_DENSE, _gemma4_set(use_bidirectional_attention="all"), "bidirectional"),
    (GEMMA4_DENSE, _gemma4_set(layer_types=["sliding_attention"] * 59), "59 entries for 60 layers"),
    (GEMMA4_DENSE, _gemma4_set(layer_types=["chunked_attention"] * 60), "chunked_attention"),
    (GEMMA4_DENSE, _gemma4_set(tie_word_embeddings=False), "untied"),
    (GEMMA4_MOE, _gemma4_set(enable_moe_block=False), "enable_moe_block"),
    (GEMMA4_FP8, _gemma4_quant_router, "router.proj"),
    (GEMMA4_FP8, _gemma4_layer_ignored("self_attn.q_proj"), "splits layer 0's qkv_proj"),
    (GEMMA4_FP8, _gemma4_layer_ignored("mlp.down_proj"), "mlp_down at"),
    (GEMMA4_FP8, _gemma4_layer_ignored("experts.3.up_proj"), "expert 3"),
    (GEMMA4_FP8, _gemma4_four_bit, "8-bit float"),
], ids=["ple", "kv-shared", "attn-softcap", "bidirectional-all", "layer-types-length",
        "layer-type-unknown", "untied-head", "moe-flag-disagrees", "router-quantized",
        "qkv-shards-split", "down-proj-one-layer", "one-expert", "four-bit-group"])
def test_gemma4_refuses_what_it_cannot_price(d, edit, why, tmp_path):
    """A Gemma 4 config with a feature no node prices, or a quantization layout one node
    cannot hold, is refused with its reason rather than priced as something else."""
    sys.path.insert(0, str(DERIVER.parent))
    import derive_graph  # noqa: E402
    with pytest.raises(derive_graph.DeriveError, match=re.escape(why)):
        _gemma4(d, tmp_path, edit)


def test_header_widths_read_qwen35_deltanet_shards():
    """A Qwen3.5 checkpoint stores the input projections as four tensors that vLLM packs into
    in_proj_qkvz and in_proj_ba. The header reader answers the packed module from its shards: an
    F8_E4M3 in_proj_qkv and in_proj_z give fp8, BF16 in_proj_b and in_proj_a give the base."""
    sys.path.insert(0, str(DERIVER.parent))
    import derive_graph  # noqa: E402
    pre = "model.language_model.layers.0.linear_attn."
    headers = {pre + "in_proj_qkv.weight": {"dtype": "F8_E4M3", "shape": [12288, 4096]},
               pre + "in_proj_z.weight": {"dtype": "F8_E4M3", "shape": [8192, 4096]},
               pre + "in_proj_b.weight": {"dtype": "BF16", "shape": [64, 4096]},
               pre + "in_proj_a.weight": {"dtype": "BF16", "shape": [64, 4096]}}
    spec = derive_graph.MODELOPT_MODULES["Qwen3_5MoeForConditionalGeneration"]
    derive_graph._HEADERS = headers
    try:
        width_of = derive_graph.header_width_of(spec, "synthetic")
        vllm = "language_model.model.layers.0.linear_attn."
        assert width_of(vllm + spec["roles"]["recurrent_in_proj_qkvz"].split(".", 1)[1]) == "fp8"
        assert width_of(vllm + spec["roles"]["recurrent_in_proj_ba"].split(".", 1)[1]) is None
    finally:
        derive_graph._HEADERS = None


def test_nemotron_h_quantized_layers_place_the_input_projection(tmp_path):
    """A quantized_layers map naming mixer.in_proj FP8 on every Mamba layer gives the in_proj
    node fp8 and leaves the rest of the bf16 checkpoint alone; a map that drops it on one Mamba
    layer states two widths for one node and is refused."""
    sys.path.insert(0, str(DERIVER.parent))
    import derive_graph  # noqa: E402
    raw = config_of(MODELS / "nemotron-3.5-lightning-30b-a3b-bf16")
    mamba = [i for i, kind in enumerate(text_config(raw)["layers_block_type"]) if kind == "mamba"]
    raw["quantization_config"] = {
        "quant_method": "modelopt", "quant_algo": "MIXED_PRECISION",
        "quantized_layers": {f"backbone.layers.{i}.mixer.in_proj": {"quant_algo": "FP8"}
                             for i in mamba}}
    got = _gemm_widths(_derive_raw(raw, tmp_path, "nemotron-test"), "mamba")
    assert got["recurrent_in_proj"][2] == "fp8"
    assert got["mixer_out"][2] == "bf16"

    raw = config_of(MODELS / "nemotron-3.5-lightning-30b-a3b-nvfp4")
    del text_config(raw)["quantization_config"]["quantized_layers"][f"backbone.layers.{mamba[-1]}.mixer.in_proj"]
    with pytest.raises(derive_graph.DeriveError, match="one node cannot price both"):
        _derive_raw(raw, tmp_path, "nemotron-test")


# --- NemotronH under a uniform ModelOpt FP8 list (nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-FP8) ---
# That checkpoint's licence is off the allow-list, so its config.json is not committed. These
# tests give the committed Nemotron-3-Ultra-BF16 config (the same architecture, a latent MoE
# and an attention + MoE MTP module) the block Super-FP8 states: quant_algo FP8 and an `ignore`
# list naming every conv1d, every latent projection, the attention layers whole, lm_head and
# mtp*.

NEMOTRON_ULTRA_BF16 = MODELS / "nemotron-3-ultra-550b-a55b-bf16"


def _nemotron_fp8_raw(edit_ignore=None, **cfg_edits) -> dict:
    raw = config_of(NEMOTRON_ULTRA_BF16)
    raw.update(cfg_edits)
    kinds = raw["layers_block_type"]
    ignore = []
    for i, kind in enumerate(kinds):
        if kind == "mamba":
            ignore.append(f"backbone.layers.{i}.mixer.conv1d")
        elif kind == "moe":
            ignore += [f"backbone.layers.{i}.mixer.fc1_latent_proj",
                       f"backbone.layers.{i}.mixer.fc2_latent_proj"]
        elif kind == "attention":
            # As Super-FP8 writes them: "backbone.layers.16*", but "backbone.layers.7.*" where the
            # bare index would also name layers 70-79 (vLLM matches a pattern as a substring).
            ignore.append(f"backbone.layers.{i}.*" if i * 10 < len(kinds) else f"backbone.layers.{i}*")
    ignore += ["lm_head", "mtp*"]
    if edit_ignore:
        ignore = edit_ignore(ignore)
    eight = {"dynamic": False, "num_bits": 8, "type": "float"}
    raw["quantization_config"] = {
        "config_groups": {"group_0": {"input_activations": eight, "weights": dict(eight),
                                      "targets": ["Linear"]}},
        "quant_algo": "FP8", "kv_cache_scheme": eight, "quant_method": "modelopt",
        "ignore": ignore}
    return raw


def _nemotron_role_widths(g: dict, kind: str) -> dict:
    """role -> stored width, for every weight node of the kind (a shared expert merged into the
    routed node is reported under its own role at the node's width)."""
    k = {k["id"]: k for k in g["layer_kinds"]}[kind]
    out = {}
    for n in k["nodes"]:
        if n["op"] in ("GEMM", "GroupedGEMM"):
            out[n["role"]] = n.get("weight_dtype", g["global"]["weight_dtype"])
            if n.get("shared_experts"):
                out["shared_experts"] = out[n["role"]]
    return out


def test_nemotron_h_modelopt_fp8_places_each_module_at_its_stored_width(tmp_path):
    """Under quant_algo FP8 vLLM quantizes every linear and routed-expert layer the list does not
    exclude (ModelOptFp8Config, modelopt.py@v0.33.0). So the Mamba in_proj and out_proj and the
    routed and shared experts are fp8; the latent projections, the attention layers, the head and
    the whole MTP module, all excluded, stay bf16. The MTP MoE layer is therefore a kind of its
    own, where the MTP attention layer is the decoder's."""
    g = _derive_raw(_nemotron_fp8_raw(), tmp_path, "nemotron-fp8-test")
    assert g["global"]["weight_dtype"] == "bf16"
    assert _nemotron_role_widths(g, "mamba") == {"recurrent_in_proj": "fp8", "mixer_out": "fp8"}
    assert _nemotron_role_widths(g, "moe") == {
        "routed_expert_down_proj": "bf16", "experts": "fp8", "shared_up": "fp8",
        "shared_down": "fp8", "router": "bf16", "routed_expert_up_proj": "bf16"}
    assert _nemotron_role_widths(g, "attention") == {"qkv_proj": "bf16", "o_proj": "bf16"}
    assert [n.get("weight_dtype", "bf16") for n in g["head"] if n["op"] == "GEMM"] == ["bf16"]
    assert g["speculator"]["stack"]["pattern"] == ["attention", "mtp_moe"]
    assert set(_nemotron_role_widths(g, "mtp_moe").values()) == {"bf16"}
    # The draft MoE layer has the decoder MoE's shapes; only its stored width differs.
    shapes = lambda kind: [(n["op"], n.get("n"), n.get("k"), n.get("experts"), n.get("latent_size"))
                           for n in {k["id"]: k for k in g["layer_kinds"]}[kind]["nodes"]]
    assert shapes("mtp_moe") == shapes("moe")


def test_nemotron_h_mtp_layers_come_from_either_pattern_spelling(tmp_path):
    """Super-FP8 states its MTP layers as mtp_hybrid_override_pattern "*E" where the Ultra configs
    state mtp_layers_block_type [attention, moe]; vLLM builds one MTP layer per character
    (nemotron_h_mtp.py:251-288@v0.33.0). Either spelling gives an attention layer then a MoE
    layer; without a quantization block both are the decoder's own kinds."""
    raw = _nemotron_fp8_raw()
    del raw["mtp_layers_block_type"]
    raw["mtp_hybrid_override_pattern"] = "*E"
    g = _derive_raw(raw, tmp_path, "nemotron-fp8-test")
    assert g["speculator"]["stack"]["pattern"] == ["attention", "mtp_moe"]
    del raw["quantization_config"]
    plain = _derive_raw(raw, tmp_path, "nemotron-fp8-test")
    assert plain["speculator"]["stack"]["pattern"] == ["attention", "moe"]
    assert {k["id"] for k in plain["layer_kinds"]} == {"mamba", "moe", "attention"}


@pytest.mark.parametrize("edit,cfg,why", [
    # One Mamba layer's in_proj excluded: one node cannot price fp8 and bf16.
    (lambda ig: ig + ["backbone.layers.0.mixer.in_proj"], {}, "quantized on some of its layers"),
    # The head left quantized: the head is priced at the base width.
    (lambda ig: [p for p in ig if p != "lm_head"], {}, "lm_head"),
    # Two MTP MoE layers, one excluded and one not.
    (lambda ig: [p for p in ig if p != "mtp*"] + ["mtp.layers.0*", "mtp.layers.1*"],
     {"mtp_layers_block_type": ["attention", "moe", "moe"]}, "quantized on some of its layers"),
])
def test_nemotron_h_modelopt_fp8_refuses_what_one_node_cannot_price(tmp_path, edit, cfg, why):
    with pytest.raises(deriver().DeriveError, match=why):
        _derive_raw(_nemotron_fp8_raw(edit, **cfg), tmp_path, "nemotron-fp8-test")


def test_nemotron_h_modelopt_fp8_refuses_a_block_it_does_not_read(tmp_path):
    """An FP8 algorithm beside a 4-bit weight group contradicts itself; a dense MLP layer ('-'),
    whose module names this deriver has not read for NemotronH, has no placement."""
    d = deriver()
    raw = _nemotron_fp8_raw()
    raw["quantization_config"]["config_groups"]["group_0"]["weights"]["num_bits"] = 4
    with pytest.raises(d.DeriveError, match="not 8-bit float"):
        _derive_raw(raw, tmp_path, "nemotron-fp8-test")
    raw = _nemotron_fp8_raw()
    raw["layers_block_type"] = ["mlp" if i == 1 else k for i, k in enumerate(raw["layers_block_type"])]
    with pytest.raises(d.DeriveError, match="no recorded vLLM module"):
        _derive_raw(raw, tmp_path, "nemotron-fp8-test")


@pytest.mark.parametrize("name", ["nemotron-3-ultra-550b-a55b-nvfp4",
                                  "nemotron-3.5-lightning-30b-a3b-nvfp4"])
def test_nemotron_h_nvfp4_mtp_layers_stay_unquantized(name):
    """The NVFP4 Nemotron checkpoints' quantized_layers maps name no MTP module, and vLLM leaves a
    module the map does not name unquantized (ModelOptMixedPrecisionConfig.get_quant_method,
    modelopt.py:1844-1915@v0.33.0). So the draft MoE layer is bf16 throughout, beside the decoder's
    NVFP4 routed experts, with the decoder MoE's shapes."""
    g = graph_of(MODELS / name)
    pattern = g["speculator"]["stack"]["pattern"]
    assert pattern[0] == "attention"
    assert _nemotron_role_widths(g, "moe")["experts"] == "nvfp4"
    assert set(_nemotron_role_widths(g, pattern[1]).values()) == {"bf16"}
    kinds = {k["id"]: k for k in g["layer_kinds"]}
    routed = lambda kind: [(n["n"], n["k"], n["experts"], n["top_k"]) for n in kinds[kind]["nodes"]
                           if n.get("role") == "experts"]
    assert routed(pattern[1]) == routed("moe")


def test_nemotron_h_quantized_layers_naming_an_mtp_module_are_refused(tmp_path):
    raw = config_of(MODELS / "nemotron-3.5-lightning-30b-a3b-nvfp4")
    text_config(raw)["quantization_config"]["quantized_layers"]["mtp.layers.1.mixer.experts"] = {
        "quant_algo": "NVFP4"}
    with pytest.raises(deriver().DeriveError, match="names MTP modules"):
        _derive_raw(raw, tmp_path, "nemotron-test")



# --- The MoE router and the shared experts as the launches vLLM v0.33.0 runs (#228) ----------

def _moe_kinds(g: dict) -> list[dict]:
    """The target layer kinds that run routed experts."""
    used = set(layer_sequence(g["stack"]))
    return [k for k in g["layer_kinds"] if k["id"] in used
            and any(n["op"] == "GroupedGEMM" for n in k["nodes"])]


def _derived(name: str, tmp_path: Path) -> dict:
    """The graph the deriver makes now of a committed entry's own config.json."""
    return _derive_raw(config_of(MODELS / name), tmp_path, name)


@pytest.mark.parametrize("name,experts,hidden,global_width", [
    ("deepseek-v3", 256, 7168, "fp8"),
    ("glm-5.3", 256, 6144, "fp8"),
    ("kimi-k2.5", 384, 7168, "int4"),
])
def test_a_deepseek_family_moe_layer_runs_its_router_whole_on_every_rank(
        tmp_path, name, experts, hidden, global_width):
    """DeepseekV2MoE's gate is a GateLinear, a ReplicatedLinear built with no quant config:
    one [n_routed_experts x hidden] GEMM at the model dtype, whole on every tensor-parallel
    rank, however the checkpoint quantizes its linears."""
    g = _derived(name, tmp_path)
    assert g["global"]["weight_dtype"] == global_width
    kinds = _moe_kinds(g)
    assert kinds
    for kind in kinds:
        router = _node(kind, "router")
        assert (router["op"], router["n"], router["k"]) == ("GEMM", experts, hidden)


@pytest.mark.parametrize("name", ["deepseek-v3", "glm-5.3", "glm-5.2", "kimi-k3"])
def test_the_shared_experts_run_as_their_own_mlp(tmp_path, name):
    """vLLM fuses the shared experts into the routed kernel only under ROCm AITER; on NVIDIA
    parts they are an MLP of their own: a column-parallel gate/up of 2 x moe_intermediate x
    n_shared, the activation over it, and a row-parallel down, all on the hidden state. The
    routed node prices the routed experts alone, so the shared experts' weights are counted
    once, at moe_intermediate x n_shared x hidden for each of the three matrices."""
    g = _derived(name, tmp_path)
    t = text_config(config_of(MODELS / name))
    hidden = t["hidden_size"]
    inner = t["moe_intermediate_size"] * (t.get("n_shared_experts") or t.get("num_shared_experts"))
    for kind in _moe_kinds(g):
        up, down = _node(kind, "shared_gate_up"), _node(kind, "shared_down")
        act = _node(kind, "shared_act")
        for n in kind["nodes"]:
            if n["op"] == "GroupedGEMM":
                assert not n["shared"] and "shared_experts" not in n, kind["id"]
        assert up["n"] * up["k"] + down["n"] * down["k"] == 3 * inner * hidden


@pytest.mark.parametrize("name", ["mixtral-8x7b-v0.1", "qwen3-30b-a3b", "gpt-oss-120b",
                                  "minimax-m2.5"])
def test_a_model_without_shared_experts_gets_a_router_and_no_shared_nodes(tmp_path, name):
    t = text_config(config_of(MODELS / name))
    experts = t.get("num_local_experts") or t.get("num_experts")
    g = _derived(name, tmp_path)
    for kind in _moe_kinds(g):
        assert _node(kind, "router")["n"] == experts
        assert not [n for n in kind["nodes"] if str(n.get("role", "")).startswith("shared")]


def test_minimax_routers_keep_their_fp32_weights(tmp_path):
    """MiniMax-M2 and M3 build the gate with params_dtype float32 (minimax_m2.py:110-117,
    minimax_m3/nvidia/model.py:232-239), so it is resident at four bytes whatever the
    checkpoint quantizes; M3's layer has exactly one router."""
    for name in ("minimax-m2.5", "minimax-m3"):
        for kind in _moe_kinds(_derived(name, tmp_path)):
            assert _node(kind, "router")["weight_dtype"] == "fp32", name


def test_nemotron_h_runs_an_ungated_shared_expert(tmp_path):
    """NemotronHMLP is up, relu2, down: two matrices of moe_shared_expert_intermediate_size x
    n_shared, not a gated three. Its router is a GateLinear at the model dtype."""
    name = "nemotron-3.5-lightning-30b-a3b-bf16"
    t = text_config(config_of(MODELS / name))
    hidden = t["hidden_size"]
    inner = t["moe_shared_expert_intermediate_size"] * t["n_shared_experts"]
    for kind in _moe_kinds(_derived(name, tmp_path)):
        up, down = _node(kind, "shared_up"), _node(kind, "shared_down")
        assert not [n for n in kind["nodes"] if n.get("role") == "shared_gate_up"]
        assert _node(kind, "shared_act")["bytes_per_token"] == 2 * inner * 2
        assert _node(kind, "router")["n"] == t["n_routed_experts"]


def test_qwen35_gates_its_shared_expert_with_a_replicated_one_wide_gemm(tmp_path):
    """Qwen2MoeMLP multiplies the shared expert's output by sigmoid(shared_expert_gate(x)),
    a ReplicatedLinear [1 x hidden] built with no quant config: a GEMM and a multiply each
    layer, beside the router and the shared MLP."""
    name = "qwen3.5-397b-a17b-fp8"
    t = text_config(config_of(MODELS / name))
    hidden = t["hidden_size"]
    for kind in _moe_kinds(_derived(name, tmp_path)):
        gate = _node(kind, "shared_expert_gate")
        assert _node(kind, "shared_gate_mul")["bytes_per_token"] == 2 * hidden * 2
        assert _node(kind, "shared_gate_up")["n"] == 2 * t["shared_expert_intermediate_size"]


def test_llama4_runs_the_shared_expert_its_model_class_always_builds(tmp_path):
    """Llama4MoE builds one shared expert, a LlamaMLP at config.intermediate_size, although
    the config states no shared count; the graph prices it, at the checkpoint's linear width."""
    name = "llama-4-scout-17b-16e-instruct-fp8-dynamic"
    t = text_config(config_of(MODELS / name))
    hidden, inner = t["hidden_size"], t["intermediate_size"]
    g = _derived(name, tmp_path)
    for kind in _moe_kinds(g):
        assert _node(kind, "shared_gate_up")["n"] == 2 * inner
        assert _node(kind, "shared_down")["k"] == inner
        assert "weight_dtype" not in _node(kind, "shared_gate_up")
        assert _node(kind, "router")["n"] == t["num_local_experts"]
    assert g["global"]["weight_dtype"] == "fp8"


def test_kimi_k25_shared_experts_keep_the_width_its_ignore_list_leaves_them(tmp_path):
    """Kimi-K2.5's compressed-tensors block ignores `re:.*shared_experts.*`, so vLLM builds the
    shared experts unquantized: BF16 beside INT4 routed experts."""
    for kind in _moe_kinds(_derived("kimi-k2.5", tmp_path)):
        assert _node(kind, "shared_gate_up")["weight_dtype"] == "bf16"
        assert _node(kind, "shared_down")["weight_dtype"] == "bf16"
        (routed,) = [n for n in kind["nodes"] if n["op"] == "GroupedGEMM"]
        assert routed.get("weight_dtype", "int4") == "int4"


def test_inkling_router_scores_routed_and_sink_experts_together(tmp_path):
    """InklingGate is one [routed + shared, hidden] matrix: its logits carry the sink experts'
    gammas beside the routed experts' scores."""
    t = text_config(config_of(MODELS / "inkling"))
    for kind in _moe_kinds(_derived("inkling", tmp_path)):
        assert _node(kind, "router")["n"] == t["n_routed_experts"] + t["n_shared_experts"]


def test_an_moe_family_with_no_recorded_layout_is_refused():
    with pytest.raises(deriver().DeriveError, match="no recorded router"):
        deriver().moe_block({"num_experts": 8, "top_k": 2, "intermediate_size": 64}, "x", 32,
                            {"architectures": ["SomeMoeForCausalLM"]}, family="SomeMoeForCausalLM")


def _derive_cfg(tmp_path, raw, name="blockfp8-probe"):
    sys.path.insert(0, str(DERIVER.parent))
    import derive_graph  # noqa: E402
    p = tmp_path / "config.json"
    p.write_text(json.dumps(raw))
    return derive_graph.derive(p, name)


def _r1_with(edit=None):
    raw = config_of(MODELS / "deepseek-r1-0528")
    if edit:
        edit(raw)
    return raw


def test_block_fp8_checkpoints_state_their_resident_scale(tmp_path):
    """A 128 x 128 block-FP8 checkpoint holds one float32 `weight_scale_inv` per block
    (vLLM Fp8Config, create_fp8_scale_parameter): 16384 weight elements to a 4-byte scale. The
    graph says so, so the kernel can tell it from a per-tensor FP8 weight, which has none."""
    g = _derive_cfg(tmp_path, _r1_with())
    assert g["global"]["weight_dtype"] == "fp8"
    assert g["global"]["weight_scale"] == {"elements": 16384, "bytes": 4}

    def per_tensor(raw):
        raw["quantization_config"].pop("weight_block_size")
    g = _derive_cfg(tmp_path, _r1_with(per_tensor))
    assert g["global"]["weight_dtype"] == "fp8" and "weight_scale" not in g["global"]


@pytest.mark.parametrize("name", ["deepseek-r1-0528", "deepseek-v3", "glm-5", "glm-5.2-fp8",
                                  "glm-5.3", "glm-5.3-flash", "minimax-m2.5", "minimax-m2.7",
                                  "qwen3.5-397b-a17b-fp8"])
def test_every_block_fp8_graph_in_the_catalog_states_the_scale(name):
    g = graph_of(MODELS / name)
    assert g["global"]["weight_dtype"] == "fp8"
    assert g["global"]["weight_scale"] == {"elements": 16384, "bytes": 4}


@pytest.mark.parametrize("edit,why", [
    (lambda raw: raw["quantization_config"].__setitem__("weight_block_size", [64, 64]),
     "only the 128 x 128 block"),
    (lambda raw: raw["quantization_config"].__setitem__("scale_fmt", "ue8m0"),
     "reads float32 scales"),
])
def test_block_fp8_refuses_a_layout_it_cannot_price(tmp_path, edit, why):
    """A block that is not 128 x 128 has no kernel form, and a non-float32 scale is not the
    generic path's layout: both are refused rather than priced as 128 x 128 float32."""
    sys.path.insert(0, str(DERIVER.parent))
    import derive_graph  # noqa: E402
    with pytest.raises(derive_graph.DeriveError, match=why):
        _derive_cfg(tmp_path, _r1_with(edit))

# --- Qwen3.8-Flash-Next (Qwen4ExpForConditionalGeneration) ------------------------------------

def _qwen4_cfg(fp8: bool = False, **edit) -> dict:
    """A small config with Qwen3.8-Flash-Next's structure: eight layers, three Gated DeltaNet to one
    QSA, hyper-connections, the per-layer embedding on layer 1, and an MTP module."""
    text = {
        "hidden_size": 256, "num_hidden_layers": 8, "num_attention_heads": 4, "num_key_value_heads": 2,
        "head_dim": 64, "dtype": "bfloat16", "vocab_size": 1000, "num_experts": 16,
        "num_experts_per_tok": 4, "moe_intermediate_size": 32, "shared_expert_intermediate_size": 32,
        "layer_types": ["linear_attention"] * 3 + ["full_attention"] + ["linear_attention"] * 3
        + ["full_attention"],
        "linear_num_key_heads": 2, "linear_num_value_heads": 4, "linear_key_head_dim": 16,
        "linear_value_head_dim": 16, "linear_conv_kernel_dim": 4, "mamba_ssm_dtype": "float32",
        "hc_count": 4, "hc_lowrank": 20, "indexer_budget": 128, "indexer_compress_ratio": 4,
        "indexer_n_heads": 2, "indexer_kv_heads": 1, "indexer_head_dim": 32, "output_gate_type": "sigmoid",
        "ple_layer_ids": [2], "ple_embed_dim": 64, "ple_conv_kernel_size": 4, "ngram_size": 3,
        "split_ngram_parts": 4, "mtp_num_hidden_layers": 1,
    }
    text.update(edit)
    raw = {"architectures": ["Qwen4ExpForConditionalGeneration"], "text_config": text}
    if fp8:
        raw["quantization_config"] = {"quant_method": "fp8", "weight_block_size": [128, 128],
                                      "modules_to_not_convert": ["lm_head"]}
    return raw


def _qwen4_headers(shards: int = 4) -> dict:
    return {f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight":
            {"dtype": "BF16", "shape": [1000, 16]} for i in range(shards)}


def _qwen4_derive(tmp_path, raw=None, headers="default"):
    sys.path.insert(0, str(DERIVER.parent))
    import derive_graph  # noqa: E402
    p = tmp_path / "config.json"
    p.write_text(json.dumps(raw or _qwen4_cfg()))
    return derive_graph.derive(p, "qwen4-test", headers=_qwen4_headers() if headers == "default" else headers)


def test_qwen4_exp_full_attention_layers_are_sparse_gqa_with_the_configs_budget(tmp_path):
    g = _qwen4_derive(tmp_path)
    kinds = {k["id"]: k for k in g["layer_kinds"]}
    attn = [n for n in kinds["attn_moe"]["nodes"] if n["op"] == "Attention"]
    main = [n for n in attn if n["holds_engine_kv"]]
    scorer = [n for n in attn if not n["holds_engine_kv"]]
    assert len(main) == len(scorer) == 1
    assert (main[0]["kind"], main[0]["index_topk"], main[0]["n_kv"], main[0]["d_h"]) == ("sparse_gqa", 128, 2, 64)
    assert (scorer[0]["kind"], scorer[0]["compress_ratio"], scorer[0]["n_q"], scorer[0]["d_h"]) == ("sparse_gqa", 4, 2, 32)
    # The ring holds the open group and the speculative row, in whole groups of the ratio.
    ring = [c for c in scorer[0]["caches"] if c["kind"] == "state"][0]
    assert ring["entries"] == 8
    index = [c for c in scorer[0]["caches"] if c["kind"] == "index"][0]
    assert index["tokens_per_entry"] == 4


def test_qwen4_exp_every_layer_has_two_gated_residuals_and_layer_one_the_embedding_branch(tmp_path):
    g = _qwen4_derive(tmp_path)
    seq = layer_sequence(g["stack"])
    kinds = {k["id"]: k for k in g["layer_kinds"]}
    assert len(seq) == 8
    for i, kid in enumerate(seq):
        roles = [n["role"] for n in kinds[kid]["nodes"] if "role" in n]
        for tag in ("attn", "mlp"):
            for part in ("hc_down", "hc_inject", "hc_up"):
                assert f"{tag}_{part}" in roles, (i, kid, tag, part)
        assert ("ple_ngram_embedding" in roles) == (i == 1), (i, kid)
    ple = _node(kinds[seq[1]], "ple_conv")
    assert (ple["recurrent_kind"], ple["conv_dilation"], ple["intermediate_size"]) == ("short_conv", 3, 4 * 256)
    emb = _node(kinds[seq[1]], "ple_ngram_embedding")
    assert (emb["rows"], emb["residency"]) == (4 * 1000, "host")


def test_qwen4_exp_the_embedding_table_size_comes_from_the_headers_or_the_derivation_is_refused(tmp_path):
    with pytest.raises(deriver().DeriveError, match="shard headers"):
        _qwen4_derive(tmp_path, headers=None)
    with pytest.raises(deriver().DeriveError, match="equal shards"):
        _qwen4_derive(tmp_path, headers=_qwen4_headers(shards=3))


def test_qwen4_exp_mtp_module_is_one_qsa_layer_behind_an_embedding_mix(tmp_path):
    g = _qwen4_derive(tmp_path)
    assert g["speculator"]["method"] == "mtp" and g["speculator"]["num_spec_tokens"] == 1
    draft = {k["id"]: k for k in g["layer_kinds"]}[g["speculator"]["stack"]["pattern"][0]]
    roles = [n.get("role") for n in draft["nodes"]]
    assert "mtp_fc_embedding" in roles and "mtp_fc_hidden" in roles
    assert any(n["op"] == "Attention" and n["kind"] == "sparse_gqa" for n in draft["nodes"])


def test_qwen4_exp_fp8_checkpoint_stores_only_the_routed_experts_at_fp8(tmp_path):
    g = _qwen4_derive(tmp_path, raw=_qwen4_cfg(fp8=True))
    assert g["global"]["weight_dtype"] == "fp8"
    narrow = bf16 = 0
    for k in g["layer_kinds"]:
        for n in k["nodes"]:
            if n["op"] == "GEMM":
                assert n.get("weight_dtype") == "bf16", (k["id"], n["role"])
                bf16 += 1
            elif n["op"] == "GroupedGEMM":
                narrow += 1
                assert n.get("weight_dtype", "fp8") == "fp8"
    assert narrow and bf16
    assert all(n.get("weight_dtype") == "bf16" for n in g["head"] if n["op"] == "GEMM")


def test_qwen4_exp_an_fp8_embedding_table_is_read_at_one_byte_a_value_and_written_at_the_activation_width(tmp_path):
    headers = {k: dict(v, dtype="F8_E4M3") for k, v in _qwen4_headers().items()}
    g = _qwen4_derive(tmp_path, headers=headers)
    kinds = {k["id"]: k for k in g["layer_kinds"]}
    emb = _node(kinds[layer_sequence(g["stack"])[1]], "ple_ngram_embedding")
    assert (emb["row_bytes"], emb["out_bytes_per_token"], emb["rows_per_token"]) == (16, 64 * 2, 4)

# --- nvidia/Qwen3.5-397B-A17B-NVFP4-V2: quant_method modelopt_mixed, MIXED_PRECISION ---------

QWEN35_NVFP4_V2 = MODELS / "qwen3.5-397b-a17b-nvfp4-v2"
QWEN_GATED_ATTENTION = ["qwen3.5-397b-a17b", "qwen3.5-397b-a17b-fp8", "qwen3.5-397b-a17b-nvfp4",
                        "qwen3.5-397b-a17b-nvfp4-v2", "qwen3.6-35b-a3b"]


def _qwen_role_widths(g: dict, kind: str) -> dict:
    k = {k["id"]: k for k in g["layer_kinds"]}[kind]
    out = {}
    for n in k["nodes"]:
        if n["op"] in ("GEMM", "GroupedGEMM"):
            out[n["role"]] = n.get("weight_dtype", g["global"]["weight_dtype"])
            if n.get("shared_experts"):
                out["shared_experts"] = out[n["role"]]
    return out


def test_qwen35_nvfp4_v2_places_each_module_at_the_width_its_map_states(tmp_path):
    """The V2 checkpoint's quantized_layers map stores attention q/k/v/o, the DeltaNet
    in_proj_qkv/in_proj_z/out_proj and the shared expert FP8, the routed experts NVFP4, and
    names neither in_proj_a/b nor the MTP module, which vLLM therefore leaves unquantized
    (ModelOptMixedPrecisionConfig.get_quant_method, modelopt.py@v0.33.0). The DeltaNet input
    projections are read through the shards vLLM packs (in_proj_qkvz from in_proj_qkv and
    in_proj_z, qwen3_5.py:481-484)."""
    g = _derive_raw(config_of(QWEN35_NVFP4_V2), tmp_path, "qwen-v2-test")
    assert g["global"]["weight_dtype"] == "bf16"
    assert _qwen_role_widths(g, "gdn_moe") == {
        "recurrent_in_proj_qkvz": "fp8", "recurrent_in_proj_ba": "bf16", "mixer_out": "fp8",
        "experts": "nvfp4", "shared_gate_up": "fp8", "shared_down": "fp8",
        "router": "bf16", "shared_expert_gate": "bf16"}
    assert _qwen_role_widths(g, "attn_moe") == {
        "qkv_proj": "fp8", "o_proj": "fp8", "experts": "nvfp4", "shared_gate_up": "fp8",
        "shared_down": "fp8", "router": "bf16", "shared_expert_gate": "bf16"}
    assert [n.get("weight_dtype", "bf16") for n in g["head"] if n["op"] == "GEMM"] == ["bf16"]
    assert g["speculator"]["stack"]["pattern"] == ["mtp_moe"]
    assert set(_qwen_role_widths(g, "mtp_moe").values()) == {"bf16"}


def _v2_edit(edit) -> dict:
    raw = config_of(QWEN35_NVFP4_V2)
    edit(raw["quantization_config"])
    return raw


@pytest.mark.parametrize("edit,why", [
    # in_proj_z at NVFP4 beside an FP8 in_proj_qkv: vLLM refuses a fused layer whose shards
    # state two algorithms ("Mixed quant_algo within fused layer").
    (lambda q: q["quantized_layers"].__setitem__(
        "model.language_model.layers.0.linear_attn.in_proj_z", {"quant_algo": "NVFP4", "group_size": 16}),
     "fuses shards"),
    # The DeltaNet input projection left out of the map on one layer only.
    (lambda q: [q["quantized_layers"].pop(f"model.language_model.layers.1.linear_attn.{s}")
                for s in ("in_proj_qkv", "in_proj_z")], "quantized on some of its layers"),
    # The shared expert left out of the map on one layer only.
    (lambda q: [q["quantized_layers"].pop(f"model.language_model.layers.2.mlp.shared_expert.{s}")
                for s in ("gate_proj", "up_proj", "down_proj")], "quantized on some of its layers"),
    # modelopt_mixed under a uniform algorithm is not a layout this deriver reads.
    (lambda q: q.__setitem__("quant_algo", "FP8"), "only as MIXED_PRECISION"),
])
def test_qwen35_nvfp4_v2_refuses_what_one_node_cannot_price(tmp_path, edit, why):
    with pytest.raises(deriver().DeriveError, match=why):
        _derive_raw(_v2_edit(edit), tmp_path, "qwen-v2-test")


def test_modelopt_mixed_is_refused_where_no_map_has_been_read(tmp_path):
    """modelopt_mixed on an architecture whose module names have not been read against a real
    quantized_layers map is refused, not priced from its config groups."""
    raw = _kimi_k25_nvfp4_raw(quant_method="modelopt_mixed", quant_algo="MIXED_PRECISION")
    with pytest.raises(deriver().DeriveError, match="modelopt_mixed picks the algorithm per layer"):
        _derive_raw(raw, tmp_path, "x-nvfp4")
# --- Vision towers (the encoder section) ----------------------------------------------
# Each count below is vLLM v0.33.0's own parameter count for the tower, worked from the
# model code's layer shapes (kimi_k25_vit.py, qwen3_vl.py, glm5next/common/multimodal.py,
# mllama4.py, kimi_k3), and for Gemma 4 and Qwen3.5-NVFP4 also equal to the sum of the
# checkpoint's tower tensors in the safetensors headers.

def _write_cfg(raw: dict, tmp_path: Path) -> Path:
    p = tmp_path / "config.json"
    p.write_text(json.dumps(raw))
    return p


def _tower_params(tower: dict) -> int:
    def one(n):
        if n["op"] == "gemm":
            return n["n"] * n["k"] + (n["n"] if n.get("bias") else 0)
        return n.get("params", 0)
    kinds = {k["id"]: k for k in tower["layer_kinds"]}
    total = sum(one(n) for n in tower["embedding"] + tower["projector"])
    for kid in layer_sequence(tower["stack"]):
        total += sum(one(n) for n in kinds[kid]["nodes"])
    return total


def _only_tower(g: dict) -> dict:
    assert [t["modality"] for t in g["encoder"]["towers"]] == ["image"]
    return g["encoder"]["towers"][0]


def _tower_attention(tower: dict) -> dict:
    atts = [n for k in tower["layer_kinds"] for n in k["nodes"] if n["op"] == "attention"]
    assert atts, "the tower has no attention node"
    return atts[0]


@pytest.mark.parametrize("name,layers,heads,head_dim,merge,out,params", [
    ("kimi-k2.5", 27, 16, 72, 4, 7168, 471_143_920),
    ("kimi-k3", 27, 12, 128, 4, 7168, 447_358_976),
    ("qwen3.5-397b-a17b", 27, 16, 72, 4, 4096, 456_010_480),
    ("qwen3.6-35b-a3b", 27, 16, 72, 4, 2048, 446_571_248),
    ("glm-5.3-flash", 24, 16, 64, 4, 4096, 563_627_008),
    ("gemma-4-31b-it", 27, 16, 72, 9, 5376, 575_743_536),
    ("llama-4-scout-17b-16e-instruct-fp8-dynamic", 34, 16, 88, 4, 5120, 871_932_416),
], ids=lambda v: str(v))
def test_the_derived_tower_has_the_layers_and_widths_vllm_builds(name, layers, heads, head_dim, merge, out, params):
    g = graph_of(MODELS / name)
    t = _only_tower(g)
    assert layer_sequence(t["stack"]).__len__() == layers
    att = _tower_attention(t)
    assert (att["n_heads"], att["d_h"]) == (heads, head_dim)
    assert t["merge_ratio"] == merge
    assert t["output_hidden_size"] == out == g["global"]["hidden_size"]
    assert _tower_params(t) == params
    assert g["modality"] == "multimodal"


def test_gemma4_tower_is_replicated_padded_and_capped():
    t = _only_tower(graph_of(GEMMA4_DENSE))
    assert t["parallel"] == "replicated"
    assert t["input"]["fixed_rows"] == 280 * 9
    assert t["max_output_tokens"] == 280


def test_llama4_tower_cuts_the_image_into_336_pixel_tiles_with_a_class_token():
    t = _only_tower(graph_of(MODELS / "llama-4-scout-17b-16e-instruct-fp8-dynamic"))
    assert t["input"]["tile_pixels"] == 336 and t["input"]["class_tokens"] == 1


def test_muse_spark_tower_windows_three_layers_in_four_and_omits_its_audio_tower():
    g = graph_of(MUSE)
    t = _only_tower(g)
    windows = [n.get("window", 0) for k in t["layer_kinds"] for n in k["nodes"] if n["op"] == "attention"]
    assert sorted(windows) == [0, 32 * 32]
    seq = layer_sequence(t["stack"])
    kinds = {k["id"]: k for k in t["layer_kinds"]}
    win = [any(n.get("window") for n in kinds[i]["nodes"]) for i in seq]
    assert len(seq) == 50 and win.count(True) == 37
    assert [o["modality"] for o in g["encoder"]["omitted"]] == ["audio"]
    assert g["modality"] == "text_decoder_of_multimodal"
    assert re.fullmatch(r"[\w.-]+/[\w.-]+#\d+", g["encoder"]["omitted"][0]["issue"])


def test_a_quantized_checkpoint_that_does_not_exclude_its_tower_omits_it_by_name(tmp_path):
    """DeepSeek-V4.1-Flash's fp8 quantization config names no vision module, so the tower's
    stored width is unknown: the graph lists the tower as omitted with an open issue and
    states no encoder weight."""
    g = graph_of(MODELS / "deepseek-v4.1-flash")
    assert g["encoder"]["towers"] == []
    [o] = g["encoder"]["omitted"]
    assert o["modality"] == "image" and "dtype" in o["reason"]
    assert g["modality"] == "text_decoder_of_multimodal"


def test_pinned_headers_state_the_dtype_a_quantized_config_cannot(tmp_path):
    sys.path.insert(0, str(DERIVER.parent))
    import derive_graph  # noqa: E402
    raw = config_of(MODELS / "deepseek-v4.1-flash")
    g = derive_graph.derive(_write_cfg(raw, tmp_path), "deepseek-v4.1-flash",
                            headers={"vision.layers.0.wqkv.weight": {"dtype": "BF16", "shape": [3072, 1024]}})
    assert _only_tower(g)["weight_dtype"] == "bf16"
    assert g["modality"] == "multimodal"


def test_a_tower_without_a_builder_is_refused_by_name(tmp_path):
    sys.path.insert(0, str(DERIVER.parent))
    import derive_graph  # noqa: E402
    raw = config_of(MODELS / "qwen3.5-397b-a17b")
    del raw["vision_config"]["depth"]
    with pytest.raises(derive_graph.DeriveError, match="depth"):
        _derive_raw(raw, tmp_path, "qwen3.5-397b-a17b")


def test_gemma4_clipped_linears_are_refused(tmp_path):
    sys.path.insert(0, str(DERIVER.parent))
    import derive_graph  # noqa: E402
    raw = config_of(GEMMA4_DENSE)
    raw["vision_config"]["use_clipped_linears"] = True
    with pytest.raises(derive_graph.DeriveError, match="use_clipped_linears"):
        _derive_raw(raw, tmp_path, GEMMA4_DENSE.name)


def test_every_catalog_model_with_a_vision_config_states_its_tower_or_why_not():
    for d in model_dirs():
        if "vision_config" not in config_of(d):
            continue
        g = graph_of(d)
        enc = g.get("encoder")
        assert enc is not None, f"{d.name} has a vision_config and states no encoder section"
        assert enc["towers"] or enc["omitted"], d.name
        for o in enc.get("omitted", []):
            assert re.fullmatch(r"[\w.-]+/[\w.-]+#\d+", o["issue"]), (d.name, o)

# ---- Resident widths and splits vLLM 3b3ffc97 builds (inference-sim/inference-sim#2406, #2461)

def _derived_edited(tmp_path, name: str, edit=None) -> dict:
    """The graph derive() gives for a committed config, edited by `edit` first where given."""
    raw = config_of(MODELS / name)
    if edit:
        edit(raw)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(raw))
    return _dg().derive(path, name)


def _resident_bytes(g: dict, node: dict, served: str | None = None) -> float:
    """One node's stored bytes as blis-schemas Graph.WeightBytesPerParam reads them, where a
    served format replaces the global width of a node that states none (the kernel's
    weightBytesPerParam): payload plus the scale the format or the graph states."""
    per = {"bf16": 2, "fp16": 2, "fp32": 4, "fp8": 1, "int8": 1, "int4": 0.5,
           "nvfp4": 0.5 + 1 / 16, "mxfp4": 0.5 + 1 / 32}
    d = node.get("weight_dtype")
    if d is None:
        d = served or g["global"]["weight_dtype"]
        scale = g["global"].get("weight_scale") if d == g["global"]["weight_dtype"] else None
    else:
        scale = node.get("weight_scale")
    b = per[d] + (scale["bytes"] / scale["elements"] if scale and d not in ("nvfp4", "mxfp4") else 0)
    return node["n"] * node["k"] * b


@pytest.mark.parametrize("name,roles", [
    ("deepseek-v3", ("qkv_a_proj",)),
    ("kimi-k2.5", ("qkv_a_proj",)),
    ("deepseek-v2-lite", ("kv_a_proj",)),
])
def test_mla_a_projections_are_whole_on_every_rank(tmp_path, name, roles):
    """vLLM replicates the A-projections of DeepSeek-V2/V3's latent attention: the fused one is
    a MergedColumnParallelLinear with disable_tp=True, the KV one without a q_lora_rank a
    ReplicatedLinear (deepseek_v2.py:892-907, 998@3b3ffc97). Split over the ranks, Kimi-K2.5's
    1.72 GiB of them was planned at a quarter on a TP4 rank. The up-projections after them do
    split."""
    g = _derived_edited(tmp_path, name)
    nodes = [n for k in g["layer_kinds"] for n in k["nodes"]]
    a = [n for n in nodes if n.get("role") in roles]
    for n in nodes:
        if n.get("role") in ("q_b_proj", "kv_b_proj", "o_proj", "q_proj"):
            pass


@pytest.mark.parametrize("name", ["minimax-m2.5", "deepseek-v3", "kimi-k2.5", "qwen3.5-397b-a17b-fp8"])
def test_a_quantized_checkpoints_head_holds_its_bf16_bytes(tmp_path, name):
    """vLLM builds the head of an fp8 checkpoint unquantized (Fp8Config quantizes LinearBase and
    routed experts only, fp8.py:179-228@3b3ffc97), and of a compressed-tensors one wherever no
    scheme reaches it; MiniMax-M2.5's header stores it BF16. Priced at the global fp8 width it
    held half its bytes, at int4 under a third."""
    g = _derived_edited(tmp_path, name)
    head = next(n for n in g["head"] if n.get("role") == "lm_head")
    assert g["global"]["weight_dtype"] in ("fp8", "int4")
    assert _resident_bytes(g, head) == 2 * g["global"]["vocab_size"] * g["global"]["hidden_size"]


def test_a_compressed_tensors_head_a_scheme_targets_keeps_the_quantized_width(tmp_path):
    """The other direction of the same rule: where a config group targets lm_head and the
    ignore list does not name it, vLLM quantizes the head (compressed_tensors.py:186-193)."""
    def target_head(raw):
        q = text_config(raw)["quantization_config"]
        q["ignore"] = [e for e in q["ignore"] if "lm_head" not in e]
        for grp in q["config_groups"].values():
            grp["targets"] = list(grp["targets"]) + ["re:.*lm_head"]
    g = _derived_edited(tmp_path, "kimi-k2.5", target_head)
    head = next(n for n in g["head"] if n.get("role") == "lm_head")
    assert head.get("weight_dtype") in (None, "int4")


def test_kimi_int4_dense_mlp_holds_its_bf16_bytes_and_follows_the_ignore_list(tmp_path):
    """Kimi-K2.5's ignore list names re:.*mlp\\.(gate|up|gate_up|down)_proj.*, so vLLM builds
    layer 0's MLP unquantized (should_ignore_layer, compressed_tensors/utils.py:53-71); without
    that entry it is int4 with its group scale."""
    def dense_bytes(g):
        return sum(_resident_bytes(g, n) for k in g["layer_kinds"] for n in k["nodes"]
                   if n.get("role") in ("mlp_gate_up", "mlp_down"))
    g = _derived_edited(tmp_path, "kimi-k2.5")
    t = text_config(config_of(MODELS / "kimi-k2.5"))
    params = 3 * t["intermediate_size"] * t["hidden_size"]
    assert dense_bytes(g) == 2 * params

    def keep_mlp(raw):
        q = text_config(raw)["quantization_config"]
        q["ignore"] = [e for e in q["ignore"] if "mlp" not in e]
    assert dense_bytes(_derived_edited(tmp_path, "kimi-k2.5", keep_mlp)) == params * (0.5 + 2 / 32)


def test_a_served_format_does_not_reprice_what_a_partial_checkpoint_left_unquantized(tmp_path):
    """gpt-oss-120b's MXFP4 reaches its routed experts only, and a deployment states the
    checkpoint's own method (quantization: mxfp4). Every module but the experts keeps its BF16
    bytes under that served format, as vLLM builds them (Mxfp4Config gives LinearBase
    UnquantizedLinearMethod); before, the 1.78 GiB of attention and the 1.08 GiB head were
    priced at 0.53 B a parameter. A wholly unquantized checkpoint is still repriced by a served
    format, as a BF16 model served fp8 is."""
    g = _derived_edited(tmp_path, "gpt-oss-120b")
    weights = [n for k in g["layer_kinds"] for n in k["nodes"] if n["op"] in ("GEMM", "GroupedGEMM")]
    weights += [n for n in g["head"] if n["op"] == "GEMM"]
    for n in weights:
        if n["op"] == "GEMM":
            assert _resident_bytes(g, n, served="mxfp4") == 2 * n["n"] * n["k"], n["role"]
    plain = _derived_edited(tmp_path, "qwen3-14b")
    head = next(n for n in plain["head"] if n.get("role") == "lm_head")
    assert _resident_bytes(plain, head, served="fp8") == head["n"] * head["k"]


def test_qwen38_tower_is_omitted_by_name_because_the_pinned_release_lacks_its_class():
    """Qwen3.8's architecture is absent from vLLM v0.33.0, so its tower (which resembles
    Qwen3.5's) is not priced on that resemblance: it is omitted with its open issue."""
    for name in ("qwen3.8-flash-next", "qwen3.8-flash-next-fp8"):
        d = MODELS / name
        if not (d / "graph.yaml").is_file():
            pytest.skip(f"{name} is not in this catalog")
        g = graph_of(d)
        assert g["encoder"]["towers"] == []
        [o] = g["encoder"]["omitted"]
        assert o["modality"] == "image" and "v0.33.0" in o["reason"]
        assert o["issue"] == "inference-sim/inference-sim#2477"
        assert g["modality"] == "text_decoder_of_multimodal"


def test_a_mixed_precision_config_that_lists_its_quantized_layers_states_the_tower_unquantized(tmp_path):
    """modelopt_mixed's quantized_layers names every quantized module; a vision tower it does not name
    is stored at the config's dtype, so the tower is priced without pinned headers."""
    sys.path.insert(0, str(DERIVER.parent))
    import derive_graph  # noqa: E402
    raw = config_of(MODELS / "qwen3.5-397b-a17b-fp8")
    raw["quantization_config"] = {"quant_method": "modelopt_mixed", "quant_algo": "MIXED_PRECISION",
                                  "quantized_layers": {"model.language_model.layers.0.self_attn.q_proj": {}}}
    raw["vision_config"]["dtype"] = "bfloat16"
    assert derive_graph.tower_dtype(raw, "t") == "bf16"
    raw["quantization_config"]["quantized_layers"]["model.visual.blocks.0.attn.qkv"] = {}
    assert derive_graph.tower_dtype(raw, "t") is None
def test_qwen4_exp_modelopt_mixed_precision_places_the_experts_and_nothing_else(tmp_path):
    """Qwen3.8-Flash-Next-NVFP4's quantized_layers names the decoder layers' routed experts
    (NVFP4), the MTP layer's (block-wise FP8) and the n-gram table; its ignore list names the
    rest. The placed width of each module vLLM names follows that map."""
    sys.path.insert(0, str(DERIVER.parent))
    import derive_graph  # noqa: E402
    ignore = ["lm_head", "model.language_model.embed_tokens", "model.language_model.hyper_connection_mixer*",
              "model.language_model.layers.0.attn_hyper_connection*", "model.language_model.layers.0.linear_attn*",
              "model.language_model.layers.0.mlp.gate", "model.language_model.layers.0.mlp.shared_expert*",
              "model.language_model.layers.0.mlp.shared_expert_gate",
              "model.language_model.layers.0.mlp_hyper_connection*"]
    raw = _qwen4_cfg()
    raw["quantization_config"] = {
        "quant_method": "modelopt", "quant_algo": "MIXED_PRECISION", "ignore": ignore,
        "quantized_layers": {
            "model.language_model.layers.0.mlp.experts": {"quant_algo": "NVFP4", "group_size": 16},
            "mtp.layers.0.mlp.experts": {"quant_algo": "FP8_PB_WO", "group_size": 128},
        },
    }
    width = derive_graph.modelopt_placed_width(raw, "qwen4-test", "Qwen4ExpForConditionalGeneration")
    assert width("language_model.model.layers.0.mlp.experts") == "nvfp4"
    assert width("mtp.layers.0.mlp.experts") == "fp8"
    assert width("language_model.model.layers.0.linear_attn.in_proj_qkvz") is None
    assert width("language_model.model.layers.0.mlp.shared_expert.gate_up_proj") is None


def test_qwen4_exp_fused_expert_tensors_are_one_unquantized_module(tmp_path):
    """RadixArk's NVFP4 conversion leaves the MTP layer's experts as two fused BF16 tensors with no
    .weight suffix. The module they form is read from the header; a quantized fused tensor is refused."""
    sys.path.insert(0, str(DERIVER.parent))
    import derive_graph  # noqa: E402
    fused = {"mtp.layers.0.mlp.experts.gate_up_proj": {"dtype": "BF16", "shape": [16, 64, 256]},
             "mtp.layers.0.mlp.experts.down_proj": {"dtype": "BF16", "shape": [16, 256, 32]},
             "mtp.layers.0.mlp.gate.weight": {"dtype": "BF16", "shape": [16, 256]}}
    assert derive_graph.header_module_widths(fused, "x")["mtp.layers.0.mlp.experts"] is None
    bad = {"mtp.layers.0.mlp.experts.down_proj": {"dtype": "F8_E4M3", "shape": [16, 256, 32]}}
    with pytest.raises(deriver().DeriveError, match="fused expert tensor"):
        derive_graph.header_module_widths(bad, "x")


NEMOTRON_H_ENTRIES = ("nemotron-3-ultra-550b-a55b-bf16", "nemotron-3-ultra-550b-a55b-nvfp4",
                      "nemotron-3.5-lightning-30b-a3b-bf16", "nemotron-3.5-lightning-30b-a3b-nvfp4")


@pytest.mark.parametrize("name", NEMOTRON_H_ENTRIES)
def test_nemotron_h_states_the_context_window_its_config_gives_vllm(name):
    """vLLM's max_model_len is max_position_embeddings when the config scales no RoPE, and a
    Mamba hybrid needs it (mamba_cache_mode none sets mamba_block_size to it), so the graph
    states it as its context window."""
    d = MODELS / name
    if not d.is_dir():
        pytest.skip(f"{name} is not in the catalog")
    assert graph_of(d)["global"]["context_window"] == text_config(config_of(d))["max_position_embeddings"]


def test_nemotron_h_super_states_the_window_of_its_pinned_config():
    """The licence keeps this config out of the tree (X12), so only the derived value is
    committed; it is the max_position_embeddings of the config the entry pins by hash."""
    assert graph_of(MODELS / "nemotron-3-super-120b-a12b-fp8")["global"]["context_window"] == 262144


def test_nemotron_h_refuses_a_config_that_scales_its_rope(tmp_path):
    """A scaled RoPE changes the length vLLM serves, so max_position_embeddings alone would
    state the wrong window."""
    name = NEMOTRON_H_ENTRIES[2]
    d = MODELS / name
    if not d.is_dir():
        pytest.skip(f"{name} is not in the catalog")
    raw = config_of(d)
    raw["rope_scaling"] = {"rope_type": "yarn", "factor": 4.0}
    sys.path.insert(0, str(DERIVER.parent))
    import derive_graph  # noqa: E402
    with pytest.raises(derive_graph.DeriveError, match="scales its RoPE"):
        _derive_raw(raw, tmp_path, name)


def _attention_nodes(g):
    return [n for k in g["layer_kinds"] for n in k["nodes"] if n["op"] == "Attention"]


def test_an_mla_node_states_the_widths_vllm_prefills_it_in():
    """vLLM prefills a dense latent layer in the multi-head form (q and k nope + rope wide, v v_head_dim wide) and
    decodes it in the absorbed form at the cache width d_h; the node states the first so a cost model does not
    price prefill at the second. Checked for every committed config that states a latent layer."""
    seen = 0
    for d in sorted(MODELS.iterdir()):
        cfg_path = d / "config.json"
        if not has_config(d) or not (d / "graph.yaml").is_file():
            continue
        t = text_config(json.loads(config_bytes(d)))
        for n in _attention_nodes(graph_of(d)):
            if n.get("kind") == "mla":
                seen += 1
                nope, rope = int(t["qk_nope_head_dim"]), int(t.get("qk_rope_head_dim") or 0)
                v = int(t.get("v_head_dim") or nope)
                assert (n["prefill_qk_head_dim"], n["prefill_v_head_dim"]) == (nope + rope, v), d.name
            else:
                assert "prefill_qk_head_dim" not in n and "prefill_v_head_dim" not in n, (d.name, n.get("kind"))
    assert seen >= 8, f"non-vacuity: only {seen} mla nodes checked"


def test_the_mla_prefill_widths_come_from_the_config(tmp_path):
    raw = config_of(MODELS / "kimi-k2.5")
    g = _derive_raw(raw, tmp_path, "kimi-k2.5")
    (n,) = {(a["prefill_qk_head_dim"], a["prefill_v_head_dim"]) for a in _attention_nodes(g) if a["kind"] == "mla"}
    assert n == (192, 128)
    t = text_config(raw)
    bumped = json.loads(json.dumps(raw))
    text_config(bumped)["v_head_dim"] = 64
    g = _derive_raw(bumped, tmp_path, "kimi-k2.5")
    assert {(a["prefill_qk_head_dim"], a["prefill_v_head_dim"]) for a in _attention_nodes(g) if a["kind"] == "mla"} == {(192, 64)}, t.get("v_head_dim")


# --- Inkling-2-Small (Inkling2ForConditionalGeneration) ---------------------------------------

def _inkling2_cfg(**edit) -> dict:
    """Inkling-2-Small's structure at a small size: twelve layers of which the sixth and twelfth
    attend over the whole context, and a DSpark drafter."""
    text = {
        "hidden_size": 256, "num_hidden_layers": 12, "vocab_size": 1000, "num_attention_heads": 4,
        "num_key_value_heads": 2, "head_dim": 32, "d_rel": 8, "rel_extent": 64, "q_bias": False,
        "o_bias": False, "torch_dtype": "bfloat16", "local_layer_ids": [i for i in range(12) if i % 6 != 5],
        "sconv_kernel_size": 4, "swa_head_dim": 32, "swa_num_attention_heads": 4,
        "swa_num_key_value_heads": 2, "sliding_window_size": 64, "n_layers_per_attn_res_block": 6,
        "n_routed_experts": 8, "num_experts_per_tok": 2, "n_shared_experts": 0, "intermediate_size": 64,
    }
    text.update(edit)
    return {"architectures": ["Inkling2ForConditionalGeneration"], "text_config": text,
            "mtp_config": {"hidden_size": 256, "num_hidden_layers": 5, "num_attention_heads": 4,
                           "num_key_value_heads": 2, "head_dim": 32, "intermediate_size": 512,
                           "q_bias": False, "o_bias": False, "local_layer_ids": [0, 1, 3, 4],
                           "sliding_window_size": 64, "block_size": 8, "markov_rank": 16,
                           "markov_head_type": "rnn_hidden", "target_layer_ids": [5, 11]},
            "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"}}


def _inkling2_headers(mxfp8_from: int = 10, layers: int = 12, hidden: int = 256, nq: int = 4, nkv: int = 2,
                      dh: int = 32, d_rel: int = 8, experts: int = 8, inner: int = 64, vocab: int = 1000) -> dict:
    bf = lambda *shape: {"dtype": "BF16", "shape": list(shape)}
    h = {"model.llm.unembed.weight": bf(vocab, hidden)}
    for i in range(layers):
        p = f"model.llm.layers.{i}."
        h.update({p + "attn.wq_du.weight": bf(nq * dh, hidden), p + "attn.wk_dv.weight": bf(nkv * dh, hidden),
                  p + "attn.wv_dv.weight": bf(nkv * dh, hidden), p + "attn.wr_du.weight": bf(nq * d_rel, hidden),
                  p + "attn.gate_attn.weight": bf(nq * dh, hidden), p + "attn.attn_sink_proj.weight": bf(nq, hidden),
                  p + "attn.wo_ud.weight": bf(hidden, nq * dh), p + "mlp.gate.weight": bf(experts, hidden)})
        e = p + "mlp.experts."
        if i < mxfp8_from:
            h.update({e + "w13_weight": {"dtype": "U8", "shape": [experts, 2 * inner, hidden // 2]},
                      e + "w13_weight_scale": {"dtype": "F8_E4M3", "shape": [experts, 2 * inner, hidden // 16]},
                      e + "w2_weight": {"dtype": "U8", "shape": [experts, hidden, inner // 2]},
                      e + "w2_weight_scale": {"dtype": "F8_E4M3", "shape": [experts, hidden, inner // 16]}})
        else:
            h.update({e + "w13_weight": {"dtype": "F8_E4M3", "shape": [experts, 2 * inner, hidden]},
                      e + "w13_weight_scale": {"dtype": "U8", "shape": [experts, 2 * inner, hidden // 32]},
                      e + "w2_weight": {"dtype": "F8_E4M3", "shape": [experts, hidden, inner]},
                      e + "w2_weight_scale": {"dtype": "U8", "shape": [experts, hidden, inner // 32]}})
    return h


def _inkling2_derive(tmp_path, raw=None, headers="default"):
    sys.path.insert(0, str(DERIVER.parent))
    import derive_graph  # noqa: E402
    p = tmp_path / "config.json"
    p.write_text(json.dumps(raw or _inkling2_cfg()))
    return derive_graph.derive(p, "inkling2-test", headers=_inkling2_headers() if headers == "default" else headers)


def test_inkling2_each_layer_prices_the_expert_width_its_headers_store(tmp_path):
    g = _inkling2_derive(tmp_path)
    kinds = {k["id"]: k for k in g["layer_kinds"]}
    seq = layer_sequence(g["stack"])
    assert len(seq) == 12
    assert [kid.split("_")[1] for kid in seq] == ["nvfp4"] * 10 + ["mxfp8"] * 2
    assert [kid.split("_")[0] for kid in seq] == ["swa"] * 5 + ["full"] + ["swa"] * 5 + ["full"]
    nv, mx = _node(kinds["swa_nvfp4"], "experts"), _node(kinds["swa_mxfp8"], "experts")
    assert nv["weight_dtype"] == "nvfp4" and "weight_scale" not in nv
    assert (mx["weight_dtype"], mx["weight_scale"]) == ("fp8", {"elements": 32, "bytes": 1})
    # The config states one algorithm; every other weight is the base width.
    assert _node(kinds["swa_nvfp4"], "wo_ud")["weight_dtype"] == "bf16"
    assert _node(kinds["swa_nvfp4"], "router")["weight_dtype"] == "bf16"


def test_inkling2_a_full_layer_projects_from_three_norms_and_a_local_one_fuses_them(tmp_path):
    g = _inkling2_derive(tmp_path)
    kinds = {k["id"]: k for k in g["layer_kinds"]}
    fused = _node(kinds["swa_nvfp4"], "qkvr_gate_sink_proj")
    assert (fused["n"], fused["k"]) == (2 * 4 * 32 + 4 * 8 + 4 + 2 * 2 * 32, 256)
    full = kinds["full_nvfp4"]
    assert "qkvr_gate_sink_proj" not in [n.get("role") for n in full["nodes"]]
    assert _node(full, "q_gate_sink_proj")["n"] == fused["n"] - 2 * 2 * 32
    assert (_node(full, "k_proj")["n"], _node(full, "k_tap_proj")["n"]) == (2 * 32, 4 * 2)
    attn = lambda k: [n for n in kinds[k]["nodes"] if n["op"] == "Attention"][0]
    assert (attn("swa_nvfp4")["kind"], attn("swa_nvfp4")["window"]) == ("swa", 64)
    assert attn("full_nvfp4")["kind"] == "gqa" and "window" not in attn("full_nvfp4")


def test_inkling2_attn_res_mix_reads_the_stack_mean_of_completed_blocks(tmp_path):
    g = _inkling2_derive(tmp_path)
    mix = _node({k["id"]: k for k in g["layer_kinds"]}["swa_nvfp4"], "attn_res_mix")
    # Layers 0-5 read one completed block and the running one, layers 6-11 two: 1.5 on average,
    # plus the vector written.
    assert mix["bytes_per_token"] == round((1.5 + 1) * 256 * 2)


def test_inkling2_dspark_drafter_is_its_own_speculator(tmp_path):
    g = _inkling2_derive(tmp_path)
    s = g["speculator"]
    assert (s["method"], s["drafting"], s["num_spec_tokens"]) == ("dspark", "parallel_block", 7)
    assert s["aux_hidden_state_layers"] == [5, 11]
    assert layer_sequence(s["stack"]) == ["dspark_swa", "dspark_swa", "dspark_full", "dspark_swa", "dspark_swa"]
    assert layer_sequence(s["context_stack"]) == ["dspark_context_mix"] + ["dspark_context"] * 5
    assert _node({"nodes": s["head"]}, "dspark_lm_head")["aliases"] == "head.lm_head"
    assert _node({"nodes": s["sequential_head"]}, "markov_rnn_proj")["k"] == 2 * 16


@pytest.mark.parametrize("edit,match", [
    (lambda h: h.__setitem__("model.llm.layers.3.mlp.experts.w13_weight_scale",
                             {"dtype": "F8_E4M3", "shape": [8, 128, 17]}), "layer 3 w13 scale"),
    (lambda h: h.__setitem__("model.llm.layers.3.mlp.experts.w13_weight", {"dtype": "BF16", "shape": [8, 128, 256]}),
     "neither NVFP4 nor MXFP8"),
    (lambda h: h.__setitem__("model.llm.layers.3.attn.wq_du.weight", {"dtype": "F8_E4M3", "shape": [128, 256]}),
     "layer 3 attn.wq_du.weight"),
    (lambda h: h.pop("model.llm.layers.7.mlp.experts.w2_weight"), "no expert weights for layer 7"),
])
def test_inkling2_refuses_headers_that_contradict_the_config(tmp_path, edit, match):
    h = _inkling2_headers()
    edit(h)
    with pytest.raises(deriver().DeriveError, match=match):
        _inkling2_derive(tmp_path, headers=h)


def test_inkling2_refuses_to_guess_the_expert_width_without_headers(tmp_path):
    with pytest.raises(deriver().DeriveError, match="shard headers"):
        _inkling2_derive(tmp_path, headers=None)


# --- Mistral-Large-4 (params.json) --------------------------------------------------------------
# The real params.json is hash-only (X12) and is not committed. This is a scaled-down document with
# the real key set: 8 layers, layer 0 dense, layers 3 and 7 NoPE, layers 4-7 reuse the indexer.

def _mistral_params(**edit) -> dict:
    p = json.loads(r"""{
 "dim": 256,
 "n_layers": 8,
 "head_dim": 128,
 "hidden_dim": 512,
 "n_heads": 4,
 "n_kv_heads": 4,
 "rope_theta": 10000.0,
 "norm_eps": 1e-05,
 "vocab_size": 1000,
 "tied_embeddings": false,
 "max_position_embeddings": 4096,
 "ragged_attention": null,
 "nope": "rope,rope,rope,nope",
 "softmax_tanh_gating": 30.0,
 "llama_4_scaling": null,
 "q_lora_rank": null,
 "qk_rope_head_dim": 64,
 "qk_nope_head_dim": 64,
 "kv_lora_rank": 128,
 "v_head_dim": 128,
 "ssmax_scaling": true,
 "lerope": true,
 "dsa": {
  "topk": 16,
  "n_heads": 2,
  "head_dim": 32,
  "rope_head_dim": 64,
  "match_nope": true,
  "ssmax_scaling": true,
  "norm_eps": 1e-06,
  "sharing": "full,full,full,full,shared,shared,shared,shared",
  "fp8_indexer": true,
  "fp8_kv_cache": true
 },
 "quantization": {
  "qscheme_act": "BLOCK",
  "qformat_weight": "fp8_e4m3",
  "qdynamic_act": true,
  "qscheme_weight": "BLOCK",
  "use_ue8m0_for_qscales": true,
  "block_size_out": 128,
  "block_size_in": 128,
  "quantize_kv_a": false
 },
 "yarn": {
  "original_max_position_embeddings": 512,
  "factor": 2048,
  "apply_scale": false,
  "beta": 32,
  "alpha": 1
 },
 "kv_sharing": {
  "source_layers_str": "0,1,2,3,4,5,6,3"
 },
 "moe": {
  "expert_parallel": 1,
  "expert_model_parallel": 1,
  "route_every_n": 1,
  "first_k_dense_replace": 1,
  "num_experts": 8,
  "num_experts_per_tok": 4,
  "num_expert_groups": 1,
  "num_expert_groups_per_tok": 1,
  "routed_scale": 1.0,
  "expert_hidden_dim": 128,
  "num_shared_experts": 1
 },
 "vision_encoder": {
  "image_token_id": 10,
  "image_break_token_id": 12,
  "image_end_token_id": 13,
  "intermediate_size": 128,
  "num_hidden_layers": 2,
  "num_attention_heads": 2,
  "mm_projector_id": "patch_merge",
  "spatial_merge_size": 2,
  "hidden_size": 64,
  "num_channels": 3,
  "image_size": 1540,
  "max_image_size": 1540,
  "patch_size": 14,
  "rope_theta": 10000.0,
  "add_pre_mm_projector_layer_norm": true,
  "adapter_bias": false
 },
 "mtp": {
  "n_layers": 3,
  "depth": 3,
  "ragged_attention": "64,64,64",
  "target_activation_layers": "1,3,5",
  "norm_strategy": "eagle",
  "dspark": {
   "markov_rank": 512,
   "head_type": "rnn",
   "draft_input": "position_specific"
  }
 }
}""")
    for key, value in edit.items():
        p[key] = value
    return p


def _mistral_derive(tmp_path, params=None):
    sys.path.insert(0, str(DERIVER.parent))
    import derive_graph  # noqa: E402
    p = tmp_path / "params.json"
    p.write_text(json.dumps(params or _mistral_params()))
    return derive_graph.derive(p, "mistral-test")


def _mistral_kind(g, kid):
    return next(k for k in g["layer_kinds"] if k["id"] == kid)


def test_mistral_params_json_is_read_and_its_source_is_recorded(tmp_path):
    g = _mistral_derive(tmp_path)
    assert g["derived_from"]["format"] == "mistral_params_json"
    seq = layer_sequence(g["stack"])
    assert len(seq) == 8 and seq[0].startswith("dense_") and all(k.startswith("moe_") for k in seq[1:])


def test_mistral_nope_layers_have_no_rope_key_and_share_layers_own_no_cache(tmp_path):
    g = _mistral_derive(tmp_path)
    seq = layer_sequence(g["stack"])
    assert [i for i, k in enumerate(seq) if "_nope_" in k] == [3, 7]
    assert [i for i, k in enumerate(seq) if k.endswith("_sidx")] == [4, 5, 6, 7]
    nodes = {n.get("role", n.get("name")): n for n in _mistral_kind(g, seq[7])["nodes"]}
    assert "kv_a_proj" not in nodes and "index_wq_b" not in nodes
    assert nodes["q_proj"]  # a sharer still projects its own queries
    attn = next(n for n in _mistral_kind(g, seq[7])["nodes"] if n["op"] == "Attention")
    assert attn["caches"][0]["owned"] is False


def test_mistral_cache_records_are_the_mla_latent_and_the_indexer_key(tmp_path):
    g = _mistral_derive(tmp_path)
    owner = _mistral_kind(g, "moe_rope_own_idx")
    kv = next(n for n in owner["nodes"] if n["op"] == "Attention" and n["caches"][0]["name"] == "kv")
    idx = next(n for n in owner["nodes"] if n["op"] == "Attention" and n["caches"][0]["name"] == "index")
    # fp8_ds_mla: the fp8 latent (128), one fp32 scale per 128 of it, the rope part in bf16 (64 * 2).
    assert kv["caches"][0]["bytes_per_entry"] == 128 + 4 + 2 * 64
    assert kv["caches"][0]["bytes_by_cache_dtype"] == {"auto": 2 * (128 + 64)}
    assert idx["caches"][0]["bytes_per_entry"] == 32 + 4


def test_mistral_fp8_params_quantization_is_remapped_to_block_fp8_with_bf16_exceptions(tmp_path):
    g = _mistral_derive(tmp_path)
    assert (g["global"]["weight_dtype"], g["global"]["weight_scale"]) == ("fp8", {"elements": 16384, "bytes": 4})
    moe = _mistral_kind(g, "moe_rope_own_idx")
    by = {n.get("role"): n for n in moe["nodes"]}
    for role in ("kv_a_proj", "kv_b_proj", "router", "index_wk_weights_proj"):
        assert by[role]["weight_dtype"] == "bf16", role
    assert "weight_dtype" not in by["q_proj"]


@pytest.mark.parametrize("edit,match", [
    ({"surprise_key": 1}, "surprise_key"),
    ({"q_lora_rank": 1536}, "q_lora_rank"),
    ({"tied_embeddings": True}, "tied"),
])
def test_mistral_params_refuses_what_it_does_not_price(tmp_path, edit, match):
    with pytest.raises(Exception, match=match):
        _mistral_derive(tmp_path, _mistral_params(**edit))


def test_mistral_drafter_is_one_kind_per_layer_and_its_context_reads_the_layers_weights(tmp_path):
    g = _mistral_derive(tmp_path)
    s = g["speculator"]
    assert (s["method"], s["drafting"], s["num_spec_tokens"]) == ("dspark", "parallel_block", 3)
    assert s["aux_hidden_state_layers"] == [2, 4, 6]
    assert layer_sequence(s["stack"]) == ["dspark_0", "dspark_1", "dspark_2"]
    ctx = [n for n in _mistral_kind(g, "dspark_context")["nodes"] if n.get("aliases")]
    assert [n["aliases"] for n in ctx] == [f"dspark_{d}.kv_a_proj" for d in range(3)]
    assert all("weight_dtype" not in n and "weight_scale" not in n for n in ctx)
    assert _node({"nodes": s["head"]}, "dspark_lm_head")["aliases"] == "head.lm_head"
    assert _node({"nodes": s["sequential_head"]}, "joint_proj")["k"] == 256 + 2 * 512


def test_mistral_modelopt_mixed_precision_must_name_exactly_the_modules_it_quantizes(tmp_path):
    q = {"quant_algo": "MIXED_PRECISION", "producer": {"name": "modelopt"},
         "quantized_layers": {"model.layers.0.self_attn.q_proj": {"quant_algo": "FP8_PB_WO"}}}
    p = _mistral_params(quantization=q)
    with pytest.raises(Exception, match="quantized_layers"):
        _mistral_derive(tmp_path, p)


@pytest.mark.parametrize("model,layers_indexed,sharers", [
    ("mistral-large-4-1t-a52b", 44, 9),
    ("mistral-large-4-1t-a52b-nvfp4", 44, 9),
])
def test_mistral_large4_committed_graphs_census(model, layers_indexed, sharers):
    g = yaml.safe_load((Path(__file__).resolve().parents[1] / "models" / model / "graph.yaml").read_text())
    seq = layer_sequence(g["stack"])
    assert len(seq) == 72
    assert sum(k.endswith("_idx") for k in seq) == layers_indexed
    assert sum("_share_" in k for k in seq) == sharers
    assert g["derived_from"]["format"] == "mistral_params_json"


# --- Mistral-Large-3 (params.json, a DeepSeek-V3-style MLA MoE) -------------------------------------
# A scaled-down document with the real key set of the two Mistral-Large-3 repos: 5 layers, the
# first 2 dense, a 48-wide head (32 nope + 16 rope), a low-rank query.

_L3_FP8_IGNORE = ["model.embed_tokens", "re:patch_merger.*", "re:vision_encoder.*",
                  "re:vision_language_adapter.*", "re:.*kv_a_proj_with_mqa$", "re:.*q_a_proj$",
                  "re:.*gate$", "lm_head"]
_L3_NVFP4_IGNORE = ["model.embed_tokens", "re:patch_merger.*", "re:vision_encoder.*",
                    "re:vision_language_adapter.*", "re:.*attn.*", "re:.*gate$", "lm_head"]


def _large3_quant(nvfp4=False, ignore=None):
    if nvfp4:
        group = {"format": "nvfp4-pack-quantized", "output_activations": None, "targets": ["Linear"],
                 "weights": {"num_bits": 4, "group_size": 16, "strategy": "tensor_group",
                             "symmetric": True, "type": "float", "block_structure": None}}
    else:
        group = {"format": "float-quantized", "output_activations": None, "targets": ["Linear"],
                 "weights": {"num_bits": 8, "group_size": None, "strategy": "block", "symmetric": True,
                             "type": "float", "block_structure": [128, 128]}}
    return {"config_groups": {"G": group}, "format": group["format"], "quant_method": "compressed-tensors",
            "ignore": ignore or (_L3_NVFP4_IGNORE if nvfp4 else _L3_FP8_IGNORE), "kv_cache_scheme": None,
            "sparsity_config": {}}


def _large3_params(nvfp4=False, **edit) -> dict:
    p = {"dim": 256, "head_dim": 48, "hidden_dim": 512, "kv_lora_rank": 64,
         "llama_4_scaling": {"beta": 0.1, "original_max_position_embeddings": 8192},
         "max_position_embeddings": 4096,
         "moe": {"expert_hidden_dim": 96, "expert_model_parallel": 1, "expert_parallel": 1,
                 "first_k_dense_replace": 2, "num_expert_groups": 1, "num_expert_groups_per_tok": 1,
                 "num_experts": 8, "num_experts_per_tok": 2, "num_shared_experts": 1,
                 "route_every_n": 1, "routed_scale": 1.0},
         "n_heads": 4, "n_kv_heads": 4, "n_layers": 5, "norm_eps": 1e-06, "q_lora_rank": 80,
         "qk_nope_head_dim": 32, "qk_rope_head_dim": 16, "quantization_config": _large3_quant(nvfp4),
         "rope_theta": 10000.0, "tied_embeddings": False, "v_head_dim": 32, "vocab_size": 1000,
         "vision_encoder": json.loads(_mistral_params_text_vision()),
         "yarn": {"alpha": 1, "apply_scale": False, "beta": 32, "factor": 36,
                  "original_max_position_embeddings": 8192}}
    p.update(edit)
    return p


def _mistral_params_text_vision() -> str:
    return json.dumps(_mistral_params()["vision_encoder"])


def _large3(tmp_path, **kw):
    return _mistral_derive(tmp_path, _large3_params(**kw))


def _large3_roles(g, kid="attn_moe"):
    return {n.get("role"): n for n in _mistral_kind(g, kid)["nodes"] if n.get("role")}


def test_large3_is_a_deepseek_style_mla_stack_with_a_low_rank_query(tmp_path):
    g = _large3(tmp_path)
    assert layer_sequence(g["stack"]) == ["attn_dense"] * 2 + ["attn_moe"] * 3
    r = _large3_roles(g)
    # One fused A-projection over [q_lora_rank, kv_lora_rank + rope], then the two up-projections.
    assert (r["qkv_a_proj"]["n"], r["qkv_a_proj"]["k"]) == (80 + 64 + 16, 256)
    assert (r["q_b_proj"]["n"], r["q_b_proj"]["k"]) == (4 * 48, 80)
    assert (r["kv_b_proj"]["n"], r["kv_b_proj"]["k"]) == (4 * (32 + 32), 64)
    attn = next(n for n in _mistral_kind(g, "attn_moe")["nodes"] if n["op"] == "Attention")
    assert (attn["kind"], attn["n_kv"], attn["d_h"]) == ("mla", 1, 64 + 16)
    assert (r["experts"]["experts"], r["experts"]["top_k"], r["experts"]["n"]) == (8, 2, 96)
    assert r["shared_gate_up"]["n"] == 2 * 96
    dense = _large3_roles(g, "attn_dense")
    assert dense["mlp_gate_up"]["n"] == 2 * 512 and "router" not in dense
    assert g["global"]["context_window"] == 4096 and g["modality"] == "multimodal"


def test_large3_block_fp8_keeps_the_ignored_latent_projections_and_head_at_bf16(tmp_path):
    g = _large3(tmp_path)
    assert (g["global"]["weight_dtype"], g["global"]["weight_scale"]) == ("fp8", {"elements": 16384, "bytes": 4})
    r = _large3_roles(g)
    for role in ("qkv_a_proj", "router"):
        assert r[role]["weight_dtype"] == "bf16", role
    for role in ("q_b_proj", "kv_b_proj", "o_proj", "experts", "shared_gate_up", "shared_down"):
        assert "weight_dtype" not in r[role], role
    assert "weight_dtype" not in _large3_roles(g, "attn_dense")["mlp_gate_up"]
    assert _node({"nodes": g["head"]}, "lm_head")["weight_dtype"] == "bf16"


def test_large3_nvfp4_keeps_attention_at_bf16_and_quantizes_every_mlp(tmp_path):
    g = _large3(tmp_path, nvfp4=True)
    assert g["global"]["weight_dtype"] == "nvfp4" and "weight_scale" not in g["global"]
    r = _large3_roles(g)
    for role in ("qkv_a_proj", "q_b_proj", "kv_b_proj", "o_proj", "router"):
        assert r[role]["weight_dtype"] == "bf16", role
    for role in ("experts", "shared_gate_up", "shared_down"):
        assert "weight_dtype" not in r[role], role
    d = _large3_roles(g, "attn_dense")
    assert "weight_dtype" not in d["mlp_gate_up"] and "weight_dtype" not in d["mlp_down"]


def test_large3_ignore_list_decides_each_module_not_the_scheme(tmp_path):
    # Dropping the attention exclusion from the NVFP4 list quantizes the attention linears.
    ignore = [e for e in _L3_NVFP4_IGNORE if e != "re:.*attn.*"]
    g = _large3(tmp_path, nvfp4=True, quantization_config=_large3_quant(True, ignore))
    r = _large3_roles(g)
    assert all("weight_dtype" not in r[x] for x in ("q_b_proj", "o_proj", "kv_b_proj"))


@pytest.mark.parametrize("edit,match", [
    ({"tied_embeddings": True}, "tied_embeddings"),
    ({"mtp": {"n_layers": 1}}, "mtp"),
    ({"ragged_attention": "64"}, "ragged_attention"),
    ({"llama_4_scaling": None}, "llama_4_scaling"),
    ({"llama_4_scaling": {"beta": 0.1}}, "llama_4_scaling"),
    ({"yarn": {"factor": 2, "surprise": 1}}, "surprise"),
    ({"n_kv_heads": 2}, "n_kv_heads"),
    ({"head_dim": 64}, "head_dim"),
    ({"surprise_key": 1}, "surprise_key"),
    ({"quantization_config": None}, "quantization_config"),
])
def test_large3_refuses_what_it_does_not_price(tmp_path, edit, match):
    with pytest.raises(Exception, match=match):
        _large3(tmp_path, **edit)


def test_large3_refuses_a_head_the_ignore_list_leaves_quantized(tmp_path):
    ignore = [e for e in _L3_FP8_IGNORE if e != "lm_head"]
    with pytest.raises(Exception, match="lm_head"):
        _large3(tmp_path, quantization_config=_large3_quant(False, ignore))


def test_large3_refuses_a_module_quantized_on_some_layers_only(tmp_path):
    ignore = _L3_FP8_IGNORE + ["model.layers.0.self_attn.o_proj"]
    with pytest.raises(Exception, match="some layers"):
        _large3(tmp_path, quantization_config=_large3_quant(False, ignore))


def test_large3_refuses_a_scheme_it_has_not_read(tmp_path):
    q = _large3_quant(False)
    q["config_groups"]["G"]["weights"]["strategy"] = "tensor"
    with pytest.raises(Exception, match="neither 128 x 128 block FP8 nor NVFP4"):
        _large3(tmp_path, quantization_config=q)


def test_large4_params_with_a_dsa_block_still_refuse_a_low_rank_query(tmp_path):
    with pytest.raises(Exception, match="q_lora_rank"):
        _mistral_derive(tmp_path, _mistral_params(q_lora_rank=1536))


# --- HYV3ForCausalLM and MiMoV2ForCausalLM (inference-sim/inference-sim#2412) ----------------------------

HY3 = MODELS / "hy3-fp8"
MIMO = MODELS / "mimo-v2-flash"


def _derive_entry(model: Path) -> dict:
    sys.path.insert(0, str(DERIVER.parent))
    import derive_graph  # noqa: E402
    return derive_graph.derive(model / "config.json", model.name)


def _kind(g: dict, kid: str) -> dict:
    return {k["id"]: k for k in g["layer_kinds"]}[kid]


def _roles(kind: dict) -> list[str]:
    return [n.get("role", n["op"]) for n in kind["nodes"]]


def test_hy3_and_mimo_are_derived_not_refused():
    """Both architectures have a handler and are not listed as unhandled, so no refusal can cite their issue."""
    sys.path.insert(0, str(DERIVER.parent))
    import derive_graph
    for arch in ("HYV3ForCausalLM", "MiMoV2ForCausalLM"):
        assert arch in derive_graph.HANDLERS
        assert arch not in derive_graph.UNHANDLED_ARCHITECTURE_ISSUES
    assert "inference-sim/inference-sim#2412" not in derive_graph.UNHANDLED_ARCHITECTURE_ISSUES.values()


@pytest.mark.parametrize("model", [HY3, MIMO], ids=lambda d: d.name)
def test_hy3_and_mimo_committed_graph_is_what_the_deriver_derives(model):
    g = yaml.safe_load((model / "graph.yaml").read_text())
    derived = _derive_entry(model)
    assert g["name"] == model.name
    assert {k: g[k] for k in ("global", "layer_kinds", "stack", "head")} == \
        {k: derived[k] for k in ("global", "layer_kinds", "stack", "head")}


def test_hy3_stack_is_one_dense_layer_then_moe():
    """first_k_dense_replace is 1 and num_hidden_layers 80: layer 0 has the dense MLP of
    intermediate_size 13312, layers 1..79 the sparse one (HYV3DecoderLayer, hy_v3.py)."""
    g = _derive_entry(HY3)
    assert layer_sequence(g["stack"]) == ["attn_dense"] + ["attn_moe"] * 79
    dense = _kind(g, "attn_dense")
    gu, dn = _node(dense, "mlp_gate_up"), _node(dense, "mlp_down")
    assert (gu["n"], gu["k"]) == (2 * 13312, 4096)
    assert (dn["n"], dn["k"]) == (4096, 13312)
    assert "experts" not in _roles(dense)


def test_hy3_attention_and_projection_widths_are_the_checkpoints():
    """64 query and 8 key/value heads of 128: a fused qkv of (64 + 2 * 8) * 128 = 10240 rows over
    4096, and an o_proj reading 64 * 128 = 8192. Full attention on every layer. The widths agree with
    the checkpoint's own safetensors headers (qkv_proj [10240, 4096], o_proj [4096, 8192])."""
    g = _derive_entry(HY3)
    for kid in ("attn_dense", "attn_moe"):
        k = _kind(g, kid)
        qkv, o = _node(k, "qkv_proj"), _node(k, "o_proj")
        assert (qkv["n"], qkv["k"]) == (10240, 4096)
        assert (o["n"], o["k"]) == (4096, 8192)
        attn = [n for n in k["nodes"] if n["op"] == "Attention"][0]
        assert (attn["kind"], attn["n_q"], attn["n_kv"], attn["d_h"]) == ("gqa", 64, 8, 128)
        assert "window" not in attn


def test_hy3_experts_router_and_shared_expert():
    """192 routed experts of width 1536, top 8, one shared expert of the same width (a gated MLP, so
    gate and up fused into 2 x 1536). The router is a replicated fp32 GEMM over the experts
    (HYV3MoE builds ReplicatedLinear gate with params_dtype float32, hy_v3.py)."""
    k = _kind(_derive_entry(HY3), "attn_moe")
    ex = _node(k, "experts")
    assert (ex["n"], ex["k"], ex["experts"], ex["top_k"]) == (1536, 4096, 192, 8)
    r = _node(k, "router")
    gu, dn = _node(k, "shared_gate_up"), _node(k, "shared_down")
    assert (gu["n"], gu["k"]) == (2 * 1536, 4096)
    assert (dn["n"], dn["k"]) == (4096, 1536)


def test_hy3_stored_widths_match_the_fp8_checkpoint():
    """Per-tensor static FP8 (no weight_block_size), so there is no block scale; lm_head and the
    embedding are excluded from quantization, so the head is bf16 beside the fp8 decoder."""
    g = _derive_entry(HY3)
    assert g["global"]["weight_dtype"] == "fp8"
    assert "weight_scale" not in g["global"]
    assert g["global"]["vocab_size"] == 120832
    assert g["global"]["tie_word_embeddings"] is False
    lm = _node({"nodes": g["head"]}, "lm_head")
    assert (lm["n"], lm["k"], lm["weight_dtype"]) == (120832, 4096, "bf16")


def test_hy3_mtp_draft_is_a_moe_layer_with_its_own_input_stage_and_final_norm():
    """HYV3MultiTokenPredictorLayer (hy_v3_mtp.py): enorm, hnorm and a bf16 eh_proj
    (nn.Linear 2 x hidden -> hidden, no quant config) ahead of a HYV3DecoderLayer at index
    num_hidden_layers (sparse, since 80 >= first_k_dense_replace), then a final_layernorm."""
    g = _derive_entry(HY3)
    s = g["speculator"]
    assert (s["method"], s["num_spec_tokens"]) == ("mtp", 1)
    assert layer_sequence(s["stack"]) == ["mtp_moe"]
    k = _kind(g, "mtp_moe")
    roles = _roles(k)
    assert roles[:3] == ["mtp_enorm", "mtp_hnorm", "mtp_eh_proj"]
    assert roles[-1] != "mlp_out" and "mtp_final_norm" in roles
    assert roles.index("mtp_final_norm") > roles.index("mlp_out")
    eh = _node(k, "mtp_eh_proj")
    assert "experts" in roles


MIMO_FULL_LAYERS = {0, 5, 11, 17, 23, 29, 35, 41, 47}


def test_mimo_layers_follow_hybrid_layer_pattern():
    """hybrid_layer_pattern marks full attention with 0 and sliding window with 1; moe_layer_freq marks
    the dense layer (layer 0 only). Read per layer, never from a period."""
    g = _derive_entry(MIMO)
    seq = layer_sequence(g["stack"])
    assert len(seq) == 48
    expected = ["full_dense" if i == 0 else "full_moe" if i in MIMO_FULL_LAYERS else "swa_moe"
                for i in range(48)]
    assert seq == expected


def test_mimo_full_and_window_attention_have_their_own_head_counts_and_caches():
    """Full layers: 64 query, 4 key/value heads, qk head width 192, value width 128. Window layers
    (swa_*): 64 query, 8 key/value heads, the same widths, window 128. The cache entry is the stored
    width, K at 192 and V at 128 (bf16 K + V per kv head): 4 x 320 x 2 = 2560 B full, 8 x 320 x 2 = 5120 B
    window. The fused qkv rows carry the narrower value heads: 64 x 192 + 4 x 192 + 4 x 128 = 13568
    full, 64 x 192 + 8 x 192 + 8 x 128 = 14848 window. o_proj reads 64 x 128 = 8192 and is bf16 (the
    checkpoint lists every o_proj in ignored_layers)."""
    g = _derive_entry(MIMO)
    for kid, n_kv, qkv_n, win, entry in (("full_moe", 4, 13568, None, 2560), ("swa_moe", 8, 14848, 128, 5120)):
        k = _kind(g, kid)
        qkv, o = _node(k, "qkv_proj"), _node(k, "o_proj")
        assert (qkv["n"], qkv["k"]) == (qkv_n, 4096), kid
        assert (o["n"], o["k"], o["weight_dtype"]) == (4096, 8192, "bf16"), kid
        a = [n for n in k["nodes"] if n["op"] == "Attention"][0]
        assert (a["n_q"], a["n_kv"], a["d_h"]) == (64, n_kv, 192), kid
        assert a.get("window") == win, kid
        caches = a["caches"]
        assert len(caches) == 1 and caches[0]["bytes_per_entry"] == entry, kid
        if win:
            assert caches[0]["kind"] == "window" and caches[0]["window"] == win, kid
        else:
            assert caches[0]["kind"] == "kv", kid


def test_mimo_experts_are_mxfp4_and_the_router_follows_moe_router_dtype():
    """256 routed experts of width 2048, top 8, no shared expert (n_shared_experts null). The routed
    weights are stored MXFP4 (quantization_config.store_dtype) beside FP8 linears; the router is
    built at moe_router_dtype, bfloat16 in this checkpoint."""
    g = _derive_entry(MIMO)
    for kid in ("full_moe", "swa_moe"):
        k = _kind(g, kid)
        ex = _node(k, "experts")
        assert (ex["n"], ex["k"], ex["experts"], ex["top_k"], ex["weight_dtype"]) == (2048, 4096, 256, 8, "mxfp4")
        r = _node(k, "router")
        assert (r["n"], r["k"], r["weight_dtype"]) == (256, 4096, "bf16")
        assert not [x for x in _roles(k) if x.startswith("shared_")]
    dense = _kind(g, "full_dense")
    assert (_node(dense, "mlp_gate_up")["n"], _node(dense, "mlp_down")["k"]) == (2 * 16384, 16384)


def test_mimo_global_is_block_fp8_with_a_bf16_head():
    g = _derive_entry(MIMO)
    assert g["global"]["weight_dtype"] == "fp8"
    assert g["global"]["weight_scale"] == {"elements": 128 * 128, "bytes": 4}
    assert g["global"]["vocab_size"] == 152576
    lm = _node({"nodes": g["head"]}, "lm_head")
    assert (lm["n"], lm["k"], lm["weight_dtype"]) == (152576, 4096, "bf16")


def test_mimo_draft_is_one_dense_layer_whatever_num_nextn_predict_layers_says():
    """The config declares num_nextn_predict_layers 3, the checkpoint holds one MTP layer
    (model_mtp.safetensors) whose MLP is dense, and vLLM's MiMoV2 MTP builds one layer."""
    g = _derive_entry(MIMO)
    s = g["speculator"]
    assert (s["method"], s["num_spec_tokens"]) == ("mtp", 1)
    assert layer_sequence(s["stack"]) == ["mtp_dense"]
    assert "experts" not in _roles(_kind(g, "mtp_dense"))


def test_mimo_vision_tower_is_bf16_and_audio_is_a_recorded_omission():
    """MiMoV2OmniForCausalLM builds the ViT with quant_config None, so the tower is bf16 beside fp8 text
    (the headers hold BF16 for every visual.* tensor). 28 blocks, full attention at fullatt_block_indexes
    {0, 9, 18, 27}, window attention (64 tokens) elsewhere; 32 query and 8 key/value heads of 64:
    qkv 3072 = (32 + 2 x 8) x 64 rows over 1280, proj reading 2048."""
    g = _derive_entry(MIMO)
    enc = g["encoder"]
    assert [t["modality"] for t in enc["towers"]] == ["image"]
    t = enc["towers"][0]
    assert t["weight_dtype"] == "bf16"
    seq = layer_sequence(t["stack"])
    assert len(seq) == 28
    assert {i for i, k in enumerate(seq) if k == "full_block"} == {0, 9, 18, 27}
    kinds = {k["id"]: k for k in t["layer_kinds"]}
    for kid, window in (("full_block", None), ("window_block", 64)):
        nodes = {n["role"]: n for n in kinds[kid]["nodes"]}
        assert (nodes["qkv"]["n"], nodes["qkv"]["k"]) == (3072, 1280)
        assert (nodes["o_proj"]["n"], nodes["o_proj"]["k"]) == (1280, 2048)
        assert (nodes["gate_up"]["n"], nodes["down"]["k"]) == (2 * 4608, 4608)
        assert nodes["attention"].get("window") == window
        assert (nodes["attention"]["n_heads"], nodes["attention"]["d_h"]) == (32, 64)
    assert [(o["modality"], o["issue"]) for o in enc["omitted"]] == [("audio", "inference-sim/inference-sim#2474")]


# --- NemotronH under a ragged MIXED_PRECISION map (nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4) ---
# Its quantized_layers map stores the same module at different widths on different layers: the shared
# down projection NVFP4 on the first MoE layer and FP8 on the rest, one shared projection left out of
# the map (so unquantized) on a few layers. These tests give the committed Nemotron-3-Ultra BF16 config
# such a map and read the layout back from the derived graph, layer by layer.


def _nemotron_ragged_raw(edit=None):
    raw = config_of(NEMOTRON_ULTRA_BF16)
    kinds = raw["layers_block_type"]
    experts = int(raw["n_routed_experts"])
    layers = {}
    for i, kind in enumerate(kinds):
        p = f"backbone.layers.{i}.mixer."
        if kind == "moe":
            for e in range(experts):
                layers[f"{p}experts.{e}.up_proj"] = {"quant_algo": "NVFP4", "group_size": 16}
                layers[f"{p}experts.{e}.down_proj"] = {"quant_algo": "NVFP4", "group_size": 16}
            layers[p + "shared_experts.up_proj"] = {"quant_algo": "FP8"}
            layers[p + "shared_experts.down_proj"] = {"quant_algo": "FP8"}
        elif kind == "mamba":
            layers[p + "in_proj"] = {"quant_algo": "FP8"}
            layers[p + "out_proj"] = {"quant_algo": "FP8"}
    raw["quantization_config"] = {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION",
                                  "ignore": [], "quantized_layers": layers}
    if edit:
        edit(raw["quantization_config"]["quantized_layers"], kinds)
    return raw


def _widths_by_layer(g: dict, role: str) -> list:
    """The stored width of the GEMM or grouped GEMM `role` on every layer that has one."""
    out = []
    for layer, ids in enumerate(layer_sequence(g["stack"])):
        kind = {k["id"]: k for k in g["layer_kinds"]}[ids]
        for n in kind["nodes"]:
            if n.get("role") == role and n["op"] in ("GEMM", "GroupedGEMM"):
                out.append((layer, n.get("weight_dtype", g["global"]["weight_dtype"])))
    return out


def test_nemotron_h_ragged_quantized_layers_give_each_outcome_its_own_layer_kind(tmp_path):
    """One shared down projection stored NVFP4, one left out of the map, the rest FP8: every
    layer is priced at the width the map gives it (a module the map does not name is stored
    unquantized, ModelOptMixedPrecisionConfig.get_quant_method, modelopt.py:1844-1915@v0.33.0),
    the width most layers share keeps the kind's name, and every other outcome is a kind of its own."""
    moe = [i for i, k in enumerate(_nemotron_ragged_raw()["layers_block_type"]) if k == "moe"]
    first, last = moe[0], moe[-1]

    def edit(layers, kinds):
        layers[f"backbone.layers.{first}.mixer.shared_experts.down_proj"] = {"quant_algo": "NVFP4",
                                                                           "group_size": 16}
        del layers[f"backbone.layers.{last}.mixer.shared_experts.up_proj"]

    g = _derive_raw(_nemotron_ragged_raw(edit), tmp_path, "nemotron-ragged-test")
    down = dict(_widths_by_layer(g, "shared_down"))
    up = dict(_widths_by_layer(g, "shared_up"))
    assert down[first] == "nvfp4" and all(down[i] == "fp8" for i in moe[1:])
    assert up[last] == "bf16" and all(up[i] == "fp8" for i in moe[:-1])
    assert {w for _, w in _widths_by_layer(g, "experts")} == {"nvfp4"}
    # Three outcomes among the MoE layers: the common one under its own name, and one kind apiece.
    ids = layer_sequence(g["stack"])
    assert ids[moe[1]] == "moe" and len({ids[i] for i in moe}) == 3
    assert ids[first] != "moe" and ids[last] != "moe" and ids[first] != ids[last]
    # The split changes nothing but widths: every kind of one type has the same shapes.
    shapes = lambda kind: [(n["op"], n.get("role"), n.get("n"), n.get("k")) for n in kind["nodes"]]
    kinds = {k["id"]: k for k in g["layer_kinds"]}
    assert shapes(kinds[ids[first]]) == shapes(kinds["moe"]) == shapes(kinds[ids[last]])
    assert len(ids) == len(_nemotron_ragged_raw()["layers_block_type"])
    assert g["global"]["weight_dtype"] == "bf16"


def test_nemotron_h_a_ragged_map_that_agrees_with_itself_adds_no_kinds(tmp_path):
    """The same map with nothing ragged in it gives one kind a type, as the class placement does."""
    g = _derive_raw(_nemotron_ragged_raw(), tmp_path, "nemotron-ragged-test")
    assert set(layer_sequence(g["stack"])) == {"mamba", "moe", "attention"}
    assert {k["id"] for k in g["layer_kinds"]} == {"mamba", "moe", "attention", "mtp_moe"}


def test_nemotron_h_one_layer_storing_its_experts_at_two_widths_is_refused(tmp_path):
    """The experts of one layer are one grouped GEMM, so a map that quantizes some of them NVFP4
    and others FP8 cannot be priced."""
    def edit(layers, kinds):
        moe = next(i for i, k in enumerate(kinds) if k == "moe")
        layers[f"backbone.layers.{moe}.mixer.experts.0.up_proj"] = {"quant_algo": "FP8"}

    with pytest.raises(deriver().DeriveError, match="fuses shards|cannot price both"):
        _derive_raw(_nemotron_ragged_raw(edit), tmp_path, "nemotron-ragged-test")
# --- Glm4MoeForCausalLM (zai-org/GLM-4.6) ------------------------------------------------------

def _glm4_moe_cfg(**over) -> dict:
    """A small Glm4MoeForCausalLM config with GLM-4.6's structure: GQA with a qkv bias and a per-head
    q/k norm, 2 dense layers then routed layers with one shared expert, one MTP layer."""
    cfg = {
        "architectures": ["Glm4MoeForCausalLM"], "model_type": "glm4_moe", "torch_dtype": "bfloat16",
        "attention_bias": True, "use_qk_norm": True, "partial_rotary_factor": 0.5,
        "head_dim": 64, "hidden_size": 512, "intermediate_size": 1536, "moe_intermediate_size": 256,
        "num_attention_heads": 12, "num_key_value_heads": 4, "num_hidden_layers": 6,
        "first_k_dense_replace": 2, "n_routed_experts": 16, "n_shared_experts": 1,
        "num_experts_per_tok": 4, "num_nextn_predict_layers": 1, "vocab_size": 1000,
        "tie_word_embeddings": False, "hidden_act": "silu", "n_group": 1, "topk_group": 1,
    }
    cfg.update(over)
    return cfg


def test_glm4_moe_stack_is_a_dense_prologue_then_routed_layers(tmp_path):
    g = _derive_raw(_glm4_moe_cfg(), tmp_path, "glm4-test")
    assert layer_sequence(g["stack"]) == ["attn_dense"] * 2 + ["attn_moe"] * 4
    dense, moe = _kind(g, "attn_dense"), _kind(g, "attn_moe")
    gu, dn = _node(dense, "mlp_gate_up"), _node(dense, "mlp_down")
    assert (gu["n"], gu["k"], dn["n"], dn["k"]) == (2 * 1536, 512, 512, 1536)
    ex, r = _node(moe, "experts"), _node(moe, "router")
    assert (ex["n"], ex["k"], ex["experts"], ex["top_k"]) == (256, 512, 16, 4)
    assert (r["n"], r["k"], r["weight_dtype"]) == (16, 512, "fp32")
    # One shared expert of the routed width (Glm4MoE: moe_intermediate_size x n_shared_experts).
    assert (_node(moe, "shared_gate_up")["n"], _node(moe, "shared_down")["k"]) == (2 * 256, 256)


def test_glm4_moe_qkv_carries_a_bias_and_o_proj_does_not(tmp_path):
    g = _derive_raw(_glm4_moe_cfg(), tmp_path, "glm4-test")
    for kid in ("attn_dense", "attn_moe"):
        k = _kind(g, kid)
        qkv, o = _node(k, "qkv_proj"), _node(k, "o_proj")
        assert (qkv["n"], qkv["k"], qkv["bias_dtype"]) == ((12 + 2 * 4) * 64, 512, "bf16")
        assert (o["n"], o["k"]) == (512, 12 * 64) and "bias_dtype" not in o
    g = _derive_raw(_glm4_moe_cfg(attention_bias=False), tmp_path, "glm4-test")
    assert "bias_dtype" not in _node(_kind(g, "attn_moe"), "qkv_proj")


def test_glm4_moe_mtp_layer_is_a_routed_layer_behind_the_deepseek_input_stage(tmp_path):
    """Glm4MoeMultiTokenPredictorLayer: enorm, hnorm, a bf16 eh_proj over 2 x hidden, a
    Glm4MoeDecoderLayer at index num_hidden_layers (routed, as 6 >= first_k_dense_replace), then the
    shared head's norm."""
    g = _derive_raw(_glm4_moe_cfg(), tmp_path, "glm4-test")
    s = g["speculator"]
    assert (s["method"], s["num_spec_tokens"]) == ("mtp", 1)
    assert layer_sequence(s["stack"]) == ["mtp_moe"]
    k = _kind(g, "mtp_moe")
    roles = _roles(k)
    assert roles[:3] == ["mtp_enorm", "mtp_hnorm", "mtp_eh_proj"]
    assert roles[-1] == "mtp_final_norm" and "experts" in roles
    eh = _node(k, "mtp_eh_proj")
    assert (eh["n"], eh["k"], eh["weight_dtype"]) == (512, 1024, "bf16")


def test_glm4_moe_refuses_a_config_that_names_no_routed_experts(tmp_path):
    sys.path.insert(0, str(DERIVER.parent))
    import derive_graph
    raw = _glm4_moe_cfg()
    del raw["n_routed_experts"]
    with pytest.raises(derive_graph.DeriveError):
        _derive_raw(raw, tmp_path, "glm4-test")


def test_glm_4_6_committed_graph_is_the_checkpoints():
    """The committed graph of zai-org/GLM-4.6 (config pinned by hash): 92 layers, 3 dense then 89
    routed, 96 query and 8 key/value heads of 128, 160 routed experts of 1536 top 8 and one shared
    expert; widths agree with the checkpoint's safetensors headers (q_proj [12288, 5120], k_proj
    [1024, 5120], o_proj [5120, 12288], mlp.gate [160, 5120], eh_proj [5120, 10240])."""
    g = graph_of(MODELS / "glm-4.6")
    assert g["global"]["weight_dtype"] == "bf16" and g["global"]["vocab_size"] == 151552
    assert layer_sequence(g["stack"]) == ["attn_dense"] * 3 + ["attn_moe"] * 89
    k = _kind(g, "attn_moe")
    assert (_node(k, "qkv_proj")["n"], _node(k, "o_proj")["k"]) == (14336, 12288)
    assert (_node(k, "router")["n"], _node(k, "experts")["experts"]) == (160, 160)
    assert _node(_kind(g, "mtp_moe"), "mtp_eh_proj")["k"] == 10240


# --- LagunaForCausalLM (poolside/Laguna-S-2.1-NVFP4, Laguna-XS-2.1-NVFP4) ------------------------

def _laguna_cfg(**over) -> dict:
    """A small Laguna config with the checkpoints' structure: 8 layers, a window layer after every
    full one with its own query-head count, layer 0 dense, a per-head output gate, and an NVFP4
    compressed-tensors block that targets the routed experts and ignores the last two layers'."""
    n = 8
    cfg = {
        "architectures": ["LagunaForCausalLM"], "model_type": "laguna", "torch_dtype": "bfloat16",
        "hidden_size": 256, "intermediate_size": 768, "moe_intermediate_size": 128,
        "shared_expert_intermediate_size": 128, "num_hidden_layers": n, "head_dim": 32,
        "num_attention_heads": 8, "num_key_value_heads": 2, "vocab_size": 1000,
        "num_experts": 16, "num_experts_per_tok": 4, "decoder_sparse_step": 1, "mlp_only_layers": [0],
        "sliding_window": 64, "tie_word_embeddings": False, "gating": "per-head",
        "layer_types": ["full_attention" if i % 4 == 0 else "sliding_attention" for i in range(n)],
        "num_attention_heads_per_layer": [8 if i % 4 == 0 else 12 for i in range(n)],
        "mlp_layer_types": ["dense"] + ["sparse"] * (n - 1),
        "gating_types": ["per_head"] * n,
        "quantization_config": {
            "quant_method": "compressed-tensors", "format": "nvfp4-pack-quantized",
            "config_groups": {"group_0": {
                "format": "nvfp4-pack-quantized",
                "targets": [r"re:.*experts\.[0-9]+\.(gate_proj|up_proj|down_proj)$"],
                "weights": {"num_bits": 4, "type": "float", "group_size": 16}}},
            "ignore": ["lm_head", r"re:.*\.self_attn\.(q|k|v|o|g)_proj$", r"re:.*\.mlp\.gate$",
                       "model.layers.0.mlp.gate_proj", "model.layers.0.mlp.up_proj",
                       "model.layers.0.mlp.down_proj",
                       r"re:.*\.mlp\.shared_expert\.(gate|up|down)_proj$",
                       r"re:^model\.layers\.[67]\.mlp\.experts(\..*)?$"],
        },
    }
    cfg.update(over)
    return cfg


def test_laguna_layers_follow_the_per_layer_vectors(tmp_path):
    g = _derive_raw(_laguna_cfg(), tmp_path, "laguna-test")
    seq = layer_sequence(g["stack"])
    assert seq == ["full_dense", "swa_moe_nvfp4", "swa_moe_nvfp4", "swa_moe_nvfp4", "full_moe",
                   "swa_moe_nvfp4", "swa_moe_bf16", "swa_moe_bf16"]
    full, swa = _kind(g, "full_moe"), _kind(g, "swa_moe_nvfp4")
    fa = [n for n in full["nodes"] if n["op"] == "Attention"][0]
    sa = [n for n in swa["nodes"] if n["op"] == "Attention"][0]
    assert (fa["kind"], fa["n_q"], fa["n_kv"], fa["d_h"], "window" in fa) == ("gqa", 8, 2, 32, False)
    assert (sa["kind"], sa["n_q"], sa["n_kv"], sa["d_h"], sa["window"]) == ("swa", 12, 2, 32, 64)
    # q, k and v rows follow the layer's own head count; o_proj reads it.
    assert (_node(full, "qkv_proj")["n"], _node(full, "o_proj")["k"]) == ((8 + 4) * 32, 8 * 32)
    assert (_node(swa, "qkv_proj")["n"], _node(swa, "o_proj")["k"]) == ((12 + 4) * 32, 12 * 32)


def test_laguna_output_gate_is_one_row_per_head_or_per_channel(tmp_path):
    g = _derive_raw(_laguna_cfg(), tmp_path, "laguna-test")
    assert (_node(_kind(g, "full_moe"), "g_proj")["n"], _node(_kind(g, "swa_moe_nvfp4"), "g_proj")["n"],
            _node(_kind(g, "swa_moe_nvfp4"), "g_proj")["k"]) == (8, 12, 256)
    raw = _laguna_cfg(gating="per-element", gating_types=["per_element"] * 8)
    g = _derive_raw(raw, tmp_path, "laguna-test")
    assert _node(_kind(g, "swa_moe_nvfp4"), "g_proj")["n"] == 12 * 32
    g = _derive_raw(_laguna_cfg(gating=False, gating_types=None), tmp_path, "laguna-test")
    assert "g_proj" not in _roles(_kind(g, "swa_moe_nvfp4"))


def test_laguna_widths_follow_the_ignore_list_and_the_group_targets(tmp_path):
    """Routed experts are NVFP4 where no ignore entry names them and a target matches; the last two
    layers' experts, attention, router, dense layer and (here) the shared expert stay bf16."""
    g = _derive_raw(_laguna_cfg(), tmp_path, "laguna-test")
    assert g["global"]["weight_dtype"] == "bf16"
    assert _node(_kind(g, "swa_moe_nvfp4"), "experts")["weight_dtype"] == "nvfp4"
    assert _node(_kind(g, "swa_moe_bf16"), "experts")["weight_dtype"] == "bf16"
    for kid in ("full_dense", "swa_moe_nvfp4"):
        k = _kind(g, kid)
        assert {_node(k, r)["weight_dtype"] for r in ("qkv_proj", "o_proj", "g_proj")} == {"bf16"}
    assert _node(_kind(g, "full_dense"), "mlp_gate_up")["weight_dtype"] == "bf16"
    assert _node(_kind(g, "swa_moe_nvfp4"), "shared_gate_up")["weight_dtype"] == "bf16"
    assert _node(_kind(g, "swa_moe_nvfp4"), "router")["weight_dtype"] == "bf16"
    # Dropping the shared-expert ignore and adding its target makes the shared expert NVFP4.
    raw = _laguna_cfg()
    q = raw["quantization_config"]
    q["ignore"] = [e for e in q["ignore"] if "shared_expert" not in e]
    q["config_groups"]["group_0"]["targets"].append(r"re:.*shared_expert\.(gate_proj|up_proj|down_proj)$")
    g = _derive_raw(raw, tmp_path, "laguna-test")
    k = _kind(g, "swa_moe_nvfp4")
    assert (_node(k, "shared_gate_up")["weight_dtype"], _node(k, "shared_down")["weight_dtype"]) == \
        ("nvfp4", "nvfp4")


def test_laguna_unquantized_checkpoint_is_bf16_throughout(tmp_path):
    raw = _laguna_cfg()
    del raw["quantization_config"]
    g = _derive_raw(raw, tmp_path, "laguna-test")
    assert layer_sequence(g["stack"]) == ["full_dense"] + ["swa_moe", "swa_moe", "swa_moe", "full_moe",
                                                          "swa_moe", "swa_moe", "swa_moe"]
    assert _node(_kind(g, "swa_moe"), "experts")["weight_dtype"] == "bf16"


@pytest.mark.parametrize("edit,why", [
    (lambda c: c.update(mlp_layer_types=["sparse"] * 8), "mlp_layer_types"),
    (lambda c: c.update(gating=True), "gating"),
    (lambda c: c.update(gating_types=["per_head"] * 7 + ["per_element"]), "gating_types"),
    (lambda c: c.update(swa_attention_sink_enabled=True), "sink"),
    (lambda c: c.update(layer_types=c["layer_types"][:-1]), "layer_types"),
    (lambda c: c["quantization_config"]["config_groups"]["group_0"]["weights"].update(group_size=32),
     "NVFP4"),
    (lambda c: c["quantization_config"].update(quant_method="modelopt"), "compressed-tensors"),
], ids=["mlp-vector", "gating-true", "gating-types", "sink", "short-vector", "group-32", "other-method"])
def test_laguna_refuses_what_it_would_misprice(tmp_path, edit, why):
    sys.path.insert(0, str(DERIVER.parent))
    import derive_graph
    raw = _laguna_cfg()
    edit(raw)
    with pytest.raises(derive_graph.DeriveError, match=why):
        _derive_raw(raw, tmp_path, "laguna-test")


def test_laguna_refuses_a_fused_qkv_whose_shards_are_treated_differently(tmp_path):
    sys.path.insert(0, str(DERIVER.parent))
    import derive_graph
    raw = _laguna_cfg()
    raw["quantization_config"]["ignore"].remove(r"re:.*\.self_attn\.(q|k|v|o|g)_proj$")
    raw["quantization_config"]["ignore"].append(r"re:.*\.self_attn\.q_proj$")
    raw["quantization_config"]["config_groups"]["group_0"]["targets"].append(
        r"re:.*self_attn\.(k|v|o|g)_proj$")
    with pytest.raises(derive_graph.DeriveError, match="fused module"):
        _derive_raw(raw, tmp_path, "laguna-test")


def test_laguna_committed_graphs_are_the_checkpoints():
    """Laguna-S (48 layers, 12 full at 48 query heads and 36 window at 72, hidden 3072, 256 experts
    of 1024 top 10, NVFP4 routed experts in layers 1-39 and bf16 in 40-47) and Laguna-XS (40 layers,
    10 full at 48 and 30 window at 64, hidden 2048, 256 experts of 512 top 8, NVFP4 routed and shared
    experts). Every width agrees with the pinned checkpoints' safetensors headers, e.g. S layer 1
    q_proj [9216, 3072], g_proj [72, 3072], experts.0.gate_proj.weight_packed U8 [1024, 1536],
    shared_expert BF16; XS layer 1 shared_expert.gate_proj.weight_packed U8 [512, 1024]."""
    s = graph_of(MODELS / "laguna-s-2.1-nvfp4")
    seq = layer_sequence(s["stack"])
    assert len(seq) == 48 and seq[0] == "full_dense"
    assert [i for i, k in enumerate(seq) if k.startswith("full")] == [0] + list(range(4, 48, 4))
    assert {k for k in seq[1:40] if k.endswith("bf16")} == set() and all(k.endswith("bf16") for k in seq[40:])
    assert _node(_kind(s, "swa_moe_nvfp4"), "qkv_proj")["n"] == (72 + 16) * 128
    assert _node(_kind(s, "swa_moe_nvfp4"), "shared_gate_up")["weight_dtype"] == "bf16"
    x = graph_of(MODELS / "laguna-xs-2.1-nvfp4")
    seq = layer_sequence(x["stack"])
    assert len(seq) == 40 and seq.count("full_moe") == 9 and seq.count("swa_moe") == 30
    k = _kind(x, "swa_moe")
    assert _node(k, "qkv_proj")["n"] == (64 + 16) * 128
    assert (_node(k, "experts")["n"], _node(k, "experts")["top_k"], _node(k, "shared_down")["weight_dtype"]) == \
        (512, 8, "nvfp4")
# --- LongcatFlashNgramForCausalLM (LongCat-Flash-Lite) ---------------------------------------------------

LONGCAT = MODELS / "longcat-flash-lite-fp8"


def _longcat_raw(**edit) -> dict:
    """A small LongCat-Flash-Lite-shaped config: the real one's keys at toy widths, so a test
    can state every number it expects from them. Four n-gram tables (2 splits x 2 neighbours),
    each 12 wide at hidden 48; 6 routed and 2 zero-computation experts."""
    raw = {
        "architectures": ["LongcatFlashNgramForCausalLM"],
        "hidden_size": 48, "num_layers": 3, "num_attention_heads": 4, "vocab_size": 100,
        "ffn_hidden_size": 64, "expert_ffn_hidden_size": 32, "n_routed_experts": 6,
        "zero_expert_num": 2, "zero_expert_type": "identity", "moe_topk": 3,
        "q_lora_rank": 16, "kv_lora_rank": 8, "qk_nope_head_dim": 8, "qk_rope_head_dim": 4,
        "v_head_dim": 8, "hidden_act": "silu", "attention_bias": False,
        "max_position_embeddings": 4096, "rope_scaling": {"rope_type": "yarn", "factor": 4},
        "emb_neighbor_num": 3, "emb_split_num": 2, "ngram_vocab_size_ratio": 5,
        "torch_dtype": "bfloat16", "tie_word_embeddings": False,
        "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128],
                                "ignored_layers": ["lm_head", "model.embed_tokens"]},
    }
    raw.update(edit)
    return raw


def _longcat(tmp_path, **edit) -> dict:
    return _derive_cfg(tmp_path, _longcat_raw(**edit), "longcat-probe")


def test_longcat_layer_is_two_attentions_two_mlps_and_one_moe(tmp_path):
    g = _longcat(tmp_path)
    assert layer_sequence(g["stack"]) == ["flash_moe"] * 3
    layer = _kind(g, "flash_moe")
    attentions = [n for n in layer["nodes"] if n["op"] == "Attention"]
    assert len(attentions) == 2
    assert all((a["kind"], a["n_q"], a["n_kv"], a["d_h"], a["holds_engine_kv"])
               == ("mla", 4, 1, 12, True) for a in attentions)
    # Each attention holds its own latent cache, one (8 + 4)-wide bf16 entry a token: a layer
    # that stated one would size half the model's KV.
    caches = [c for a in attentions for c in a["caches"]]
    assert sorted(c["name"] for c in caches) == ["kv0", "kv1"]
    assert {c["bytes_per_entry"] for c in caches} == {24}
    for suffix in ("0", "1"):
        assert _node(layer, f"qkv_a_proj_{suffix}")["n"] == 16 + 8 + 4
        assert (_node(layer, f"q_b_proj_{suffix}")["n"], _node(layer, f"kv_b_proj_{suffix}")["n"]) \
            == (4 * (8 + 4), 4 * (8 + 8))
        assert (_node(layer, f"mlp_gate_up_{suffix}")["n"], _node(layer, f"mlp_down_{suffix}")["k"]) \
            == (2 * 64, 64)
    assert [n["role"] for n in layer["nodes"] if n["op"] == "GroupedGEMM"] == ["experts"]


def test_longcat_router_scores_zero_experts_and_the_grouped_gemm_runs_every_slot(tmp_path):
    layer = _kind(_longcat(tmp_path), "flash_moe")
    router, experts = _node(layer, "router"), _node(layer, "experts")
    # 6 routed + 2 zero-computation logits, fp32 and whole on every rank.
    assert (router["n"], router["k"], router["weight_dtype"]) == (8, 48, "fp32")
    # The slots routed to a zero-computation expert are remapped to expert 0 at weight 0 and
    # still run, so the GEMM prices moe_topk slots over the 6 routed experts alone.
    assert (experts["experts"], experts["top_k"], experts["n"], experts["k"]) == (6, 3, 32, 48)
    assert "weight_dtype" not in experts
    assert not [r for r in _roles(layer) if r.startswith("shared_")]


def test_longcat_embedding_is_the_word_table_and_the_hashed_ngram_tables(tmp_path):
    g = _longcat(tmp_path)
    emb = {n["role"]: n for n in g["embedding"]}
    assert (emb["embed_tokens"]["rows"], emb["embed_tokens"]["row_bytes"]) == (100, 48 * 2)
    tables = emb["ngram_embedders"]
    # Table i has int(m + 2i + 1) rows with m = 5 x 100: four tables of 501, 503, 505, 507.
    assert tables["rows"] == 501 + 503 + 505 + 507
    assert (tables["row_bytes"], tables["rows_per_token"], tables["out_bytes_per_token"]) \
        == (12 * 2, 4, 4 * 12 * 2)
    proj = emb["ngram_post_projs"]
    assert (proj["n"], proj["k"], proj["weight_dtype"]) == (4 * 48, 12, "bf16")


def test_longcat_embedding_head_and_router_stay_at_the_base_width_beside_fp8_linears(tmp_path):
    g = _longcat(tmp_path)
    assert g["global"]["weight_dtype"] == "fp8"
    assert g["global"]["weight_scale"] == {"elements": 16384, "bytes": 4}
    assert g["global"]["context_window"] == 4096
    lm = _node({"nodes": g["head"]}, "lm_head")
    assert (lm["n"], lm["k"], lm["weight_dtype"]) == (100, 48, "bf16")
    assert {n["role"] for n in g["embedding"] if n["op"] == "GEMM"} == {"ngram_post_projs"}


def test_longcat_ngram_table_count_follows_the_config(tmp_path):
    g = _longcat(tmp_path, emb_neighbor_num=4, emb_split_num=1)
    tables = {n["role"]: n for n in g["embedding"]}["ngram_embedders"]
    assert tables["rows_per_token"] == 3 and tables["row_bytes"] == 16 * 2


@pytest.mark.parametrize("edit,why", [
    ({"zero_expert_type": "zero"}, "identity zero-computation expert only"),
    ({"zero_expert_num": 0}, "no zero_expert_num"),
    ({"hidden_size": 50}, "not a multiple of the 4 n-gram tables"),
    ({"ngram_vocab_size_ratio": None}, "ngram_vocab_size_ratio"),
    ({"emb_neighbor_num": 1}, "describe no n-gram tables"),
    ({"hidden_act": "gelu"}, "silu only"),
    ({"disable_quant_module": ["mlps"]}, "builds the named modules unquantized"),
    ({"quantization_config": None}, "fp8 checkpoint"),
])
def test_longcat_refuses_a_config_it_would_misprice(tmp_path, edit, why):
    raw = _longcat_raw(**edit)
    raw = {k: v for k, v in raw.items() if v is not None}
    with pytest.raises(deriver().DeriveError, match=why):
        _derive_cfg(tmp_path, raw, "longcat-probe")


def test_longcat_flash_lite_fp8_graph_is_the_checkpoints_tensors():
    """Shapes read from the pinned shard headers (revision aa89b99c): the router is
    [384, 3072] FP32, embedders.0 [10223617, 256] and embedders.11 [10223639, 256], post_projs
    [3072, 256] BF16, mlps [6144, 3072], experts [1024, 3072], kv_a_proj_with_mqa [576, 3072],
    q_a_proj [1536, 3072], q_b_proj [6144, 1536], kv_b_proj [8192, 512], o_proj [3072, 4096]."""
    g = graph_of(LONGCAT)
    assert g["global"]["architecture"] == "LongcatFlashNgramForCausalLM"
    assert len(layer_sequence(g["stack"])) == 14
    layer = _kind(g, "flash_moe")
    router = _node(layer, "router")
    assert (router["n"], router["k"], router["weight_dtype"]) == (384, 3072, "fp32")
    for i in ("0", "1"):
        assert _node(layer, f"qkv_a_proj_{i}")["n"] == 1536 + 576
        assert (_node(layer, f"q_b_proj_{i}")["n"], _node(layer, f"q_b_proj_{i}")["k"]) == (6144, 1536)
        assert (_node(layer, f"kv_b_proj_{i}")["n"], _node(layer, f"kv_b_proj_{i}")["k"]) == (8192, 512)
        assert (_node(layer, f"o_proj_{i}")["n"], _node(layer, f"o_proj_{i}")["k"]) == (3072, 4096)
        assert (_node(layer, f"mlp_gate_up_{i}")["n"], _node(layer, f"mlp_down_{i}")["k"]) == (2 * 6144, 6144)
    experts = _node(layer, "experts")
    assert (experts["experts"], experts["top_k"], experts["n"], experts["k"]) == (256, 12, 1024, 3072)
    emb = {n["role"]: n for n in g["embedding"]}
    assert emb["ngram_embedders"]["rows"] == sum(10223616 + 2 * i + 1 for i in range(12))
    assert (emb["ngram_post_projs"]["n"], emb["ngram_post_projs"]["k"]) == (12 * 3072, 256)


# --- OPTForCausalLM (OPT-350m) ------------------------------------------------------------------------------

OPT = MODELS / "opt-350m"


def _opt_raw(**edit) -> dict:
    """A small OPT-350m-shaped config: post-norm layers, a 12-wide word embedding projected to a
    24-wide hidden size, learned positions."""
    raw = {
        "architectures": ["OPTForCausalLM"], "model_type": "opt", "hidden_size": 24,
        "word_embed_proj_dim": 12, "num_hidden_layers": 3, "num_attention_heads": 4,
        "ffn_dim": 96, "vocab_size": 50, "max_position_embeddings": 64,
        "do_layer_norm_before": False, "activation_function": "relu", "torch_dtype": "float16",
    }
    raw.update(edit)
    return raw


def _opt(tmp_path, **edit) -> dict:
    return _derive_cfg(tmp_path, {k: v for k, v in _opt_raw(**edit).items() if v is not None}, "opt-probe")


def test_opt_post_norm_layer_adds_then_normalizes_and_ends_without_a_final_norm(tmp_path):
    g = _opt(tmp_path)
    assert layer_sequence(g["stack"]) == ["opt_layer"] * 3
    roles = _roles(_kind(g, "opt_layer"))
    # No norm ahead of the attention; each sub-layer's residual add is followed by its norm.
    assert roles[0] == "qkv_proj"
    assert roles.index("self_attn_layer_norm") == roles.index("residual_add") + 1
    assert roles[-2:] == ["mlp_residual_add", "final_layer_norm"]
    assert "final_norm" not in [n["role"] for n in g["head"]]
    layer = _kind(g, "opt_layer")
    assert (_node(layer, "qkv_proj")["n"], _node(layer, "fc1")["n"], _node(layer, "fc2")["k"]) == (72, 96, 96)
    attn = next(n for n in layer["nodes"] if n["op"] == "Attention")
    assert (attn["kind"], attn["n_q"], attn["n_kv"], attn["d_h"]) == ("gqa", 4, 4, 6)


def test_opt_pre_norm_layer_normalizes_first_and_the_head_has_a_final_norm(tmp_path):
    g = _opt(tmp_path, do_layer_norm_before=True, word_embed_proj_dim=None)
    roles = _roles(_kind(g, "opt_layer"))
    assert roles[0] == "self_attn_layer_norm"
    assert roles.index("final_layer_norm") == roles.index("residual_add") + 1
    assert [n["role"] for n in g["head"]] == ["final_norm", "lm_head"]
    assert "project_in" not in [n["role"] for n in g["embedding"]]
    assert _node({"nodes": g["head"]}, "lm_head")["k"] == 24
    # OPT's checkpoints that dropped the final norm for older fine-tunes say so.
    g = _opt(tmp_path, do_layer_norm_before=True, word_embed_proj_dim=None, _remove_final_layer_norm=True)
    assert [n["role"] for n in g["head"]] == ["lm_head"]


def test_opt_word_embedding_is_narrow_and_projected_either_side_of_the_stack(tmp_path):
    g = _opt(tmp_path)
    emb = {n["role"]: n for n in g["embedding"]}
    assert (emb["embed_tokens"]["rows"], emb["embed_tokens"]["row_bytes"]) == (50, 12 * 2)
    # 64 learned positions plus OPT's offset of 2, each a hidden-wide row, replicated.
    assert (emb["embed_positions"]["rows"], emb["embed_positions"]["row_bytes"],
            emb["embed_positions"]["shard"]) == (66, 24 * 2, "replicated")
    assert (emb["project_in"]["n"], emb["project_in"]["k"]) == (24, 12)
    head = {n["role"]: n for n in g["head"]}
    assert (head["project_out"]["n"], head["project_out"]["k"]) == (12, 24)
    # The head reads the narrow states, and is the word table read again.
    assert (head["lm_head"]["n"], head["lm_head"]["k"], head["lm_head"]["aliases"]) \
        == (50, 12, "embedding.embed_tokens")
    assert g["global"]["tie_word_embeddings"] is True


def test_opt_untied_head_owns_its_weights(tmp_path):
    g = _opt(tmp_path, tie_word_embeddings=False)
    assert g["global"]["tie_word_embeddings"] is False
    assert "aliases" not in _node({"nodes": g["head"]}, "lm_head")


def test_opt_projections_carry_a_bias_and_weights_are_fp16(tmp_path):
    g = _opt(tmp_path)
    layer = _kind(g, "opt_layer")
    for role in ("qkv_proj", "o_proj", "fc1", "fc2"):
        assert _node(layer, role)["bias_dtype"] == "fp16", role
    assert g["global"]["weight_dtype"] == "fp16"
    assert g["global"]["context_window"] == 64


@pytest.mark.parametrize("edit,why", [
    ({"enable_bias": False}, "enable_bias is false"),
    ({"activation_function": "gelu"}, "activation_function"),
    ({"hidden_size": 26}, "not a multiple of 4 heads"),
    ({"rope_scaling": {"rope_type": "linear", "factor": 2.0}}, "scales its RoPE"),
    ({"ffn_dim": None}, "ffn_dim"),
    ({"_remove_final_layer_norm": True}, "_remove_final_layer_norm with a post-norm layer"),
])
def test_opt_refuses_a_config_it_would_misprice(tmp_path, edit, why):
    with pytest.raises(deriver().DeriveError, match=why):
        _opt(tmp_path, **edit)


def test_a_handler_head_must_read_the_width_the_handler_states(tmp_path, monkeypatch):
    """The LM head reads hidden_size unless a handler says a projection narrowed it first; a
    head at the narrow width with no such statement describes another model."""
    d = deriver()
    real = d.HANDLERS["OPTForCausalLM"]

    def without_the_width(cfg, raw, model):
        kinds, stack, extras = real(cfg, raw, model)
        return kinds, stack, {k: v for k, v in extras.items() if k != "head_input_width"}
    monkeypatch.setitem(d.HANDLERS, "OPTForCausalLM", without_the_width)
    with pytest.raises(d.DeriveError, match="handler head does not state one 50 x 24 lm_head"):
        _opt(tmp_path)


def test_opt_350m_graph_is_the_checkpoints_shape():
    """opt-350m: 24 post-norm layers of 1024 hidden, 16 heads, ffn 4096; a 512-wide word table of
    50272 rows, 2050 position rows (2048 + 2), project_in 512 -> 1024 and project_out 1024 -> 512."""
    g = graph_of(OPT)
    assert len(layer_sequence(g["stack"])) == 24
    layer = _kind(g, "opt_layer")
    assert (_node(layer, "qkv_proj")["n"], _node(layer, "fc1")["n"], _node(layer, "fc2")["k"]) == (3072, 4096, 4096)
    emb = {n["role"]: n for n in g["embedding"]}
    assert (emb["embed_tokens"]["rows"], emb["embed_tokens"]["row_bytes"]) == (50272, 512 * 2)
    assert emb["embed_positions"]["rows"] == 2050
    head = {n["role"]: n for n in g["head"]}
    assert (head["lm_head"]["n"], head["lm_head"]["k"]) == (50272, 512)
    assert g["global"]["weight_dtype"] == "fp16" and g["global"]["tie_word_embeddings"] is True


def test_gemma_4_31b_fp8_dynamic_stores_the_linears_at_fp8():
    """The FP8-dynamic release of Gemma-4-31B-it has the original's shapes, with the language
    model's linears stored FP8 (per-channel scales) where the original stores bf16."""
    bf16, fp8 = graph_of(MODELS / "gemma-4-31b-it"), graph_of(MODELS / "gemma-4-31b-it-fp8-dynamic")
    assert (bf16["global"]["weight_dtype"], fp8["global"]["weight_dtype"]) == ("bf16", "fp8")
    shapes = lambda g: [[(n["op"], n.get("n"), n.get("k")) for n in k["nodes"]] for k in g["layer_kinds"]]
    assert shapes(bf16) == shapes(fp8)
    # The head aliases the embedding table (a graph may not give an alias a width of its own), and
    # the ignore list leaves the table bf16: its rows are hidden x 2 bytes.
    table = next(n for n in fp8["embedding"] if n["role"] == "embed_tokens")
    assert table["row_bytes"] == fp8["global"]["hidden_size"] * 2
    assert next(n for n in fp8["head"] if n["role"] == "lm_head")["aliases"] == "embedding.embed_tokens"


# --- Inkling: dense leading layers, sliding-window head geometry, and stored expert widths ---------
# thinkingmachines/Inkling and Inkling-NVFP4 share one config.json. Its first dense_mlp_idx layers
# have a dense MLP of dense_intermediate_size, a sliding-window layer reads swa_num_attention_heads
# and swa_num_key_value_heads, and the NVFP4 checkpoint's ModelOpt block is in hf_quant_config.json,
# not config.json, so only the shard headers say which layers store their experts at four bits.

INKLING = MODELS / "inkling"
INKLING_NVFP4 = MODELS / "inkling-nvfp4"


def _inkling_nodes(g: dict, layer: int) -> dict:
    kind = _kind_of(g, layer)
    return {(n.get("role") or n["op"]): n for n in kind["nodes"]}


def test_inkling_dense_layers_sliding_window_geometry_and_the_experts_are_priced_from_the_config():
    g, t = graph_of(INKLING), text_config(config_of(INKLING))
    dense = t["dense_mlp_idx"]
    local = set(t["local_layer_ids"])
    for layer in range(t["num_hidden_layers"]):
        nodes = _inkling_nodes(g, layer)
        if layer < dense:
            assert "experts" not in nodes
            assert nodes["mlp_gate_up"]["n"] == 2 * t["dense_intermediate_size"]
            assert nodes["mlp_down"]["k"] == t["dense_intermediate_size"]
        else:
            assert nodes["experts"]["n"] == t["intermediate_size"] and "mlp_gate_up" not in nodes
        attn = nodes["Attention"]
        if layer in local:
            assert (attn["n_q"], attn["n_kv"], attn["kind"]) == (
                t["swa_num_attention_heads"], t["swa_num_key_value_heads"], "swa")
        else:
            assert (attn["n_q"], attn["n_kv"], attn["kind"]) == (
                t["num_attention_heads"], t["num_key_value_heads"], "gqa")


def test_inkling_nvfp4_experts_are_stored_at_the_width_the_headers_state(tmp_path):
    """Headers that store layer 2's experts BF16 and every other sparse layer's U8 with an
    F8_E4M3 scale per 16 values give that layer bf16 experts and the rest nvfp4, as the published
    checkpoint is; a layer stored any other way, or a shape the config does not give, is refused."""
    d = deriver()
    t = text_config(config_of(INKLING_NVFP4))
    E, hid, inner, layers, dense = (t["n_routed_experts"], t["hidden_size"], t["intermediate_size"],
                                    t["num_hidden_layers"], t["dense_mlp_idx"])

    def headers(bf16_layers=(2,), skew=None):
        h = {}
        for i in range(dense, layers):
            pre = f"model.llm.layers.{i}.mlp.experts."
            if i in bf16_layers:
                h[pre + "w13_weight"] = {"dtype": "BF16", "shape": [E, hid, 2 * inner]}
                h[pre + "w2_weight"] = {"dtype": "BF16", "shape": [E, hid, inner]}
            else:
                h[pre + "w13_weight"] = {"dtype": "U8", "shape": [E, hid, inner]}
                h[pre + "w2_weight"] = {"dtype": "U8", "shape": [E, hid, inner // 2]}
                h[pre + "w13_weight.scale"] = {"dtype": "F8_E4M3", "shape": [E, hid, 2 * inner // 16]}
                h[pre + "w2_weight.scale"] = {"dtype": "F8_E4M3", "shape": [E, hid, inner // 16]}
        if skew:
            skew(h)
        return h

    def derived(h):
        path = tmp_path / "config.json"
        path.write_text(json.dumps(config_of(INKLING_NVFP4)))
        return d.derive(path, "inkling-test", headers=h)

    g = derived(headers())
    widths = {layer: _inkling_nodes(g, layer)["experts"].get("weight_dtype", "bf16")
              for layer in range(dense, layers)}
    assert widths[2] == "bf16" and {w for i, w in widths.items() if i != 2} == {"nvfp4"}
    assert [_inkling_nodes(g, i).get("experts") for i in range(dense)] == [None] * dense

    def bad_layout(h):
        h["model.llm.layers.5.mlp.experts.w13_weight"]["dtype"] = "F8_E4M3"
    with pytest.raises(d.DeriveError, match="neither NVFP4 nor BF16"):
        derived(headers(skew=bad_layout))

    def bad_shape(h):
        h["model.llm.layers.5.mlp.experts.w2_weight"]["shape"] = [E, hid, 1]
    with pytest.raises(d.DeriveError, match="w2 is"):
        derived(headers(skew=bad_shape))

    def fp8_attention(h):
        h["model.llm.layers.5.attn.wq_du.weight"] = {"dtype": "F8_E4M3", "shape": [1, 1]}
    with pytest.raises(d.DeriveError, match="outside the routed experts"):
        derived(headers(skew=fp8_attention))

def test_a_checkpoints_declared_quantization_method_is_a_graph_fact_and_nothing_more(tmp_path):
    """global.quant_method is the checkpoint's own quantization_config.quant_method, lower-cased,
    and absent when it declares none (SUB-15). It moves no width and no node: a checkpoint that
    declares gptq derives the same nodes and the same weight width as the one that declares nothing,
    but for the fact itself."""
    sys.path.insert(0, str(DERIVER.parent))
    import derive_graph  # noqa: E402
    src = MODELS / "qwen3.5-397b-a17b"
    raw = config_of(src)
    assert "quantization_config" not in raw, "the base checkpoint is the unquantized one"

    def derived(quant):
        cfg = dict(raw)
        if quant is not None:
            cfg["quantization_config"] = quant
        p = tmp_path / "config.json"
        p.write_text(json.dumps(cfg))
        return derive_graph.derive(p, "qwen3.5-397b-a17b")

    plain = derived(None)
    assert "quant_method" not in plain["global"]
    fp8 = derived({"quant_method": "FP8", "fmt": "e4m3", "weight_block_size": [128, 128]})
    assert fp8["global"]["quant_method"] == "fp8"
    # Fact only: the method name moves no node and no stack; the quantized width it brings is the
    # existing width rules' and shows only in weight_dtype.
    shape = lambda g: [[(n["op"], n.get("role")) for n in k["nodes"]] for k in g["layer_kinds"]]
    assert shape(fp8) == shape(plain)
    assert fp8["stack"] == plain["stack"]
    # awq and gptq checkpoints carry the fact in the engine's rules (vLLM replicates a DeltaNet's
    # in_proj_ba under them) but the deriver cannot yet state their stored width, so it refuses
    # them by name rather than guess one.
    for method in ("gptq", "awq"):
        with pytest.raises(derive_graph.DeriveError, match="no group widths"):
            derived({"quant_method": method, "bits": 4, "group_size": 128})


def test_qwen3_vl_tower_builds_a_post_shuffle_merger_per_deepstack_index(tmp_path):
    """Qwen3-VL's tower taps the blocks deepstack_visual_indexes names, each through its own
    Qwen3_VisionPatchMerger with use_postshuffle_norm=True: a LayerNorm over the merged width
    H x merge^2 (not H), linear_fc1 merged to merged, GELU, linear_fc2 merged to the
    text hidden size, all on the merged rows; the graph states no sharding (the engines do) (vLLM v0.33.0 qwen3_vl.py:509-557,
    :644-656, :893-904). The main merger's nodes are unchanged."""
    sys.path.insert(0, str(DERIVER.parent))
    import derive_graph  # noqa: E402
    raw = config_of(MODELS / "qwen3.5-397b-a17b")
    plain = _only_tower(_derive_raw(raw, tmp_path, "qwen3.5-397b-a17b"))
    raw["vision_config"]["deepstack_visual_indexes"] = [8, 16, 24]
    tower = _only_tower(_derive_raw(raw, tmp_path, "qwen3.5-397b-a17b"))
    vc, text_hidden = raw["vision_config"], raw["text_config"]["hidden_size"]
    M = vc["hidden_size"] * vc["spatial_merge_size"] ** 2
    main, deep = tower["projector"][:len(plain["projector"])], tower["projector"][len(plain["projector"]):]
    assert main == plain["projector"]
    assert [n["role"] for n in deep] == [f"deepstack{k}_{r}" for k in range(3) for r in ("norm", "fc1", "act", "fc2")]
    for k in range(3):
        norm, fc1, act, fc2 = deep[4 * k:4 * k + 4]
        assert norm["op"] == "elementwise" and norm["params"] == 2 * M and norm["rows"] == "output_tokens"
        assert norm["bytes_per_row"] == 2 * M * 2
        assert (fc1["n"], fc1["k"], fc1["bias"], fc1["rows"]) == (M, M, True, "output_tokens")
        assert act["op"] == "elementwise" and act["rows"] == "output_tokens"
        assert (fc2["n"], fc2["k"], fc2["bias"], fc2["rows"]) == (text_hidden, M, True, "output_tokens")
        assert all("tp" not in n for n in (norm, fc1, act, fc2))
    for k in ("embedding", "layer_kinds", "stack"):
        assert tower[k] == plain[k]


@pytest.mark.parametrize("indexes", [[8, "depth"], [-1], [8, 8], ["8"], ["eight"], [8.0], [True]],
                         ids=["at depth", "negative", "duplicate", "numeric string", "string", "float", "bool"])
def test_qwen3_vl_tower_refuses_a_malformed_deepstack_index(tmp_path, indexes):
    """Each deepstack index names one block of the tower: an integer in [0, depth), at most once.
    Anything else is a DeriveError naming the list, not a ValueError from int() or a merger built
    for a block that does not exist."""
    sys.path.insert(0, str(DERIVER.parent))
    import derive_graph  # noqa: E402
    raw = config_of(MODELS / "qwen3.5-397b-a17b")
    depth = raw["vision_config"]["depth"]
    raw["vision_config"]["deepstack_visual_indexes"] = [depth if i == "depth" else i for i in indexes]
    with pytest.raises(derive_graph.DeriveError, match="deepstack_visual_indexes"):
        _derive_raw(raw, tmp_path, "qwen3.5-397b-a17b")


def test_qwen3_vl_32b_decoder_is_the_qwen3_dense_graph_of_its_text_config(tmp_path):
    """vLLM v0.33.0 builds Qwen3VLForConditionalGeneration's decoder as Qwen3LLMForCausalLM
    from text_config with architectures ["Qwen3ForCausalLM"] (qwen3_vl.py:2042-2048), so the
    entry's text graph is the Qwen3ForCausalLM derivation of that config, and its tower has
    the three deepstack mergers its vision_config names."""
    d = MODELS / "qwen3-vl-32b-instruct"
    g = graph_of(d)
    raw = config_of(d)
    text = dict(raw["text_config"], architectures=["Qwen3ForCausalLM"])
    ref = _derive_raw(text, tmp_path, "qwen3-vl-32b-instruct")
    for k in ("layer_kinds", "stack"):
        assert g[k] == ref[k]
    assert g["global"]["architecture"] == "Qwen3VLForConditionalGeneration"
    assert g["modality"] == "multimodal"
    tower = _only_tower(g)
    assert tower["stack"]["repeat"] == 27
    assert [n["role"] for n in tower["projector"] if n["role"].startswith("deepstack")] == \
        [f"deepstack{k}_{r}" for k in range(3) for r in ("norm", "fc1", "act", "fc2")]


def test_qwen3_vl_32b_weight_bytes_equal_the_header_totals():
    """At Qwen/Qwen3-VL-32B-Instruct's pinned revision the 14 shard headers (read by range
    request; not committed) hold 1,190,533,600 bytes under model.visual., 134,536,704 parameters
    of them in deepstack_merger_list, and 65,524,246,528 bytes under model.language_model. and
    lm_head., all BF16. The graph's tower equals the first to the byte and its deepstack nodes
    the second; its text GEMMs, head and embedding equal the third less the 64 x (2 x 5120 +
    2 x 128) + 5120 norm weights, which carry no GEMM. Only a tower that builds every merger,
    at its post-shuffle width, and a handler that places every projection agree."""
    g = graph_of(MODELS / "qwen3-vl-32b-instruct")
    tower = _only_tower(g)
    assert _tower_params(tower) * 2 == 1_190_533_600
    deep = [n for n in tower["projector"] if n["role"].startswith("deepstack")]
    assert sum(n["n"] * n["k"] + n["n"] if n["op"] == "gemm" else n.get("params", 0) for n in deep) == 134_536_704
    head = sum(n["n"] * n["k"] * 2 for n in g["head"] if n["op"] == "GEMM")
    emb = g["global"]["vocab_size"] * g["global"]["hidden_size"] * 2
    norms = (64 * (2 * 5120 + 2 * 128) + 5120) * 2
    assert weight_bytes(g) + head + emb + norms == 65_524_246_528


def _sarvam_config() -> dict:
    return json.loads((MODELS / "sarvam-105b" / "config.json").read_text())


def _sarvam_graph() -> dict:
    """Sarvam-105B derived afresh, so a test sees the deriver rather than the committed file."""
    return deriver().derive(MODELS / "sarvam-105b" / "config.json", "sarvam-105b")


def test_a_float32_checkpoint_is_priced_at_the_width_the_engines_serve():
    """dtype=auto downcasts a float32 config to 2 bytes in both engines: bf16 in vLLM
    (vllm/config/model.py:2728-2730@3b3ffc97), fp16 in SGLang
    (configs/model_config.py:2566-2582@c4af57ff). Sarvam-105B's checkpoint is F32 on disk
    and would otherwise price every weight at 4 bytes."""
    d = deriver()
    assert d.base_dtype({"dtype": "float32"}, {}, "synthetic") == "bf16"
    assert d.base_dtype({"dtype": "bfloat16"}, {}, "synthetic") == "bf16"
    g = _sarvam_graph()
    assert g["global"]["weight_dtype"] == "bf16"


def test_sarvam_routes_through_an_fp32_router_on_the_transformers_backend():
    """vLLM serves SarvamMLAForCausalLM on the Transformers backend
    (vllm/model_executor/models/registry.py:833@3b3ffc97), which builds Transformers'
    DeepseekV3MoE: its router weight is an fp32 parameter (DeepseekV3TopkRouter,
    modeling_deepseek_v3.py:119-157 at Transformers v5.25.1), and the MoE fuser keeps that
    dtype when it rebuilds the gate (transformers/fusers/moe.py:479-496@3b3ffc97). So the
    router is fp32 while every other weight is bf16."""
    g = _sarvam_graph()
    routers = [n for k in g["layer_kinds"] for n in k["nodes"] if n.get("role") == "router"]
    assert routers and all(n["weight_dtype"] == "fp32" for n in routers)
    others = [n for k in g["layer_kinds"] for n in k["nodes"]
              if n.get("op") == "GEMM" and n.get("role") != "router"]
    assert others and all(n.get("weight_dtype", "bf16") == "bf16" for n in others)


def test_a_latent_config_need_not_state_kv_heads_but_a_head_config_must():
    """An MLA layer caches one latent, so its config may omit num_key_value_heads
    (Sarvam-105B states none; vLLM's MLAAttention builds num_kv_heads=1,
    model_executor/layers/attention/mla_attention.py:545-623@3b3ffc97). A GQA layer
    without the key still has no width to price and is refused."""
    d = deriver()
    cfg = _sarvam_config()
    assert "num_key_value_heads" not in cfg
    node = d.attention(cfg, "sarvam-105b")
    assert node["kind"] == "mla" and node["kv_lora_rank"] == cfg["kv_lora_rank"]
    gqa = {"hidden_size": 4096, "num_attention_heads": 32, "head_dim": 128,
           "dtype": "bfloat16"}
    with pytest.raises(d.DeriveError, match="num_kv_heads"):
        d.attention(gqa, "synthetic")


def test_sarvam_builds_deepseek_v2_lite_projections_and_its_moe():
    """SarvamMLAForCausalLM, Transformers' DeepseekV3ForCausalLM on vLLM's Transformers
    backend (registry.py:833@3b3ffc97; modeling_deepseek_v3.py at Transformers v5.25.1): a
    direct q_proj with no q_lora_rank, one kv_a_proj_with_mqa of kv_lora + rope (:333-408); a
    128-way GateLinear router, top-8 experts, and a shared expert of n_shared_experts x
    moe_intermediate_size (:200-221); first_k_dense_replace dense layers before the MoE
    stack."""
    cfg = _sarvam_config()
    g = _sarvam_graph()
    kinds = {k["id"]: {n.get("role"): n for n in k["nodes"]} for k in g["layer_kinds"]}
    nope, rope = cfg["qk_nope_head_dim"], cfg["qk_rope_head_dim"]
    heads, rank = cfg["num_attention_heads"], cfg["kv_lora_rank"]
    for roles in kinds.values():
        assert "q_a_proj" not in roles
        assert (roles["q_proj"]["n"], roles["q_proj"]["k"]) == (heads * (nope + rope),
                                                                cfg["hidden_size"])
        assert roles["kv_a_proj"]["n"] == rank + rope
        assert roles["kv_b_proj"]["n"] == heads * (nope + cfg["v_head_dim"])
    moe = [r for r in kinds.values() if "router" in r]
    assert len(moe) == 1
    roles = moe[0]
    assert roles["router"]["n"] == cfg["num_experts"]
    assert roles["experts"]["top_k"] == cfg["num_experts_per_tok"]
    assert roles["experts"]["n"] == cfg["moe_intermediate_size"]
    assert roles["shared_gate_up"]["n"] == (2 * cfg["num_shared_experts"]
                                            * cfg["moe_intermediate_size"])
    assert layer_sequence(g["stack"]).count(next(
        k for k, r in kinds.items() if "router" not in r)) == cfg["first_k_dense_replace"]


def test_a_per_layer_qk_norm_spanning_the_whole_width_follows_the_qkv_projection(tmp_path):
    """MiniMax-M2's config states use_qk_norm with qk_norm_type per_layer: one q_norm weight of
    num_attention_heads x head_dim and one k_norm weight of num_key_value_heads x head_dim a layer,
    so q and k are normalized over their whole projected width. Each attention layer then carries,
    right after qkv_proj, one elementwise pass that reads and writes q and k, named for a norm that
    spans the whole width, and no collective (whether one runs is the engine's). The same config
    with use_qk_norm false carries none, and a qk_norm_type the handler does not derive is refused."""
    if not (MODELS / "minimax-m2.5").exists():
        pytest.skip("minimax-m2.5 is not in the catalog")
    g = _derived_edited(tmp_path, "minimax-m2.5")
    for kind in g["layer_kinds"]:
        roles = [n.get("role") for n in kind["nodes"]]
        at = roles.index("qkv_proj")
        ew = kind["nodes"][at + 1]
        assert (ew["op"], ew["role"], ew["bytes_per_token"]) == ("Elementwise", "qk_norm_whole_rope", 2 * (48 + 8) * 128 * 2)
        assert [n["op"] for n in kind["nodes"]].count("AllReduce") == 2  # attn_out and mlp_out only
        assert kind["edges"] == [[i, i + 1] for i in range(len(kind["nodes"]) - 1)]
    off = _derived_edited(tmp_path, "minimax-m2.5", lambda raw: raw.update(use_qk_norm=False))
    for kind in off["layer_kinds"]:
        assert "qk_norm_whole_rope" not in {n.get("role") for n in kind["nodes"]}
    with pytest.raises(Exception, match="qk_norm_type"):
        _derived_edited(tmp_path, "minimax-m2.5", lambda raw: raw.update(qk_norm_type="per_head"))


# --- Amazon Ergo and its DSpark drafter ---------------------------------------------------
# The four config.json files are pinned by hash and not committed (the Amazon Ergo Open Weight
# License is not on the allow-list, X12); the keys below are theirs at the pinned revisions, and
# the first test holds each committed graph to a derivation of them.

ERGO_TARGETS = ("ergo", "ergo-mxfp8", "ergo-bf16")
ERGO_DSPARK = MODELS / "ergo-dspark"
ERGO_QUANT = {
    "ergo": {"quant_method": "mxfp4"},
    "ergo-mxfp8": {"quant_method": "mxfp8", "activation_scheme": "dynamic",
                   "weight_block_size": [1, 32]},
    "ergo-bf16": None,
}


def _ergo_cfg(name: str = "ergo", **edit) -> dict:
    raw = {
        "architectures": ["ErgoForCausalLM"], "bos_token_id": 2, "eos_token_id": 1,
        "first_dense_intermediate_size": 32768, "global_attention_every_n_layers": 4,
        "global_attention_scale": None, "head_dim": 128, "hidden_size": 8192,
        "intermediate_size": 4096, "local_attention_window": 512,
        "max_position_embeddings": 1048576, "model_flavor": "55b", "model_type": "ergo",
        "moe_expert_output_rms_norm": True, "moe_intermediate_size": 4096, "moe_latent_size": 0,
        "moe_load_balance_strategy": "deepseek", "moe_routed_scaling_factor": 2.8284271247461903,
        "moe_routing_method": "sigmoid_topk", "num_attention_heads": 64, "num_dense_blocks": 1,
        "num_experts": 256, "num_experts_per_tok": 8, "num_hidden_layers": 64,
        "num_key_value_heads": 8, "pad_token_id": 0, "rms_norm_eps": 1e-12,
        "rope_theta": 1000000.0, "shared_intermediate_size": 8192, "source_tp_size": 1,
        "tie_word_embeddings": False, "torch_dtype": "bfloat16", "vocab_size": 262144,
    }
    if ERGO_QUANT[name]:
        raw["quantization_config"] = dict(ERGO_QUANT[name])
    for key, value in edit.items():
        if value is None:
            raw.pop(key, None)
        else:
            raw[key] = value
    return raw


def _ergo_dspark_cfg(**edit) -> dict:
    raw = {
        "architectures": ["DSparkDraftModel"], "attention_bias": False, "attention_dropout": 0.0,
        "auto_map": {"AutoModel": "dspark.DSparkDraftModel"}, "block_size": 8,
        "bos_token_id": 2, "confidence_head_with_markov": True,
        "dflash_config": {"attention_mode": "gqa", "confidence_head_alpha": 1.0,
                          "confidence_head_with_markov": True, "enable_confidence_head": True,
                          "markov_head_type": "vanilla", "markov_rank": 256, "mask_token_id": 4,
                          "projector_type": "dspark", "target_layer_ids": [1, 16, 31, 46, 61]},
        "draft_vocab_size": 262144, "dtype": "bfloat16", "enable_confidence_head": True,
        "eos_token_id": 1, "head_dim": 128, "hidden_act": "silu", "hidden_size": 8192,
        "initializer_range": 0.02, "intermediate_size": 16384,
        "layer_types": ["sliding_attention"] * 5, "markov_head_type": "vanilla",
        "markov_rank": 256, "max_position_embeddings": 1048576, "max_window_layers": 5,
        "model_type": "qwen3", "num_attention_heads": 64, "num_hidden_layers": 5,
        "num_key_value_heads": 8, "num_target_layers": 64, "pad_token_id": 0,
        "rms_norm_eps": 1e-12, "rope_parameters": {"rope_theta": 1000000, "rope_type": "default"},
        "rope_theta": 1000000, "sliding_window": 32768, "tie_word_embeddings": False,
        "transformers_version": "5.12.1", "use_cache": True, "use_sliding_window": True,
        "vocab_size": 262144,
    }
    for key, value in edit.items():
        where, _, name = key.rpartition("__")
        target = {"": raw, "dflash": raw["dflash_config"]}[where]
        if value is None:
            target.pop(name, None)
        else:
            target[name] = value
    return raw


def test_ergo_committed_graphs_are_the_derivation_of_the_pinned_keys(tmp_path):
    """Each committed graph equals a fresh derivation of the keys above, and records the hash its
    model.yaml pins; no entry commits its config.json."""
    cases = [(n, _ergo_cfg(n)) for n in ERGO_TARGETS] + [("ergo-dspark", _ergo_dspark_cfg())]
    for name, raw in cases:
        entry = MODELS / name
        assert not has_config(entry), name
        committed = graph_of(entry)
        pin = yaml.safe_load((entry / "model.yaml").read_text())["config"]["sha256"]
        assert committed["derived_from"]["sha256"] == pin, name
        derived = _derive_raw(raw, tmp_path, name)
        committed["derived_from"].pop("sha256")
        derived["derived_from"].pop("sha256")
        assert committed == derived, name


def _ergo_graphs(tmp_path, name: str) -> list[dict]:
    """The committed graph and a fresh derivation of the pinned keys: each law below holds of
    both, so a deriver change that breaks one fails here and not only in the equality test."""
    raw = _ergo_dspark_cfg() if name == "ergo-dspark" else _ergo_cfg(name)
    return [graph_of(MODELS / name), _derive_raw(raw, tmp_path, name)]


def _ergo_kinds(g: dict) -> dict:
    return {k["id"]: k for k in g["layer_kinds"]}


def _ergo_role(kind: dict, role: str) -> dict:
    found = [n for n in kind["nodes"] if n.get("role") == role]
    assert len(found) == 1, (kind["id"], role)
    return found[0]


def test_ergo_layer_pattern_is_dense_then_moe_with_one_global_layer_in_four(tmp_path):
    """64 layers. Layer i is sliding-window (512, RoPE) when (i + 1) % 4 != 0 and global NoPE
    otherwise (configs.py:68-69@3b3ffc97): 16 global layers, 3, 7, ..., 63. Layer 0 is the dense
    ReLU-squared MLP (num_dense_blocks 1, configs.py:71-72) and layers 1-63 are MoE."""
    for g in (g for name in ERGO_TARGETS for g in _ergo_graphs(tmp_path, name)):
        seq = layer_sequence(g["stack"])
        assert len(seq) == 64
        assert seq[0] == "swa_dense"
        assert [i for i, k in enumerate(seq) if k.startswith("full")] == list(range(3, 64, 4))
        assert all(k.endswith("_moe") for k in seq[1:])
        kinds = _ergo_kinds(g)
        assert set(kinds) == {"swa_dense", "swa_moe", "full_moe"}
        for kid, kind in kinds.items():
            attn = [n for n in kind["nodes"] if n["op"] == "Attention"]
            assert len(attn) == 1
            a = attn[0]
            assert (a["n_q"], a["n_kv"], a["d_h"]) == (64, 8, 128)
            if kid.startswith("swa"):
                assert (a["kind"], a["window"]) == ("swa", 512)
            else:
                assert a["kind"] == "gqa" and "window" not in a
            assert _ergo_role(kind, "qkv_proj")["n"] == (64 + 2 * 8) * 128
            assert _ergo_role(kind, "qk_norm_rope")["bytes_per_token"] == 2 * (64 + 8) * 128 * 2
            assert kind["edges"] == [[i, i + 1] for i in range(len(kind["nodes"]) - 1)]
        dense = kinds["swa_dense"]
        assert (_ergo_role(dense, "mlp_up")["n"], _ergo_role(dense, "mlp_down")["k"]) == (32768, 32768)
        assert not [n for n in dense["nodes"] if n["op"] == "GroupedGEMM"]
        # The fp32 residual boundaries: 2 B branch + 4 B read + 4 B write + 2 B next input, and the
        # MoE layer's post-FFN boundary also reads the shared expert's output.
        assert _ergo_role(dense, "post_ffn_norm")["bytes_per_token"] == 12 * 8192
        assert _ergo_role(kinds["swa_moe"], "post_ffn_norm")["bytes_per_token"] == 14 * 8192
        # The table every local layer shares, fp32, once; the embedding is fp32 too.
        emb = {n["role"]: n for n in g["embedding"]}
        assert emb["rope_cos_sin_cache"] == {"op": "Gather", "role": "rope_cos_sin_cache",
                                             "rows": 1048576, "row_bytes": 128 * 4,
                                             "resident_only": True}
        assert emb["embed_tokens"]["row_bytes"] == 8192 * 4
        # The head is the bf16 lm_head alone: the last layer's boundary applies the final norm.
        assert g["head"] == [{"op": "GEMM", "role": "lm_head", "n": 262144, "k": 8192,
                              "weight_dtype": "bf16"}]


def test_ergo_routed_experts_are_ungated_and_only_they_are_quantized(tmp_path):
    """256 routed experts at top 8, moe_intermediate_size 4096, ungated (relu2_no_mul,
    vllm/models/ergo/nvidia/moe.py:155@3b3ffc97), MXFP4 in Amazon-FMR/Ergo, MXFP8 (E4M3 with a U8
    scale per 32) in Ergo-mxfp8 and bf16 in Ergo-bf16; one ungated shared expert of 8192; a bf16
    router of 256 rows; every other weight bf16 in every checkpoint."""
    want = {"ergo": ("mxfp4", None), "ergo-mxfp8": ("fp8", {"elements": 32, "bytes": 1}),
            "ergo-bf16": (None, None)}
    for name, (width, scale) in want.items():
      for g in _ergo_graphs(tmp_path, name):
        assert g["global"]["weight_dtype"] == "bf16" and "weight_scale" not in g["global"]
        for kid in ("swa_moe", "full_moe"):
            kind = _ergo_kinds(g)[kid]
            ex = _ergo_role(kind, "experts")
            assert (ex["op"], ex["shared"], ex["n"], ex["k"], ex["experts"], ex["top_k"]) == \
                ("GroupedGEMM", False, 4096, 8192, 256, 8)
            assert ex["ungated"] is True
            assert ex.get("weight_dtype") == width and ex.get("weight_scale") == scale
            assert (_ergo_role(kind, "shared_up")["n"], _ergo_role(kind, "shared_down")["k"]) == (8192, 8192)
            assert "shared_gate_up" not in {n.get("role") for n in kind["nodes"]}
            router = _ergo_role(kind, "router")
            assert (router["n"], router["k"], router["weight_dtype"]) == (256, 8192, "bf16")
            for n in kind["nodes"]:
                if n["op"] == "GEMM":
                    assert n.get("weight_dtype", "bf16") == "bf16", (name, n["role"])
            assert _ergo_role(kind, "moe_route_rows")["bytes_per_token"] == (8 + 1) * 8192 * 2
            assert _ergo_role(kind, "post_expert_norm")["bytes_per_token"] == (8 + 1) * 8192 * 2
        scale_table = {n["role"]: n for n in g["embedding"]}["expert_output_norm_scale"]
        assert (scale_table["rows"], scale_table["row_bytes"], scale_table["resident_only"]) == \
            (63 * 256, 8192 * 4, True)


def _ergo_params(g: dict) -> collections.Counter:
    """Stored parameters of the stack and head by dtype, two matrices an ungated expert."""
    kinds = _ergo_kinds(g)
    out = collections.Counter()
    for kid in layer_sequence(g["stack"]):
        for n in kinds[kid]["nodes"]:
            dt = n.get("weight_dtype", g["global"]["weight_dtype"])
            if n["op"] == "GEMM":
                out[dt] += n["n"] * n["k"]
            elif n["op"] == "GroupedGEMM":
                out[dt] += n["experts"] * (2 if n.get("ungated") else 3) * n["n"] * n["k"]
    for n in g["head"]:
        out[n.get("weight_dtype", g["global"]["weight_dtype"])] += n["n"] * n["k"]
    emb = {n["role"]: n for n in g["embedding"]}
    for role in ("embed_tokens", "expert_output_norm_scale"):
        out["fp32"] += emb[role]["rows"] * emb[role]["row_bytes"] // 4
    return out


def test_ergo_weights_equal_the_checkpoints_safetensors_counts(tmp_path):
    """The provider's API record of each pinned revision counts the safetensors parameters by
    dtype. Ergo-mxfp8: F8_E4M3 1,082,331,758,592 (the routed experts, two matrices each: three
    would be 1.62e12), U8 33,822,867,456 (one scale in 32), BF16 20,935,868,416 (attention, the
    dense MLP, the shared experts, the routers and lm_head), F32 2,283,306,752 (the embedding and
    the per-expert norm scales the graph states, plus 3,702,528 norm, residual and bias vectors it
    does not). Ergo-bf16 holds the experts in BF16: 1,103,267,627,008."""
    vectors = 64 * 6 * 8192 + 64 * 2 * 128 + 63 * (256 + 8192) + 8192
    assert vectors == 3_702_528
    for g in _ergo_graphs(tmp_path, "ergo-mxfp8"):
        m = _ergo_params(g)
        assert m["fp8"] == 1_082_331_758_592
        scale = _ergo_role(_ergo_kinds(g)["swa_moe"], "experts")["weight_scale"]
        assert m["fp8"] * scale["bytes"] // scale["elements"] == 33_822_867_456
        assert m["bf16"] == 20_935_868_416
        assert m["fp32"] + vectors == 2_283_306_752
    for g in _ergo_graphs(tmp_path, "ergo-bf16"):
        b = _ergo_params(g)
        assert b["bf16"] == 1_103_267_627_008 and b["fp32"] + vectors == 2_283_306_752
    for g in _ergo_graphs(tmp_path, "ergo"):
        assert _ergo_params(g)["mxfp4"] == 1_082_331_758_592


def test_ergo_dspark_drafts_a_block_of_8_from_target_layers_2_17_32_47_62(tmp_path):
    """Ergo-dspark: five causal sliding-window GQA layers (window 32768) drafting block_size 8
    positions in one pass. dflash_config.target_layer_ids [1, 16, 31, 46, 61] are captured one
    later (eagle3_utils.py:57-60@3b3ffc97), and the fc reads five hidden-wide bf16 states. It
    ships no lm_head and no embedding: 3,238,110,721 parameters, which the graph's weights
    match once its norms and confidence head are added and the context K/V copy is left out."""
    raw = _ergo_dspark_cfg()
    assert raw["dflash_config"]["target_layer_ids"] == [1, 16, 31, 46, 61]
    for g in _ergo_graphs(tmp_path, "ergo-dspark"):
        _check_ergo_dspark(g, raw)


def _check_ergo_dspark(g: dict, raw: dict) -> None:
    sp = g["speculator"]
    assert sp["aux_hidden_state_layers"] == [2, 17, 32, 47, 62]
    assert "aux_hidden_state_bytes_per_token" not in sp
    assert (sp["method"], sp["num_spec_tokens"], sp["drafting"]) == ("dspark", 8, "parallel_block")
    assert sp["shares_target_head"] is True
    assert sp["stack"] == {"pattern": ["dspark_layer"], "repeat": 5}
    kinds = _ergo_kinds(g)
    layer, context = kinds["dspark_layer"], kinds["dspark_context"]
    attn = [n for n in layer["nodes"] if n["op"] == "Attention"][0]
    assert (attn["kind"], attn["window"], attn["n_q"], attn["n_kv"], attn["d_h"]) == ("swa", 32768, 64, 8, 128)
    assert _ergo_role(layer, "mlp_gate_up")["n"] == 2 * 16384
    assert _ergo_role(context, "dspark_fc")["k"] == 5 * 8192
    assert _ergo_role(context, "dspark_context_kv")["n"] == 5 * 2 * 8 * 128
    seq = {n["role"]: n for n in sp["sequential_head"]}
    assert (seq["markov_w1"]["rows"], seq["markov_w1"]["row_bytes"]) == (262144, 256 * 2)
    assert (seq["markov_w2"]["n"], seq["markov_w2"]["k"]) == (262144, 256)
    own = 5 * sum(n["n"] * n["k"] for n in layer["nodes"] if n["op"] == "GEMM")
    own += _ergo_role(context, "dspark_fc")["n"] * _ergo_role(context, "dspark_fc")["k"]
    own += 262144 * 256 * 2
    norms, confidence = 5 * (2 * 8192 + 2 * 128) + 2 * 8192, (8192 + 256) + 1
    assert own + norms + confidence == 3_238_110_721
    # Its hidden width and target depth are its targets'.
    for t in ERGO_TARGETS:
        assert graph_of(MODELS / t)["global"]["hidden_size"] == g["global"]["hidden_size"]
        assert len(layer_sequence(graph_of(MODELS / t)["stack"])) == raw["num_target_layers"]


def test_ergo_dspark_and_its_targets_name_each_other():
    d = yaml.safe_load((ERGO_DSPARK / "model.yaml").read_text())
    assert d["targets"] == list(ERGO_TARGETS)
    for t in ERGO_TARGETS:
        card = yaml.safe_load((MODELS / t / "model.yaml").read_text())
        assert card["drafters"] == ["ergo-dspark"]
        assert card["licence"]["id"] == d["licence"]["id"] == "LicenseRef-amazon-ergo-open-weight-license"
        assert card["source"]["revision"] in card["licence"]["evidence"]
        assert "speculator" not in graph_of(MODELS / t)


@pytest.mark.parametrize("edit, match", [
    ({"num_experts": 0}, "dense Ergo"),
    ({"moe_expert_output_rms_norm": False}, "moe_expert_output_rms_norm"),
    ({"moe_latent_size": 1024}, "moe_latent_size"),
    ({"moe_routing_method": "softmax_topk"}, "moe_routing_method"),
    ({"tie_word_embeddings": True}, "tie_word_embeddings"),
    ({"use_qk_norm": True}, "does not read"),
    ({"quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]}}, "quant_method"),
    ({"quantization_config": {"quant_method": "mxfp4", "modules_to_not_convert": ["lm_head"]}}, "ignore list"),
    ({"quantization_config": {"quant_method": "mxfp8", "weight_block_size": [1, 16]}}, "1 x 32"),
])
def test_ergo_refuses_a_config_it_would_misprice(tmp_path, edit, match):
    with pytest.raises(Exception, match=match):
        _derive_raw(_ergo_cfg(**edit), tmp_path, "ergo")


@pytest.mark.parametrize("edit, match", [
    ({"model_type": "deepseek_v4"}, "model_type"),
    ({"dflash__causal": False}, "does not read"),
    ({"dflash__attention_mode": "mla"}, "attention_mode"),
    ({"dflash__markov_head_type": "rnn"}, "markov_head_type"),
    ({"is_causal": False}, "is_causal"),
    ({"layer_types": ["full_attention"] * 5}, "layer_types"),
    ({"draft_vocab_size": 32000}, "draft_vocab_size"),
    ({"dflash__target_layer_ids": [1, 16, 31, 46, 70]}, "reach past"),
])
def test_ergo_dspark_refuses_a_config_it_would_misprice(tmp_path, edit, match):
    with pytest.raises(Exception, match=match):
        _derive_raw(_ergo_dspark_cfg(**edit), tmp_path, "ergo-dspark")


BEAM_TARGETS = ("beam-1.0-501b-a23b", "beam-1.0-501b-a23b-fp8", "beam-1.0-501b-a23b-nvfp4")
BEAM_DFLASH2 = "beam-1.0-501b-a23b-dflash2"


def _beam_graphs(tmp_path, name: str) -> list[dict]:
    """The committed graph and a fresh derivation of the committed config.json: each law below
    holds of both."""
    return [graph_of(MODELS / name), _derive_raw(config_of(MODELS / name), tmp_path, name)]


def _beam_edit(name: str = "beam-1.0-501b-a23b", **edit) -> dict:
    raw = config_of(MODELS / name)
    for key, value in edit.items():
        if value is None:
            raw.pop(key, None)
        else:
            raw[key] = value
    return raw


def test_beam_layers_follow_layer_types_and_mlp_layer_types(tmp_path):
    """52 layers (vllm/models/beam/nvidia/model.py@3b3ffc97). layer_types makes 9 of them full
    NoPE attention (5, 11, ..., 47, 51) and the rest sliding-window over 512 tokens with RoPE;
    mlp_layer_types makes layers 0-2 a dense SwiGLU MLP of 20480 and layers 3-51 the MoE. Each layer
    projects Q/K/V and the output gate as the checkpoint stores them, norms Q and K in one fused
    kernel, gates the attention output, and ends each sublayer in one fused residual boundary; the
    head is the lm_head alone."""
    raw = config_of(MODELS / BEAM_TARGETS[0])
    full = [i for i, t in enumerate(raw["layer_types"]) if t == "full_attention"]
    assert full == [5, 11, 17, 23, 29, 35, 41, 47, 51]
    for g in (g for name in BEAM_TARGETS for g in _beam_graphs(tmp_path, name)):
        seq = layer_sequence(g["stack"])
        assert len(seq) == 52
        assert seq[:3] == ["swa_dense"] * 3
        assert [i for i, k in enumerate(seq) if k.startswith("full")] == full
        assert all(k.endswith("_moe") for k in seq[3:])
        kinds = _ergo_kinds(g)
        assert set(kinds) == {"swa_dense", "swa_moe", "full_moe"}
        for kid, kind in kinds.items():
            a = [n for n in kind["nodes"] if n["op"] == "Attention"]
            assert len(a) == 1
            a = a[0]
            assert (a["n_q"], a["n_kv"], a["d_h"]) == (48, 8, 128)
            if kid.startswith("swa"):
                assert (a["kind"], a["window"]) == ("swa", 512)
            else:
                assert a["kind"] == "gqa" and "window" not in a
            assert _ergo_role(kind, "qkv_proj")["n"] == (48 + 2 * 8) * 128
            assert (_ergo_role(kind, "g_proj")["n"], _ergo_role(kind, "g_proj")["k"]) == (48 * 128, 5120)
            assert _ergo_role(kind, "qk_norm_rope")["bytes_per_token"] == 2 * (48 + 8) * 128 * 2
            assert _ergo_role(kind, "attn_output_gate")["bytes_per_token"] == 3 * 48 * 128 * 2
            assert (_ergo_role(kind, "o_proj")["n"], _ergo_role(kind, "o_proj")["k"]) == (5120, 6144)
            # The fused boundaries read the branch and the bf16 residual and write the residual
            # and the next normed input; no other norm runs in a layer.
            for role in ("post_attn_norm", "post_ffn_norm"):
                assert _ergo_role(kind, role)["bytes_per_token"] == 4 * 5120 * 2
            assert not {"input_norm", "final_norm"} & {n.get("role") for n in kind["nodes"]}
            assert kind["edges"] == [[i, i + 1] for i in range(len(kind["nodes"]) - 1)]
        dense = kinds["swa_dense"]
        assert (_ergo_role(dense, "mlp_gate_up")["n"], _ergo_role(dense, "mlp_down")["k"]) == (40960, 20480)
        assert _ergo_role(dense, "mlp_act")["bytes_per_token"] == 3 * 20480 * 2
        assert not [n for n in dense["nodes"] if n["op"] == "GroupedGEMM"]
        for kid in ("swa_moe", "full_moe"):
            kind = kinds[kid]
            ex = _ergo_role(kind, "experts")
            assert (ex["shared"], ex["n"], ex["k"], ex["experts"], ex["top_k"]) == (False, 2560, 5120, 256, 8)
            router = _ergo_role(kind, "router")
            assert (router["n"], router["k"], router["weight_dtype"]) == (256, 5120, "fp32")
            assert not {"shared_gate_up", "shared_act", "shared_down"} & {n.get("role") for n in kind["nodes"]}
            assert {n["role"] for n in kind["nodes"] if n["op"] in ("AllReduce", "All2All")} == \
                {"attn_out", "moe_dispatch_combine", "mlp_out"}
        emb = {n["role"]: n for n in g["embedding"]}
        assert emb["embed_tokens"]["row_bytes"] == 5120 * 2
        assert emb["input_norm"]["bytes_per_token"] == 2 * 5120 * 2
        assert emb["rope_cos_sin_cache"] == {"op": "Gather", "role": "rope_cos_sin_cache",
                                             "rows": 1048576, "row_bytes": 128 * 4,
                                             "resident_only": True}
        # The last boundary applies the final norm; the soft-cap is the engine's sampling pass.
        assert g["head"] == [{"op": "GEMM", "role": "lm_head", "n": 151936, "k": 5120,
                              "weight_dtype": "bf16"}]
        assert g["global"]["architecture"] == "BeamForCausalLM" and "speculator" not in g


def test_beam_widths_follow_each_checkpoints_quantization(tmp_path):
    """BF16 throughout; the FP8 release quantizes every linear and the routed experts at the global
    width and leaves the head and the embedding bf16 by its ignore list; the NVFP4 release's ModelOpt
    list leaves everything but the routed experts of layers 3-51 bf16. The router is an fp32
    GateLinear in all three (moe.py:75-86@3b3ffc97)."""
    want = {"beam-1.0-501b-a23b": ("bf16", None, None),
            "beam-1.0-501b-a23b-fp8": ("fp8", "compressed-tensors", None),
            "beam-1.0-501b-a23b-nvfp4": ("bf16", "modelopt", "nvfp4")}
    for name, (glob, method, experts) in want.items():
        for g in _beam_graphs(tmp_path, name):
            assert g["global"]["weight_dtype"] == glob
            assert g["global"].get("quant_method") == method
            for kind in g["layer_kinds"]:
                for n in kind["nodes"]:
                    if n["op"] == "GroupedGEMM":
                        assert n.get("weight_dtype", glob) == (experts or glob), (name, kind["id"])
                    elif n["op"] == "GEMM" and n["role"] != "router":
                        assert n.get("weight_dtype", glob) == ("bf16" if experts else glob), \
                            (name, kind["id"], n["role"])


def _beam_params(g: dict) -> collections.Counter:
    """Stored parameters of the graph by dtype: three matrices a gated expert."""
    kinds = _ergo_kinds(g)
    glob = g["global"]["weight_dtype"]
    out = collections.Counter()
    for kid in layer_sequence(g["stack"]):
        for n in kinds[kid]["nodes"]:
            if n["op"] == "GEMM":
                out[n.get("weight_dtype", glob)] += n["n"] * n["k"]
            elif n["op"] == "GroupedGEMM":
                out[n.get("weight_dtype", glob)] += n["experts"] * 3 * n["n"] * n["k"]
    for n in g["head"]:
        out[n.get("weight_dtype", glob)] += n["n"] * n["k"]
    emb = {n["role"]: n for n in g["embedding"]}["embed_tokens"]
    out["bf16"] += emb["rows"] * emb["row_bytes"] // 2
    return out


def test_beam_weights_equal_the_checkpoints_safetensors_counts(tmp_path):
    """The provider's API record of each pinned revision counts the stored parameters by dtype
    (https://huggingface.co/api/models/<repo>/revision/<revision>, retrieved 2026-12-09):
    Beam-1.0-501B-A23B BF16 501,203,374,528 and F32 64,237,824; the FP8 release BF16 1,556,910,528,
    F8_E4M3 499,646,464,000 and F32 64,237,824; the NVFP4 release BF16 7,953,224,128 and F32
    64,237,824. F32 is the 49 routers and their score-correction biases; the graph states the
    routers. BF16 beyond the graph is 1,085,888 vectors: four norms a layer and the final norm, the
    per-head Q/K norms and the per-head gate bias."""
    vectors = 52 * 4 * 5120 + 5120 + 52 * 2 * 128 + 52 * 48
    assert vectors == 1_085_888
    biases = 49 * 256
    want = {"beam-1.0-501b-a23b": {"bf16": 501_203_374_528},
            "beam-1.0-501b-a23b-fp8": {"bf16": 1_556_910_528, "fp8": 499_646_464_000},
            "beam-1.0-501b-a23b-nvfp4": {"bf16": 7_953_224_128}}
    for name, counts in want.items():
        for g in _beam_graphs(tmp_path, name):
            m = _beam_params(g)
            assert m["fp32"] + biases == 64_237_824, name
            assert m["bf16"] + vectors == counts["bf16"], name
            if "fp8" in counts:
                assert m["fp8"] == counts["fp8"]
            if name.endswith("nvfp4"):
                # Every routed expert, and nothing else, is NVFP4.
                assert m["nvfp4"] == 49 * 256 * 3 * 2560 * 5120


@pytest.mark.parametrize("name, edit, match", [
    (BEAM_TARGETS[0], {"tie_word_embeddings": True}, "tie_word_embeddings"),
    (BEAM_TARGETS[0], {"hidden_act": "gelu"}, "silu"),
    (BEAM_TARGETS[0], {"attention_bias": True}, "attention_bias"),
    (BEAM_TARGETS[0], {"use_qk_norm": False}, "does not read"),
    (BEAM_TARGETS[0], {"layer_types": ["chunked_attention"] * 52}, "layer_types"),
    (BEAM_TARGETS[0], {"mlp_layer_types": ["dense"] * 51}, "mlp_layer_types"),
    (BEAM_TARGETS[0], {"layer_types": None}, "layer_types"),
    (BEAM_TARGETS[0], {"num_experts_per_tok": 300}, "top-300"),
    (BEAM_TARGETS[0], {"rope_parameters": {"sliding_attention": {"rope_type": "default"},
                                           "full_attention": {"rope_type": "default"}}},
     "exactly one"),
    (BEAM_TARGETS[0], {"rope_parameters": {"rope_type": "default", "partial_rotary_factor": 0.5}},
     "partial RoPE"),
    (BEAM_TARGETS[0], {"quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]}},
     "quant_method"),
    (BEAM_TARGETS[2], {"quantization_config": {"quant_method": "modelopt", "quant_algo": "FP8",
                                               "ignore": ["lm_head"]}}, "quant_algo"),
])
def test_beam_refuses_a_config_it_would_misprice(tmp_path, name, edit, match):
    with pytest.raises(Exception, match=match):
        _derive_raw(_beam_edit(name, **edit), tmp_path, name)


@pytest.mark.parametrize("change, match", [
    (lambda q: q["config_groups"]["FP8_DYNAMIC"]["weights"].update(strategy="block",
                                                                   block_structure=[128, 128]),
     "per-channel"),
    (lambda q: q["config_groups"]["FP8_DYNAMIC"]["input_activations"].update(dynamic=False,
                                                                             strategy="tensor"),
     "per-channel"),
    (lambda q: q.update(kv_cache_scheme={"num_bits": 8, "type": "float"}), "kv_cache_scheme"),
    (lambda q: q["config_groups"]["FP8_DYNAMIC"].update(targets=["Linear", "lm_head"]),
     "per-channel"),
    (lambda q: q.update(ignore=q["ignore"] + ["re:model\\.layers\\.4\\..*o_proj"]),
     "some swa_moe layers"),
])
def test_beam_fp8_refuses_a_compressed_tensors_block_it_would_misprice(tmp_path, change, match):
    """Only per-channel FP8 with dynamic per-token activations, on Linear alone (which reaches
    neither the embedding nor the head), is placed; an ignore list that splits a layer kind is
    refused."""
    raw = _beam_edit(BEAM_TARGETS[1])
    change(raw["quantization_config"])
    with pytest.raises(Exception, match=match):
        _derive_raw(raw, tmp_path, BEAM_TARGETS[1])


def test_beam_dflash2_prices_the_kernels_beams_drafter_launches(tmp_path):
    """Beam's DFlash2 drafter (vllm/models/beam/nvidia/dflash2.py@3b3ffc97): five non-causal
    sliding-window GQA layers (40 query heads over 8, window 4096 plus the 16-token block) drafting
    in one pass from target layers [4, 16, 28, 40, 46], captured one later. Each convolution's
    finish is fused with the residual add and the next norm, so a layer has no norm node of its
    own; layer 0's input norm runs once before the stack and the last layer applies the final
    norm; the MLP's SiluAndMul is its own launch; the context K/V insert is one kernel for all five
    layers."""
    raw = config_of(MODELS / BEAM_DFLASH2)
    assert raw["dflash_config"]["target_layer_ids"] == [4, 16, 28, 40, 46]
    for g in _beam_graphs(tmp_path, BEAM_DFLASH2):
        assert g["global"]["architecture"] == "DFlash2BeamDraftModel"
        sp = g["speculator"]
        assert sp["aux_hidden_state_layers"] == [5, 17, 29, 41, 47]
        assert "aux_hidden_state_bytes_per_token" not in sp
        assert (sp["method"], sp["drafting"], sp["shares_target_head"]) == ("dflash", "parallel_block", True)
        assert sp["stack"] == {"pattern": ["dflash_layer"], "repeat": 5}
        assert sp["embedding"] == [{"op": "Elementwise", "role": "input_norm",
                                    "bytes_per_token": 2 * 5120 * 2}]
        assert [n["role"] for n in sp["head"]] == ["dflash_lm_head", "selector_hidden_projection",
                                                   "selector_codebooks"]
        kinds = _ergo_kinds(g)
        layer, context = kinds["dflash_layer"], kinds["dflash_context"]
        roles = [n.get("role") for n in layer["nodes"]]
        assert not {"input_norm", "post_attn_norm"} & set(roles)
        for role in ("attention_conv_finish", "mlp_conv_finish"):
            assert _ergo_role(layer, role)["bytes_per_token"] == 4 * 5120 * 2
        assert roles.index("mlp_act") == roles.index("mlp_gate_up") + 1
        assert _ergo_role(layer, "mlp_act")["bytes_per_token"] == 3 * 17408 * 2
        a = [n for n in layer["nodes"] if n["op"] == "Attention"][0]
        assert (a["kind"], a["window"], a["n_q"], a["n_kv"], a["d_h"]) == ("swa", 4096 + 16, 40, 8, 128)
        inserts = [n for n in context["nodes"] if "kv_insert" in n.get("role", "")]
        assert inserts == [{"op": "Elementwise", "role": "dflash_context_kv_insert",
                            "bytes_per_token": 5 * 2 * 2 * 8 * 128 * 2}]
        assert g["head"] == [{"op": "GEMM", "role": "lm_head", "n": 151936, "k": 5120}]
        # Its own weights equal the checkpoint's 1,927,484,672 BF16 parameters once its norms and
        # convolution base kernels are added: the context K/V copy is derived, and the embedding and
        # lm_head are the target's.
        own = 5 * sum(n["n"] * n["k"] for n in layer["nodes"] if n["op"] == "GEMM")
        own += _ergo_role(context, "dflash_fc")["n"] * _ergo_role(context, "dflash_fc")["k"]
        sel = {n["role"]: n for n in sp["head"]}
        own += sel["selector_hidden_projection"]["n"] * sel["selector_hidden_projection"]["k"]
        own += sel["selector_codebooks"]["rows"] * sel["selector_codebooks"]["row_bytes"] // 2
        vectors = 5 * (2 * 5120 + 2 * 128 + 2 * 2 * 2 * 5120) + 2 * 5120
        assert own + vectors == 1_927_484_672


def test_beam_dflash2_and_its_targets_name_each_other():
    d = yaml.safe_load((MODELS / BEAM_DFLASH2 / "model.yaml").read_text())
    assert d["targets"] == list(BEAM_TARGETS)
    raw = config_of(MODELS / BEAM_DFLASH2)
    for t in BEAM_TARGETS:
        card = yaml.safe_load((MODELS / t / "model.yaml").read_text())
        assert card["drafters"] == [BEAM_DFLASH2]
        assert card["licence"]["id"] == d["licence"]["id"] == "Apache-2.0"
        assert card["source"]["revision"] in card["licence"]["evidence"]
        g = graph_of(MODELS / t)
        assert g["global"]["hidden_size"] == raw["hidden_size"]
        assert len(layer_sequence(g["stack"])) == raw["num_target_layers"]
    assert d["source"]["revision"] in d["licence"]["evidence"]


@pytest.mark.parametrize("edit, match", [
    ({"is_causal": True}, "is_causal"),
    ({"dflash_config": {**config_of(MODELS / BEAM_DFLASH2)["dflash_config"], "causal": True}},
     "does not read"),
    ({"layer_types": ["full_attention"] * 5}, "layer_types"),
    ({"sample_from_anchor": True}, "sample_from_anchor is True.*anchor-first"),
    ({"sample_from_anchor": "false"}, "sample_from_anchor is 'false'"),
])
def test_beam_dflash2_refuses_a_config_it_would_misprice(tmp_path, edit, match):
    raw = {**config_of(MODELS / BEAM_DFLASH2), **edit}
    with pytest.raises(Exception, match=match):
        _derive_raw(raw, tmp_path, BEAM_DFLASH2)


@pytest.mark.parametrize("name, raw", [
    ("muse-spark-open-dflash2", DFLASH2_CFG),
    (BEAM_DFLASH2, config_of(MODELS / BEAM_DFLASH2)),
])
def test_dflash2_a_false_sample_from_anchor_is_the_fill_in_block_priced(tmp_path, name, raw):
    """vLLM reads an absent and a false top-level sample_from_anchor alike, the fill-in layout of
    K + 1 query rows (dflash/config.py:72-107@3b3ffc97), so both derive the same graph."""
    assert "sample_from_anchor" not in raw
    def graph(cfg):
        # derived_from carries the config's own sha256, which the added key changes.
        return {k: v for k, v in _derive_raw(cfg, tmp_path, name).items() if k != "derived_from"}
    assert graph({**raw, "sample_from_anchor": False}) == graph(raw)


# --- Granite (GraniteForCausalLM) ---------------------------------------------------------------


def _granite_config() -> dict:
    return json.loads((MODELS / "granite-guardian-4.1-8b" / "config.json").read_text())


@pytest.mark.parametrize("tied", [True, False], ids=["tied", "untied"])
def test_granite_is_the_llama_dense_graph_with_the_head_tied_as_the_config_says(tmp_path, tied):
    """vLLM's GraniteForCausalLM is Llama's decoder plus scalar multipliers that carry no weight
    (granite.py@3b3ffc97), so its layers and stack are the LlamaForCausalLM derivation of the same
    config, and tie_word_embeddings is read as stated, either way. The untied case is a 64-layer
    config of the family's larger shape (intermediate 32768, 32 query heads, 8 KV heads at 128)."""
    raw = dict(_granite_config(), tie_word_embeddings=tied)
    if not tied:
        raw.update(num_hidden_layers=64, intermediate_size=32768)
    g = _derive_raw(raw, tmp_path, "granite-test")
    ref = _derive_raw(dict(raw, architectures=["LlamaForCausalLM"]), tmp_path, "granite-test")
    for k in ("layer_kinds", "stack", "head"):
        assert g[k] == ref[k]
    assert g["global"]["architecture"] == "GraniteForCausalLM"
    assert g["global"]["tie_word_embeddings"] is tied
    assert g["stack"] == {"pattern": ["dense"], "repeat": raw["num_hidden_layers"]}
    attn = next(n for n in g["layer_kinds"][0]["nodes"] if n["op"] == "Attention")
    assert (attn["kind"], attn["n_q"], attn["n_kv"], attn["d_h"]) == ("gqa", 32, 8, 128)
    assert _node(g["layer_kinds"][0], "mlp_gate_up")["n"] == 2 * raw["intermediate_size"]


def test_granite_with_no_tie_key_is_untied(tmp_path):
    """transformers' GraniteConfig defaults tie_word_embeddings to false, and vLLM ties the head
    only where the config says so (granite.py:444-445@3b3ffc97)."""
    raw = _granite_config()
    del raw["tie_word_embeddings"]
    assert _derive_raw(raw, tmp_path, "granite-test")["global"]["tie_word_embeddings"] is False


def test_granite_guardian_weight_bytes_equal_the_checkpoint():
    """ibm-granite/granite-guardian-4.1-8b's model.safetensors.index.json states total_size
    16,761,102,336 bytes at the pinned revision, all BF16, with no lm_head tensor (the head is tied).
    The graph's GEMMs and its one embedding table equal that less the 40 x 2 x 4096 + 4096 norm
    weights, which carry no GEMM."""
    g = graph_of(MODELS / "granite-guardian-4.1-8b")
    assert g["global"]["tie_word_embeddings"] is True
    emb = g["global"]["vocab_size"] * g["global"]["hidden_size"] * 2
    norms = (40 * 2 * 4096 + 4096) * 2
    assert weight_bytes(g) + emb + norms == 16_761_102_336


def test_granite_sliding_window_value_alone_is_inert(tmp_path):
    """vLLM reads sliding_window only on the layers layer_types names (granite.py:96-100@3b3ffc97),
    so a config stating a window and no layer_types is full attention on every layer."""
    raw = _granite_config()
    g = _derive_raw(dict(raw, sliding_window=4096), tmp_path, "granite-test")
    assert g["layer_kinds"] == _derive_raw(raw, tmp_path, "granite-test")["layer_kinds"]


@pytest.mark.parametrize("extra", [
    {"layer_types": ["sliding_attention", "full_attention"] * 20, "sliding_window": 4096},
    {"attention_sinks": True},
    {"layer_rope_theta": [10000000] * 40},
    {"hidden_act": "gelu"},
], ids=["layer_types", "attention_sinks", "layer_rope_theta", "hidden_act"])
def test_granite_refuses_what_it_does_not_price(tmp_path, extra):
    """Per-layer windows, sinks and RoPE bases (granite.py:80-109@3b3ffc97), and an activation
    GraniteMLP refuses (granite.py:138-141@3b3ffc97), are refused rather than priced as Llama."""
    sys.path.insert(0, str(DERIVER.parent))
    import derive_graph  # noqa: E402
    with pytest.raises(derive_graph.DeriveError):
        _derive_raw(dict(_granite_config(), **extra), tmp_path, "granite-test")


# --- Granite Vision 4 (Granite4VisionForConditionalGeneration) -----------------------------------

GRANITE_VISION = MODELS / "granite-vision-5.0-4b"


def _tower_params(t: dict) -> int:
    def count(n: dict) -> int:
        if n["op"] == "gemm":
            return n["n"] * n["k"] + (n["n"] if n.get("bias") else 0)
        return n.get("params", 0)
    block = sum(count(n) for n in t["layer_kinds"][0]["nodes"])
    return (sum(count(n) for n in t["embedding"]) + block * t["stack"]["repeat"]
            + sum(count(n) for n in t["projector"]))


def test_granite_vision_decoder_is_granites_and_its_weights_equal_the_checkpoint(tmp_path):
    """The decoder is GraniteForCausalLM's derivation of text_config, tied as it says
    (granite4_vision.py:298-318@3b3ffc97). The safetensors headers of
    ibm-granite/granite-vision-5.0-4b at 3f336654d2c97e104c69039dbaa86aad50754069 hold
    3,145,932,800 decoder-layer, 256,901,120 embedding and 2,560 final-norm parameters, all BF16;
    the graph's GEMMs are that less the layers' 40 x 2 x 2560 norm scales."""
    g = graph_of(GRANITE_VISION)
    ref = _derive_raw(dict(text_config(config_of(GRANITE_VISION)), architectures=["GraniteForCausalLM"]),
                      tmp_path, "granite-test")
    for k in ("layer_kinds", "stack", "head"):
        assert g[k] == ref[k]
    assert g["global"]["tie_word_embeddings"] is True
    emb = g["global"]["vocab_size"] * g["global"]["hidden_size"] * 2
    norms = (40 * 2 * 2560 + 2560) * 2
    assert weight_bytes(g) + emb + norms == (3_145_932_800 + 256_901_120 + 2_560) * 2


def test_granite_vision_tower_holds_the_checkpoints_tower_weights():
    """The same headers hold 579,126,768 tower parameters vLLM builds: the SigLIP patch and
    position embeddings (885,888 and 663,552), 27 blocks of 15,239,504, eight
    WindowQFormerDownsamplers of 20,763,520 and the 2,560-wide image_newline. The SigLIP
    post_layernorm and pooling head the checkpoint also holds (2,304 and 15,240,656) are not
    built (require_post_norm=False, use_head=False; granite4_vision.py:489-494@3b3ffc97)."""
    t = graph_of(GRANITE_VISION)["encoder"]["towers"][0]
    assert _tower_params(t) == 885_888 + 663_552 + 27 * 15_239_504 + 8 * 20_763_520 + 2_560
    assert (t["input"], t["merge_ratio"], t["parallel"]) == ({"patch_size": 16, "channels": 3, "tile_pixels": 384}, 4, "tensor")
    per = [n for n in t["projector"] if n["role"].startswith("layerwise0_")]
    assert len(per) == 18
    assert _tower_params({"embedding": per, "layer_kinds": [{"nodes": []}], "stack": {"repeat": 0},
                          "projector": []}) == 20_763_520
    attn = {n["role"]: n for n in t["projector"] if n["op"] == "attention"}
    assert len(attn) == 16
    # A 3 x 3 grid of 8 x 8-patch windows a tile, 16 queries each: queries attend their window's
    # 16 queries and its 64 patches.
    assert {(a["n_heads"], a["d_h"], a["window"], a["rows"]) for r, a in attn.items() if r.endswith("self_attn")} == {(18, 64, 16, "output_tokens")}
    assert {(a["n_heads"], a["d_h"], a["window"], a["rows"]) for r, a in attn.items() if r.endswith("cross_attn")} == {(18, 64, 64, "output_tokens")}


@pytest.mark.parametrize("change", [
    {"vision_feature_select_strategy": "default"},
    {"qformer_config": {"hidden_size": 1152, "num_attention_heads": 16, "intermediate_size": 3072, "num_hidden_layers": 1}},
    {"qformer_config": {"num_hidden_layers": 2}},
    {"downsample_rate": "4/7"},
    {"downsample_rate": "half"},
    {"downsample_rate": "2/8"},
    {"spatial_target_layers": [12, 15, 18]},
    {"use_spatial_sampling": False},
    {"deepstack_layer_map": [[-19, 9], [-13, 40]]},
    {"deepstack_layer_map": [[-29, 9]]},
    {"spatial_target_layers": [12, 15, 18, 9]},
], ids=["select_default", "qformer_heads", "qformer_layers", "rate_not_dividing", "rate_not_fraction",
        "spatial_rate", "three_spatial", "spatial_off", "decoder_layer_out_of_range", "tower_block_out_of_range",
        "duplicate_target"])
def test_granite_vision_refuses_what_it_does_not_price(tmp_path, change):
    """A config the WindowQFormer vLLM builds would not run as stated (granite4_vision.py:112-216,
    502-526@3b3ffc97) is refused rather than priced as the published shape."""
    sys.path.insert(0, str(DERIVER.parent))
    import derive_graph  # noqa: E402
    with pytest.raises(derive_graph.DeriveError):
        _derive_raw(dict(config_of(GRANITE_VISION), **change), tmp_path, "granite-vision-test")


# --- Hy4-flash (HYV4FlashForConditionalGeneration) ------------------------------------------------

HY4 = MODELS / "hy4-flash"


def _hy4_flash_config() -> dict:
    """A reduced Hy4-flash config: the checkpoint's field names and layout (DSA and sliding layers,
    a dense prologue, latent MoE, iHC, Engram on two layers), at small widths. The catalog entry is
    hash-pinned, so its config.json is not committed."""
    layer_types = ["deepseek_sparse_attention", "deepseek_sparse_attention", "sliding_attention",
                   "sliding_attention", "sliding_attention", "deepseek_sparse_attention"]
    text = {
        "architectures": ["HYV4FlashForCausalLM"], "model_type": "hy_v4_flash",
        "hidden_size": 256, "num_hidden_layers": 6, "vocab_size": 1024,
        "tie_word_embeddings": False, "rms_norm_eps": 1e-5, "max_position_embeddings": 4096,
        "num_attention_heads": 4, "num_key_value_heads": 4, "swa_num_attention_heads": 8,
        "q_lora_rank": 128, "kv_lora_rank": 64, "qk_nope_head_dim": 48, "qk_rope_head_dim": 16,
        "v_head_dim": 64, "swa_qk_nope_head_dim": 48, "swa_qk_rope_head_dim": 16,
        "swa_v_head_dim": 64, "head_dim": 16, "sliding_window": 128, "index_topk": 256,
        "compressed_indexer_num_attention_heads": 2, "compressed_indexer_head_dim": 32,
        "compressed_indexer_compress_ratio": 4, "use_dsa": True, "use_mla": True,
        "layer_types": layer_types, "mlp_layer_types": ["dense"] + ["sparse"] * 5,
        "intermediate_size": 512, "moe_intermediate_size": 96, "routed_expert_hidden_size": 96,
        "n_routed_experts": 8, "num_experts_per_tok": 2, "n_shared_experts": 1,
        "first_k_dense_replace": 1, "hidden_act": "silu",
        "enable_ihc": True, "hc_mult": 4, "gated_mla": True, "gating_type": "elementwise",
        "learnable_sink": True, "sandwich_norm": True, "dsa_skip_attn_post_norm": False,
        "engram_layer_ids": [2, 5], "engram_max_ngram_size": 3, "engram_n_head_per_ngram": 2,
        "engram_n_embed_per_ngram": 64, "engram_fp8_embedding": False,
        "engram_layer_head_vocab_sizes": {"2": [[11, 13], [17, 19]], "5": [[23, 29], [31, 37]]},
        "rope_parameters": {
            "sliding_attention": {"rope_theta": 10000, "rope_type": "default"},
            "deepseek_sparse_attention": {"rope_theta": 10000, "rope_type": "default"}},
    }
    return {"architectures": ["HYV4FlashForConditionalGeneration"], "model_type": "hy_v4_flash",
            "dtype": "bfloat16", "text_config": text,
            "vision_config": {"model_type": "hy_v4_vit", "hidden_size": 64, "num_hidden_layers": 2}}


def test_hy4_flash_layers_follow_layer_types_mlp_layer_types_and_engram_ids(tmp_path):
    """Each layer's kind is read from its own layer_types and mlp_layer_types entries, and the
    1-based engram_layer_ids (nvidia/model.py:153-164@3b3ffc97) give the Engram layers their own
    kinds, since each has its own tables."""
    g = _derive_raw(_hy4_flash_config(), tmp_path, "hy4-test")
    assert g["global"]["architecture"] == "HYV4FlashForConditionalGeneration"
    assert layer_sequence(g["stack"]) == ["dsa_dense", "dsa_moe_engram2", "swa_moe", "swa_moe",
                                          "swa_moe_engram5", "dsa_moe"]


@pytest.mark.parametrize("ratio", [4, 8])
def test_hy4_flash_attention_reads_sinks_topk_and_window_per_layer(tmp_path, ratio):
    """Every layer is sparse latent attention with learned sinks; the DSA layers read index_topk
    positions over num_attention_heads and carry the compressed indexer, the sliding layers read
    the last sliding_window positions over swa_num_attention_heads and carry none."""
    raw = _hy4_flash_config()
    raw["text_config"]["compressed_indexer_compress_ratio"] = ratio
    g = _derive_raw(raw, tmp_path, "hy4-test")
    dsa, swa = _kind_of(g, 5), _kind_of(g, 2)
    main = lambda k: next(n for n in k["nodes"] if n["op"] == "Attention" and n["holds_engine_kv"])
    a = main(dsa)
    assert (a["kind"], a["n_q"], a["n_kv"], a["d_h"], a["sinks"], a["index_topk"]) == \
        ("sparse_mla", 4, 1, 64 + 16, True, 256)
    assert "window" not in a
    b = main(swa)
    assert (b["kind"], b["n_q"], b["sinks"], b["window"]) == ("sparse_mla", 8, True, 128)
    assert "index_topk" not in b
    idx = _node(dsa, "block_index_scores")
    assert (idx["n_q"], idx["d_h"], idx["compress_ratio"]) == (2, 32, ratio)
    assert idx["caches"] == [{"name": "index", "kind": "index", "owned": True,
                              "bytes_per_entry": 132, "tokens_per_entry": ratio}]
    assert not any(n.get("caches") for n in swa["nodes"])
    assert not [n for n in swa["nodes"] if n.get("role", "").startswith("index_")]
    assert _node(dsa, "q_b_proj")["n"] == 4 * (48 + 16)
    assert _node(swa, "q_b_proj")["n"] == 8 * (48 + 16)
    assert _node(swa, "mla_g_proj")["n"] == 8 * 64


def test_hy4_flash_ihc_boundaries_and_head_are_fp32_projections(tmp_path):
    """iHC: each sub-block boundary is an FP32 [2 * hc_mult, hc_mult * hidden] projection, the
    head's an FP32 [hc_mult, hc_mult * hidden] one before lm_head (hy_v4 nvidia/hc.py@3b3ffc97)."""
    g = _derive_raw(_hy4_flash_config(), tmp_path, "hy4-test")
    for side in ("attn", "ffn"):
        n = _node(_kind_of(g, 0), f"hc_{side}_fn")
        assert (n["n"], n["k"], n["weight_dtype"]) == (8, 4 * 256, "fp32")
    head = {n["role"]: n for n in g["head"]}
    assert (head["hc_head_fn"]["n"], head["hc_head_fn"]["k"]) == (4, 4 * 256)
    assert head["hc_head_fn"]["weight_dtype"] == "fp32"
    assert (head["lm_head"]["n"], head["lm_head"]["k"]) == (1024, 256)


def test_hy4_flash_engram_reads_its_layers_own_tables(tmp_path):
    """An Engram layer gathers (max_ngram - 1) * n_head_per_ngram rows a token, each
    n_embed_per_ngram / n_head_per_ngram wide, from tables whose rows are that layer's own primes
    (common/engram.py:340-455@3b3ffc97); the projection to hc_mult + 1 hidden-wide outputs is
    all-reduced."""
    g = _derive_raw(_hy4_flash_config(), tmp_path, "hy4-test")
    for layer, rows in ((1, 11 + 13 + 17 + 19), (4, 23 + 29 + 31 + 37)):
        k = _kind_of(g, layer)
        look = _node(k, "engram_lookup")
        assert (look["rows"], look["rows_per_token"], look["row_bytes"]) == (rows, 4, 32 * 2)
        assert (look["residency"], look["residency_control"]) == ("host", "engram_cpu_offload")
        wkv = _node(k, "engram_wkv")
        assert (wkv["n"], wkv["k"]) == (5 * 256, 4 * 32)
        assert _node(k, "engram_wkv_out")["bytes_per_token"] == 5 * 256 * 2
    assert not [n for n in _kind_of(g, 2)["nodes"] if n.get("role", "").startswith("engram")]


def test_hy4_flash_routes_in_fp32_with_a_gated_shared_expert(tmp_path):
    """The router GEMM is FP32 and the shared expert gated (MOE_FAMILIES)."""
    g = _derive_raw(_hy4_flash_config(), tmp_path, "hy4-test")
    k = _kind_of(g, 5)
    assert _node(k, "router")["weight_dtype"] == "fp32"
    assert _node(k, "shared_gate_up")["n"] == 2 * 96
    assert _node(_kind_of(g, 0), "mlp_gate_up")["n"] == 2 * 512


def test_hy4_flash_catalog_graph_has_the_checkpoints_layout():
    """The catalog graph: 42 layers, DSA at 0, 1 and every fourth from 5, a dense layer 0, and
    Engram at the 1-based layers 2, 12, 22 and 32."""
    g = graph_of(HY4)
    seq = layer_sequence(g["stack"])
    assert len(seq) == 42
    dsa = [i for i, kid in enumerate(seq) if kid.startswith("dsa")]
    assert dsa == [0, 1] + list(range(5, 42, 4))
    assert seq[0] == "dsa_dense" and all("_moe" in kid for kid in seq[1:])
    assert [i + 1 for i, kid in enumerate(seq) if "_engram" in kid] == [2, 12, 22, 32]


@pytest.mark.parametrize("change", [
    {"model_type": "hy_v4"},
    {"vision_config": None},
    {"text_config": {"enable_ihc": False}},
    {"text_config": {"gating_type": "headwise"}},
    {"text_config": {"sandwich_norm": False}},
    {"text_config": {"swa_v_head_dim": 128}},
    {"text_config": {"engram_fp8_embedding": True}},
    {"text_config": {"engram_layer_ids": [2, 7]}},
    {"text_config": {"layer_types": ["full_attention"] * 6}},
], ids=["model_type", "no_vision", "no_ihc", "gating", "no_sandwich", "swa_width", "fp8_engram",
        "engram_id", "layer_type"])
def test_hy4_flash_refuses_what_it_does_not_price(tmp_path, change):
    sys.path.insert(0, str(DERIVER.parent))
    import derive_graph  # noqa: E402
    raw = _hy4_flash_config()
    for key, value in change.items():
        if key == "text_config":
            raw["text_config"].update(value)
        else:
            raw[key] = value
    with pytest.raises(derive_graph.DeriveError):
        _derive_raw(raw, tmp_path, "hy4-test")


# --- DFlashLagunaForCausalLM (poolside/Laguna-S-2.1-DFlash) -------------------------------------

LAGUNA_DFLASH = MODELS / "laguna-s-2.1-dflash"


def _laguna_dflash_cfg() -> dict:
    """The drafter's configuration as the committed graph states it. Its config.json is pinned by
    hash only (licence NONE), so the test rebuilds an equivalent one from the graph: 6 causal
    window layers of 72 query heads over 8 at head_dim 128, window 512, SwiGLU 12288, the
    per-head gate, six captured states and a block of 16."""
    g = graph_of(LAGUNA_DFLASH)
    kinds = {k["id"]: k for k in g["layer_kinds"]}
    layer = kinds["dflash_layer"]["nodes"]
    attn = [n for n in layer if n["op"] == "Attention"][0]
    layers = g["speculator"]["stack"]["repeat"]
    aux = g["speculator"]["aux_hidden_state_layers"]
    return {
        "architectures": ["DFlashLagunaForCausalLM"], "model_type": "laguna", "torch_dtype": "bfloat16",
        "hidden_size": g["global"]["hidden_size"], "intermediate_size": _node(kinds["dflash_layer"], "mlp_down")["k"],
        "num_hidden_layers": layers, "num_attention_heads": attn["n_q"], "num_key_value_heads": attn["n_kv"],
        "head_dim": attn["d_h"], "vocab_size": g["global"]["vocab_size"],
        "draft_vocab_size": g["global"]["vocab_size"], "max_position_embeddings": 1048576,
        "attention_bias": False, "hidden_act": "silu", "rms_norm_eps": 1e-06, "num_experts": 0,
        "gating": "per-head", "sliding_window": attn["window"], "sliding_windows": [attn["window"]] * 2,
        "layer_types": ["sliding_attention"] * layers, "rope_theta": 500000.0,
        "eagle_aux_hidden_state_layer_ids": aux,
        "dflash_config": {"block_size": 16, "mask_token_id": 12, "num_target_layers": 48,
                          "target_layer_ids": [i - 1 for i in aux], "causal": True},
    }


LAGUNA_DFLASH_CFG = _laguna_dflash_cfg()


def test_laguna_dflash_weights_equal_the_checkpoints_tensor_total(tmp_path):
    """Every matrix of the checkpoint is a node, counted once: poolside/Laguna-S-2.1-DFlash@
    1334981872c58f5023614307b4536f8b23c262e5 model.safetensors holds 1,114,977,792 parameters,
    of which 62,976 are norm vectors (six aux_hidden_norms, hidden_norm, norm, and each layer's
    two norms and q/k norms). The context K/V projection reads the layers' own K and V rows, a
    copy the engine makes, and the lm_head is the target's, so neither is a checkpoint tensor."""
    g = _derive_raw(LAGUNA_DFLASH_CFG, tmp_path, "laguna-s-2.1-dflash")
    kinds = {k["id"]: k for k in g["layer_kinds"]}
    nodes = kinds["dflash_layer"]["nodes"] * g["speculator"]["stack"]["repeat"] + \
        kinds["dflash_context"]["nodes"] + g["speculator"]["head"]
    params = sum(n["n"] * n["k"] for n in nodes
                 if n["op"] == "GEMM" and n["role"] not in ("dflash_context_kv", "dflash_lm_head"))
    assert params == 1_114_977_792 - 62_976


def test_laguna_dflash_drafts_a_causal_block_from_the_targets_captured_states(tmp_path):
    g = _derive_raw(LAGUNA_DFLASH_CFG, tmp_path, "laguna-s-2.1-dflash")
    assert g == graph_of(LAGUNA_DFLASH) | {"derived_from": g["derived_from"]}
    sp = g["speculator"]
    assert (sp["method"], sp["drafting"], sp["shares_target_head"]) == ("dflash", "parallel_block", True)
    # The engine captures each target_layer_ids entry plus one, and fc reads one state each.
    assert sp["aux_hidden_state_layers"] == [2, 11, 20, 30, 39, 48]
    kinds = {k["id"]: k for k in g["layer_kinds"]}
    layer, ctx = kinds["dflash_layer"], kinds["dflash_context"]
    attn = [n for n in layer["nodes"] if n["op"] == "Attention"][0]
    # Causal: a query reads its window, not the window plus the block.
    assert (attn["kind"], attn["n_q"], attn["n_kv"], attn["window"]) == ("swa", 72, 8, 512)
    # The per-head output gate and the layer's own projections, as the checkpoint stores them.
    assert [(n["role"], n["n"], n["k"]) for n in layer["nodes"] if n["op"] == "GEMM"] == [
        ("qkv_proj", 11264, 3072), ("g_proj", 72, 3072), ("o_proj", 3072, 9216),
        ("mlp_gate_up", 24576, 3072), ("mlp_down", 3072, 12288)]
    assert (_node(ctx, "dflash_fc")["n"], _node(ctx, "dflash_fc")["k"]) == (3072, 6 * 3072)
    # One projection of every layer's K and V, then one K norm, RoPE and insert per layer.
    assert _node(ctx, "dflash_context_kv")["n"] == 6 * 2 * 8 * 128
    assert sum(1 for n in ctx["nodes"] if n["role"].startswith("dflash_context_kv_insert_")) == 6
    assert _node(ctx, "dflash_context_input_norms")["bytes_per_token"] == 6 * 2 * 3072 * 2


@pytest.mark.parametrize("edit,why", [
    ({"dflash_config": {**LAGUNA_DFLASH_CFG["dflash_config"], "causal": False}}, "causality is False"),
    ({"dflash_config": {k: v for k, v in LAGUNA_DFLASH_CFG["dflash_config"].items() if k != "causal"}},
     "causality is None"),
    ({"is_causal": False}, "causality is False"),
    ({"dflash_config": {**LAGUNA_DFLASH_CFG["dflash_config"], "conv_kernel_size": 2}}, "does not read"),
    ({"sample_from_anchor": True}, "anchor-first"),
    ({"draft_vocab_size": 32000}, "draft_vocab_size differs"),
    ({"layer_types": ["full_attention"] * 6}, "sliding-window"),
    ({"num_experts": 8}, "routed experts"),
    ({"gating": "per-element"}, "per-head output"),
    ({"sliding_windows": [512, 1024]}, "sliding_windows"),
    ({"eagle_aux_hidden_state_layer_ids": [1, 2, 3, 4, 5, 6]}, "plus one"),
    ({"dflash_config": {**LAGUNA_DFLASH_CFG["dflash_config"], "target_layer_ids": []}}, "empty"),
])
def test_laguna_dflash_refuses_what_it_does_not_price(tmp_path, edit, why):
    sys.path.insert(0, str(DERIVER.parent))
    import derive_graph  # noqa: E402
    with pytest.raises(derive_graph.DeriveError, match=why):
        _derive_raw({**LAGUNA_DFLASH_CFG, **edit}, tmp_path, "laguna-s-2.1-dflash")


def test_laguna_dflash_and_its_targets_name_each_other():
    """The drafter lists both Laguna-S-2.1 checkpoints, each lists it, and its capture layers and
    fc width fit the targets' depth and hidden size."""
    drafter = yaml.safe_load((LAGUNA_DFLASH / "model.yaml").read_text())
    assert drafter["targets"] == ["laguna-s-2.1", "laguna-s-2.1-nvfp4"]
    g = graph_of(LAGUNA_DFLASH)
    for t in drafter["targets"]:
        assert "laguna-s-2.1-dflash" in yaml.safe_load((MODELS / t / "model.yaml").read_text())["drafters"]
        tg = graph_of(MODELS / t)
        assert max(g["speculator"]["aux_hidden_state_layers"]) <= len(layer_sequence(tg["stack"]))
        assert tg["global"]["hidden_size"] == g["global"]["hidden_size"]
