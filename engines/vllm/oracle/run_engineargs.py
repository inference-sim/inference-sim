# Original to blis-vllm.
"""Tier 1, the dynamic half: run engine blocks through vLLM's own
EngineArgs(...).create_engine_config() and record whether it accepts each and the values it
resolves (vllm/engine/arg_utils.py@3b3ffc97).

The rules packs are compared with the release's source text by their MatchSource tests; this
runs the same settings through the release's configuration classes, so a refusal or a default the
pack gets wrong, or states from a misreading of the source, shows as a difference. The Go side
(core/vllm TestEngineArgsAgainstVLLM) resolves the same cases with the factory.

async_scheduling is not recorded as a resolved value: the CPU platform turns it off after the
configuration resolves it (vllm/platforms/cpu.py:357-360@3b3ffc97, listed in oracle/mocks.json),
so the CPU answer is the platform's and not the engine's. Its refusals are recorded.

Usage: python -I oracle/run_engineargs.py <vllm checkout> <cases.json> > trace.json
       python -I oracle/run_engineargs.py --key-names <vllm checkout> <keys.json> > names.json
       python -I oracle/run_engineargs.py --key-names-source <vllm checkout> <keys.json> > names.json
(the second form asks, for the engine block's keys, whether EngineArgs takes each name; the
third answers the same from the checkout's source text alone, without importing vLLM, for a
checkout the oracle environment cannot import: the commit the engine models, which is newer than
the release the environment installs. On the release it can import, the two forms must agree.)
cases.json holds {"cases": [{"name", "args"}]}: args are EngineArgs keyword arguments. The model is
facebook/opt-125m (a configuration only, no weights are read), the CPU platform.
"""
import json
import os
import sys


def key_names(vllm_root: str, keys_path: str) -> dict:
    """Whether each engine-block key is a name vLLM's EngineArgs takes (blis-vllm#93).

    keys_path holds {"top": [...], "nested": {"compilation_config": ["cudagraph_mode", ...]}}.
    A top-level key is an EngineArgs field, or an environment variable (env's own keys are not
    checked here); a nested key is a field of the config class the EngineArgs field of that name
    is built from, which is read from the dataclass the field's annotation names.
    """
    import dataclasses
    import typing

    if vllm_root not in sys.path:
        sys.path.append(vllm_root)
    from vllm.engine.arg_utils import EngineArgs  # noqa: E402

    with open(keys_path) as f:
        want = json.load(f)
    fields = {f.name: f for f in dataclasses.fields(EngineArgs)}
    out = {"top": {k: k in fields for k in want["top"]}, "nested": {}}
    # The class behind each config-object argument is the one VllmConfig holds it as, found by the
    # name vLLM gives it: the config object's argument name, camel-cased ("kv_events_config" is
    # KVEventsConfig, "eplb_config" is EPLBConfig). Matching is by lower-cased letters.
    import vllm.config as vc  # noqa: E402

    by_letters = {n.lower(): getattr(vc, n) for n in dir(vc) if n.endswith("Config")}
    classes = {g: by_letters.get(g.replace("_", "")) for g in want["nested"]}
    # A field whose annotation names a dataclass (quantization_config is "dict[str, Any] |
    # QuantizationConfigArgs | None", vllm/engine/arg_utils.py:626@3b3ffc97) is read from that class:
    # the camel-case rule finds no class for it.
    import re  # noqa: E402

    for g in want["nested"]:
        f = fields.get(g)
        ann = f.type if f is not None and isinstance(f.type, str) else (repr(f.type) if f is not None else "")
        mods = [vc] + [m for n, m in sorted(sys.modules.items()) if n.startswith("vllm.config.") and m is not None]
        for name in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", ann):
            c = next((getattr(m, name) for m in mods if hasattr(m, name)), None)
            if c is not None and (getattr(c, "__dataclass_fields__", None) or getattr(c, "model_fields", None)):
                classes[g] = c
                break
    for g, leaves in want["nested"].items():
        cls = classes.get(g)
        known = set()
        if cls is not None:
            known = set(getattr(cls, "model_fields", {}) or {}) | set(getattr(cls, "__dataclass_fields__", {}) or {})
        out["nested"][g] = {leaf: leaf in known for leaf in leaves}
    return out


def key_names_source(vllm_root: str, keys_path: str) -> dict:
    """key_names from the source text: the annotated fields of class EngineArgs in
    vllm/engine/arg_utils.py, and of the config class (vllm/config/*.py, found by the same
    camel-case rule as key_names) behind each nested group, with the fields of base classes
    defined in the same file."""
    import ast
    import glob

    def fields(classes: dict, name: str, seen=()) -> set:
        node = classes.get(name)
        if node is None or name in seen:
            return set()
        out = {t.target.id for t in node.body if isinstance(t, ast.AnnAssign) and isinstance(t.target, ast.Name)}
        for base in node.bases:
            if isinstance(base, ast.Name):
                out |= fields(classes, base.id, seen + (name,))
        return out

    def classes_of(path: str) -> dict:
        with open(path) as f:
            return {n.name: n for n in ast.parse(f.read()).body if isinstance(n, ast.ClassDef)}

    with open(keys_path) as f:
        want = json.load(f)
    arg_classes = classes_of(os.path.join(vllm_root, "vllm/engine/arg_utils.py"))
    args = fields(arg_classes, "EngineArgs")
    out = {"top": {k: k in args for k in want["top"]}, "nested": {}}
    config_classes, by_name = {}, {}
    for path in sorted(glob.glob(os.path.join(vllm_root, "vllm/config/*.py"))):
        cls = classes_of(path)
        for name in cls:
            by_name[name] = fields(cls, name)
            if name.endswith("Config"):
                config_classes[name.lower()] = by_name[name]
    # The annotation of each EngineArgs field, as source text: a field whose annotation names a
    # config class with fields (quantization_config is "dict[str, Any] | QuantizationConfigArgs |
    # None", vllm/engine/arg_utils.py:626@3b3ffc97) is read from that class, as key_names does.
    annotations = {}
    node = arg_classes.get("EngineArgs")
    for t in (node.body if node is not None else []):
        if isinstance(t, ast.AnnAssign) and isinstance(t.target, ast.Name):
            a = t.annotation
            annotations[t.target.id] = a.value if isinstance(a, ast.Constant) and isinstance(a.value, str) else ast.unparse(a)
    import re

    for g, leaves in want["nested"].items():
        known = config_classes.get(g.replace("_", ""), set())
        for name in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", annotations.get(g, "")):
            if by_name.get(name):
                known = by_name[name]
                break
        out["nested"][g] = {leaf: leaf in known for leaf in leaves}
    return out


def main() -> None:
    if len(sys.argv) > 3 and sys.argv[1] == "--key-names-source":
        print(json.dumps(key_names_source(sys.argv[2], sys.argv[3]), indent=1, sort_keys=True))
        return
    if len(sys.argv) > 3 and sys.argv[1] == "--key-names":
        print(json.dumps(key_names(sys.argv[2], sys.argv[3]), indent=1, sort_keys=True))
        return
    vllm_root, cases_path = sys.argv[1], sys.argv[2]
    if vllm_root not in sys.path:
        sys.path.append(vllm_root)
    os.environ.setdefault("VLLM_LOGGING_LEVEL", "ERROR")
    # The V2 model runner is the only runner (vLLM aac1b2a4f3, "[Core] Remove Model Runner V1"), so
    # no runner is chosen here; core/vllm TestEngineArgsAgainstVLLM's engine block states V2 to match.
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, here)
    from vllm.engine.arg_utils import EngineArgs  # noqa: E402

    with open(cases_path) as f:
        cases = json.load(f)["cases"]
    model = os.environ.get("ORACLE_MODEL", "facebook/opt-125m")
    results = []
    for c in cases:
        args = dict(model=model, enforce_eager=True)
        args.update(c["args"])
        row = {"name": c["name"]}
        try:
            cfg = EngineArgs(**args).create_engine_config()
        except Exception as e:  # noqa: BLE001 - any refusal at start-up is the answer
            row["accepted"] = False
            # The first line of the message after the class name: pydantic's own wording of the rule.
            lines = [ln.strip() for ln in str(e).splitlines() if ln.strip()]
            row["error"] = f"{type(e).__name__}: {' | '.join(lines[:3])}"[:400]
        else:
            s, k = cfg.scheduler_config, cfg.cache_config
            row["accepted"] = True
            row["resolved"] = {
                "max_num_seqs": s.max_num_seqs,
                "max_num_batched_tokens": s.max_num_batched_tokens,
                "max_model_len": cfg.model_config.max_model_len,
                "scheduling_policy": s.policy,
                "enable_chunked_prefill": bool(s.enable_chunked_prefill),
                "long_prefill_token_threshold": s.long_prefill_token_threshold,
                "enable_prefix_caching": bool(k.enable_prefix_caching),
                "block_size": k.block_size,
                "watermark": s.watermark,
                "max_loras": (cfg.lora_config.max_loras if cfg.lora_config is not None else 0),
            }
        results.append(row)
    from run_scheduler import provenance  # noqa: E402

    prov = provenance(vllm_root, cases_path)
    prov["tier"] = 1
    print(json.dumps({"provenance": prov, "cases": results}, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
