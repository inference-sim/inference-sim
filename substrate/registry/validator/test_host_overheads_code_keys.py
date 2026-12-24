"""The engine-path coefficients are keyed by the code that does the work (M3.2 Table W row 6).

Every entry of cost-model-host-overheads.yaml prices work in an engine's host, scheduler or launch
path, so each states the chips' host CPU (scope.host_cpu) and the CodeIDs of the two engines'
code-path tables (code_ids, inputs/engine_code_ids.json). What is checked:

  - nothing else changed: every value, unit, method, interval and transfer is carried to its new key
    unchanged, against a snapshot of the file before it was keyed (testdata/host_overheads_before_code_keys.json);
  - the keys are the ones the catalog and the engines state, so a refit engine or a new chip cannot
    leave a stale key behind (the writer's --check is the same comparison);
  - every entry is keyed, and keyed by the path its name prices.
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml

REG = Path(__file__).resolve().parent.parent
INPUT = json.loads((REG / "inputs" / "engine_code_ids.json").read_text())
SNAPSHOT = json.loads((Path(__file__).parent / "testdata" / "host_overheads_before_code_keys.json").read_text())
CURRENT = yaml.safe_load((REG / "coefficients" / "cost-model-host-overheads.yaml").read_text())["coefficients"]

HOST = {"host_admission_per_request", "host_admission_per_token", "host_admission_per_token_rust_frontend",
        "host_output_token", "host_completion", "host_step_per_request", "engine_step_device_overhead", "engine_step_factor"}
GRAPHS = {"host_launch_eager_per_layer", "host_launch_eager_per_kernel", "host_launch_per_kernel",
          "host_launch_blocking_per_kernel", "host_replay_graph_per_step"}


# Entries the file gained after the snapshot was taken. Each is checked by the other tests here (keyed,
# scoped to its chips' host CPU) but has no snapshot value to be carried unchanged from.
ADDED_AFTER_SNAPSHOT = {
    ("host_admission_per_request", ("a100-80", "a100-sxm", "b300", "gb200-nvl72", "gb300", "h100", "h200", "l40s", "rtx6000pro-server"), (), "assumed"):
        "SGLang's 40 ms on every part but B200, split from vLLM's entry when SGLang's B200 value was measured",
    ("host_admission_per_request", ("b200",), (), "calibrated"):
        "SGLang's admission delay on B200, fitted on fit-role concurrency-1 units only",
    ("host_admission_per_request", ("b200", "b300", "h100", "h200"), (), "transferred"):
        "vLLM's admission delay, fitted on fit-role concurrency-1 units of host CodeID 1226cbf6d263 only, scoped to the four parts with residuals; replaces the assumed 40 ms the snapshot holds; at vLLM 3b3ffc977c2a a transfer to the changed host path (inference-sim#2890)",
    ("host_admission_per_request", ("a100-80", "a100-sxm", "l40s", "rtx6000pro-server"), (), "transferred"):
        "the same value on the x86 parts with no residual, transferred from the calibrated entry (VAL-10: a calibrated scope is the parts its fit covers)",
    ("host_admission_per_request", ("gb200-nvl72", "gb300"), (), "assumed"):
        "the same value on the Grace parts, assumed: a different CPU architecture from the fitted x86 parts (VAL-10)",
    ("host_launch_eager_per_kernel", ("h200",), ("deepseek-v4-pro",), "calibrated"):
        "row 29: DeepSeek-V4-Pro's uncompiled prefill dispatch on H200, fitted on fit-role units only",
    ("host_launch_blocking_per_kernel", ("h200",), ("kimi-k3",), "calibrated"):
        "the launch round trip of a run that states CUDA_LAUNCH_BLOCKING=1, calibrated on one Kimi-K3 H200 deployment, not held out",
    ("host_admission_per_token", ("a100-80", "a100-sxm", "b200", "b300", "gb200-nvl72", "gb300", "h100", "h200", "l40s", "rtx6000pro-server"), ("tokenizer:757622126525aeeb131756849d93298070ff3f0319c455ec8c5bb0f6b1cebbe8",), "assumed"):
        "the frontend's tokenizer rate of this tokenizer, timed on an Apple M5 Max (internal experiments) and assumed on serving hosts; the generic assumed entry stays for other tokenizers",
    ("host_admission_per_token", ("a100-80", "a100-sxm", "b200", "b300", "gb200-nvl72", "gb300", "h100", "h200", "l40s", "rtx6000pro-server"), ("tokenizer:bb1f1626cf01448f1e3b6036d0a061ffc66c91d9046aada14ea23a5441b5ad6e",), "assumed"):
        "the frontend's tokenizer rate of this tokenizer, timed on an Apple M5 Max (internal experiments) and assumed on serving hosts; the generic assumed entry stays for other tokenizers",
    ("host_admission_per_token", ("a100-80", "a100-sxm", "b200", "b300", "gb200-nvl72", "gb300", "h100", "h200", "l40s", "rtx6000pro-server"), ("tokenizer:0614fe83cadab421296e664e1f48f4261fa8fef6e03e63bb75c20f38e37d07d3",), "assumed"):
        "the frontend's tokenizer rate of this tokenizer, timed on an Apple M5 Max (internal experiments) and assumed on serving hosts; the generic assumed entry stays for other tokenizers",
    ("host_admission_per_token", ("a100-80", "a100-sxm", "b200", "b300", "gb200-nvl72", "gb300", "h100", "h200", "l40s", "rtx6000pro-server"), ("tokenizer:b6c497a7469b33ced9c38afb1ad6e47f03f5e5dc05f15930799210ec050c5103",), "assumed"):
        "the frontend's tokenizer rate of this tokenizer, timed on an Apple M5 Max (internal experiments) and assumed on serving hosts; the generic assumed entry stays for other tokenizers",
    ("host_admission_per_token", ("a100-80", "a100-sxm", "b200", "b300", "gb200-nvl72", "gb300", "h100", "h200", "l40s", "rtx6000pro-server"), ("tokenizer:c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b",), "assumed"):
        "DeepSeek-V4.1's frontend admission rate, re-keyed from the model name to its tokenizer (same value and evidence)",
    ("host_admission_per_request", ("a100-80", "a100-sxm", "b200", "b300", "gb200-nvl72", "gb300", "h100", "h200", "l40s", "rtx6000pro-server"), ("tokenizer:c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b",), "not_charged"):
        "DeepSeek-V4.1's zero fixed admission cost, re-keyed from the model name to its tokenizer (same value and evidence)",
    ("host_admission_per_token_rust_frontend", ("a100-80", "a100-sxm", "b200", "b300", "gb200-nvl72", "gb300", "h100", "h200", "l40s", "rtx6000pro-server"), ("tokenizer:c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b",), "assumed"):
        "the Rust frontend's rate, re-keyed by the DeepSeek-V4.1 tokenizer (design 9); the value is unchanged",
    ("host_admission_per_token", ("gb200-nvl72",), ("tokenizer:c93b11a3d64e1cd925d2264178fce1741f31bf44d20ee1f2259ea2bdd01f8282",), "measured"):
        "Ergo's per-token render cost, measured by the serving engine's render timer on GB200 NVL72 (scripts/fit_ergo_admission.py); the generic assumed entry stays for other tokenizers and parts",
    ("host_launch_per_kernel", ("b60",), (), "assumed"):
        "Intel Arc Pro B60 x86 host kernel launch/dispatch gap calibration",
    ("host_admission_per_token", ("b60",), (), "not_charged"):
        "Intel Arc Pro B60 x86 host overhead calibration",
    ("host_admission_per_request", ("b60",), (), "not_charged"):
        "Intel Arc Pro B60 x86 host overhead calibration",
    ("host_output_token", ("b60",), (), "not_charged"):
        "Intel Arc Pro B60 x86 host overhead calibration",
    ("host_completion", ("b60",), (), "not_charged"):
        "Intel Arc Pro B60 x86 host overhead calibration",
    ("host_launch_eager_per_kernel", ("b60",), (), "not_charged"):
        "Intel Arc Pro B60 x86 host overhead calibration",
    ("host_step_per_request", ("b60",), (), "not_charged"):
        "Intel Arc Pro B60 x86 host overhead calibration",
    ("host_replay_graph_per_step", ("b60",), (), "not_charged"):
        "Intel Arc Pro B60 x86 host overhead calibration",
}


# Snapshot entries a later change replaced by an entry of another method (listed in ADDED_AFTER_SNAPSHOT).
REPLACED_AFTER_SNAPSHOT = {
    ("host_admission_per_request", ("a100-80", "a100-sxm", "b200", "b300", "gb200-nvl72", "gb300", "h100", "h200", "l40s", "rtx6000pro-server"), (), "assumed"):
        "vLLM's assumed 40 ms, replaced by the measured entry",
    ("host_admission_per_token", ("a100-80", "a100-sxm", "b200", "b300", "gb200-nvl72", "gb300", "h100", "h200", "l40s", "rtx6000pro-server"), ("deepseek-v4.1-flash",), "assumed"):
        "re-keyed by the DeepSeek-V4.1 tokenizer (design 9): the value is carried to that key unchanged",
    ("host_admission_per_request", ("a100-80", "a100-sxm", "b200", "b300", "gb200-nvl72", "gb300", "h100", "h200", "l40s", "rtx6000pro-server"), ("deepseek-v4.1-flash",), "not_charged"):
        "re-keyed by the DeepSeek-V4.1 tokenizer (design 9): the value is carried to that key unchanged",
    ("host_admission_per_token_rust_frontend", ("a100-80", "a100-sxm", "b200", "b300", "gb200-nvl72", "gb300", "h100", "h200", "l40s", "rtx6000pro-server"), ("deepseek-v4.1-flash",), "assumed"):
        "re-keyed by the DeepSeek-V4.1 tokenizer (design 9): the value is carried to that key unchanged",
}


# Entries measured on one engine's code state that engine's CodeID alone (a `# engine:` line in the
# entry; scripts/emit_host_overheads_scope.py writes the key from it).
ALL_PARTS = ("a100-80", "a100-sxm", "b200", "b300", "gb200-nvl72", "gb300", "h100", "h200", "l40s", "rtx6000pro-server")
ENGINE_SCOPED = {
    ("host_launch_per_kernel", ("b60",), "assumed"): ["vllm"],
    ("host_admission_per_token", ("b60",), "not_charged"): ["vllm"],
    ("host_admission_per_request", ("b60",), "not_charged"): ["vllm"],
    ("host_output_token", ("b60",), "not_charged"): ["vllm"],
    ("host_completion", ("b60",), "not_charged"): ["vllm"],
    ("host_launch_eager_per_kernel", ("b60",), "not_charged"): ["vllm"],
    ("host_step_per_request", ("b60",), "not_charged"): ["vllm"],
    ("host_replay_graph_per_step", ("b60",), "not_charged"): ["vllm"],
    ("host_admission_per_request", ("b200", "b300", "h100", "h200"), "transferred"): ["vllm"],
    ("host_admission_per_request", ("a100-80", "a100-sxm", "l40s", "rtx6000pro-server"), "transferred"): ["vllm"],
    ("host_admission_per_request", ("gb200-nvl72", "gb300"), "assumed"): ["vllm"],
    ("host_admission_per_request", tuple(p for p in ALL_PARTS if p != "b200"), "assumed"): ["sglang"],
    ("host_admission_per_request", ("b200",), "calibrated"): ["sglang"],
    ("host_admission_per_token", ("gb200-nvl72",), "measured"): ["vllm"],
}


def _code_id(engine: str, path: str) -> str:
    return INPUT["engines"][engine][path]


def _chip_cpu(chip: str) -> str:
    return yaml.safe_load((REG.parent / "catalog" / "hardware" / f"{chip}.yaml").read_text())["HostCPU"].lower()


def _split(entry: dict) -> tuple[str, dict]:
    ((name, body),) = entry.items()
    return name, body


def _identity(name: str, body: dict) -> tuple:
    sc = body["scope"]
    return (name, tuple(sc.get("hardware", ())), tuple(sc.get("model", ())) + tuple("tokenizer:" + t for t in sc.get("tokenizer", ())), body["method"])


def test_every_value_is_carried_to_its_new_key_unchanged():
    before = {_identity(e["name"], e): e for e in SNAPSHOT["entries"]}
    assert set(REPLACED_AFTER_SNAPSHOT) <= set(before), "a listed replaced entry is not in the snapshot"
    before = {k: v for k, v in before.items() if k not in REPLACED_AFTER_SNAPSHOT}
    after = {}
    for e in CURRENT:
        name, body = _split(e)
        key = _identity(name, body)
        assert key not in after, f"{key} is stated twice"
        after[key] = body
    assert set(ADDED_AFTER_SNAPSHOT) <= set(after), "a listed later addition is gone"
    assert not set(ADDED_AFTER_SNAPSHOT) & set(before), "a listed later addition is in the snapshot"
    assert set(before) == set(after) - set(ADDED_AFTER_SNAPSHOT), "an entry was added, dropped or re-scoped"
    for key, old in before.items():
        new = dict(after[key])
        new.pop("rationale", None)
        new.pop("sources", None)
        new.pop("code_ids")
        new["scope"] = {k: v for k, v in new["scope"].items() if k != "host_cpu"}
        want = {k: v for k, v in old.items() if k != "name"}
        assert new == want, f"{key}: a field other than the keys changed"


def test_host_cpu_is_the_cpu_of_the_chips_the_entry_names():
    for e in CURRENT:
        name, body = _split(e)
        # An entry that names no hardware applies to every part, so it states every host CPU the catalog's parts run on.
        chips = body["scope"].get("hardware") or [p.stem for p in (REG.parent / "catalog" / "hardware").glob("*.yaml")]
        want = sorted({_chip_cpu(c) for c in chips})
        assert sorted(body["scope"]["host_cpu"]) == want, f"{name} {body['scope'].get('hardware', 'every part')}"


def test_every_entry_is_keyed_by_the_code_path_its_name_prices():
    seen = set()
    for e in CURRENT:
        name, body = _split(e)
        path = "host" if name in HOST else "graphs"
        assert name in HOST | GRAPHS, f"{name} is bound to no code path; bind it in coefficient.CodePathOf"
        engines = ENGINE_SCOPED.get((name, tuple(body["scope"].get("hardware", ())), body["method"]), list(INPUT["engines"]))
        want = sorted(_code_id(eng, path) for eng in engines)
        assert sorted(body["code_ids"]) == want, name
        seen.add(name)
    assert seen <= HOST | GRAPHS


def test_the_two_engines_state_different_code_for_the_two_paths():
    ids = {(e, p): _code_id(e, p) for e in INPUT["engines"] for p in ("host", "graphs")}
    assert len(set(ids.values())) == 4, ids
    assert len(INPUT["engines"]) == 2
