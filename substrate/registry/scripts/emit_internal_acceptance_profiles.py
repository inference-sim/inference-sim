#!/usr/bin/env python3
"""Generate acceptance profiles from internal deployment measurements.

    emit_internal_acceptance_profiles.py [--check]

The Muse-Spark and AgentX sweeps record accepted drafts by position. Pool
only sweeps of the same deployment and K. The earlier DeepSeek deployment
records acceptance lengths by client count.

$BLIS_CATALOG names the catalog. An empty value selects the default.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent
TARGET = REPO / "acceptance" / "internal-deployment-measurements.yaml"
SET_NAME = "internal-deployment-measurements"
INPUT = REPO / "validator" / "testdata" / "internal" / "muse-dspark-vllm-gb200.json"
# The second input states tokens per verify step at each client count, not counters: the report it
# transcribes gives no draft counts, so it has no per-position rates and its levels are pooled with
# equal weight.
INPUT_LEVELS = REPO / "validator" / "testdata" / "internal" / "deepseek-v41-flash-dspark-vllm-h100.json"
INPUT_AGENTX = INPUT.parent / "deepseek-v41-flash-1017-dspark-sglang-h20.json"
CATALOG = Path(os.environ.get("BLIS_CATALOG") or REPO.parent / "catalog")
SOURCE = "internal deployment measurements"

# Facts of the measurement that no engine counter carries, each with its evidence.
#
# THINKING: the sweep replayed recorded agentic requests that carry no switch turning
# reasoning off, against a server launched with its reasoning parser and effort map, so the
# model reasoned at its default. A reasoning-only reply that reached max_tokens with empty
# content was observed in the same deployment's profiling phase. The counters are not split
# by request, so no thinking-off profile exists.
THINKING = "on"  # the file states it too; they must agree
# CATEGORY: the workload is an agentic coding replay , which is
# a coding workload but not SPEED-Bench's coding prompts, the category InferenceX's profiles
# carry. The key spells it "coding", as the profile set a run selects by.
CATEGORY = "coding"
# TEMPERATURE: the replayed requests state no sampling, so the server's default applies. The
# engine's default is 1.0 unless the checkpoint's generation_config sets another; that file was
# not inspected, so this is the engine default and not a verified value.
TEMPERATURE = 1.0


def rates(sweeps: list[dict], k: int, *, digits: int = 4) -> list[float]:
    drafts = sum(s["drafts"] for s in sweeps)
    for s in sweeps:
        if len(s["accepted_at_position"]) != k:
            raise SystemExit(f"sweep {s['id']}: {len(s['accepted_at_position'])} positions, K is {k}")
    out = [sum(s["accepted_at_position"][i] for s in sweeps) / drafts for i in range(k)]
    if any(a < b for a, b in zip(out, out[1:])):
        raise SystemExit("pooled rates are not non-increasing; the counters are not cumulative")
    return [round(r, digits) for r in out]


def sweep_al(s: dict) -> float:
    return 1 + sum(s["accepted_at_position"]) / s["drafts"]


def check_catalog(d: dict, catalog: Path) -> str:
    names = {p.parent.name for p in (catalog / "models").glob("*/model.yaml")}
    for key in ("model", "drafter"):
        if d[key] not in names:
            raise SystemExit(f"{key} {d[key]!r} is not in the catalog at {catalog}")
    graph = yaml.safe_load((catalog / "models" / d["model"] / "graph.yaml").read_text())
    return graph["global"]["architecture"]


def check_model(d: dict, catalog: Path) -> str:
    names = {p.parent.name for p in (catalog / "models").glob("*/model.yaml")}
    if d["model"] not in names:
        raise SystemExit(f"model {d['model']!r} is not in the catalog at {catalog}")
    graph = yaml.safe_load((catalog / "models" / d["model"] / "graph.yaml").read_text())
    return graph["global"]["architecture"]


def levels_profile(input_path: Path, catalog: Path) -> tuple[dict, list[str]]:
    """The profile of a measurement that states tokens per verify step at each client count."""
    d = json.loads(input_path.read_text())
    arch = check_model(d, catalog)
    if (d["thinking"], d["category"]) != (THINKING, CATEGORY):
        raise SystemExit("the levels file and the emitter disagree on thinking mode or category")
    tps = [lv["tokens_per_step"] for lv in d["levels"]]
    al = round(sum(tps) / len(tps), 2)
    lo, hi = min(tps), max(tps)
    k = d["num_spec_tokens"]
    if not 1 <= al <= k + 1:
        raise SystemExit(f"acceptance length {al} is outside [1, {k + 1}] at K {k}")
    clients = [lv["clients"] for lv in d["levels"]]
    caveats = [
        f"Internal deployment measurements of {d['model']} with its own drafter "
        f"on vLLM, {d['hardware']}. One value, at K {k}, under the standard verifier (vLLM's "
        "default) and the probabilistic draft sampler; it has no per-position rates.",
        f"Covers K {k}, thinking {THINKING} and category {CATEGORY} only: a run at another K "
        "borrows from it by the registry's same-drafter step and takes the value at K "
        f"{k} (above it) or 1 + K(AL-1)/{k} (below it), neither of which was measured.",
        f"The levels (clients {clients[0]} to {clients[-1]}) give tokens per verify step "
        f"{lo:.2f} to {hi:.2f}; the profile is their unweighted mean, {al}. The report gives "
        "no draft counts, so the levels cannot be weighted.",
        "A prefill/decode variant of the same deployment measured "
        f"{d['disaggregated_check']['decode_pod_tokens_per_step'][0]} to "
        f"{d['disaggregated_check']['decode_pod_tokens_per_step'][1]} on its decode pod; it is not pooled.",
        f"Thinking {THINKING} is the server's default reasoning, not a recorded switch.",
        "The workload is an agentic coding replay, which is a coding workload but not "
        "SPEED-Bench's coding prompts that InferenceX's profiles use; the two are not "
        "interchangeable. InferenceX's profile for this model (block verifier, SPEED-Bench) "
        "stays the value of a run that states the block verifier.",
        f"Sampling temperature {TEMPERATURE} is the engine's default for a request that states "
        "none; the checkpoint's own generation configuration was not inspected.",
    ]
    profile = {
        "model": d["model"], "draft_sampler": d["settings"]["draft_sample_method"],
        "verifier": d["settings"]["rejection_sample_method"],
        "engine": d["engine"], "architecture": arch,
        "speculative_method": d["speculative_method"], "num_spec_tokens": k,
        "thinking": THINKING, "category": CATEGORY,
        "acceptance_length": al, "method": "measured",
        "provenance": {
            "source": SOURCE, "benchmark": d["workload"], "hardware": d["hardware"],
            "engine_image": d["engine_image"],
            "settings": {"engine": d["engine"], "draft_sample_method": d["settings"]["draft_sample_method"],
                         "rejection_sample_method": d["settings"]["rejection_sample_method"]},
            "sampling": {"temperature": TEMPERATURE},
        },
    }
    return profile, caveats


def agentx_profiles(input_path: Path, catalog: Path) -> tuple[list[dict], list[str]]:
    """Each AgentX sweep has a different K and gets its own profile."""
    d = json.loads(input_path.read_text())
    arch = check_model(d, catalog)
    device, target = d["hardware"], d["transfer_target"]
    if not (catalog / "hardware" / f"{target}.yaml").is_file():
        raise SystemExit(f"AgentX transfer target {target!r} is not in the catalog")
    sampler = d["settings"]["draft_sample_method"]
    verifier = d["settings"]["rejection_sample_method"]
    profiles = []
    for sweep in d["sweeps"]:
        k, drafts = sweep["num_spec_tokens"], sweep["drafts"]
        counts = sweep["accepted_at_position"]
        if k < 1 or drafts <= 0 or k * drafts != sweep["proposed"]:
            raise SystemExit(f"AgentX K={k}: inconsistent round or proposal count")
        if any(type(n) is not int or not 0 <= n <= drafts for n in counts) or sum(counts) != sweep["accepted"]:
            raise SystemExit(f"AgentX K={k}: inconsistent position counts")
        if sweep["completed"] <= 0 or sweep["cancelled"] < 0:
            raise SystemExit(f"AgentX K={k}: inconsistent request counts")
        profiles.append({
            "model": d["model"], "architecture": arch, "engine": d["engine"],
            "draft_sampler": sampler, "verifier": verifier,
            "speculative_method": d["speculative_method"], "num_spec_tokens": k,
            "thinking": d["thinking"], "category": d["category"],
            "acceptance_length": round(sweep_al(sweep), 6),
            "per_position_rates": rates([sweep], k, digits=6),
            "method": "transferred",
            "transferred_from": (
                f"{d['model']}/{d['speculative_method']}/k{k}/thinking-{d['thinking']}/{d['category']}"
                f"/draft-{sampler}/verify-{verifier}/engine-{d['engine']}"),
            "transfer_rule": f"Use the {device} acceptance length and position rates unchanged on {target}.",
            "rationale": (
                "The checkpoint, workload, sampler and verifier are held fixed. The effect of "
                f"kernel numerics on acceptance has not been measured on {target}."),
            "provenance": {
                "source": f"{SOURCE} ({device}, transferred to {target})",
                "benchmark": d["workload"], "date": d["date"], "prompts": sweep["completed"],
                "engine_image": d["engine_image"], "tp": d["tp"],
                "settings": {**d["settings"], "measured_on": device, "transfer_target": target},
                "sampling": dict(d["sampling"]),
            },
        })
    replay = d["replay"]
    cancelled = ", ".join(f"{s['cancelled']} at K={s['num_spec_tokens']}" for s in d["sweeps"])
    caveats = [
        f"{d['model']} on SGLang used {device} for {d['workload']}. "
        f"The catalog lacks {device}. The transfer to {target} does not restrict lookup to that chip.",
        f"Each K covered one {replay['duration_seconds']}-second window at concurrency "
        f"{replay['concurrency']}. Excluding cancelled requests ({cancelled}) may bias "
        "the sample toward shorter requests.",
        "The run used the SGLang defaults for temperature, top-p and draft sampling. "
        "Block verification was disabled. Thinking was off by default and all completed "
        "responses reported zero reasoning tokens.",
    ]
    return profiles, caveats


def generate(input_path: Path = INPUT, catalog: Path = CATALOG, levels_path: Path = INPUT_LEVELS,
             agentx_path: Path = INPUT_AGENTX) -> str:
    d = json.loads(input_path.read_text())
    k = d["num_spec_tokens"]
    arch = check_catalog(d, catalog)
    r = rates(d["sweeps"], k)
    al = round(1 + sum(r), 3)
    lo, hi = sorted(sweep_al(s) for s in d["sweeps"])
    if (d["thinking"], d["category"]) != (THINKING, CATEGORY):
        raise SystemExit("the counters file and the emitter disagree on thinking mode or category")
    caveats = [
        f"Internal deployment measurements of {d['model']} with the {d['drafter']} "
        f"drafter on vLLM, {d['hardware']}. The profile pools two sweeps of it. "
        f"One value, at K {k}.",
        f"Covers K {k}, thinking {THINKING} and category {CATEGORY} only. It has no value at "
        f"another K, none with thinking off, and none for another category: a run at "
        f"another K borrows from it by the registry's same-drafter step, and one with "
        f"thinking off or another category is refused unless a fallback is stated.",
        f"The two sweeps give acceptance lengths {lo:.2f} and {hi:.2f}; the pooled value is "
        f"{al}. Acceptance varies with load, so a run at one load can sit outside that range: "
        "the profile is the mean over each whole sweep.",
        f"Thinking {THINKING} is the server's default reasoning, not a recorded switch: the "
        "replayed requests carried no setting that turned reasoning off, and the counters are "
        "not split by request.",
        "The workload is an agentic coding replay, which is a "
        "coding workload but not SPEED-Bench's coding prompts that InferenceX's profiles use; "
        "the two are not interchangeable.",
        f"Sampling temperature {TEMPERATURE} is the engine's default for a request that states "
        "none; the checkpoint's own generation configuration was not inspected.",
        "Per-position rates are the pooled drafts accepted at each position over the drafts "
        "verified, under adaptive verification; the engine's logged acceptance rate divides by "
        "the drafts actually proposed and differs from (AL-1)/K.",
    ]
    profile = {
        "model": d["model"], "drafter": d["drafter"],
        "draft_sampler": d["settings"]["draft_sample_method"],
        "verifier": d["settings"]["rejection_sample_method"],
        "engine": d["engine"], "architecture": arch,
        "speculative_method": d["speculative_method"], "num_spec_tokens": k,
        "thinking": THINKING, "category": CATEGORY,
        "acceptance_length": al, "per_position_rates": r, "method": "measured",
        "provenance": {
            "source": SOURCE,
            "benchmark": d["workload"],
            "hardware": d["hardware"],
            "engine_image": d["engine_image"],
            "settings": {"engine": d["engine"], "draft_sample_method": d["settings"]["draft_sample_method"],
                         "rejection_sample_method": d["settings"]["rejection_sample_method"],
                         "adaptive": d["settings"]["enable_adaptive_verification"],
                         "drafts_verified": f"{sum(s['drafts'] for s in d['sweeps']):.10g}"},
            "sampling": {"temperature": TEMPERATURE},
        },
    }
    lvl_profile, lvl_caveats = levels_profile(levels_path, catalog)
    agentx, agentx_caveats = agentx_profiles(agentx_path, catalog)
    doc = {"kind": "AcceptanceProfileSet", "name": SET_NAME,
           "caveats": caveats + lvl_caveats + agentx_caveats,
           "profiles": [profile, lvl_profile, *agentx]}
    header = (
        "# Speculative acceptance, from internal deployment measurements.\n"
        "#\n"
        "# GENERATED by scripts/emit_internal_acceptance_profiles.py from\n"
        "# validator/testdata/internal/muse-dspark-vllm-gb200.json,\n"
        "# validator/testdata/internal/deepseek-v41-flash-dspark-vllm-h100.json and\n"
        f"# validator/testdata/internal/{agentx_path.name}.\n"
        "# Re-run it and commit the diff rather than editing values here;\n"
        "# `emit_internal_acceptance_profiles.py --check` is the drift gate.\n")
    return header + yaml.dump(doc, sort_keys=False, width=88, allow_unicode=True,
                              default_flow_style=False)


def main(argv: list[str]) -> int:
    text = generate().encode("utf-8")
    if argv[1:] == ["--check"]:
        if not TARGET.is_file() or TARGET.read_bytes() != text:
            print(f"{TARGET} differs from what emit_internal_acceptance_profiles.py generates",
                  file=sys.stderr)
            return 1
        return 0
    if argv[1:]:
        print(__doc__, file=sys.stderr)
        return 2
    TARGET.parent.mkdir(exist_ok=True)
    TARGET.write_bytes(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
