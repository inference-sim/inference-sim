"""The Blackwell TRT-LLM MXFP4 grouped ramp (scripts/fit_trtllm_mxfp4_grouped_ramp.py).

What is checked: the split holds out every second geometry whole, whole sweeps (a geometry at one tensor-parallel
width, every token count) are the unit the interval resamples, each Blackwell part carries seven unkeyed `assumed`
entries with an interval that contains the value (the engine release lists no sm_100a or sm_103a MoE build to key them
to, and an unkeyed fit is not `measured`), no Hopper part carries them, and the renderer is idempotent and refuses an
entry of the family it does not maintain.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import yaml

REG = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("fit_mxfp4", REG / "scripts" / "fit_trtllm_mxfp4_grouped_ramp.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
SET = REG / "coefficients" / "cost-model-primitives.yaml"


def committed():
    doc = yaml.safe_load(SET.read_text())
    return [(n, b) for e in doc["coefficients"] for n, b in e.items() if n in mod.NAMES]


def rows(geos, tps, tokens=(1, 8, 64)):
    out = [(g, tp, t) for g in geos for tp in tps for t in tokens]
    return {"hidden_size": np.array([r[0][0] for r in out]), "inter_size": np.array([r[0][1] for r in out]),
            "topk": np.array([r[0][2] for r in out]), "num_experts": np.array([r[0][3] for r in out]),
            "moe_tp_size": np.array([r[1] for r in out]), "moe_ep_size": np.ones(len(out)),
            "num_tokens": np.array([r[2] for r in out])}, out


def test_the_split_holds_out_every_second_geometry_whole():
    geos = [(h, i, 6, 256) for h in (2048, 3072, 4096) for i in (512, 1024)]
    r, out = rows(geos, (1, 2))
    held = mod.geometry_split(r)
    for j, g in enumerate(sorted(set(geos))):
        mine = [held[k] for k, row in enumerate(out) if row[0] == g]
        assert all(m == (j % 2 == 1) for m in mine), (g, mine)


def test_a_sweep_is_one_geometry_at_one_width_across_its_token_counts():
    geos = [(4096, 2048, 6, 256), (7168, 3072, 6, 384)]
    r, out = rows(geos, (1, 4))
    ids = mod.sweep_ids(r)
    assert len(set(ids)) == 4
    for k, row in enumerate(out):
        assert len({ids[j] for j, o in enumerate(out) if o[:2] == row[:2]}) == 1


def test_each_blackwell_part_has_seven_unkeyed_assumed_entries_with_an_interval():
    got = committed()
    for chip in ("b200", "b300", "gb200-nvl72", "gb300"):
        mine = [(n, b) for n, b in got if b["scope"] == {"hardware": [chip]}]
        assert sorted(n for n, _ in mine) == sorted(mod.NAMES), (chip, [n for n, _ in mine])
        for n, b in mine:
            assert b["method"] == "assumed" and b["fitted"] is False and not b.get("kernel_impls"), (chip, n)
            lo, hi = b["ci95"]
            assert lo <= b["value"] <= hi, (chip, n, b["value"], b["ci95"])
    assert not any(b["scope"].get("hardware", [None])[0] in ("h100", "h200") for n, b in got)


def test_the_renderer_is_idempotent_and_refuses_a_stranger():
    held = {"new": (1.225, 0.95), "old": (1.82, 0.55), "n": 216}
    fit = {"sku": "b200_sxm", "chip": "b200", "eps": 0.35, "mh": 1, "floor_us": 25.0, "err": 1.2, "n": 324,
           "geoms": 3, "g1": 1.24, "g2": 1.47, "ci": {"eps": (0.265, 0.435), "mh": (1, 1), "floor": (19.5, 30.5), "g1": (1.19, 1.33), "g2": (1.29, 1.75)}, "peak_tf": 4500.0,
           "train": held, "held": held, "held_geoms": [(4096, 2048, 6, 256)], "extra": {}, "ok": True}
    stub = "kind: CoefficientSet\n\ncoefficients:\n  - gemm_eps_max_fp8:\n      value: 0.7\n      scope: {hardware: [b200]}\n"
    out = mod.render(stub, [fit])
    for n in mod.NAMES:
        assert f"  - {n}:\n" in out
    assert mod.render(out, [fit]) == out
    stranger = stub + f"  - {mod.NAMES[0]}:\n      value: 0.5\n      scope: {{hardware: [h200]}}\n"
    with pytest.raises(SystemExit):
        mod.render(stranger, [fit])
