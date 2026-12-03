"""The Blackwell CuteDSL MXFP8 dense ramp (scripts/fit_cutedsl_mxfp8_linear_ramp.py).

What is checked: the envelope is the highest fraction of peak at each token count, b200 and b300 each carry two
unkeyed `assumed` entries whose interval contains the value, no other part carries them (the registry has no
rows for the Grace Blackwell parts: the kernel falls back, recorded), and the renderer is idempotent and refuses
an entry of the family it does not maintain.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import yaml

REG = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("fit_cutedsl", REG / "scripts" / "fit_cutedsl_mxfp8_linear_ramp.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
SET = REG / "coefficients" / "cost-model-primitives.yaml"


def committed():
    doc = yaml.safe_load(SET.read_text())
    return [(n, b) for e in doc["coefficients"] for n, b in e.items() if n in mod.NAMES]


def test_the_envelope_is_the_best_fraction_of_peak_at_each_token_count():
    peak = 1e15
    rs = [("m", 8, 1024, 1024, 2 * 8 * 1024 * 1024 / (0.2 * peak)), ("m", 8, 4096, 1024, 2 * 8 * 4096 * 1024 / (0.4 * peak)),
          ("m", 64, 1024, 1024, 2 * 64 * 1024 * 1024 / (0.5 * peak))]
    env = mod.envelope(rs, peak)
    assert env == pytest.approx({8: 0.4, 64: 0.5})


def test_the_ramp_is_recovered_from_a_noiseless_envelope():
    env = {m: 0.5 * m / (m + 200) for m in (1, 4, 16, 64, 256, 1024, 4096, 16384, 65536)}
    eps, mh, res = mod.fit(env)
    assert (eps, mh) == (0.5, 200) and res < 1e-9


def test_b200_and_b300_have_two_unkeyed_assumed_entries_with_an_interval():
    got = committed()
    for chip in ("b200", "b300"):
        mine = [(n, b) for n, b in got if b["scope"] == {"hardware": [chip]}]
        assert sorted(n for n, _ in mine) == sorted(mod.NAMES), (chip, [n for n, _ in mine])
        for n, b in mine:
            assert b["method"] == "assumed" and b["fitted"] is False and not b.get("kernel_impls"), (chip, n)
            lo, hi = b["ci95"]
            assert lo <= b["value"] <= hi, (chip, n, b["value"], b["ci95"])
    assert {b["scope"]["hardware"][0] for _, b in got} == {"b200", "b300"}


def test_the_renderer_is_idempotent_and_refuses_a_stranger():
    fit = {"chip": "b200", "eps": 0.489, "mh": 207, "res": 0.04, "ci": {"eps": (0.42, 0.49), "mh": (203, 434)},
           "peak_tf": 4500.0, "n": 600, "shapes": 8, "held_shapes": 8, "held": (0.067, 0.236), "fp8": (0.767, 180),
           "cross": {"fit on a, scored on b": (0.06, 0.18)}, "ok": True}
    stub = "kind: CoefficientSet\n\ncoefficients:\n  - gemm_eps_max_fp8:\n      value: 0.7\n      scope: {hardware: [b200]}\n"
    out = mod.render(stub, [fit])
    for n in mod.NAMES:
        assert f"  - {n}:\n" in out
    assert mod.render(out, [fit]) == out
    stranger = stub + f"  - {mod.NAMES[0]}:\n      value: 0.5\n      scope: {{hardware: [h200]}}\n"
    with pytest.raises(SystemExit):
        mod.render(stranger, [fit])
