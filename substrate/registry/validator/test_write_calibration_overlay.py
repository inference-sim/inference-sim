"""The calibration-overlay writer (scripts/write_calibration_overlay.py) on synthetic serving runs of a known form.

What is checked is when an overlay is written and what it holds: runs of one model on one chip whose decode steps are
f x BLIS's step + h give that f and h; first-token times at low concurrency give the host term H; rows made with an overlay are refused; a stalled run does not move
them; a deviation key (an image, a month) with few runs keeps the model's factor and one with many its own; too few fit runs, or
an unknown role, give no overlay; held-out runs never enter a value; and the written file holds entries of the
cost-model-host-overheads set, calibrated, scoped to the model and the chip.
"""

from __future__ import annotations

import csv
import json
import random
import subprocess
import sys
from pathlib import Path

import yaml

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "write_calibration_overlay.py"
COLS = ["run_id", "model", "hardware", "deviation", "measured_step_ms", "blis_step_ms", "role",
        "measured_ttft_ms", "blis_ttft_ms", "blis_host_ms"]


def runs(path: Path, groups, stalled: int = 0, seed: int = 5) -> None:
    """groups: (model, chip, deviation) -> (f, h ms, H ms or None, fit runs, held-out runs)."""
    rng = random.Random(seed)
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(COLS)
        for (model, chip, dev), (f, h, H, nfit, nheld) in groups.items():
            for i in range(nfit + nheld):
                blis = rng.uniform(5, 40)
                t = ["", "", ""]
                if H is not None:
                    bt, bh = rng.uniform(60, 200), 40.0
                    t = [H + (bt - bh) + rng.uniform(-0.05, 0.05), bt, bh]
                w.writerow([f"{model}-{dev}-{i}", model, chip, dev, f * blis + h + rng.uniform(-0.02, 0.02), blis,
                            "fit" if i < nfit else "heldout", *t])
            for i in range(stalled):
                blis = rng.uniform(5, 40)
                w.writerow([f"{model}-stall{i}", model, chip, dev, blis * 20, blis, "fit", "", "", ""])


def write(tmp: Path, csv_path: Path, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPT), "--runs", str(csv_path), "--out", str(tmp / "out"), "--engine", "vllm"],
                          capture_output=True, text=True, check=check)


def entries(tmp: Path, *key: str) -> dict:
    d = tmp / "out" / "__".join(key)
    doc = yaml.safe_load((d / "coefficients" / "cost-model-host-overheads.yaml").read_text())
    assert doc["kind"] == "CoefficientSet" and doc["name"] == "cost-model-host-overheads"
    out = {k: v for c in doc["coefficients"] for k, v in c.items()}
    out["_prov"] = json.loads((d / "provenance.json").read_text())
    return out


def test_a_models_runs_give_its_device_factor_step_and_host_terms_and_a_stall_does_not_move_them(tmp_path):
    p = tmp_path / "runs.csv"
    runs(p, {("gpt-oss-120b", "h200", ""): (1.4, 1.5, 12.0, 14, 6)}, stalled=2)
    write(tmp_path, p)
    e = entries(tmp_path, "gpt-oss-120b", "h200")
    f, h, H = e["engine_step_factor"], e["engine_step_device_overhead"], e["host_admission_per_request"]
    assert abs(f["value"] - 1.4) < 0.01 and f["units"] == "dimensionless"
    assert abs(h["value"] - 1500) < 60 and h["units"] == "us_per_step"
    assert abs(H["value"] - 12000) < 200 and H["units"] == "us_per_request"
    for c in (f, h, H):
        assert c["method"] == "calibrated" and c["fitted"] is True and c["code_ids"]
        assert c["scope"]["model"] == ["gpt-oss-120b"] and c["scope"]["hardware"] == ["h200"]
    assert e["_prov"]["screened"] == 2 and e["_prov"]["fit_runs"] == 14
    assert e["_prov"]["heldout_step_mdape_after"] < e["_prov"]["heldout_step_mdape_before"]


def test_a_deviation_with_few_runs_keeps_the_models_factor_and_one_with_many_its_own(tmp_path):
    p = tmp_path / "runs.csv"
    runs(p, {("m", "b200", "2026-06"): (1.2, 0.0, None, 40, 0), ("m", "b200", "2026-07"): (1.2, 0.0, None, 40, 0),
             ("m", "b200", "2026-08"): (2.0, 0.0, None, 2, 0), ("m", "b200", "2026-09"): (2.0, 0.0, None, 200, 0)})
    write(tmp_path, p)
    model = entries(tmp_path, "m", "b200")["engine_step_factor"]["value"]
    few = entries(tmp_path, "m", "b200", "2026-08")["engine_step_factor"]["value"]
    many = entries(tmp_path, "m", "b200", "2026-09")["engine_step_factor"]["value"]
    assert abs(few - model) < abs(few - 2.0), (few, model)
    assert abs(many - 2.0) < 0.05, many
    assert "host_admission_per_request" not in entries(tmp_path, "m", "b200")


def test_no_overlay_for_too_few_runs_and_an_unknown_role_is_refused_by_name(tmp_path):
    p = tmp_path / "runs.csv"
    runs(p, {("few", "b200", ""): (1.2, 0.0, None, 3, 0)})
    out = write(tmp_path, p).stdout
    assert not (tmp_path / "out" / "few__b200").exists() and "fewer than" in out
    q = tmp_path / "bad.csv"
    q.write_text(",".join(COLS) + "\nr1,m,b200,,11,10,train,,,\n")
    r = write(tmp_path, q, check=False)
    assert r.returncode != 0 and "'train'" in r.stderr


def test_held_out_runs_never_enter_a_value(tmp_path):
    p = tmp_path / "runs.csv"
    with p.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(COLS)
        for i in range(6):
            w.writerow([f"f{i}", "m", "b300", "", 11.0, 10.0, "fit", "", "", ""])
        for i in range(50):
            w.writerow([f"h{i}", "m", "b300", "", 20.0, 10.0, "heldout", "", "", ""])
    write(tmp_path, p)
    e = entries(tmp_path, "m", "b300")
    assert abs(e["engine_step_factor"]["value"] - 1.1) < 1e-9 and "engine_step_device_overhead" not in e


def test_rows_from_a_run_made_with_an_overlay_are_refused(tmp_path):
    q = tmp_path / "overlaid.csv"
    q.write_text(",".join(COLS + ["registry_overlay"]) + "\n" +
                 "\n".join(f"r{i},m,b200,,11,10,fit,,,,sha256:abc" for i in range(6)) + "\n")
    r = write(tmp_path, q, check=False)
    assert r.returncode != 0 and "sha256:abc" in r.stderr and not (tmp_path / "out" / "m__b200").exists()
