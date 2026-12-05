"""The calibration-overlay writer (scripts/write_calibration_overlay.py) on synthetic serving runs of known overhead.

What is checked is when an overlay is written and what it holds: runs of one image that all take a known time per step beyond
BLIS's price give that value; a stalled run does not move it; an image with too few fit runs, or whose runs are not slower than
BLIS, gets no overlay; held-out runs never enter the value; and the written file is one entry of the cost-model-host-overheads
set, calibrated, keyed by chip and the engine's host code identity.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import random
import subprocess
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent.parent / "scripts"
SCRIPT = HERE / "write_calibration_overlay.py"


def runs(path: Path, groups: dict[tuple[str, str], tuple[float, int, int]], stalled: int = 0, seed: int = 5) -> None:
    """groups: (image, chip) -> (overhead ms, fit runs, held-out runs)."""
    rng = random.Random(seed)
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run_id", "image", "hardware", "measured_step_ms", "blis_step_ms", "role"])
        for (image, chip), (over, nfit, nheld) in groups.items():
            for i in range(nfit + nheld):
                blis = rng.uniform(5, 40)
                w.writerow([f"{image}-{i}", image, chip, blis + over + rng.uniform(-0.05, 0.05), blis, "fit" if i < nfit else "heldout"])
            for i in range(stalled):
                blis = rng.uniform(5, 40)
                w.writerow([f"{image}-stall{i}", image, chip, blis * 20, blis, "fit"])


def write(tmp: Path, csv_path: Path) -> str:
    out = subprocess.run([sys.executable, str(SCRIPT), "--runs", str(csv_path), "--out", str(tmp / "out")],
                         capture_output=True, text=True, check=True)
    return out.stdout


def entry(tmp: Path, image: str, chip: str) -> dict:
    d = tmp / "out" / f"{image}__{chip}"
    doc = yaml.safe_load((d / "coefficients" / "cost-model-host-overheads.yaml").read_text())
    assert doc["kind"] == "CoefficientSet" and doc["name"] == "cost-model-host-overheads"
    [c] = doc["coefficients"]
    return c["engine_step_device_overhead"] | {"_prov": json.loads((d / "provenance.json").read_text())}


def test_runs_of_one_image_give_its_overhead_and_a_stalled_run_does_not_move_it(tmp_path):
    p = tmp_path / "runs.csv"
    runs(p, {("img-a", "b200"): (2.0, 12, 6)}, stalled=2)
    write(tmp_path, p)
    e = entry(tmp_path, "img-a", "b200")
    assert abs(e["value"] - 2000) < 60, e["value"]
    assert e["method"] == "calibrated" and e["fitted"] is True and e["units"] == "us_per_step"
    assert e["scope"]["hardware"] == ["b200"] and e["code_ids"]
    assert e["_prov"]["screened"] == 2 and e["_prov"]["fit_runs"] == 12
    assert e["_prov"]["heldout_step_mdape_after"] < e["_prov"]["heldout_step_mdape_before"]


def test_no_overlay_for_too_few_runs_or_for_an_image_blis_already_prices_slower(tmp_path):
    p = tmp_path / "runs.csv"
    runs(p, {("img-few", "b200"): (2.0, 3, 0), ("img-fast", "h200"): (-1.0, 10, 0)})
    out = write(tmp_path, p)
    assert not (tmp_path / "out" / "img-few__b200").exists() and not (tmp_path / "out" / "img-fast__h200").exists()
    assert "fewer than" in out and "already at or above" in out


def test_held_out_runs_never_enter_the_value(tmp_path):
    p = tmp_path / "runs.csv"
    with p.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run_id", "image", "hardware", "measured_step_ms", "blis_step_ms", "role"])
        for i in range(6):
            w.writerow([f"f{i}", "img-h", "b300", 11.0, 10.0, "fit"])
        for i in range(50):
            w.writerow([f"h{i}", "img-h", "b300", 20.0, 10.0, "heldout"])
    write(tmp_path, p)
    assert entry(tmp_path, "img-h", "b300")["value"] == 1000.0
