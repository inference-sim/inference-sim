# Original to this repository.
"""Tests of the fit tool. Run: python3 -m pytest substrate/tools/frontfit -q

The expected values come from outside the tool: references built inside the tests by plain loops (the pairs a fit reads), the features the stage's Go
tests are held to (substrate/decision/testdata/features.json), and `blis front`'s own reading of the Results in testdata/resultdocs (testdata/points.json,
checked by cmd/front_fit_command_test.go). No test runs the Go binary: a stub script acts as `blis` (make_stub). FRONTFIT_DIR names another copy of frontfit.py to test (the mutation checks use it).
"""
import collections
import copy
import gzip
import json
import math
import os
import platform
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("FRONTFIT_DIR", HERE))
import frontfit as F  # noqa: E402

TESTDATA = os.path.join(HERE, "testdata")
DECISION = os.path.join(HERE, "..", "..", "decision")
COMMIT = "0123456789abcdef0123456789abcdef01234567"


# ------------------------------------------------------------------ the stub blis, the fixture and the ledger
REGISTRY = {"metrics": [
    {"id": "total_tokens_per_second_per_gpu", "statistic": "rate", "unit": "token/s/GPU"},
    {"id": "interactivity_p90", "statistic": "p90", "of": "request", "unit": "token/s", "definition": "1000 / tpot_p90_ms"},
    {"id": "interactivity_p50", "statistic": "p50", "of": "request", "unit": "token/s", "definition": "1000 / tpot_p50_ms"},
    {"id": "ttft_p90_ms", "statistic": "p90", "of": "request", "unit": "ms"},
    {"id": "ttft_p50_ms", "statistic": "p50", "of": "request", "unit": "ms"},
    {"id": "tpot_p90_ms", "statistic": "p90", "of": "request", "unit": "ms"}]}
DEFAULT_FIGURES = {"m_tot": 3.4, "m_act": 3.4, "c_hbm": 80.0, "c_bw": 3.35, "c_fp8": 1.98, "lisl": 7.0, "losl": 6.0}
STUB = """#!{python}
import json, os, sys
here = os.path.dirname(os.path.abspath(__file__))
cfg = json.load(open(os.path.join(here, "stub.json")))
args = sys.argv[1:]
if args[:2] == ["metrics", "--json"]:
    print(json.dumps(cfg["registry"]))
elif args[:2] == ["front", "figures"]:
    rest, models, chips, files, i = args[2:], [], [], [], 0
    while i < len(rest):
        if rest[i] == "--model":
            models.append(rest[i + 1]); i += 2
        elif rest[i] == "--chip":
            chips.append(rest[i + 1]); i += 2
        else:
            files.append(rest[i]); i += 1
    if models or chips:
        print(json.dumps({{"models": {{n: cfg["models"][n] for n in models}}, "chips": {{n: cfg["chips"][n] for n in chips}}}}))
    else:
        pts = {{}}
        for f in files:
            name = json.load(open(f))["name"]
            pts[name] = dict(cfg["defaults"], **cfg["results"].get(name, {{}}))
        print(json.dumps({{"kind": "CaseFigures", "points": pts}}))
else:
    sys.stderr.write("stub blis: unknown command\\n")
    sys.exit(2)
"""


def make_stub(tmp, **update):
    """An executable script acting as `blis` (it runs no Go): `metrics --json`, `front figures FILE...` and `front figures --model .. --chip ..`.
    Its answers are in tmp/stub.json: `registry`, `defaults` and `results` (per Result name) for the operator's points, `models` and `chips`
    (per catalog name) for the table's. A call merges `update` into the file. -> the path of the script."""
    exe, cfg = tmp / "blis", tmp / "stub.json"
    if not exe.exists():
        exe.write_text(STUB.format(python=sys.executable))
        exe.chmod(0o755)
    cur = json.load(open(cfg)) if cfg.exists() else {"registry": REGISTRY, "defaults": DEFAULT_FIGURES, "results": {}, "models": {}, "chips": {}}
    for k, v in update.items():
        cur[k] = dict(cur[k], **v) if isinstance(cur[k], dict) and isinstance(v, dict) and k in ("results", "models", "chips") else v
    json.dump(cur, open(cfg, "w"))
    return exe


def registry_of(tmp):
    return F.load_registry(str(make_stub(tmp)))


def sets_of(registry):
    """The pointer's objective sets: p90 is the stage's; p50 states the median time to first token (and the same X and I)."""
    d = lambda m: dict(metric=m, scope="cluster", definition_sha256=F.definition_sha(registry[m]))
    return {"p90": {"X": d("total_tokens_per_second_per_gpu"), "I": d("interactivity_p90"), "T": d("ttft_p90_ms")},
            "p50": {"X": d("total_tokens_per_second_per_gpu"), "I": d("interactivity_p90"), "T": d("ttft_p50_ms")}}


# ------------------------------------------------------------------ the fixture's rows
GLM_SIZES = (6.612, 3.689)       # the fixture's glm5.2 rows state no model sizes; the catalog stub is given these


def subset_table():
    """The fixture's rows, as a points table now states them: each row has its ledger unit and role (synthetic, kept in roles.json: a committed file may not
    pair an identifier with a role, D4), names the objective set p90, and carries the case figures of its model and chip (the glm5.2 rows had none)."""
    roles = json.load(open(os.path.join(TESTDATA, "subset", "roles.json")))
    out = []
    for ln in open(os.path.join(TESTDATA, "subset", "table.jsonl")):
        r = json.loads(ln)
        r.update(roles[r["id"]], objectives="p90")
        if r["m_tot"] is None:
            r["m_tot"], r["m_act"] = GLM_SIZES
        out.append(r)
    return out


def synthetic_ledger(tmp, rows):
    """A ledger directory, written for the test, in which every unit of `rows` has the role the row states: fit and anchor from the published lists,
    select and held from the legacy sides, and a unit of role `undetermined` on no list. Two sources are training-only (fit, select and validate): each has
    a unit list, and a unit of theirs trains when it is on the published fit list."""
    d = tmp / "ledger"
    (d / "published").mkdir(parents=True, exist_ok=True)
    (d / "units").mkdir(exist_ok=True)
    unit_role = {r["unit"]: r["role"] for r in rows if r.get("unit")}
    lst = lambda role: "".join(f"  - {u}\n" for u, ro in sorted(unit_role.items()) if ro == role)
    (d / "published" / "fit.yaml").write_text("kind: PublishedUnits\nrole: fit\nunits:\n" + lst("fit"))
    (d / "published" / "anchor.yaml").write_text("kind: PublishedUnits\nrole: anchor\nunits:\n" + lst("anchor"))
    side = {"select": "FIT", "fit": "FIT", "held": "HELD", "anchor": "HELD"}
    plain = {r["unit"]: r["role"] for r in rows if r.get("unit") and not r.get("source")}
    (d / "legacy-map.yaml").write_text("kind: LegacyMap\nunits:\n" + "".join(f"  - {u} {side[ro]}\n" for u, ro in sorted(plain.items()) if ro in side))
    with gzip.open(d / "units" / "inferencex.jsonl.gz", "wt") as f:
        for u in sorted(plain):
            f.write(json.dumps({"unit_id": u}) + "\n")
    for src in sorted({r["source"] for r in rows if r.get("source")}):
        with gzip.open(d / "units" / f"{src}.jsonl.gz", "wt") as f:
            for u in sorted({r["unit"] for r in rows if r.get("source") == src}):
                f.write(json.dumps({"unit_id": u}) + "\n")
    train = "      - {role: fit, from: 0, to: 69}\n      - {role: select, from: 70, to: 84}\n      - {role: validate, from: 85, to: 99}\n"
    (d / "ledger.yaml").write_text(
        "kind: Ledger\nrules:\n  inferencex:\n    cut_points:\n      - {role: fit, from: 0, to: 29}\n      - {role: held, from: 50, to: 79}\n"
        "    legacy:\n      FIT:\n        - {role: fit, from: 0, to: 74}\n  # a comment\n"
        "  configiq:\n    cut_points:\n      - {role: fit, from: 0, to: 29}\n      - {role: anchor, from: 80, to: 99}\n"
        "  vllm-ci-perf:\n    cut_points:\n" + train + "  sglang-nightly:\n    cut_points:\n" + train)
    return d


def subset_points(tmp_path=None, rows=None, sets=None):
    """The fixture's points with the keep and role the ledger gives them (a ledger written to match the fixture's synthetic units)."""
    import tempfile
    from pathlib import Path
    tmp = Path(tmp_path or tempfile.mkdtemp())
    rows = rows or subset_table()
    ledger = F.Ledger(str(synthetic_ledger(tmp, rows)))
    out = []
    for r in rows:
        keep, role, why = ledger.classify(r)
        out.append(dict(F.row_of_table(r), keep=keep, role=role, why=why))
    return F.Points(out, sets, F.stage_descriptors(registry_of(tmp)) if sets else None)


MONOTONE = {"XI": (1, 1, 0), "XT": (1, 0, -1), "IT": (0, 1, -1), "XIT": (1, 1, -1)}      # the signs of dX, dI, dT in each front's model


def hand_pairs(P, include, roles=("fit",)):
    """The ordered pairs a fit reads, by plain loops: two points of one case holding the same role in `roles`, both included; inner points first, then
    external points (those of a rule that drops pairs of one configuration dropped). Written without Pairs. -> (ia, ib, simulator-model mask)."""
    out = []
    for ext in (False, True):
        for a in range(P.n):
            for b in range(P.n):
                if a == b or P.ext[a] != ext or P.ext[b] != ext or not (include[a] and include[b]):
                    continue
                if P.case[a] != P.case[b] or P.role[a] != P.role[b] or P.role[a] not in roles:
                    continue
                if ext and P.pair_rule[a] == "different_config" and P.config[a] == P.config[b]:
                    continue
                out.append((a, b, ext or bool(P.ok[a] and P.ok[b])))
    # the order of the shipped writer: the groups of one case and role in order of first appearance of the group, then the pairs inside it
    first = {}
    for a, b, _ in out:
        first.setdefault((P.ext[a], P.case[a], P.role[a]), len(first))
    out.sort(key=lambda t: (bool(P.ext[t[0]]), first[(P.ext[t[0]], P.case[t[0]], P.role[t[0]])]))
    return np.array([t[0] for t in out], int), np.array([t[1] for t in out], int), np.array([t[2] for t in out], bool)


def test_the_models_are_fitted_on_the_fit_pairs_of_one_case_and_nothing_else():
    """Guards #2750: a fit reads only the pairs of two fit-role points of one case. The reference is built here, by plain loops that do not use Pairs:
    its pairs are fitted with fit_model and F.fit_all must give the same predictions, the same row counts and a hash of the same rows."""
    P = subset_points()
    left_out = F.excluded_points(P)
    assert 0 < left_out.sum() < P.n, "the fixture must hold points the ledger leaves out"
    assert set(P.role[~left_out]) == {"fit", "select"}, "only ledger roles fit and select train"
    assert {"fit", "select", "held", "anchor", "undetermined"} <= set(P.role), "the fixture holds a point of every role"
    pairs = F.Pairs(P, F.EPSILON)
    models, fallbacks, digest, record = F.fit_all(pairs, ~left_out, {f: 2 for f in F.FRONTS})
    ia, ib, sim = hand_pairs(P, ~left_out)
    assert len(ia) and set(P.role[ia]) == {"fit"} and (P.case[ia] == P.case[ib]).all()
    X = F.pair_features(P, ia, ib)
    probe = np.concatenate([X, X[::7] * 1.5 + 0.1])
    worst = 0.0
    for f in F.FRONTS:
        y = F.pair_labels(P, ia, ib, f, F.EPSILON)
        for kind, d in (("model", models), ("fallback", fallbacks)):
            keep = sim if kind == "model" else np.ones(len(ia), bool)
            Xk = X[keep].copy()
            if kind == "fallback":
                Xk[:, :3] = np.nan
            ref = F.fit_model(Xk, y[keep], f, F.HPS[2], kind == "model")
            assert record[f"{kind}-{f}"]["rows"] == int(np.isfinite(y[keep]).sum()), (kind, f)
            Xp = probe.copy()
            if kind == "fallback":
                Xp[:, :3] = np.nan
            worst = max(worst, float(np.abs(d[f].predict_proba(Xp)[:, 1] - ref.predict_proba(Xp)[:, 1]).max()))
    # The reference and the writer's fit run in this process on one platform, so their trees are equal wherever the test runs. (The fixture was once
    # compared with a file written on macOS, where the column sampler draws as it does there and not on Linux; that comparison is gone with the file.)
    # What training guarantees on every platform is held as well: monotone in the simulator's differences, and a probability.
    assert worst < 1e-9, worst
    for f, signs in MONOTONE.items():
        c = models[f]
        for col, sgn in enumerate(signs):
            if sgn:
                hi = probe.copy()
                hi[:, col] += 1.0
                assert (sgn * (c.predict_proba(hi)[:, 1] - c.predict_proba(probe)[:, 1])).min() >= -1e-7, (f, col)
        p = c.predict_proba(probe)[:, 1]
        assert ((p >= 0) & (p <= 1)).all()
    h = hand_pairs(P, ~left_out, ("fit", "select"))
    assert len(h[0]) > len(ia), "the fixture holds select pairs, which a fit does not read"


def test_pair_features_equal_the_ones_the_stage_is_held_to():
    fx = json.load(open(os.path.join(DECISION, "testdata", "features.json")))
    assert fx["feats"] == F.FEATS and "src" not in F.FEATS
    rows = []
    for k, p in enumerate(fx["points"]):
        d = dict(p, case="c", group="g", unit=str(k), role="fit", measured=[0, 0, 0], simulated=[p["sim_log_x"], p["sim_log_i"], p["sim_log_t"]], ok=True)
        rows.append(F.row_of_table(d))
    P = F.Points(rows)
    for pr in fx["pairs"]:
        X = F.pair_features(P, np.array([pr["a"]]), np.array([pr["b"]]))[0]
        want = np.array([np.nan if v is None else v for v in pr["x"]], np.float32)
        assert np.allclose(X, want, rtol=1e-6, atol=1e-6, equal_nan=True), (pr["a"], pr["b"])


def test_labels_follow_the_dominance_tolerance():
    rows = [dict(id=str(i), case="c", group="g", unit=str(i), role="fit", measured=m, simulated=None, ok=False, kind=0, lconc=1.0)
            for i, m in enumerate([[1.0, 1.0, 1.0], [1.0 + math.log(1.06), 1.0 + math.log(1.06), 1.0 - math.log(1.06)], [1.0 + math.log(1.04), 1.0, 1.0]])]
    P = F.Points([F.row_of_table(r) for r in rows])
    ia, ib = np.array([1, 2, 0]), np.array([0, 0, 1])
    # point 1 beats 0 by 6% on X, I and T (log T lower is better: stored as -log T above); 2 beats 0 by 4% on X only; 0 does not beat 1
    assert F.pair_labels(P, ia, ib, "XI", 0.05).tolist() == [1.0, 0.0, 0.0]
    assert F.pair_labels(P, ia, ib, "XI", 0.03).tolist() == [1.0, 0.0, 0.0]
    assert F.pair_labels(P, np.array([2]), np.array([0]), "XI", 0.03).tolist() == [0.0]   # 4% on X alone is not better on I
    P.V[0, 2] = np.nan
    assert np.isnan(F.pair_labels(P, np.array([1]), np.array([0]), "XT", 0.05)).all()


# ------------------------------------------------------------------ a Result is read as blis front reads it
def test_results_are_read_as_blis_front_reads_them():
    want = json.load(open(os.path.join(TESTDATA, "points.json")))
    rdir = os.path.join(TESTDATA, "resultdocs")
    seen = 0
    for name, w in want.items():
        doc = F.load_doc(os.path.join(rdir, name + ".json"))
        row = F.operator_row(name, doc, doc, {"role": "fit"}, {})
        got = {"LogX": row["V"][0], "LogI": row["V"][1], "LogT": None if row["V"][2] is None else -row["V"][2]}
        for k in ("LogX", "LogI", "LogT"):
            assert (got[k] is None) == (w[k] is None) and (w[k] is None or abs(got[k] - w[k]) < 1e-12), (name, k)
        for k, col in (("Kind", "kind"), ("TP", "tp"), ("EP", "ep"), ("DP", "dp"), ("GPUs", "gpus"), ("PD", "pd"), ("Spec", "spec"),
                       ("Seqs", "seqs"), ("Btok", "btok"), ("PDFrac", "pdfrac"), ("LConc", "lconc"), ("Engine", "engine")):
            g = row[col]
            assert (g is None) == (w[k] is None) and (w[k] is None or abs(g - w[k]) < 1e-12), (name, k, g, w[k])
        assert row["ok"] == w["Simulated"] or name == "nofigures"
        seen += 1
    assert seen == 8


# ------------------------------------------------------------------ an operator's runs
BASE = json.load(open(os.path.join(TESTDATA, "base_result.json")))


def result(name, model, chip, tp, conc, spec, x, tpot, ttft, seqs=128):
    r = copy.deepcopy(BASE)
    r["name"] = name
    r["input"]["scenario"]["model"], r["input"]["scenario"]["cluster"]["hardware"] = model, chip
    pool = r["input"]["deployment"]["pools"][0]
    pool["parallel"]["tp"] = tp
    pool["engine"]["max_num_seqs"] = seqs
    if spec:
        pool["engine"]["speculative_config"] = {"method": "ngram"}
    r["frame"]["generator"]["load"] = {"concurrency": conc}
    for mid, v in (("total_tokens_per_second_per_gpu", x), ("tpot_p90_ms", tpot), ("ttft_p90_ms", ttft)):
        r["metrics"][mid]["value"] = v
    return r


def make_operator(tmp, groups=3, seed=1, refuse=()):
    """Measured and simulated Results of `groups` model-chip groups, one case each, from a made-up serving law. Returns the paths and the roles."""
    rng = np.random.default_rng(seed)
    md, sd = tmp / "measured", tmp / "simulated"
    md.mkdir()
    sd.mkdir()
    roles = {}
    for g in range(groups):
        model, chip = f"model-{g}", ["h100", "h200", "b200"][g % 3]
        shift = rng.normal(0, 0.3)
        for tp in (1, 2, 4):
            for conc in (4, 16, 64):
                for spec in (0, 1):
                    for seqs in (128, 256):
                        name = f"g{g}-tp{tp}-c{conc}-s{spec}-q{seqs}"
                        u = np.exp(rng.normal(0, 0.05, 3))
                        big = seqs == 256
                        x = 400 * conc ** 0.4 / tp ** 0.5 * (1.3 if spec else 1.0) * (1.15 if big else 1.0) * u[0]
                        itl = 8 * tp ** -0.3 * (1 + conc / 40) * (0.8 if spec else 1.0) * (0.9 if big else 1.0) * u[1]
                        ttft = 80 * (1 + conc / 8) / tp ** 0.2 * (0.85 if spec else 1.0) * (0.9 if big else 1.0) * u[2]
                        json.dump(result(name, model, chip, tp, conc, spec, x, itl, ttft, seqs), open(md / f"{name}.json", "w"))
                        if name in refuse:
                            json.dump({"kind": "Refusal", "name": name, "reason": "unsupported layout"}, open(sd / f"{name}.json", "w"))
                        else:
                            e = np.exp(rng.normal(shift, 0.1, 3))
                            json.dump(result(name, model, chip, tp, conc, spec, x * e[0], itl * e[1], ttft * e[2], seqs), open(sd / f"{name}.json", "w"))
                        roles[name] = "fit" if tp != 4 else "select"
    json.dump(roles, open(tmp / "roles.json", "w"))
    make_stub(tmp)
    return roles


def argv(tmp, out, *extra):
    return ["--measured", str(tmp / "measured"), "--simulated", str(tmp / "simulated"), "--roles", str(tmp / "roles.json"),
            "--blis", str(tmp / "blis"), "--out", str(out), "--replaces", "none", "--writer-commit", COMMIT, *extra]


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("op")
    roles = make_operator(tmp, refuse=("g0-tp2-c16-s1-q128",))
    out = tmp / "artifact"
    art = F.run(F.parser().parse_args(argv(tmp, out)))
    return tmp, out, roles, art


def test_the_artifact_is_a_schema_2_decision_artifact_with_every_model(fitted):
    tmp, out, roles, art = fitted
    on_disk = json.load(open(out / "artifact.json"))
    assert on_disk == json.loads(json.dumps(art))
    assert on_disk["kind"] == "DecisionArtifact" and on_disk["schema_version"] == 3
    assert on_disk["features"] == F.FEATS and len(F.FEATS) == 28
    assert on_disk["fallback_masked_features"] == ["dX", "dI", "dT"]
    for f in F.FRONTS:
        for pre in ("model-", "fallback-"):
            assert (out / f"{pre}{f}.json").stat().st_size > 0
    import xgboost as xgb
    c = xgb.XGBClassifier()
    c.load_model(str(out / "model-XIT.json"))
    assert c.n_features_in_ == 28


def test_the_models_are_monotone_in_the_simulators_differences(fitted):
    import xgboost as xgb
    tmp, out, roles, art = fitted
    rng = np.random.default_rng(3)
    for f, signs in (("XI", (1, 1, 0)), ("XT", (1, 0, -1)), ("IT", (0, 1, -1)), ("XIT", (1, 1, -1))):
        c = xgb.XGBClassifier()
        c.load_model(str(out / f"model-{f}.json"))
        X = rng.normal(0, 1, (300, 28)).astype(np.float32)
        X[:, 3:5] = rng.integers(0, 4, (300, 2))
        for col, s in enumerate(signs):
            if s == 0:
                continue
            lo, hi = X.copy(), X.copy()
            hi[:, col] += 1.5
            d = (c.predict_proba(hi)[:, 1] - c.predict_proba(lo)[:, 1]) * s
            assert d.min() >= -1e-7, (f, col)


def test_provenance_is_recorded_and_follows_the_data(fitted, tmp_path):
    tmp, out, roles, art = fitted
    assert art["epsilon"] == F.EPSILON and art["writer_commit"] == COMMIT
    assert art["training_data_hash"].startswith("sha256:") and len(art["training_data_hash"]) == 71
    assert art["role_counts"] == dict(fit=sum(1 for r in roles.values() if r == "fit"), select=sum(1 for r in roles.values() if r == "select"), validate=0)
    w = art["chosen"]["writer"]
    assert w["tool"] == "frontfit" and w["version"] == F.WRITER_VERSION and w["xgboost"]
    src = art["chosen"]["sources"]["operator"]
    assert src["points"] == len(roles) and len(src["measured_sha256"]) == 64
    assert art["chosen"]["sources"]["base"] is None
    # the same inputs give the same hash; one changed figure gives another
    again = F.run(F.parser().parse_args(argv(tmp, tmp_path / "again")))
    assert again["training_data_hash"] == art["training_data_hash"]
    p = tmp / "measured" / "g1-tp1-c4-s0-q128.json"
    doc = json.load(open(p))
    doc["metrics"]["tpot_p90_ms"]["value"] *= 3
    json.dump(doc, open(p, "w"))
    try:
        changed = F.run(F.parser().parse_args(argv(tmp, tmp_path / "changed")))
    finally:
        doc["metrics"]["tpot_p90_ms"]["value"] /= 3
        json.dump(doc, open(p, "w"))
    assert changed["training_data_hash"] != art["training_data_hash"]
    assert changed["chosen"]["sources"]["operator"]["measured_sha256"] != src["measured_sha256"]


# ------------------------------------------------------------------ DEC-2: only rows marked for training
@pytest.mark.parametrize("mark", ["held", "anchor", None, "test"])
def test_a_row_not_marked_for_training_is_refused_and_nothing_is_written(tmp_path, mark):
    roles = make_operator(tmp_path)
    name = "g1-tp2-c16-s0-q128"
    marks = dict(roles)
    if mark is None:
        del marks[name]
    else:
        marks[name] = mark
    json.dump(marks, open(tmp_path / "roles.json", "w"))
    with pytest.raises(F.Refusal) as e:
        F.run(F.parser().parse_args(argv(tmp_path, tmp_path / "out")))
    assert name in str(e.value) and "DEC-2" in str(e.value)
    assert not (tmp_path / "out").exists()


def catalog_of(rows, names):
    """The stub's catalog tables for a table's rows: each catalog name of a model or chip key states the figures its rows carry (one value per key)."""
    models, chips = {}, {"gb200": dict(c_hbm=186.0, c_bw=8.0, c_fp8=5.0)}
    for r in rows:
        model, chip = r["group"].split("|", 1)
        for n in names["models"].get(model, [model]):
            models[n] = dict(m_tot=r["m_tot"], m_act=r["m_act"])
        for n in names["chips"].get(chip, [chip]):
            chips[n] = dict(c_hbm=r["c_hbm"], c_bw=r["c_bw"], c_fp8=r["c_fp8"])
    return dict(models=models, chips=chips)


def case_names_of(rows, chips=None):
    return {"models": {k: [k + "-cat"] for k in sorted({r["group"].split("|", 1)[0] for r in rows})}, "chips": chips or {}}


def base_pointer(tmp, rows, extra=None, figures_of=None):
    """A pointer to a table of `rows`, with the objective sets and case names the table needs, and the stub's catalog set to the figures of
    `figures_of` (default: the rows themselves, so every row's figures are the function's)."""
    table = tmp / "base.jsonl"
    table.write_text("".join(json.dumps(r) + "\n" for r in rows))
    ptr = tmp / "pointer.json"
    extra = dict(extra or {})
    names = extra.setdefault("case_names", case_names_of(rows))
    make_stub(tmp, **catalog_of(figures_of or rows, names))
    extra.setdefault("objective_sets", sets_of(registry_of(tmp)))
    json.dump(dict({"kind": "TrainingDataPointer", "path": "base.jsonl", "sha256": F.sha_file(str(table))}, **extra), open(ptr, "w"))
    return ptr


def base_args(tmp, rows, extra=None, figures_of=None, ledger_of=None):
    """The arguments that name a base table, the ledger its rows are checked against and the blis stub."""
    return ["--base", str(base_pointer(tmp, rows, extra, figures_of)), "--ledger", str(synthetic_ledger(tmp, ledger_of or subset_table())), "--blis", str(tmp / "blis")]


def base_only(tmp, rows, out, *extra, **kw):
    """The shipped stage's way: the table alone."""
    return F.run(F.parser().parse_args(["--out", str(out), "--writer-commit", COMMIT, "--replaces", "none", *extra, *base_args(tmp, rows, **kw)]))


def test_held_and_anchor_rows_of_the_base_data_never_reach_a_fit(tmp_path):
    rows = subset_table()
    roles = {r["role"] for r in rows}
    assert {"held", "anchor", "undetermined"} <= roles, "the fixture must hold held, anchor and undetermined rows"
    make_operator(tmp_path)
    kept = [r for r in rows if r["role"] not in ("held", "anchor", "undetermined")]
    with_all = F.run(F.parser().parse_args(argv(tmp_path, tmp_path / "a", *base_args(tmp_path, rows))))
    only_kept = F.run(F.parser().parse_args(argv(tmp_path, tmp_path / "b", *base_args(tmp_path, kept))))
    assert with_all["training_data_hash"] == only_kept["training_data_hash"]
    assert with_all["role_counts"] == only_kept["role_counts"]
    assert with_all["certification"] == only_kept["certification"]       # the bounds read training rows only (DEC-2)
    left = with_all["chosen"]["ledger"]["rows_left_out_by_reason"]
    assert left["held"] > 0 and left["anchor"] > 0
    for f in F.FRONTS:
        assert (tmp_path / "a" / f"model-{f}.json").read_bytes() == (tmp_path / "b" / f"model-{f}.json").read_bytes()


def refusal_of(tmp_path, rows, **kw):
    """Run the shipped stage's way on `rows`; the refusal it ends in. Nothing may be written."""
    with pytest.raises(F.Refusal) as e:
        base_only(tmp_path, rows, tmp_path / "out", **kw)
    assert not (tmp_path / "out").exists()
    return str(e.value)


def test_a_base_row_with_no_ledger_unit_or_a_unit_the_ledger_lacks_is_refused_and_nothing_is_written(tmp_path):
    """Guards DEC-2 (#2750): a base row names its ledger unit, or the table is refused. The old writer counted such rows and left them out, so a table
    with a row of no unit was fitted; now it is not, whatever the row's source."""
    rows = subset_table()
    plain = [k for k, r in enumerate(rows) if not r.get("source") and r["role"] == "fit"][3]
    source = [k for k, r in enumerate(rows) if r.get("source")][5]
    for k, why in ((plain, "no ledger unit"), (source, "no ledger unit")):
        broken = copy.deepcopy(rows)
        broken[k]["unit"] = None
        msg = refusal_of(tmp_path, broken, figures_of=rows)
        assert "DEC-2" in msg and repr(rows[k]["id"]) in msg and why in msg
    for k in (plain, source):
        stray = copy.deepcopy(rows)
        stray[k]["unit"] = "no-such-unit"
        stray[k].pop("role")
        msg = refusal_of(tmp_path, stray, figures_of=rows)
        assert "DEC-2" in msg and repr(rows[k]["id"]) in msg and "no-such-unit" in msg
    # and a row whose source the ledger does not list, or does not give training roles only, is refused too
    for src, text in (("nobody", "does not list"), ("configiq", "training-only")):
        odd = copy.deepcopy(rows)
        odd[source]["source"] = src
        msg = refusal_of(tmp_path, odd, figures_of=rows)
        assert "DEC-2" in msg and repr(rows[source]["id"]) in msg and text in msg


def test_a_training_only_row_whose_unit_is_not_on_the_published_fit_list_is_left_out_and_counted(tmp_path):
    """Guards DEC-2 (#2750): a unit of a training-only source trains only when it is on the published fit list. The old writer trained on every row of such a source."""
    rows = subset_table()
    undetermined = [r for r in rows if r["role"] == "undetermined"]
    fit_source = [r for r in rows if r.get("source") and r["role"] == "fit"]
    assert undetermined and fit_source and all(r.get("source") for r in undetermined)
    art = base_only(tmp_path, rows, tmp_path / "a")
    assert art["chosen"]["ledger"]["rows_left_out_by_reason"]["training_only_unit_role_not_published"] == len(undetermined)
    assert art["chosen"]["ledger"]["units_by_role"].get("undetermined", 0) == 0
    ledger = F.Ledger(str(synthetic_ledger(tmp_path, rows)))
    assert ledger.classify(undetermined[0]) == (False, "undetermined", "training_only_unit_role_not_published")
    assert ledger.classify(fit_source[0]) == (True, "fit", "")
    # the rows left out change nothing: the table without them is the same fit
    kept = [r for r in rows if r["role"] != "undetermined"]
    again = base_only(tmp_path, kept, tmp_path / "b")
    assert again["training_data_hash"] == art["training_data_hash"] and again["certification"] == art["certification"]
    for f in F.FRONTS:
        assert (tmp_path / "a" / f"model-{f}.json").read_bytes() == (tmp_path / "b" / f"model-{f}.json").read_bytes()
    # on the published fit list the same rows train
    listed = copy.deepcopy(rows)
    for r in listed:
        if r["role"] == "undetermined":
            r["role"] = "fit"
    more = base_only(tmp_path, listed, tmp_path / "c", ledger_of=listed)
    assert more["training_data_hash"] != art["training_data_hash"] and "training_only_unit_role_not_published" not in more["chosen"]["ledger"]["rows_left_out_by_reason"]


def test_the_role_the_ledger_gives_a_unit_decides_and_a_table_that_states_another_is_refused(tmp_path):
    # The table's role string is not trusted: a held unit marked fit in the table is refused, not trained on.
    rows = subset_table()
    reg = registry_of(tmp_path)
    liar = [dict(r, role="fit") if r["role"] == "held" else r for r in rows]
    with pytest.raises(F.Refusal, match="the ledger says its unit has role held"):
        F.read_base(str(base_pointer(tmp_path, liar)), F.Ledger(str(synthetic_ledger(tmp_path, rows))), reg)
    liar = [dict(r, role="fit") if r["role"] == "undetermined" else dict(r, role="undetermined") if r.get("source") and r["role"] == "fit" else r for r in rows]
    with pytest.raises(F.Refusal, match="the ledger says its unit has role"):
        F.read_base(str(base_pointer(tmp_path, liar)), F.Ledger(str(synthetic_ledger(tmp_path, rows))), reg)
    # a row of a source the ledger classifies as training-only is kept when its unit is on the published fit list; every other row is refused or left out
    led = F.Ledger(str(synthetic_ledger(tmp_path, rows)))
    assert led.classify({"id": "1", "source": "vllm-ci-perf", "unit": "v0"}) == (True, "fit", "")
    assert led.classify({"id": "1", "source": "sglang-nightly", "unit": "s0"}) == (True, "fit", "")
    assert led.classify({"id": "1", "source": "vllm-ci-perf", "unit": "v2"}) == (False, "undetermined", "training_only_unit_role_not_published")
    assert led.classify({"id": "1", "unit": "x0"}) == (False, "held", "held")
    assert led.classify({"id": "1", "unit": "u4"}) == (False, "anchor", "anchor")
    assert led.classify({"id": "1", "unit": "u3"}) == (True, "select", "")
    for bad, text in (({"id": "1", "source": "configiq", "unit": "u0"}, "training-only"), ({"id": "1", "source": "nobody", "unit": "u0"}, "does not list"),
                      ({"id": "1", "source": "vllm-ci-perf", "unit": "u0"}, "not a unit of the source"), ({"id": "1", "source": "vllm-ci-perf"}, "no ledger unit"),
                      ({"id": "1"}, "no ledger unit"), ({"id": "1", "unit": "nope"}, "not in the ledger")):
        with pytest.raises(F.Refusal, match=text):
            led.classify(bad)
    assert led.training_only == {"vllm-ci-perf", "sglang-nightly"}


def test_no_source_model_or_chip_identifier_is_a_feature_and_the_source_code_is_never_read():
    assert "src" not in F.FEATS and len(F.FEATS) == 28
    for n in F.FEATS:
        assert not any(w in n.lower() for w in ("src", "source", "model_id", "chip_id", "name", "dataset")), n
    rows = subset_table()
    P0 = F.Points([F.row_of_table(r) for r in rows])
    P1 = F.Points([F.row_of_table(dict(r, src=3.0)) for r in rows])
    ia, ib = np.array([0, 1, 2]), np.array([1, 2, 0])
    assert np.array_equal(F.pair_features(P0, ia, ib), F.pair_features(P1, ia, ib), equal_nan=True)
    assert F.pair_features(P0, ia, ib).shape == (3, 28)


def test_the_base_data_is_read_by_pointer_and_digest_and_never_copied(tmp_path):
    rows = subset_table()
    make_operator(tmp_path)
    args = base_args(tmp_path, rows)
    art = F.run(F.parser().parse_args(argv(tmp_path, tmp_path / "out", *args)))
    base = art["chosen"]["sources"]["base"]
    assert base["table_sha256"] == F.sha_file(str(tmp_path / "base.jsonl")) and base["rows"] == len(rows)
    text = (tmp_path / "out" / "artifact.json").read_text()
    assert rows[0]["id"] not in text and rows[0]["case"] not in text
    # a table whose digest differs from its pointer is refused
    (tmp_path / "base.jsonl").write_text((tmp_path / "base.jsonl").read_text() + "\n")
    with pytest.raises(F.Refusal, match="sha256"):
        F.run(F.parser().parse_args(argv(tmp_path, tmp_path / "out2", *args)))


def test_the_shipped_stage_is_fitted_from_the_base_table_alone_and_graded_out_of_fold(tmp_path):
    rows = subset_table()
    names = case_names_of(rows, {"b200": ["b200"]})
    art = base_only(tmp_path, rows, tmp_path / "shipped", "--cv-by", "case", extra={"case_names": names})
    cv = art["chosen"]["cross_validation"]
    assert "operator" not in {k for k, v in art["chosen"]["sources"].items() if v}
    assert cv["held_out_cases"] > 1 and all(set(f["held_out"]) for f in cv["folds"])
    # every grade is out of fold: a fold's cases are held out of the fit that grades them
    assert sum(f["cases"] for f in cv["folds"]) == cv["held_out_cases"]
    assert art["features"] == F.FEATS and art["certification"]["fronts"]
    ctx = art["case_context"]
    assert ctx["models"]["dsr1"]["names"] == ["dsr1-cat"] and ctx["chips"]["b200"]["c_hbm"] == 180.0
    assert set(ctx["chips"]["b200"]) == {"c_hbm", "c_bw", "c_fp8", "names"}
    assert set(ctx["chips"]["h100"]) == {"c_hbm", "c_bw", "c_fp8"}, "a chip key the pointer names no catalog name for is a catalog name itself"


def test_a_fold_never_trains_on_a_row_of_the_group_it_grades(tmp_path, monkeypatch):
    rows = subset_table()
    seen = []
    real = F.fit_all

    def spy(pairs, include, hp):
        seen.append(include.copy())
        return real(pairs, include, hp)
    monkeypatch.setattr(F, "fit_all", spy)
    base_only(tmp_path, rows, tmp_path / "o")
    P = F.Points([dict(F.row_of_table(r), keep=True) for r in rows])
    final = seen[-1]
    assert len(seen) > 2
    removed = np.zeros(P.n, bool)
    for inc in seen[:-1]:
        left = final & ~inc
        removed |= left
        assert not (inc & ~final).any()
        # the groups a fold removes share no group with the rows it keeps, the external rows of the group included
        gone = {P.group[k] for k in np.where(left & ~P.ext)[0]}
        assert not gone & {P.group[k] for k in np.where(inc)[0]}
    assert (removed == (final & ~P.ext)).sum() >= 1 and removed[final & ~P.ext].all()      # every kept decision point is held out in some fold


# ------------------------------------------------------------------ DEC-5: held-out grades before the artifact
def test_the_artifact_carries_held_out_grades_for_every_front(fitted):
    tmp, out, roles, art = fitted
    g = art["chosen"]["grades"]
    assert {"decision_stage", "simulator_alone", "all_points_rule"} <= set(g)
    for f in F.FRONTS:
        assert 0 <= g["decision_stage"][f]["front_f1"] <= 1 and g["decision_stage"][f]["cases"] == 3
        assert g["decision_stage"][f]["configuration_order"] is not None and g["decision_stage"][f]["ordered_pairs"] > 0
        assert g["simulator_alone"][f]["front_f1"] is not None
    cv = art["chosen"]["cross_validation"]
    assert cv["by"] == "group" and sorted(h for fold in cv["folds"] for h in fold["held_out"]) == ["model-0|h100", "model-1|h200", "model-2|b200"]


def test_each_fold_is_fitted_without_the_group_it_is_graded_on(tmp_path, monkeypatch):
    make_operator(tmp_path)
    seen = []
    real = F.fit_all

    def spy(pairs, include, hp):
        seen.append(include.copy())
        return real(pairs, include, hp)
    monkeypatch.setattr(F, "fit_all", spy)
    F.run(F.parser().parse_args(argv(tmp_path, tmp_path / "out")))
    # the first calls are the folds, the last is the final fit on everything
    assert len(seen) == 4
    final = seen[-1]
    for inc in seen[:-1]:
        left = np.where(final & ~inc)[0]
        assert len(left) == 36
    held_union = np.zeros(len(final), bool)
    for inc in seen[:-1]:
        held_union |= final & ~inc
    assert held_union.sum() == 108


def test_a_fit_that_cannot_be_graded_is_refused(tmp_path):
    roles = make_operator(tmp_path)
    marks = {n: {"role": r, "group": "one-group"} for n, r in roles.items()}      # three cases, one model-chip group
    json.dump(marks, open(tmp_path / "roles.json", "w"))
    with pytest.raises(F.Refusal, match="DEC-5"):
        F.run(F.parser().parse_args(argv(tmp_path, tmp_path / "out")))
    assert not (tmp_path / "out").exists()
    art = F.run(F.parser().parse_args(argv(tmp_path, tmp_path / "out", "--cv-by", "case")))      # graded by case instead
    assert art["chosen"]["cross_validation"]["by"] == "case" and art["chosen"]["grades"]["decision_stage"]["XI"]["cases"] == 3


def test_no_artifact_is_written_without_grades(tmp_path):
    class Dummy:
        def save_model(self, p):
            open(p, "w").write("{}")
    for grades in (None, {}, {"decision_stage": {f: {"front_f1": None} for f in F.FRONTS}}):
        with pytest.raises(F.Refusal, match="DEC-5"):
            F.write_artifact(str(tmp_path / "o"), {f: Dummy() for f in F.FRONTS}, {f: Dummy() for f in F.FRONTS}, "sha256:" + "0" * 64,
                             dict(fit=1, select=0, validate=0), 0.05, COMMIT, {}, grades, {})
        assert not (tmp_path / "o").exists()


def test_the_replaced_artifact_is_graded_on_the_same_held_out_cases(tmp_path):
    make_operator(tmp_path)
    art = F.run(F.parser().parse_args(argv(tmp_path, tmp_path / "out")))
    args = argv(tmp_path, tmp_path / "out2")
    args[args.index("--replaces") + 1] = str(tmp_path / "out")      # an artifact with this writer's features
    again = F.run(F.parser().parse_args(args))
    r = again["chosen"]["grades"]["replaced_artifact"]
    assert all(r[f]["cases"] == 3 and r[f]["front_f1"] is not None for f in F.FRONTS)
    assert "replaced_artifact" not in art["chosen"]["grades"]


def test_each_models_form_is_chosen_by_the_select_job_and_recorded(tmp_path):
    """Guards #2750: the form of each model is chosen on select-role pairs (the removed --select-hyper-parameters chose it on inner folds of every point)."""
    make_operator(tmp_path)
    art = F.run(F.parser().parse_args(argv(tmp_path, tmp_path / "out")))
    sel = art["chosen"]["selection"]
    assert set(sel) == {f"{k}-{f}" for k in ("model", "fallback") for f in F.FRONTS}
    for f in F.FRONTS:
        for kind, key in (("model", "hyper_parameters_simulator_model"), ("fallback", "hyper_parameters_fallback")):
            r = sel[f"{kind}-{f}"]
            assert r["select_pairs"] >= F.SELECT_MIN and len(r["loss"]) == len(F.HPS)
            assert art["chosen"][key][f] == F.HPS[r["chosen"]]
            assert r["chosen"] == min(range(len(F.HPS)), key=lambda h: (r["loss"][h], h != F.DEFAULT_HP))


# ------------------------------------------------------------------ the simulator's refusals
def test_a_point_the_simulator_refused_trains_only_the_fallback(fitted):
    tmp, out, roles, art = fitted
    t = art["chosen"]["training"]
    assert t["fallback-XI"]["rows"] > t["model-XI"]["rows"]


# ------------------------------------------------------------------ certification (protocol 62)
CERT = json.load(open(os.path.join(TESTDATA, "certify.json")))
EPS = CERT["eps"]


def cert_rows(cases, role="fit", tag=""):
    """Rows of fixture cases, a configuration string becoming a distinct tensor-parallel degree."""
    cfgs, rows = {}, []
    for c in cases:
        for k, i in enumerate(c["ids"]):
            tp = cfgs.setdefault(c["config"][k], len(cfgs) + 1)
            p = c["pred"][k]
            rows.append(dict(id=f"{tag}{c['case']}#{i}", case=c["case"], group=c["group"], unit=f"{tag}{c['case']}#{i}", role=role, ok=p[0] is not None,
                             measured=[c["meas"][k][0], c["meas"][k][1], None], simulated=[p[0], p[1], None], kind=0, tp=float(tp), lconc=math.log(c["conc"][k])))
    return rows


def cert_points(cases):
    return F.Points([F.row_of_table(r) for r in cert_rows(cases)])


def test_the_bound_is_the_certify_scripts_quantile_of_the_training_separating_errors():
    P = cert_points(CERT["train"])
    for alpha, want in CERT["bound"].items():
        got = F.certification_bounds(P, np.ones(P.n, bool), float(alpha), CERT["min_pairs"], F.math.log(1.05))
        assert got["fronts"]["XI"]["pairs"] == CERT["training_pairs"]
        assert got["fronts"]["XI"]["bound"] == want, alpha


def test_certified_pairs_and_their_correctness_are_counted_as_the_certify_script_counts_them():
    seen = 0
    for c in CERT["test"]:
        pred = np.array([[np.nan if v is None else v for v in r] for r in c["pred"]])
        meas, conc = np.array(c["meas"]), np.array(c["conc"])
        for alpha, want in c["by_alpha"].items():
            o = F.certify_outcomes(pred, meas, c["config"], conc, CERT["bound"][alpha], EPS)
            w = want["counts"]
            assert (o["eligible"], o["certified"], o["certified_correct"]) == (w["eligible"], w["certified"], w["certified_correct"]), (c["case"], alpha)
            seen += o["certified"]
    assert seen > 100


def test_a_front_with_fewer_training_pairs_than_the_minimum_has_no_bound():
    P = cert_points(CERT["train"])
    c = F.certification_bounds(P, np.ones(P.n, bool), 0.1, CERT["training_pairs"] + 1, EPS)
    assert c["fronts"]["XI"]["bound"] is None and c["fronts"]["XI"]["pairs"] == CERT["training_pairs"]
    assert c["fronts"]["XT"]["bound"] is None            # no time-to-first-token in the fixture: no eligible pair on a front that judges it


def test_the_bound_reads_only_the_points_marked_for_training():
    P = cert_points(CERT["train"])
    half = np.arange(P.n) % 2 == 0
    full = F.certification_bounds(P, np.ones(P.n, bool), 0.1, 5, EPS)["fronts"]["XI"]
    part = F.certification_bounds(P, half, 0.1, 5, EPS)["fronts"]["XI"]
    assert part["pairs"] < full["pairs"] and part["bound"] != full["bound"]
    P.V[~half] += 100.0                         # the measurements of the points left out change nothing
    assert F.certification_bounds(P, half, 0.1, 5, EPS)["fronts"]["XI"] == part


def test_the_artifact_records_alpha_the_bounds_and_the_pairs_behind_them(fitted):
    tmp, out, roles, art = fitted
    c = art["certification"]
    assert c["alpha"] == 0.10 and c["min_pairs"] == 30 and set(c["fronts"]) == set(F.FRONTS)
    assert all(v["bound"] is not None and v["bound"] >= 0 and v["pairs"] >= 30 for v in c["fronts"].values())
    assert json.load(open(out / "artifact.json"))["certification"] == c
    g = art["chosen"]["grades"]["certification"]
    assert g["alpha"] == 0.10 and all(g["fronts"][f]["eligible_pairs"] > 0 for f in F.FRONTS)


def test_a_front_with_too_few_pairs_certifies_nothing_and_the_option_sets_alpha(tmp_path):
    make_operator(tmp_path)
    art = F.run(F.parser().parse_args(argv(tmp_path, tmp_path / "a", "--min-pairs", "1000000", "--alpha", "0.2")))
    assert art["certification"]["alpha"] == 0.2 and all(v["bound"] is None for v in art["certification"]["fronts"].values())
    loose = F.run(F.parser().parse_args(argv(tmp_path, tmp_path / "b", "--alpha", "0.5")))
    strict = F.run(F.parser().parse_args(argv(tmp_path, tmp_path / "c", "--alpha", "0.05")))
    for f in F.FRONTS:
        assert loose["certification"]["fronts"][f]["bound"] <= strict["certification"]["fronts"][f]["bound"]


def test_a_margin_equal_to_the_bound_is_not_certified_and_one_beyond_it_is():
    e = EPS
    P = np.array([[5.0 + e + 0.3, 2.0 + e + 0.6], [5.0, 2.0]])
    M = np.array([[5.0 + 2 * e, 2.0 + 2 * e], [5.0, 2.0]])           # measured: the first dominates, in agreement
    cfg, conc = ["a", "b"], [4.0, 4.0]
    margin = float(F.margins(P, e)[0, 1])
    assert math.isclose(margin, 0.3)
    got = lambda b: F.certify_outcomes(P, M, cfg, conc, b, e)
    assert got(np.nextafter(margin, 0))["certified"] == 1 and got(np.nextafter(margin, 0))["certified_correct"] == 1
    assert got(margin)["certified"] == 0
    assert got(np.nextafter(margin, 1))["certified"] == 0


def test_eligible_pairs_differ_in_configuration_and_share_a_concurrency():
    M = np.array([[2.0, 2.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
    el = F.eligible(M, ["a", "b", "a", "b"], [4.0, 4.0, 4.0, 8.0], EPS)
    assert el[0, 1] and not el[0, 2] and not el[0, 3] and not el[1, 0]       # same configuration, other concurrency, or the wrong direction: none


def test_each_folds_bound_is_estimated_without_the_group_it_is_certified_on(tmp_path, monkeypatch):
    make_operator(tmp_path)
    seen = []
    real = F.certification_bounds

    def spy(P, include, alpha, min_pairs, eps):
        seen.append(include.copy())
        return real(P, include, alpha, min_pairs, eps)
    monkeypatch.setattr(F, "certification_bounds", spy)
    F.run(F.parser().parse_args(argv(tmp_path, tmp_path / "out")))
    final = seen[-1]
    assert len(seen) == 4 and final.sum() == 108
    for inc in seen[:-1]:
        assert (final & ~inc).sum() == 36 and not (inc & ~final).any()


# ------------------------------------------------------------------ design 15.6: the simulator alone names the larger sum of oriented log objectives
def hand_points(rows):
    """Points of one case from (tp, lconc, measured, simulated): the objectives are log X, log I and -log T, larger is better."""
    out = []
    for i, (tp, conc, v, s) in enumerate(rows):
        base = dict(id=f"p{i}", case="c", group="g", unit=f"u{i}", role="fit", pair_rule="all", config="{}", external=False, ok=s is not None,
                    V=list(v), S=list(s) if s is not None else [None] * 3, origin="operator")
        base.update({c: 0.0 for c in F.POINT_COLS})
        base.update(tp=float(tp), lconc=math.log(conc), gpus=float(tp))
        out.append(base)
    return F.Points(out)


def grade_simulator_alone(P):
    g = F.grade_cases(P, {"c": np.arange(P.n)}, {"sim": F.system_simulator_alone(F.EPSILON)}, F.EPSILON)["sim"]
    return {f: (g[f]["configuration_order"], g[f]["ordered_pairs"]) for f in F.FRONTS}


def test_the_simulator_alone_names_the_larger_sum_for_a_pair_it_predicts_as_a_trade_off():
    # Measured: point 0 beats point 1 on every objective. Simulated: point 0 is far better on I, slightly worse on X and T, a trade-off
    # that neither point dominates on XI, but the sum of its log objectives is the larger.
    P = hand_points([(1, 8, (1.0, 1.0, -1.0), (0.9, 2.0, -1.1)),
                     (2, 8, (0.5, 0.5, -2.0), (1.0, 0.5, -1.0))])
    got = grade_simulator_alone(P)
    # XI, IT and XIT sums favour point 0; on XT the simulator's sums (-0.2 and 0.0) favour point 1, so the pair is not named there
    assert {f: got[f] for f in F.FRONTS} == {"XI": (1.0, 1), "IT": (1.0, 1), "XIT": (1.0, 1), "XT": (0.0, 1)}


def test_a_tie_and_a_point_the_simulator_did_not_answer_are_not_named():
    tie = hand_points([(1, 8, (1.0, 1.0, -1.0), (1.0, 2.0, -1.0)),
                       (2, 8, (0.5, 0.5, -2.0), (2.0, 1.0, -1.0))])      # XI sums: 3.0 and 3.0
    assert grade_simulator_alone(tie)["XI"] == (0.0, 1)
    unanswered = hand_points([(1, 8, (1.0, 1.0, -1.0), (1.0, 1.0, -1.0)),
                              (2, 8, (0.5, 0.5, -2.0), None)])
    assert grade_simulator_alone(unanswered)["XI"] == (0.0, 1)


def random_case(rng, n=12):
    rows = []
    for i in range(n):
        v = rng.normal(0, 1, 3)
        rows.append((int(rng.integers(1, 5)), 8, tuple(v), tuple(v + rng.normal(0, 0.7, 3))))
    return rows


def named_of(P, front):
    sub = np.arange(P.n)
    _, named = F.system_simulator_alone(F.EPSILON)(P, sub, front)
    return named


def test_the_simulator_alone_names_exactly_the_point_with_the_larger_oriented_sum_and_swapping_a_pair_flips_the_call():
    rng = np.random.default_rng(11)
    for _ in range(20):
        rows = random_case(rng)
        P = hand_points(rows)
        for f, ks in F.FRONTS.items():
            named = named_of(P, f)
            tot = P.S[:, list(ks)].sum(1)
            for a in range(P.n):
                for b in range(P.n):
                    if a == b:
                        continue
                    assert named(a, b) == bool(tot[a] > tot[b])
                    assert not (named(a, b) and named(b, a))
                    if tot[a] != tot[b]:
                        assert named(a, b) != named(b, a)


def test_a_constant_added_to_every_points_log_objective_changes_no_grade():
    rng = np.random.default_rng(5)
    for _ in range(10):
        rows = random_case(rng, 14)
        shift = rng.normal(0, 2, 3)
        moved = [(tp, c, v, None if s is None else tuple(np.array(s) + shift)) for tp, c, v, s in rows]
        assert grade_simulator_alone(hand_points(rows)) == grade_simulator_alone(hand_points(moved))


def test_scaling_one_objectives_predictions_by_the_same_factor_changes_no_grade():
    rng = np.random.default_rng(6)
    for k in range(3):
        rows = random_case(rng, 14)
        for factor in (0.1, 3.0, 40.0):
            # a factor on the value is a constant on its log; the third objective is -log T, so a factor on T is minus the constant
            shift = np.zeros(3)
            shift[k] = math.log(factor) * (-1 if k == 2 else 1)
            scaled = [(tp, c, v, tuple(np.array(s) + shift)) for tp, c, v, s in rows]
            assert grade_simulator_alone(hand_points(rows)) == grade_simulator_alone(hand_points(scaled))


def test_the_combined_stages_grade_is_the_side_with_the_higher_probability(monkeypatch):
    P = hand_points([(1, 8, (1.0, 1.0, -1.0), (0.0, 0.0, 0.0)), (2, 8, (0.5, 0.5, -2.0), (0.0, 0.0, 0.0))])
    for p01, p10, want in ((0.7, 0.2, (1.0, 1)), (0.2, 0.7, (0.0, 1)), (0.3, 0.3, (0.0, 1))):
        pi = np.array([[0.0, p01], [p10, 0.0]])
        monkeypatch.setattr(F, "combined", lambda models, fallbacks, P_, idx, front, pi=pi: (pi, None))
        g = F.grade_cases(P, {"c": np.arange(P.n)}, {"fit": F.system_combined(None, None)}, F.EPSILON)["fit"]
        assert (g["XI"]["configuration_order"], g["XI"]["ordered_pairs"]) == want


def test_an_operator_fold_leaves_out_the_base_rows_of_its_group():
    # An operator's held-out group that the base table also has: training leaves out every row of the group, the
    # base rows included (#2767), and grading reads only the operator's points of the fold.
    class P:
        n = 5
        origin = np.array(["operator", "operator", "base", "base", "operator"])
        ext = np.array([False, False, False, True, False])
    key_col = np.array(["g1", "g1", "g1", "g2", "g2"])
    out, graded = F.fold_masks(P, key_col, {"g1"}, base_only=False)
    assert out.tolist() == [True, True, True, False, False]
    assert graded.tolist() == [True, True, False, False, False]
    out, graded = F.fold_masks(P, key_col, {"g2"}, base_only=True)
    assert out.tolist() == [False, False, False, True, True]
    assert graded.tolist() == [False, False, False, False, True]


def test_the_python_front_is_the_source_components_as_blis_front_computes_it():
    nan = float("nan")
    # acyclic: the one-point rule
    acyclic = np.array([[nan, 0.9, 0.8], [0.1, nan, 0.7], [0.2, 0.3, nan]])
    assert F.on_front(acyclic).tolist() == [True, False, False]
    # an undominated three-cycle stands together
    cycle = np.array([[nan, 0.9, 0.1], [0.1, nan, 0.9], [0.9, 0.1, nan]])
    assert F.on_front(cycle).tolist() == [True, True, True]
    # a cycle dominated from outside falls together
    dom = np.full((4, 4), 0.1)
    np.fill_diagonal(dom, nan)
    dom[0, 1] = dom[1, 2] = dom[2, 0] = 0.9
    dom[3, :3] = 0.9
    assert F.on_front(dom).tolist() == [False, False, False, True]
    # never empty, and the one-point rule whenever the graph has no cycle
    rng = np.random.default_rng(3)
    for _ in range(300):
        n = int(rng.integers(1, 9))
        pi = rng.random((n, n))
        np.fill_diagonal(pi, nan)
        on = F.on_front(pi)
        assert on.any()
        e = pi > 0.5
        reach = e.copy()
        for k in range(n):
            reach |= reach[:, [k]] & reach[[k], :]
        if not np.diag(reach).any():
            assert on.tolist() == (~e.any(0)).tolist()


# ------------------------------------------------------------------ the training support (DEC-5)
def support_rows(spec):
    """Points of a training set. `spec` is a list of (case, overrides of the configuration columns); the columns not overridden are constant."""
    base = dict(kind=0, lconc=math.log(16), tp=math.log(4), ep=0.0, dp=0.0, gpus=math.log(4), pd=0.0, spec=0.0, seqs=math.log(256), btok=math.log(8192),
                pdfrac=float("nan"), m_tot=3.0, m_act=3.0, c_hbm=80.0, c_bw=3.0, c_fp8=2.0, engine=0, lisl=7.0, losl=6.0)
    rows = []
    for i, (case, over) in enumerate(spec):
        rows.append(dict(id=f"p{i}", case=case, group="m|c", unit=f"u{i}", role="fit", source=None, pair_rule="all", config="{}", external=False, ok=True,
                         V=[1.0, 1.0, -1.0], S=[1.0, 1.0, -1.0], origin="base", keep=True, why="", **dict(base, **over)))
    return F.Points(rows)


def test_a_training_set_in_which_only_tp_varies_records_exactly_tp():
    P = support_rows([("c1", dict(tp=math.log(t))) for t in (1, 2, 8)] + [("c2", dict(tp=math.log(t))) for t in (2, 4)])
    sup = F.training_support(P, np.ones(P.n, bool))
    assert sorted(sup["dimensions"]) == ["tp"]
    assert sup["dimensions"]["tp"] == {"min": 1.0, "max": 8.0}


def test_a_dimension_that_differs_only_between_cases_did_not_vary_in_training():
    # every case holds its own constant ep and engine, and the cases differ: nothing varied within a case
    P = support_rows([("c1", dict(ep=0.0, engine=0)), ("c1", dict(ep=0.0, engine=0)), ("c2", dict(ep=math.log(8), engine=1)), ("c2", dict(ep=math.log(8), engine=1))])
    assert F.training_support(P, np.ones(P.n, bool))["dimensions"] == {}


def test_only_the_points_that_trained_count_toward_the_support_and_codes_are_named():
    P = support_rows([("c1", dict(kind=0)), ("c1", dict(kind=3)), ("c1", dict(kind=1, spec=1.0))])
    used = np.array([True, True, False])
    sup = F.training_support(P, used)
    assert sup["dimensions"] == {"layout_kind": {"values": ["tp", "pd"]}}


def test_the_support_names_only_dimensions_blis_front_compares_and_never_the_instance_count_router_or_scheduler():
    assert set(F.SUPPORT_COLUMNS) <= set(json.load(open(os.path.join(TESTDATA, "support_dimensions.json"))))
    assert not {"instances", "router", "scheduler"} & set(F.SUPPORT_COLUMNS)


def test_the_artifact_records_the_support_of_its_training_data(tmp_path):
    rows = subset_table()
    out = tmp_path / "shipped"
    art = F.run(F.parser().parse_args(["--out", str(out), "--writer-commit", COMMIT, "--replaces", "none", "--cv-by", "case", *base_args(tmp_path, rows)]))
    dims = art["training_support"]["dimensions"]
    assert dims and set(dims) <= set(F.SUPPORT_COLUMNS)
    assert not {"instances", "router", "scheduler"} & set(dims)
    assert json.load(open(out / "artifact.json"))["training_support"] == art["training_support"]


# ------------------------------------------------------------------ DEC-2 and #2750: roles, pairs, the select job and the error job
def world(counts, seed=0, noisy=(), case="c", tag=""):
    """Operator-origin points of one case, `counts` of each role ({role: n}). The simulator's values are the measured ones with a little noise, so the
    labels are learnable from the features; the points of a role in `noisy` have measured values unrelated to the simulator's. Equal seeds give equal
    points role by role in the order of `counts`, so two worlds that differ only in a later role share every earlier one."""
    rng = np.random.default_rng(seed)
    rows = []
    for role, n in counts.items():
        for i in range(n):
            v = rng.normal(0, 1, 3) + rng.normal(0, 1)
            s = v + rng.normal(0, 0.4, 3)
            if role in noisy:
                v = rng.normal(0, 1, 3) + rng.normal(0, 1)
            d = dict(id=f"{tag}{role}{i}", case=case, group="g", unit=f"{tag}{role}{i}", role=role, pair_rule="all", config="{}", external=False,
                     ok=True, V=list(v), S=list(s), origin="operator", objectives=None)
            d.update({c: 0.0 for c in F.POINT_COLS})
            d.update(tp=float(rng.choice([0, 0.69, 1.39])), lconc=float(rng.choice([1.4, 2.8, 4.2])), gpus=float(rng.choice([0, 1, 2])), seqs=float(rng.integers(3, 6)))
            rows.append(d)
    return rows


def raw(models):
    return {f: m.get_booster().save_raw() for f, m in models.items()}


def fit_world(rows, hp=None):
    P = F.Points(rows)
    pairs = F.Pairs(P, F.EPSILON)
    include = np.ones(P.n, bool)
    models, fallbacks, digest, record = F.fit_all(pairs, include, hp or {f: 2 for f in F.FRONTS})
    return P, pairs, include, models, fallbacks, digest


def moved(rows, k, by=3.0):
    out = copy.deepcopy(rows)
    out[k]["V"] = [v + by for v in out[k]["V"]]
    return out


def test_only_fit_role_rows_reach_the_fitted_models_and_the_training_hash():
    """Guards #2750: changing what a select-role or validate-role point measured leaves the fitted models and the training hash as they were; changing
    a fit-role point's measurement changes them. The old fit pooled the roles, so a select row's measurement moved the models."""
    rows = world({"fit": 14, "select": 12, "validate": 12}, seed=3)
    _, pairs0, _, m0, f0, h0 = fit_world(rows)
    for role in ("select", "validate"):
        k = [i for i, r in enumerate(rows) if r["role"] == role][2]
        other = moved(rows, k)
        _, pairs1, _, m1, f1, h1 = fit_world(other)
        assert not np.array_equal(pairs0.Y["XIT"], pairs1.Y["XIT"], equal_nan=True), "the change is seen by the pairs of its role"
        assert h1 == h0 and raw(m1) == raw(m0) and raw(f1) == raw(f0), role
    k = [i for i, r in enumerate(rows) if r["role"] == "fit"][2]
    _, _, _, m2, f2, h2 = fit_world(moved(rows, k))
    assert h2 != h0 and (raw(m2) != raw(m0) or raw(f2) != raw(f0))


def test_a_pair_joins_two_points_of_one_case_and_one_role_and_never_two_roles():
    """Guards #2750 (D2): a fit point and a select point of one case form no pair, and no pair of two roles is formed. The old Pairs joined every two
    points of a case, so a fit read pairs that carried a select point's measurement."""
    rows = world({"fit": 6, "select": 5, "validate": 4}, seed=1) + world({"fit": 3, "validate": 2}, seed=2, case="d", tag="d")
    P = F.Points(rows)
    pairs = F.Pairs(P, F.EPSILON)
    assert (P.role[pairs.ia] == P.role[pairs.ib]).all() and (P.case[pairs.ia] == P.case[pairs.ib]).all()
    assert (pairs.role == P.role[pairs.ia]).all()
    assert len(pairs.ia) == sum(n * (n - 1) for n in (6, 5, 4, 3, 2))
    assert {(P.id[a], P.id[b]) for a, b in zip(pairs.ia, pairs.ib) if P.role[a] != P.role[b]} == set()
    # one fit point and one select point of one case: no pair at all, in any order
    lone = F.Pairs(F.Points(world({"fit": 1, "select": 1}, seed=4)), F.EPSILON)
    assert len(lone.ia) == 0
    # a fit reads the fit pairs; the select job the select pairs; neither the other's
    every = np.ones(P.n, bool)
    assert set(P.role[pairs.ia[pairs.rows(every, "fallback")]]) == {"fit"}
    assert set(P.role[pairs.ia[pairs.rows(every, "fallback", ("select",))]]) == {"select"}
    assert len(pairs.rows(every, "fallback", ("fit", "select", "validate"))) == len(pairs.ia)


FORMS = [dict(max_depth=4, n_estimators=200), dict(max_depth=2, n_estimators=120), dict(max_depth=1, n_estimators=1)]


def test_the_select_job_reads_select_pairs_only_and_a_planted_select_set_moves_its_choice(monkeypatch):
    """Guards #2750: each model's form is chosen on select-role pairs. Two worlds share their fit points and differ in the select points: where the
    select points follow the simulator a flexible form wins, where their measurements are unrelated to it the default form (here the nearly constant
    one) does. The old writer chose no form on select pairs, so neither would move it. (The forms are replaced by three that differ much, the default last.)"""
    monkeypatch.setattr(F, "HPS", FORMS)
    monkeypatch.setattr(F, "DEFAULT_HP", 2)
    results = {}
    for name, noisy in (("learnable", ()), ("planted", ("select",))):
        rows = world({"fit": 30, "select": 25, "validate": 12}, seed=0, noisy=noisy)
        P = F.Points(rows)
        pairs = F.Pairs(P, F.EPSILON)
        include = np.ones(P.n, bool)
        hp, rec = F.select_job(pairs, include)
        results[name] = (hp, rec, rows)
        # the record is what the loss of the model fitted on the fit pairs is on the select pairs, computed here by plain loops
        for f in F.FRONTS:
            for kind in ("model", "fallback"):
                fa, fb, fsim = hand_pairs(P, include, ("fit",))
                sa, sb, ssim = hand_pairs(P, include, ("select",))
                kf = fsim if kind == "model" else np.ones(len(fa), bool)
                ks = ssim if kind == "model" else np.ones(len(sa), bool)
                X, Xs = F.pair_features(P, fa[kf], fb[kf]), F.pair_features(P, sa[ks], sb[ks])
                if kind == "fallback":
                    X[:, :3] = np.nan
                    Xs[:, :3] = np.nan
                y, ys = F.pair_labels(P, fa[kf], fb[kf], f, F.EPSILON), F.pair_labels(P, sa[ks], sb[ks], f, F.EPSILON)
                loss = [F.log_loss(ys, F.fit_model(X, y, f, F.HPS[h], kind == "model").predict_proba(Xs)[:, 1]) for h in range(3)]
                r = rec[f"{kind}-{f}"]
                assert r["select_pairs"] == 25 * 24 and np.allclose(r["loss"], loss, atol=1e-12), (kind, f)
                assert hp[(kind, f)] == min(range(3), key=lambda h: (loss[h], h != 2))
    (hp_a, rec_a, rows_a), (hp_b, rec_b, rows_b) = results["learnable"], results["planted"]
    assert [r for r in rows_a if r["role"] == "fit"] == [r for r in rows_b if r["role"] == "fit"]
    assert all(hp_a[("model", f)] != 2 for f in F.FRONTS) and all(hp_b[("model", f)] == 2 for f in F.FRONTS)      # the models that read the simulator's values
    assert all(rec_b[k]["loss"] is not None for k in rec_b), "the default was chosen on the select pairs' loss, not for want of them"
    # a quantity of the fit points alone does not touch what the select job counts, and the validate points enter nothing it reads
    changed = moved(rows_a, [i for i, r in enumerate(rows_a) if r["role"] == "fit"][0], 4.0)
    changed = [dict(r, V=[v + 9 for v in r["V"]]) if r["role"] == "validate" else r for r in changed]
    P = F.Points(changed)
    _, rec_c = F.select_job(F.Pairs(P, F.EPSILON), np.ones(P.n, bool))
    assert {k: v["select_pairs"] for k, v in rec_c.items()} == {k: v["select_pairs"] for k, v in rec_a.items()}
    assert rec_c["model-XIT"]["loss"] != rec_a["model-XIT"]["loss"], "the fit points do change the loss, as they train the model"


def test_with_fewer_than_the_minimum_of_labelled_select_pairs_the_default_form_is_chosen_and_the_record_says_why(monkeypatch):
    """Guards #2750: a model whose select pairs number under SELECT_MIN keeps the default form and the record names the reason; at the minimum it is chosen by loss."""
    monkeypatch.setattr(F, "HPS", FORMS)
    monkeypatch.setattr(F, "DEFAULT_HP", 2)
    assert F.SELECT_MIN == 100
    few, enough = 10, 11             # 10 x 9 = 90 ordered pairs, 11 x 10 = 110
    for n, chose_by_loss in ((few, False), (enough, True)):
        P = F.Points(world({"fit": 30, "select": n}, seed=0))
        hp, rec = F.select_job(F.Pairs(P, F.EPSILON), np.ones(P.n, bool))
        for k, r in rec.items():
            assert r["select_pairs"] == n * (n - 1)
            if chose_by_loss:
                assert r["loss"] is not None and "reason" not in r
            else:
                assert r["loss"] is None and r["chosen"] == 2 and "fewer than 100 labelled select pairs" in r["reason"]
        assert (any(v != 2 for v in hp.values())) == chose_by_loss
    # no select point at all: the same
    P = F.Points(world({"fit": 30}, seed=0))
    hp, rec = F.select_job(F.Pairs(P, F.EPSILON), np.ones(P.n, bool))
    assert set(hp.values()) == {2} and all(r["select_pairs"] == 0 and r["loss"] is None for r in rec.values())


def test_the_error_job_reports_validate_pairs_only_and_none_when_there_are_none():
    """Guards #2750: the typical error is that of the fitted models on validate-role pairs, and nothing else. The old writer reported no such error."""
    rows = world({"fit": 30, "select": 10, "validate": 15}, seed=5)
    P, pairs, include, models, fallbacks, _ = fit_world(rows)
    err = F.error_job(pairs, include, models, fallbacks)
    va, vb, vsim = hand_pairs(P, include, ("validate",))
    assert len(va) == 15 * 14
    for f in F.FRONTS:
        for kind, d in (("model", models), ("fallback", fallbacks)):
            keep = vsim if kind == "model" else np.ones(len(va), bool)
            X = F.pair_features(P, va[keep], vb[keep])
            if kind == "fallback":
                X[:, :3] = np.nan
            y = F.pair_labels(P, va[keep], vb[keep], f, F.EPSILON)
            m = np.isfinite(y)
            p = d[f].predict_proba(X[m])[:, 1]
            e = err[f"{kind}-{f}"]
            assert e["validate_pairs"] == int(m.sum())
            assert abs(e["log_loss"] - F.log_loss(y[m], p)) < 1e-12 and abs(e["accuracy"] - ((p > 0.5) == (y[m] > 0.5)).mean()) < 1e-12
    # the fit and select points enter it only through the models, and the validate points not at all through them
    other = [dict(r, V=[v + 7 for v in r["V"]]) if r["role"] in ("fit", "select") else r for r in rows]
    _, pairs2, include2, models2, fallbacks2, _ = fit_world(other)
    again = F.error_job(pairs2, include2, models2, fallbacks2)
    assert {k: v["validate_pairs"] for k, v in again.items()} == {k: v["validate_pairs"] for k, v in err.items()}
    # no validate point: nothing is reported, and None says so
    P, pairs, include, models, fallbacks, _ = fit_world(world({"fit": 30, "select": 10}, seed=5))
    assert F.error_job(pairs, include, models, fallbacks) == {f"{k}-{f}": dict(validate_pairs=0, log_loss=None, accuracy=None) for k in ("model", "fallback") for f in F.FRONTS}
    # one validate point alone makes no pair
    P, pairs, include, models, fallbacks, _ = fit_world(world({"fit": 30, "validate": 1}, seed=5))
    assert all(v["validate_pairs"] == 0 and v["log_loss"] is None for v in F.error_job(pairs, include, models, fallbacks).values())


# ------------------------------------------------------------------ #2773: what each objective is
def refused_text(tmp_path, rows, **kw):
    return refusal_of(tmp_path, rows, figures_of=subset_table(), **kw)


def test_a_case_that_mixes_a_median_with_p90_rows_is_refused_naming_source_row_and_objective(tmp_path):
    """Guards #2773: one row stating median TTFT among P90 rows of its case is refused, naming its source, its id and objective T. The old writer read
    every row's T as the P90 and paired the median with it."""
    rows = subset_table()
    case = "vci|dsv4|h200|8192x1024|nightly"
    idx = [k for k, r in enumerate(rows) if r["case"] == case]
    assert len(idx) > 4 and rows[idx[0]]["source"] == "vllm-ci-perf"
    odd = copy.deepcopy(rows)
    odd[idx[3]]["objectives"] = "p50"
    msg = refused_text(tmp_path, odd)
    assert repr(rows[idx[3]]["id"]) in msg and "'vllm-ci-perf'" in msg and "objective T" in msg and "ttft_p50_ms" in msg and "ttft_p90_ms" in msg
    # the closest table that is accepted: the same row stating P90, the pointer defining the median set all the same
    art = base_only(tmp_path, rows, tmp_path / "ok")
    assert art["chosen"]["objectives"]["rows_by_objective_set"]["vllm-ci-perf|p90"]["admitted_objectives"] == ["X", "I", "T"]
    assert not any(k.endswith("|p50") for k in art["chosen"]["objectives"]["rows_by_objective_set"])
    # a row of the case that states a request-scope figure, or another metric of X, is refused as well
    sets = sets_of(registry_of(tmp_path))
    sets["p50"]["T"] = dict(sets["p90"]["T"], scope="request")
    assert "objective T" in refused_text(tmp_path, odd, extra={"objective_sets": sets, "case_names": case_names_of(rows)})


def test_a_set_whose_definition_version_differs_from_the_registrys_is_refused_naming_set_and_objective(tmp_path):
    """Guards #2773: a table whose descriptor states another version of a metric's definition than the registry's is refused, naming the set and the objective."""
    rows = subset_table()
    sets = sets_of(registry_of(tmp_path))
    sets["p90"]["I"]["definition_sha256"] = "0" * 64
    msg = refused_text(tmp_path, rows, extra={"objective_sets": sets})
    assert "'p90'" in msg and "objective I" in msg and "interactivity_p90" in msg
    sets = sets_of(registry_of(tmp_path))
    del sets["p90"]["T"]
    assert "'p90'" in refused_text(tmp_path, rows, extra={"objective_sets": sets})
    assert "objective_sets" in refused_text(tmp_path, rows, extra={"objective_sets": {}})
    odd = copy.deepcopy(rows)
    odd[0]["objectives"] = "no-such-set"
    msg = refused_text(tmp_path, odd)
    assert "no-such-set" in msg and repr(rows[0]["id"]) in msg
    # the registry the writer is given is the one the versions are of: a table written against another definition of ttft_p90_ms is refused
    ptr = base_pointer(tmp_path, rows)
    reg = copy.deepcopy(REGISTRY)
    for d in reg["metrics"]:
        if d["id"] == "ttft_p90_ms":
            d["unit"] = "s"
    make_stub(tmp_path, registry=reg)
    with pytest.raises(F.Refusal) as e:
        F.run(F.parser().parse_args(["--out", str(tmp_path / "out"), "--writer-commit", COMMIT, "--replaces", "none", "--base", str(ptr),
                                     "--ledger", str(synthetic_ledger(tmp_path, rows)), "--blis", str(tmp_path / "blis")]))
    assert "'p90'" in str(e.value) and "objective T" in str(e.value) and "ttft_p90_ms" in str(e.value) and not (tmp_path / "out").exists()


def test_a_case_of_a_median_set_is_accepted_and_never_paired_on_a_front_that_uses_its_objective(tmp_path):
    """Guards #2773: a case all of whose rows state median TTFT is accepted, enters no label of the fronts XT, IT and XIT (which judge T), still enters
    XI's, and the artifact counts its rows by objective set. The old writer labelled the median's pairs on every front."""
    rows = subset_table()
    case = "dsv4|gb300|fp4|agentic"
    median = copy.deepcopy(rows)
    for r in median:
        if r["case"] == case:
            r["objectives"] = "p50"
    inside = [r for r in median if r["case"] == case]
    art = base_only(tmp_path, median, tmp_path / "out", figures_of=rows)
    by = art["chosen"]["objectives"]["rows_by_objective_set"]
    want = collections.Counter(f"{r.get('source') or ('external' if r['external'] else 'decision')}|{r['objectives']}" for r in median)
    assert {k: v["points"] for k, v in by.items()} == dict(want)
    for k, v in by.items():
        assert v["admitted_objectives"] == (["X", "I"] if k.endswith("|p50") else ["X", "I", "T"]), k
    assert sum(v["points"] for k, v in by.items() if k.endswith("|p50")) == len(inside) > 0
    # the pairs, read as the writer reads them
    reg = registry_of(tmp_path)
    stage = F.stage_descriptors(reg)
    ledger = F.Ledger(str(synthetic_ledger(tmp_path, rows)))
    for table, labelled in ((median, False), (rows, True)):
        ptr = base_pointer(tmp_path, table, figures_of=rows)
        brows, _, sets = F.read_base(str(ptr), ledger, reg)
        P = F.Points(brows, sets, stage)
        pairs = F.Pairs(P, F.EPSILON)
        mine = np.array([P.case[a] == case and P.case[b] == case for a, b in zip(pairs.ia, pairs.ib)])
        assert mine.sum() > 0 and not (P.case[pairs.ia] != P.case[pairs.ib]).any()
        for f in ("XT", "IT", "XIT"):
            assert np.isfinite(pairs.Y[f][mine]).any() == labelled, f
            assert np.isfinite(pairs.Y[f][~mine]).any()
        assert np.isfinite(pairs.Y["XI"][mine]).any(), "a front that does not judge T still uses the case"


# ------------------------------------------------------------------ #2776: the case figures are the function's
def test_a_base_row_whose_figure_differs_from_the_catalogs_is_refused_naming_row_and_figure(tmp_path):
    """Guards #2776: a table whose model or chip figure differs from what `blis front figures` derives is refused, naming the row and the figure. The old
    writer trusted the table's own figures (and a context file's for an operator)."""
    rows = subset_table()
    k = [i for i, r in enumerate(rows) if r["group"] == "dsv4|h200" and not r.get("source")][4]
    for col, delta in (("m_tot", 0.5), ("m_act", -0.25), ("c_hbm", 1.0), ("c_bw", 0.1), ("c_fp8", 0.5)):
        odd = copy.deepcopy(rows)
        odd[k][col] += delta
        msg = refusal_of(tmp_path, odd, figures_of=rows)
        assert repr(rows[k]["id"]) in msg and f"{col} is" in msg, (col, msg)
    near = copy.deepcopy(rows)
    near[k]["m_tot"] += 1e-12
    base_only(tmp_path, near, tmp_path / "near", figures_of=rows)           # within the tolerance of the comparison
    # a model the pointer gives no catalog name cannot be checked, and is refused rather than trusted
    names = case_names_of(rows)
    del names["models"]["dsr1"]
    msg = refusal_of(tmp_path, rows, extra={"case_names": names})
    assert "'dsr1'" in msg and "case_names" in msg
    # and a pointer with no case_names at all
    ptr = base_pointer(tmp_path, rows)
    doc = json.load(open(ptr))
    del doc["case_names"]
    json.dump(doc, open(ptr, "w"))
    with pytest.raises(F.Refusal, match="case_names"):
        F.run(F.parser().parse_args(["--out", str(tmp_path / "out"), "--writer-commit", COMMIT, "--replaces", "none", "--base", str(ptr),
                                     "--ledger", str(synthetic_ledger(tmp_path, rows)), "--blis", str(tmp_path / "blis")]))


def test_the_artifacts_case_context_is_the_figures_the_function_derives_for_every_model_and_chip(tmp_path):
    """Guards #2776: case_context is written from the derived figures (and holds every model and chip of the table with its catalog names), not from the rows."""
    rows = subset_table()
    names = case_names_of(rows, {"b200": ["b200", "b200-sxm"]})
    art = base_only(tmp_path, rows, tmp_path / "out", extra={"case_names": names})
    cat = json.load(open(tmp_path / "stub.json"))
    ctx = art["case_context"]
    models = {r["group"].split("|", 1)[0] for r in rows}
    chips = {r["group"].split("|", 1)[1] for r in rows}
    assert set(ctx["models"]) == models and set(ctx["chips"]) == chips
    for m in models:
        (name,) = names["models"][m]
        assert ctx["models"][m] == dict(cat["models"][name], names=[name])
    for c in chips:
        want = dict(cat["chips"][c])
        if c in names["chips"]:
            want["names"] = sorted(names["chips"][c])
        assert ctx["chips"][c] == want
    assert set(ctx["chips"]["b200"]) == {"c_hbm", "c_bw", "c_fp8", "names"} and ctx["chips"]["b200"]["names"] == ["b200", "b200-sxm"]
    # the stub's figures are what is written, whatever the rows say: a catalog that changes with the rows unchanged is refused, so move both
    moved_rows = [dict(r, c_hbm=100.0) if r["group"].endswith("|h100") else r for r in rows]
    art2 = base_only(tmp_path, moved_rows, tmp_path / "out2")
    assert art2["case_context"]["chips"]["h100"]["c_hbm"] == 100.0 and art["case_context"]["chips"]["h100"]["c_hbm"] == 80.0


def test_an_operators_case_figures_come_from_blis_front_figures(tmp_path):
    """Guards #2776: an operator's point takes its seven case figures from `blis front figures`, so changing the stub's figure changes the row and the
    training hash. The old writer read them from a context file (--context) the operator wrote."""
    make_operator(tmp_path)
    first = F.run(F.parser().parse_args(argv(tmp_path, tmp_path / "a")))
    name = "g0-tp1-c4-s0-q128"
    rows, _ = F.read_operator(F.parser().parse_args(argv(tmp_path, tmp_path / "x")), str(tmp_path / "blis"))
    row = [r for r in rows if r["id"] == name][0]
    assert {c: row[c] for c in ("m_tot", "m_act", "c_hbm", "c_bw", "c_fp8", "lisl", "losl")} == DEFAULT_FIGURES
    make_stub(tmp_path, results={name: dict(m_tot=9.9, lisl=8.0)})
    second = F.run(F.parser().parse_args(argv(tmp_path, tmp_path / "b")))
    assert second["training_data_hash"] != first["training_data_hash"]
    rows, _ = F.read_operator(F.parser().parse_args(argv(tmp_path, tmp_path / "x")), str(tmp_path / "blis"))
    row = [r for r in rows if r["id"] == name][0]
    assert row["m_tot"] == 9.9 and row["lisl"] == 8.0 and row["c_bw"] == DEFAULT_FIGURES["c_bw"]
    # a point that the stub gives no figures for, or a run with no blis, is refused
    with pytest.raises(F.Refusal, match="--blis"):
        F.results_figures(None, [str(tmp_path / "measured" / f"{name}.json")])
    with pytest.raises(F.Refusal, match="registry"):
        F.run(F.parser().parse_args([a for a in argv(tmp_path, tmp_path / "c") if a not in ("--blis", str(tmp_path / "blis"))]))
    with pytest.raises(F.Refusal, match="cannot run|failed"):
        F.results_figures(str(tmp_path / "no-such-blis"), [str(tmp_path / "measured" / f"{name}.json")])


@pytest.mark.parametrize("flag", ["--context", "--select-hyper-parameters", "--add-certification"])
def test_the_removed_options_are_not_accepted(tmp_path, capsys, flag):
    """Guards #2750 and #2776: the context file, the inner-fold form selection and the bounds-only mode are gone, so the parser rejects them
    (argparse's error, exit code 2) and no fit starts."""
    with pytest.raises(SystemExit) as e:
        F.parser().parse_args(argv(tmp_path, tmp_path / "out", flag, str(tmp_path / "x")))
    assert not isinstance(e.value, F.Refusal) and e.value.code == 2
    assert flag in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_interactivity_is_the_named_constant_over_the_p90_time_per_output_token():
    """Guards #2773 and DEV-8: an operator's interactivity is MS_PER_S over tpot_p90_ms, the bits of the old 1000.0 over it."""
    assert F.MS_PER_S == 1000.0
    doc = F.load_doc(os.path.join(TESTDATA, "resultdocs", "conc16.json"))
    row = F.operator_row("conc16", doc, None, {"role": "fit"}, DEFAULT_FIGURES)
    tpot = doc["metrics"]["tpot_p90_ms"]["value"]
    assert row["V"][1] == math.log(1000.0 / tpot) and row["objectives"] == F.OPERATOR_SET
    assert row["V"][2] == -math.log(doc["metrics"]["ttft_p90_ms"]["value"])


# ------------------------------------------------------------------ certification reads fit-role points only (DEC-2, #2750)
def test_the_bounds_are_unchanged_by_select_or_held_rows_and_are_estimated_from_fit_points_only():
    """Guards DEC-2 and #2750: adding select-role or held rows to the input leaves the certification bounds as they were, and changing a fit-role point's
    measurement changes them. The old bound took every included point, so a select row moved it."""
    fit = cert_rows(CERT["train"])
    sel = cert_rows(CERT["train"][:3], "select", "s-")
    held = cert_rows(CERT["train"][3:6], "held", "h-")
    bound = lambda rows, include=None: F.certification_bounds(F.Points([F.row_of_table(r) for r in rows]), np.ones(len(rows), bool) if include is None else include,
                                                             0.1, 5, EPS)
    want = bound(fit)
    assert want["fronts"]["XI"]["pairs"] == CERT["training_pairs"] and want["fronts"]["XI"]["bound"] is not None
    assert bound(fit + sel) == want and bound(fit + sel + held) == want
    include = np.array([r["role"] != "held" for r in fit + sel + held])
    assert bound(fit + sel + held, include) == want
    wild = [dict(r, measured=[r["measured"][0] + 50, r["measured"][1] - 50, None]) for r in sel + held]
    assert bound(fit + wild) == want
    k = len(fit) // 2
    shifted = copy.deepcopy(fit)
    shifted[k]["measured"] = [shifted[k]["measured"][0] + 1.0, shifted[k]["measured"][1] - 1.0, None]
    assert bound(shifted) != want
    assert bound(sel)["fronts"]["XI"] == dict(bound=None, pairs=0), "select points alone are no sample"


def test_the_artifacts_bounds_do_not_read_the_select_rows_of_the_table(tmp_path):
    """Guards DEC-2 and #2750: a table with its select-role rows and the same table without them have one certification."""
    rows = subset_table()
    without = [r for r in rows if r["role"] != "select"]
    assert len(without) < len(rows)
    a = base_only(tmp_path, rows, tmp_path / "a")
    b = base_only(tmp_path, without, tmp_path / "b")
    assert a["certification"] == b["certification"] and a["certification"]["fronts"]["XI"]["pairs"] > 0
    assert a["training_data_hash"] == b["training_data_hash"]
