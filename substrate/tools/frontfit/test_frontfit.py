# Original to this repository.
"""Tests of the fit tool. Run: python3 -m pytest substrate/tools/frontfit -q

The expected values come from outside the tool: the shipped writer's own functions (testdata/subset, written by the
pipeline that wrote the shipped artifact), the features the stage's Go tests are held to (substrate/decision/testdata/
features.json), and `blis front`'s own reading of the Results in testdata/resultdocs (testdata/points.json, checked by
cmd/front_fit_command_test.go). FRONTFIT_DIR names another copy of frontfit.py to test (the mutation checks use it).
"""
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


# ------------------------------------------------------------------ parity with the pipeline that wrote the shipped artifact
def subset_table():
    """The fixture's rows. Their units and roles are synthetic and kept in a file of their own: a committed file may not pair an identifier with a role (D4)."""
    roles = json.load(open(os.path.join(TESTDATA, "subset", "roles.json")))
    return [dict(json.loads(ln), **roles[json.loads(ln)["id"]]) for ln in open(os.path.join(TESTDATA, "subset", "table.jsonl"))]


def synthetic_ledger(tmp, rows):
    """A ledger directory, written for the test, in which every unit of `rows` has the role the row states: fit and anchor from the published lists,
    select and held from the legacy sides, and a unit of role `undetermined` on no list. Two sources are training-only (fit, select and validate)."""
    d = tmp / "ledger"
    (d / "published").mkdir(parents=True, exist_ok=True)
    (d / "units").mkdir(exist_ok=True)
    unit_role = {r["unit"]: r["role"] for r in rows if r.get("unit")}
    lst = lambda role: "".join(f"  - {u}\n" for u, ro in sorted(unit_role.items()) if ro == role)
    (d / "published" / "fit.yaml").write_text("kind: PublishedUnits\nrole: fit\nunits:\n" + lst("fit"))
    (d / "published" / "anchor.yaml").write_text("kind: PublishedUnits\nrole: anchor\nunits:\n" + lst("anchor"))
    side = {"select": "FIT", "fit": "FIT", "held": "HELD", "anchor": "HELD"}
    (d / "legacy-map.yaml").write_text("kind: LegacyMap\nunits:\n" + "".join(f"  - {u} {side[ro]}\n" for u, ro in sorted(unit_role.items()) if ro in side))
    with gzip.open(d / "units" / "inferencex.jsonl.gz", "wt") as f:
        for u in sorted(unit_role):
            f.write(json.dumps({"unit_id": u}) + "\n")
    train = "      - {role: fit, from: 0, to: 69}\n      - {role: select, from: 70, to: 84}\n      - {role: validate, from: 85, to: 99}\n"
    (d / "ledger.yaml").write_text(
        "kind: Ledger\nrules:\n  inferencex:\n    cut_points:\n      - {role: fit, from: 0, to: 29}\n      - {role: held, from: 50, to: 79}\n"
        "    legacy:\n      FIT:\n        - {role: fit, from: 0, to: 74}\n  # a comment\n"
        "  configiq:\n    cut_points:\n      - {role: fit, from: 0, to: 29}\n      - {role: anchor, from: 80, to: 99}\n"
        "  vllm-ci-perf:\n    cut_points:\n" + train + "  sglang-nightly:\n    cut_points:\n" + train)
    return d


def subset_points(tmp_path=None):
    """The fixture's points with the keep and role the ledger gives them (a ledger written to match the fixture's synthetic units)."""
    import tempfile
    from pathlib import Path
    tmp = Path(tmp_path or tempfile.mkdtemp())
    rows = subset_table()
    ledger = F.Ledger(str(synthetic_ledger(tmp, rows)))
    out = []
    for r in rows:
        keep, role, why = ledger.classify(r)
        out.append(dict(F.row_of_table(r), keep=keep, role=role, why=why))
    return F.Points(out)


MONOTONE = {"XI": (1, 1, 0), "XT": (1, 0, -1), "IT": (0, 1, -1), "XIT": (1, 1, -1)}      # the signs of dX, dI, dT in each front's model


def test_the_shipped_writers_models_are_reproduced_from_the_same_rows():
    exp = json.load(open(os.path.join(TESTDATA, "subset", "expected.json")))
    assert exp["xgboost"] == pytest.importorskip("xgboost").__version__
    P = subset_points()
    left_out = F.excluded_points(P)
    assert 0 < left_out.sum() < P.n, "the fixture must hold points the ledger leaves out"
    assert set(P.role[~left_out]) == {"fit", "select", "training_only_source"}, "only ledger roles fit and select, and training-only sources, train"
    pairs = F.Pairs(P, F.EPSILON)
    models, fallbacks, digest, record = F.fit_all(pairs, ~left_out, {f: 2 for f in F.FRONTS})
    assert digest == exp["training_data_hash"]
    assert {k: v["rows"] for k, v in record.items()} == exp["rows"]
    probe = np.array([[np.nan if v is None else v for v in r] for r in exp["probe"]], np.float32)
    worst = 0.0
    for f in F.FRONTS:
        for kind, d in (("model", models), ("fallback", fallbacks)):
            X = probe.copy()
            if kind == "fallback":
                X[:, :3] = np.nan
            got, want = d[f].predict_proba(X)[:, 1], np.array(exp["proba"][f"{kind}-{f}"])
            worst = max(worst, float(np.abs(got - want).max()))
    # The rows are the writer's on every platform (the hash and counts above). The trees are the writer's to 1e-6 where the fixture was
    # written: macOS, on arm64 and on x86-64 alike (they agree to 1.2e-7). On Linux the same rows, settings and versions grow different
    # trees, because the column sampler (colsample_bytree) draws differently there; row sampling and the first tree agree. So elsewhere
    # the models are held to what training guarantees on every platform.
    if exp["system"] == platform.system():
        assert worst < 1e-6, worst
    else:
        for f, signs in MONOTONE.items():
            c = models[f]
            X = probe.copy()
            for col, sgn in enumerate(signs):
                if sgn:
                    hi = X.copy()
                    hi[:, col] += 1.0
                    assert (sgn * (c.predict_proba(hi)[:, 1] - c.predict_proba(X)[:, 1])).min() >= -1e-7, (f, col)
            p = c.predict_proba(X)[:, 1]
            assert ((p >= 0) & (p <= 1)).all()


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
    json.dump({"*": {"m_tot": 3.4, "m_act": 3.4, "c_hbm": 80.0, "c_bw": 3.35, "c_fp8": 1.98, "lisl": 7.0, "losl": 6.0}}, open(tmp / "context.json", "w"))
    return roles


def argv(tmp, out, *extra):
    return ["--measured", str(tmp / "measured"), "--simulated", str(tmp / "simulated"), "--roles", str(tmp / "roles.json"),
            "--context", str(tmp / "context.json"), "--out", str(out), "--replaces", "none", "--writer-commit", COMMIT, *extra]


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("op")
    roles = make_operator(tmp, refuse=("g0-tp2-c16-s1-q128",))
    out = tmp / "artifact"
    art = F.run(F.parser().parse_args(argv(tmp, out)))
    return tmp, out, roles, art


def test_the_artifact_is_a_schema_4_decision_artifact_with_every_model(fitted):
    tmp, out, roles, art = fitted
    on_disk = json.load(open(out / "artifact.json"))
    assert on_disk == json.loads(json.dumps(art))
    assert on_disk["kind"] == "DecisionArtifact" and on_disk["schema_version"] == 4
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


def base_pointer(tmp, rows, extra=None):
    table = tmp / "base.jsonl"
    table.write_text("".join(json.dumps(r) + "\n" for r in rows))
    ptr = tmp / "pointer.json"
    json.dump(dict({"kind": "TrainingDataPointer", "path": "base.jsonl", "sha256": F.sha_file(str(table))}, **(extra or {})), open(ptr, "w"))
    return ptr


def base_args(tmp, rows, extra=None):
    """The arguments that name a base table and the ledger its rows are checked against."""
    return ["--base", str(base_pointer(tmp, rows, extra)), "--ledger", str(synthetic_ledger(tmp, subset_table()))]


def test_held_and_anchor_rows_of_the_base_data_never_reach_a_fit(tmp_path):
    rows = subset_table()
    roles = {r["role"] for r in rows}
    assert {"held", "anchor"} & roles, "the fixture must hold held or anchor rows"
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


def test_rows_in_no_ledger_unit_are_counted_and_never_trained_on(tmp_path):
    # DEC-2: a row with no unit, or a unit the ledger does not list, has no role, and a row with no role is not a training row.
    rows = subset_table()
    make_operator(tmp_path)
    lost = [dict(r, id="nounit-" + r["id"], unit=None, role="not_in_ledger") for r in rows if r["role"] == "fit" and not r.get("source")][:40]
    stray = [dict(r, id="stray-" + r["id"], unit="no-such-unit", role="fit") for r in rows if r["role"] == "fit" and not r.get("source")][:40]
    assert lost and stray
    base = F.run(F.parser().parse_args(argv(tmp_path, tmp_path / "a", *base_args(tmp_path, rows))))
    more = F.run(F.parser().parse_args(argv(tmp_path, tmp_path / "b", *base_args(tmp_path, rows + lost + stray))))
    assert more["training_data_hash"] == base["training_data_hash"] and more["role_counts"] == base["role_counts"]
    for f in F.FRONTS:
        assert (tmp_path / "a" / f"model-{f}.json").read_bytes() == (tmp_path / "b" / f"model-{f}.json").read_bytes()
    a, b = base["chosen"]["ledger"]["rows_left_out_by_reason"], more["chosen"]["ledger"]["rows_left_out_by_reason"]
    assert b["no_ledger_unit"] - a.get("no_ledger_unit", 0) == len(lost) and b["unit_not_in_the_ledger"] - a.get("unit_not_in_the_ledger", 0) == len(stray)


def test_the_role_the_ledger_gives_a_unit_decides_and_a_table_that_states_another_is_refused(tmp_path):
    # The table's role string is not trusted: a held unit marked fit in the table is refused, not trained on.
    rows = subset_table()
    liar = [dict(r, role="fit") if r["role"] == "held" else r for r in rows]
    with pytest.raises(F.Refusal, match="the ledger says its unit has role held"):
        F.read_base(str(base_pointer(tmp_path, liar)), F.Ledger(str(synthetic_ledger(tmp_path, rows))))
    # a row of a source the ledger classifies as training-only is kept; one of a source it gives held or anchor roles, or does not know, is not
    led = F.Ledger(str(synthetic_ledger(tmp_path, rows)))
    assert led.classify({"id": "1", "source": "vllm-ci-perf"})[0] and led.classify({"id": "1", "source": "sglang-nightly"})[0]
    assert led.classify({"id": "1", "source": "configiq"}) == (False, "source_not_training_only", "source_not_training_only")
    assert led.classify({"id": "1", "source": "nobody"}) == (False, "unknown_source", "unknown_source")
    assert led.classify({"id": "1", "source": "vllm-ci-perf", "unit": "u0"})[0] is False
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
    names = {"models": {"dsr1": ["deepseek-r1-0528"]}, "chips": {"b200": ["b200"]}}
    ptr_args = base_args(tmp_path, rows, {"case_names": names})
    out = tmp_path / "shipped"
    art = F.run(F.parser().parse_args(["--out", str(out), "--writer-commit", COMMIT, "--replaces", "none", "--cv-by", "case", *ptr_args]))
    cv = art["chosen"]["cross_validation"]
    assert "operator" not in {k for k, v in art["chosen"]["sources"].items() if v}
    assert cv["held_out_cases"] > 1 and all(set(f["held_out"]) for f in cv["folds"])
    # every grade is out of fold: a fold's cases are held out of the fit that grades them
    assert sum(f["cases"] for f in cv["folds"]) == cv["held_out_cases"]
    assert art["features"] == F.FEATS and art["certification"]["fronts"]
    ctx = art["case_context"]
    assert ctx["models"]["dsr1"]["names"] == ["deepseek-r1-0528"] and ctx["chips"]["b200"]["c_hbm"] == 180.0
    assert set(ctx["chips"]["b200"]) == {"c_hbm", "c_bw", "c_fp8", "names"}


def test_a_fold_never_trains_on_a_row_of_the_group_it_grades(tmp_path, monkeypatch):
    rows = subset_table()
    seen = []
    real = F.fit_all

    def spy(pairs, include, hp):
        seen.append(include.copy())
        return real(pairs, include, hp)
    monkeypatch.setattr(F, "fit_all", spy)
    F.run(F.parser().parse_args(["--out", str(tmp_path / "o"), "--writer-commit", COMMIT, "--replaces", "none", *base_args(tmp_path, rows)]))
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


def test_hyper_parameters_can_be_chosen_on_inner_folds(tmp_path):
    make_operator(tmp_path)
    art = F.run(F.parser().parse_args(argv(tmp_path, tmp_path / "out", "--select-hyper-parameters")))
    votes = art["chosen"]["inner_fold_mean_f1_by_hyper_parameters"]
    assert set(votes) == set(F.FRONTS) and all(len(v) == len(F.HPS) for v in votes.values())


# ------------------------------------------------------------------ the simulator's refusals
def test_a_point_the_simulator_refused_trains_only_the_fallback(fitted):
    tmp, out, roles, art = fitted
    t = art["chosen"]["training"]
    assert t["fallback-XI"]["rows"] > t["model-XI"]["rows"]


# ------------------------------------------------------------------ certification (design 15.7)
EPS = math.log(1.05)


def cert_points(errors, concs=None, lengths=True, case="c"):
    """One case of points with different configurations and one concurrency, each with a known error (prediction less measurement) on log X, log I and
    -log T. The measurements are drawn, the predictions are the measurements plus the stated errors, so each pair's separating error is known."""
    rng = np.random.default_rng(7)
    rows = []
    for k, e in enumerate(errors):
        v = rng.normal(0, 1.0, 3)
        base = dict(id=f"{case}#{k}", case=case, group=case, unit=f"{case}#{k}", role="fit", ok=True, measured=list(v), simulated=list(v + e),
                    kind=0, tp=float(k + 1), lconc=math.log(4 if concs is None else concs[k]))
        if lengths is True or (lengths and lengths[k]):
            base.update(lisl=7.0, losl=6.0)
        rows.append(base)
    return F.Points([F.row_of_table(r) for r in rows])


def all_pairs_sep(errors, objectives):
    e = np.asarray(errors, float)[:, objectives]
    i, j = np.triu_indices(len(e), 1)
    return np.abs(e[i] - e[j])


def test_a_bound_is_the_quantile_of_the_objectives_own_separating_error():
    # X and I are predicted to within 0.02; T is off by up to 2.0. The bound of X must be as small as X's own error, not the largest error of the front.
    rng = np.random.default_rng(3)
    errors = np.column_stack([rng.uniform(-0.02, 0.02, 40), rng.uniform(-0.02, 0.02, 40), rng.uniform(-2, 2, 40)])
    P = cert_points(errors)
    c = F.certification_bounds(P, np.ones(P.n, bool), 0.1, 30, EPS)
    r = c["fronts"]["XT"]["strata"]["fixed_length/one_setting"]
    assert r["pairs"] == 40 * 39 // 2
    assert r["bounds"]["X"] <= 0.04 and r["bounds"]["T"] > 1.0, r
    sep = all_pairs_sep(errors, [0, 2])
    b = np.array([r["bounds"]["X"], r["bounds"]["T"]])
    assert (sep > b).any(axis=1).mean() <= 0.1                      # at most alpha of the training pairs fail Theorem 1's condition on some objective
    assert (sep[:, 0] <= b[0]).all() or (sep[:, 0] > b[0]).mean() <= 0.1
    xi = c["fronts"]["XI"]["strata"]["fixed_length/one_setting"]["bounds"]
    assert xi["X"] <= 0.04 and xi["I"] <= 0.04, xi                    # a front that does not judge T does not pay for T's error


def test_the_bound_is_a_sample_value_and_the_pairs_it_leaves_above_it_are_few():
    errors = np.column_stack([np.linspace(0, 1, 30), np.linspace(1, 0, 30), np.zeros(30)])
    P = cert_points(errors)
    c = F.certification_bounds(P, np.ones(P.n, bool), 0.2, 30, EPS)
    b = c["fronts"]["XI"]["strata"]["fixed_length/one_setting"]["bounds"]
    sep = all_pairs_sep(errors, [0, 1])
    assert b["X"] in set(sep[:, 0].tolist()) and b["I"] in set(sep[:, 1].tolist())
    assert (sep > np.array([b["X"], b["I"]])).any(axis=1).mean() <= 0.2


def test_every_pair_of_different_configurations_at_one_load_counts_not_only_pairs_measured_to_dominate():
    # The measurements here dominate nowhere (each point is better on one objective and worse on another), and the bound still rests on every pair.
    rng = np.random.default_rng(5)
    errors = rng.normal(0, 0.1, (12, 3))
    P = cert_points(errors)
    P.V[:, 0] = np.arange(12.0)
    P.V[:, 1] = -np.arange(12.0)
    P.V[:, 2] = 0.0
    P.S[:] = P.V + errors
    c = F.certification_bounds(P, np.ones(P.n, bool), 0.1, 30, EPS)
    assert c["fronts"]["XI"]["strata"]["fixed_length/one_setting"]["pairs"] == 66


def test_pairs_of_other_concurrencies_or_the_same_configuration_or_without_an_answer_are_not_training_pairs():
    errors = np.zeros((6, 3))
    P = cert_points(errors, concs=[4, 4, 4, 8, 8, 8])
    P.tp[:] = [1, 2, 2, 1, 2, 3]
    P.ok[5] = False
    c = F.certification_bounds(P, np.ones(P.n, bool), 0.1, 1, EPS)
    # at load 4: (0,1) (0,2) differ, (1,2) is one configuration; at load 8: (3,4) differs, (3,5) and (4,5) have no answer from point 5
    assert c["fronts"]["XI"]["strata"]["fixed_length/one_setting"]["pairs"] == 3


def test_a_trace_workload_has_a_bound_of_its_own_and_too_few_pairs_certify_nothing():
    rng = np.random.default_rng(11)
    errors = np.column_stack([rng.normal(0, 0.05, 20), rng.normal(0, 0.05, 20), rng.normal(0, 0.05, 20)])
    errors[10:] *= 20                                               # the trace points are twenty times worse
    lengths = [True] * 10 + [False] * 10
    P = cert_points(errors, lengths=lengths)
    c = F.certification_bounds(P, np.ones(P.n, bool), 0.1, 30, EPS)["fronts"]["XI"]["strata"]
    fixed, other = c["fixed_length/one_setting"], c["other/one_setting"]
    assert fixed["pairs"] == 45 and fixed["bounds"] is not None
    assert other["pairs"] == 145 and other["bounds"]["X"] > 10 * fixed["bounds"]["X"]
    few = F.certification_bounds(P, np.ones(P.n, bool), 0.1, 100, EPS)["fronts"]["XI"]["strata"]
    assert few["fixed_length/one_setting"]["bounds"] is None and few["fixed_length/one_setting"]["pairs"] == 45 and few["other/one_setting"]["bounds"] is not None


def test_pairs_that_differ_in_one_setting_and_pairs_that_differ_in_several_have_bounds_of_their_own():
    rng = np.random.default_rng(13)
    n = 30
    errors = rng.normal(0, 0.05, (n, 3))
    P = cert_points(errors)
    P.spec[:] = 0.0
    P.tp[:] = np.arange(n) % 5 + 1
    P.spec[:] = np.arange(n) // 5 % 2                         # tp varies in 5 steps, spec in 2: points differ in one setting or two
    P.ep[:] = np.arange(n) // 10
    errors_big = errors.copy()
    P.S[:] = P.V + errors
    # a pair differing in two or more settings is predicted far worse than one differing in a single setting
    multi = np.array([(P.ep[i] != P.ep[0]) or (P.spec[i] != P.spec[0]) for i in range(n)])
    P.S[multi] += rng.normal(0, 1.0, (int(multi.sum()), 3))
    c = F.certification_bounds(P, np.ones(P.n, bool), 0.1, 30, EPS)["fronts"]["XI"]["strata"]
    one, several = c["fixed_length/one_setting"], c["fixed_length/several"]
    assert one["pairs"] > 0 and several["pairs"] > 0 and one["pairs"] + several["pairs"] == len(F.CasePairs(P, np.arange(n), "XI", same_role=True))
    if one["bounds"] and several["bounds"]:
        assert several["bounds"]["X"] > one["bounds"]["X"]


def test_a_pair_is_of_one_setting_only_when_the_engine_is_the_same_and_one_setting_differs():
    def kind(tp=(1.0, 2.0), seqs=(128.0, 128.0), engine=(0.0, 0.0)):
        P = cert_points(np.zeros((2, 3)))
        P.tp[:], P.seqs[:], P.engine[:] = tp, seqs, engine
        return list(F.CasePairs(P, np.arange(2), "XI").stratum)
    assert kind() == ["fixed_length/one_setting"]
    assert kind(seqs=(128.0, 256.0)) == ["fixed_length/several"]                       # tp and seqs differ
    assert kind(engine=(0.0, 1.0)) == ["fixed_length/several"]                         # one setting, but two engines
    assert kind(tp=(2.0, 2.0), seqs=(128.0, 256.0)) == ["fixed_length/one_setting"]    # seqs alone differs


def test_split_conformal_bounds_split_cases_between_the_scale_and_the_calibration_and_keep_the_rank():
    rng = np.random.default_rng(31)
    by_case = [(f"case{k}", np.abs(rng.normal(0, 0.1, (40, 2)))) for k in range(30)]
    b = F.conformal_bound(by_case, 0.1, 30)
    cal = np.concatenate([e for c, e in by_case if F.calibration_case(c)])
    fit = np.concatenate([e for c, e in by_case if not F.calibration_case(c)])
    scale = np.median(fit, axis=0)
    score = np.sort((cal / scale).max(axis=1))
    assert np.allclose(b, score[math.ceil((len(cal) + 1) * 0.9) - 1] * scale)
    assert F.conformal_bound(by_case[:2], 0.1, 30) is None or len(by_case[:2]) > 1     # too few calibration pairs: nothing
    assert F.conformal_bound([(c, e[:3]) for c, e in by_case], 0.001, 1) is None      # the rank (n + 1)(1 - alpha) exceeds n: no bound


def test_the_bound_reads_only_the_points_marked_for_training():
    rng = np.random.default_rng(2)
    P = cert_points(rng.normal(0, 0.3, (30, 3)))
    half = np.arange(P.n) % 2 == 0
    full = F.certification_bounds(P, np.ones(P.n, bool), 0.1, 5, EPS)["fronts"]["XI"]["strata"]["fixed_length/one_setting"]
    part = F.certification_bounds(P, half, 0.1, 5, EPS)["fronts"]["XI"]["strata"]["fixed_length/one_setting"]
    assert part["pairs"] < full["pairs"] and part["bounds"] != full["bounds"]
    P.V[~half] += 100.0                         # the measurements of the points left out change nothing
    assert F.certification_bounds(P, half, 0.1, 5, EPS)["fronts"]["XI"]["strata"]["fixed_length/one_setting"] == part


def test_dominance_needs_every_objective_to_clear_its_bound_and_non_dominance_needs_one():
    e = EPS
    b = [0.1, 0.5]
    D = np.array([[e + 0.2, e + 0.6],     # clears both: i dominates j
                  [e + 0.2, e + 0.4],     # clears X, not I: dominance not certified; j does not dominate i either; non-dominance needs both orders
                  [-(e + 0.2), -(e + 0.6)],   # j dominates i
                  [e + 0.3, -(e + 0.6)],  # i better on X, worse on I by more than the bound: both orders non-dominating
                  [e + 0.3, -(e + 0.4)]]) # the I margin of the trade-off is inside its bound: not certified
    rel = F.certified_relation(D, e, b)
    assert rel[0] == 1 and np.isnan(rel[1]) and rel[2] == -1 and rel[3] == 0 and np.isnan(rel[4])


def test_a_margin_equal_to_the_bound_is_not_certified_and_one_beyond_it_is():
    e = EPS
    D = np.array([[e + 0.3, e + 0.6]])
    assert np.isnan(F.certified_relation(D, e, [0.3, 0.3])[0]) or F.certified_relation(D, e, [0.3, 0.3])[0] == 1   # (D - e) may round below 0.3
    margin = float(D[0, 0] - e)
    assert F.certified_relation(D, e, [np.nextafter(margin, 0), 0.0])[0] == 1
    assert np.isnan(F.certified_relation(D, e, [margin, 0.0])[0])


def test_when_every_pairs_separating_error_is_within_its_bound_every_certified_pair_has_the_measured_relation():
    # Theorem 1's deterministic case: errors bounded objective by objective by b/2 each, so any two points' separating errors are within b.
    rng = np.random.default_rng(17)
    b = np.array([0.15, 0.3, 0.6])
    errors = rng.uniform(-1, 1, (400, 3)) * (b / 2)
    meas = rng.normal(0, 0.4, (400, 3))
    pred = meas + errors
    i, j = np.triu_indices(400, 1)
    sel = rng.random(len(i)) < 0.2
    i, j = i[sel], j[sel]
    rel = F.certified_relation(pred[i] - pred[j], EPS, b)
    truth = F.measured_relation(meas[i] - meas[j], EPS)
    cert = ~np.isnan(rel)
    assert cert.sum() > 200 and (rel[cert] == truth[cert]).all()
    assert {-1.0, 0.0, 1.0} <= set(rel[cert].tolist())               # all three relations are certified, and none wrongly
    # the one-bound rule of the version 3 artifact, at the largest bound, certifies fewer of the same pairs
    one = F.certified_relation(pred[i] - pred[j], EPS, [b.max()] * 3)
    assert (~np.isnan(one)).sum() < cert.sum()


def test_certified_pairs_are_counted_by_stratum_and_the_wrong_ones_by_the_measured_relation():
    e = EPS
    meas = np.array([[0.0, 0, 0], [1.0, 1.0, 1.0], [0.0, 0.0, 0.0]])
    pred = meas.copy()
    pred[2] += [2.0, 2.0, 2.0]                    # point 2 is predicted far above point 0 and measured equal to it
    P = F.Points([F.row_of_table(dict(id=f"p{k}", case="c", group="c", unit=f"u{k}", role="fit", ok=True, measured=list(meas[k]), simulated=list(pred[k]),
                                      kind=0, tp=float(k + 1), lconc=1.0, lisl=7.0, losl=6.0)) for k in range(3)])
    cps = F.pair_cases(P, np.ones(3, bool), "XI")
    o = F.certify_outcomes(cps, {"fixed_length/one_setting": [0.1, 0.1]}, e)
    assert o["pairs"] == 3 and o["certified_fixed_length/one_setting"] == 3 and o["wrong_fixed_length/one_setting"] == 2     # (0,2) and (1,2) are certified dominance of 2, measured not
    assert o["wrong"] == 2 and o["certified_dominance"] == 3 and o["wrong_dominance"] == 2
    assert F.certify_outcomes(cps, {"other/several": [0.1] * 2}, e).get("certified", 0) == 0


def test_a_wilson_interval_brackets_the_rate_and_is_wide_for_few_pairs():
    lo, hi = F.wilson(5, 50)
    assert lo < 0.1 < hi and 0.04 < lo and hi < 0.22
    lo2, hi2 = F.wilson(0, 10)
    assert lo2 == 0 or lo2 < 1e-12
    assert hi2 > 0.25 and F.wilson(0, 0) is None


def test_the_artifact_records_alpha_the_bounds_and_the_pairs_behind_them(fitted):
    tmp, out, roles, art = fitted
    c = art["certification"]
    assert art["schema_version"] == 4
    assert c["alpha"] == 0.10 and c["min_pairs"] == 30 and set(c["fronts"]) == set(F.FRONTS)
    for f, v in c["fronts"].items():
        r = v["strata"]["fixed_length/one_setting"]
        assert set(r["bounds"]) == set(F.OBJ_NAMES[o] for o in F.FRONTS[f]) and all(x >= 0 for x in r["bounds"].values()) and r["pairs"] >= 30
        assert v["strata"]["other/one_setting"] == dict(bounds=None, pairs=0)       # the operator's runs all state their lengths
    assert json.load(open(out / "artifact.json"))["certification"] == c
    g = art["chosen"]["grades"]["certification"]
    assert g["alpha"] == 0.10 and all(g["fronts"][f]["pairs"] > 0 and g["fronts"][f]["error_rate_wilson95"] is not None or g["fronts"][f]["certified"] == 0 for f in F.FRONTS)


def test_a_front_with_too_few_pairs_certifies_nothing_and_the_option_sets_alpha(tmp_path):
    make_operator(tmp_path)
    art = F.run(F.parser().parse_args(argv(tmp_path, tmp_path / "a", "--min-pairs", "1000000", "--alpha", "0.2")))
    assert art["certification"]["alpha"] == 0.2
    assert all(r["bounds"] is None for v in art["certification"]["fronts"].values() for r in v["strata"].values())
    loose = F.run(F.parser().parse_args(argv(tmp_path, tmp_path / "b", "--alpha", "0.5")))
    strict = F.run(F.parser().parse_args(argv(tmp_path, tmp_path / "c", "--alpha", "0.05")))
    for f in F.FRONTS:
        for o in loose["certification"]["fronts"][f]["strata"]["fixed_length/one_setting"]["bounds"]:
            assert loose["certification"]["fronts"][f]["strata"]["fixed_length/one_setting"]["bounds"][o] <= strict["certification"]["fronts"][f]["strata"]["fixed_length/one_setting"]["bounds"][o]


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


def test_certification_of_a_version_3_artifact_is_replaced_without_touching_its_models(tmp_path):
    rows = subset_table()
    ptr = base_pointer(tmp_path, rows)
    art = json.load(open(os.path.join(DECISION, "artifact", "artifact.json")))
    art["schema_version"] = 3
    art["certification"] = dict(alpha=0.1, min_pairs=30, fronts={f: dict(bound=1.0, pairs=100) for f in F.FRONTS})
    d = tmp_path / "old"
    d.mkdir()
    (d / "model-XI.json").write_text("{}")
    json.dump(art, open(d / "artifact.json", "w"))
    a = F.parser().parse_args(["--add-certification", str(d), "--base", str(ptr), "--ledger", str(synthetic_ledger(tmp_path, rows)), "--writer-commit", COMMIT])
    new = F.add_certification(a)
    P = subset_points(tmp_path)
    want = F.certification_bounds(P, ~F.excluded_points(P), 0.10, 30, math.log(1.05))
    assert new["schema_version"] == 4 and new["certification"] == want
    assert new["chosen"]["grades"]["certification"]["fronts"]["XI"]["pairs"] > 0
    assert (d / "model-XI.json").read_text() == "{}" and new["training_data_hash"] == art["training_data_hash"]
    new["schema_version"] = 1
    json.dump(new, open(d / "artifact.json", "w"))
    with pytest.raises(F.Refusal, match="version 2 or 3"):
        F.add_certification(a)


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


def test_a_context_file_that_states_a_data_source_is_refused(tmp_path):
    p = tmp_path / "ctx.json"
    json.dump({"*": {"m_tot": 3.4, "src": 1}}, open(p, "w"))
    with pytest.raises(F.Refusal, match="src"):
        F.read_context(str(p))
    json.dump({"*": {"m_tot": 3.4, "lisl": 7.0}}, open(p, "w"))
    assert F.read_context(str(p)) == {"*": {"m_tot": 3.4, "lisl": 7.0}}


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


# ------------------------------------------------------------------ design 15.5: a stage is fitted to one evaluator's values
def estimate_of(doc):
    d = copy.deepcopy(doc)
    d["evaluator"] = {"command": "estimate", "form": "reduced", "regime": "r", "path": "p", "per_request": "absent"}
    return d


def test_an_artifact_names_the_evaluator_of_the_values_it_was_fitted_to(tmp_path):
    make_operator(tmp_path)
    sim = tmp_path / "simulated"
    for p in sim.iterdir():
        d = json.load(open(p))
        if d.get("kind") != "Refusal":
            json.dump(estimate_of(d), open(p, "w"))
    art = F.run(F.parser().parse_args(argv(tmp_path, tmp_path / "est")))
    assert art["evaluator"] == "estimate"
    assert json.load(open(tmp_path / "est" / "artifact.json"))["evaluator"] == "estimate"


def test_an_artifact_fitted_to_run_names_no_evaluator_and_loads_as_before(fitted):
    tmp, out, roles, art = fitted
    assert "evaluator" not in art


def test_simulated_values_of_two_evaluators_are_refused(tmp_path):
    make_operator(tmp_path)
    p = sorted((tmp_path / "simulated").iterdir())[0]
    json.dump(estimate_of(json.load(open(p))), open(p, "w"))
    with pytest.raises(F.Refusal, match="more than one evaluator"):
        F.run(F.parser().parse_args(argv(tmp_path, tmp_path / "mixed")))
    assert not (tmp_path / "mixed").exists()


def test_a_training_pair_has_two_points_of_one_role():
    rng = np.random.default_rng(23)
    P = cert_points(rng.normal(0, 0.2, (12, 3)))
    P.role[:6] = "fit"
    P.role[6:] = "select"
    got = F.certification_bounds(P, np.ones(P.n, bool), 0.1, 1, EPS)["fronts"]["XI"]["strata"]["fixed_length/one_setting"]["pairs"]
    assert got == 2 * (6 * 5 // 2)                      # pairs inside each role; none across
    P.role[:] = "fit"
    assert F.certification_bounds(P, np.ones(P.n, bool), 0.1, 1, EPS)["fronts"]["XI"]["strata"]["fixed_length/one_setting"]["pairs"] == 66
