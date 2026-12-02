"""Writes the expected values of the stage's parity tests with pairlib.py (xgboost 2.1):

  python3 -I gen_parity.py check                      the Python features equal testdata/features.json
  python3 -I gen_parity.py combined ARTIFACT_DIR      rewrites combined/parity.json from the points in it, with ARTIFACT_DIR's models
  python3 -I gen_parity.py fixture                    rewrites artifact/parity.json from the fixture artifact (see gen_artifact.py)
"""
import json, os, sys
import numpy as np
import xgboost as xgb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pairlib as L

HERE = os.path.dirname(os.path.abspath(__file__))
FRONTS = ("XI", "XT", "IT", "XIT")


def load(dirn):
    m, f = {}, {}
    for fr in FRONTS:
        for d, fn in ((m, "model-"), (f, "fallback-")):
            p = os.path.join(dirn, fn + fr + ".json")
            if os.path.exists(p):
                c = xgb.XGBClassifier(); c.load_model(p); d[fr] = c
    return m, f


def check():
    fx = json.load(open(os.path.join(HERE, "features.json")))
    assert fx["feats"] == L.FEATS
    for pr in fx["pairs"]:
        got = np.array(L.pair_features(fx["points"][pr["a"]], fx["points"][pr["b"]]), np.float32)
        want = np.array([np.nan if x is None else x for x in pr["x"]], np.float32)
        assert np.array_equal(got, want, equal_nan=True), (pr["a"], pr["b"], got, want)
    print("features agree on", len(fx["pairs"]), "pairs")


def record(models, fallbacks, points):
    out = {}
    for fr in FRONTS:
        pi, ans = L.combined(models, fallbacks, points, fr)
        placed = [True] * len(points)
        np.fill_diagonal(pi, 0.0)
        out[fr] = dict(pi=pi.tolist(), answered=[bool(a) for a in ans], on_front=L.on_front(pi.tolist(), placed), front_score=[float(x) for x in L.front_score(pi)])
    return out


if __name__ == "__main__":
    what = sys.argv[1]
    check()
    if what == "combined":
        models, fallbacks = load(sys.argv[2])
        path = os.path.join(HERE, "combined", "parity.json")
        fx = json.load(open(path))
        for c in fx["cases"]:
            pts = c["points"]
            for p in pts:
                p.pop("src", None)
            c["fronts"] = record(models, fallbacks, pts)
        json.dump(fx, open(path, "w"), separators=(",", ":"))
        print("combined", len(fx["cases"]), "cases")
    elif what == "fixture":
        models, _ = load(os.path.join(HERE, "artifact"))
        path = os.path.join(HERE, "artifact", "parity.json")
        par = json.load(open(path)); fx = json.load(open(os.path.join(HERE, "features.json")))
        pts = [fx["points"][k] for k in par["points"]]
        out = {}
        for fr in FRONTS:
            n = len(pts)
            g = np.zeros((n, n))
            for i in range(n):
                for j in range(n):
                    if i != j:
                        g[i, j] = models[fr].predict_proba(np.array([L.pair_features(pts[i], pts[j]) + [np.nan] * 25], np.float32))[0, 1]
            pi = g / np.maximum(1.0, g + g.T); np.fill_diagonal(pi, 0.0)
            out[fr] = dict(pi=pi.tolist(), on_front=L.on_front(pi.tolist(), [True] * n), front_score=[float(x) for x in L.front_score(pi)])
        par["fronts"] = out
        json.dump(par, open(path, "w"), separators=(",", ":"))
