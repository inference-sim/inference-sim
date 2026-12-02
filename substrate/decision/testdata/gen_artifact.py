"""Writes the fixture artifact, artifact/: four small XGBoost models of the 53 stage inputs (schema version 1, no fallback), fitted with xgboost 2.1 on
synthetic pairs of the ten real points of features.json (each given random simulator predictions, the measurement being the prediction plus noise, a
pair labelled 1 when the first point dominates the second by more than 5% on every objective of the front). The 24 inputs this stage does not have are
missing in every row. Run gen_parity.py fixture afterwards to write artifact/parity.json.

  python3 -I gen_artifact.py     (needs xgboost 2.1)
"""
import json, math, os, sys
import numpy as np
import xgboost as xgb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pairlib as L

HERE = os.path.dirname(os.path.abspath(__file__))
FRONTS = {"XI": (0, 1), "XT": (0, 2), "IT": (1, 2), "XIT": (0, 1, 2)}
STAGE = list(L.FEATS) + [d + "_" + g for g in ("L1K", "L1KH", "L1F") for d in ("dX", "dI", "dT")] + ["dT_adj"] + \
    ["ref_a", "ref_b", "ddX", "ddI", "ddT", "sdX_a", "sdI_a", "sdT_a", "sdX_b", "sdI_b", "sdT_b", "pi_a", "pi_b"] + ["ver", "same_version"]
assert len(STAGE) == 53
rng = np.random.default_rng(11)
pts = json.load(open(os.path.join(HERE, "features.json")))["points"]
rows, labels = [], {f: [] for f in FRONTS}
eps = math.log(1.05)
for _ in range(4000):
    i, j = rng.choice(len(pts), 2, replace=False)
    a, b = dict(pts[i]), dict(pts[j])
    a["m_tot"] = a["m_tot"] + rng.normal(0, 1.5)        # sizes vary continuously, so that the trees can tell the size from the engine the real points tie it to
    truth = {}
    for p, tag in ((a, "a"), (b, "b")):
        t = rng.normal(size=3)
        truth[tag] = t
        e = rng.normal(size=3) * 0.35
        p["sim_log_x"], p["sim_log_i"], p["sim_log_t"] = float(t[0] + e[0]), float(t[1] + e[1]), float(-t[2] + e[2])   # T: the model's log T is lower-better; the measurement t[2] is higher-better
    x = L.pair_features(a, b) + [np.nan] * 25
    rows.append(x)
    d = truth["a"] - truth["b"]
    big = a["m_tot"] > 6.9      # the fixture's models learn that a dominance is rarer for the smaller model, so the case figures change its probabilities
    for f, ks in FRONTS.items():
        labels[f].append(float(all(d[k] > eps for k in ks) and (big or rng.random() < 0.15)))
X = np.array(rows, np.float32)
for f, ks in FRONTS.items():
    cons = [0] * len(STAGE)
    cons[0], cons[1], cons[2] = (1 if 0 in ks else 0), (1 if 1 in ks else 0), (-1 if 2 in ks else 0)
    clf = xgb.XGBClassifier(objective="binary:logistic", tree_method="hist", max_bin=64, learning_rate=0.08, min_child_weight=10, subsample=0.8, colsample_bytree=0.8,
                            reg_lambda=5.0, n_jobs=1, random_state=0, monotone_constraints="(" + ",".join(map(str, cons)) + ")", verbosity=0, max_depth=3, n_estimators=25)
    clf.fit(X, np.array(labels[f], int))
    clf.save_model(os.path.join(HERE, "artifact", f"model-{f}.json"))
art = json.load(open(os.path.join(HERE, "artifact", "artifact.json")))
art["features"] = STAGE
art["role_counts"] = {"fit": 99, "select": 0, "validate": 0}
# the case figures of the fixture's models and chips, for the tests of blis front: Llama 3.1 70B (log of 70.6 and of 70.6 billion parameters) on an H200 (141 GB,
# 4.8 TB/s, 1.98 PFLOP/s), and a model the "training data" holds without a size, which the trees were fitted with missing
art["case_context"] = {"models": {"llama-3.1-70b": {"m_tot": math.log(70.6), "m_act": math.log(70.6), "names": ["llama-3.1-70b-instruct"]},
                                   "unsized": {"m_tot": None, "m_act": None, "names": ["unsized-model"]}},
                       "chips": {"h200": {"c_hbm": 141.0, "c_bw": 4.8, "c_fp8": 1.98}}}
json.dump(art, open(os.path.join(HERE, "artifact", "artifact.json"), "w"), indent=1)
print("positive rates", {f: float(np.mean(v)) for f, v in labels.items()})
