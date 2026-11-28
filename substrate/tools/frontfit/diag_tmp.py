import hashlib, json, os, platform, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, xgboost as xgb
import test_frontfit as T
import frontfit as F
P = T.subset_points(); left = F.excluded_points(P); pairs = F.Pairs(P, F.EPSILON)
inc = ~left
out = {"platform": platform.system() + "-" + platform.machine(), "xgboost": xgb.__version__, "numpy": np.__version__, "cpu_count": os.cpu_count()}
rows = pairs.rows(inc, "model")
X, y = pairs.xy(rows, "XI", "model")
out["X_sha"] = hashlib.sha256(np.ascontiguousarray(X, np.float32).tobytes()).hexdigest()
out["y_sha"] = hashlib.sha256(np.ascontiguousarray(y, np.float32).tobytes()).hexdigest()
out["X_dtype"] = str(X.dtype); out["shape"] = list(X.shape)
clf = F.fit_model(X, y, "XI", F.HPS[2], True)
b = clf.get_booster()
cfg = json.loads(b.save_config())
lp = cfg["learner"]["learner_train_param"]; gb = cfg["learner"]["gradient_booster"]
out["learner_train_param"] = lp
out["updater"] = gb.get("updater", gb.get("gbtree_train_param"))
out["tree_train_param"] = gb.get("tree_train_param")
out["generic"] = cfg["learner"]["generic_param"]
d = b.get_dump(dump_format="json", with_stats=True)
out["n_trees"] = len(d)
out["tree0"] = json.loads(d[0]); out["tree1"] = json.loads(d[1])
out["base_score"] = cfg["learner"]["learner_model_param"]["base_score"]
out["pred5"] = [float(v) for v in clf.predict_proba(X[:5])[:, 1]]
json.dump(out, open(sys.argv[1], "w"), indent=1, sort_keys=True)
print(json.dumps({k: out[k] for k in ("platform", "xgboost", "numpy", "cpu_count", "X_sha", "y_sha", "base_score", "pred5", "generic")}, sort_keys=True))
