# Original to this repository.
"""blis front fit: refit the decision stage's artifact on an operator's measured runs.

    python3 -I frontfit.py --measured DIR --simulated DIR --roles roles.json --out DIR
        [--context ctx.json] [--base POINTER.json] [--ledger DIR] [--replaces DIR|none] [--cv-by group|case]
        [--folds N] [--select-hyper-parameters] [--epsilon 0.05] [--writer-commit HEX]
    python3 -I frontfit.py --base POINTER.json --out DIR [--ledger DIR] --replaces none [--writer-commit HEX]     (the shipped stage)

The writer of substrate/decision/artifact/ (design 15.4), for anyone's runs. It reads

  --measured   a directory of Result documents (JSON, or YAML when PyYAML is installed) of measured runs,
               one per point: the deployment is the Result's input, the objectives are its figures
               total_tokens_per_second_per_gpu, tpot_p90_ms (interactivity is 1000 over it: InferenceX's
               statistic, the P90 over requests of each request's time per output token) and ttft_p90_ms at
               cluster scope.
  --simulated  the simulator's Result (or a refusal document) for each point, matched by name. A point with no
               document, or with a refusal, is a point the simulator did not answer: only the fallback model
               learns from it.
  --roles      {"<name>": "fit" | "select" | "validate"}, or an object {"role", "unit", "case", "group"}. Every
               point must be marked a training role; a point marked held or anchor, or not marked, is refused (DEC-2).
  --base       a pointer to the shipped training data's points table, {"kind": "TrainingDataPointer", "path",
               "sha256", ...}. The table stays where it is: it is read, its digest is checked, and the artifact
               records the pointer and digest, never the rows. Every row is checked against the ledger (--ledger, default this
               checkout's catalog/ledger), whatever role the table states: a row trains only when its unit is in the ledger with role
               fit or select, or it is a row of a source the ledger classifies as training-only (`source` names it). A row in no ledger
               unit, of a held, anchor or undetermined unit, or of any other source is left out and counted by reason; a table that states
               another role for a unit than the ledger gives it is refused (DEC-2). With no --measured the base table alone is fitted and
               graded out of fold: each model-chip group (or case) of its decision points is held out of every row, the models are fitted
               on the rest, and the group is graded by the models that did not see it. This is how the shipped stage is written. The
               pointer's `case_names` ({"models": {name: [catalog names]}, "chips": {...}}) say which catalog names stand for the table's.

It writes DIR/artifact.json (schema version 4, with the certification bounds) and DIR/model-<front>.json and DIR/fallback-<front>.json for
the fronts XI, XT, IT and XIT, in the format `blis front --artifact DIR` loads. Before it writes anything it grades the
fit on held-out units (DEC-5): the operator's points are held out by model and chip (or by case), each fold is
fitted without them, and the front F1 and configuration order of the combined rule are reported beside those of the
simulator alone and of the artifact being replaced. The grades are in the artifact.

The learner, the 28 pair features (no identifier of a model, chip or data source is one: DEC-4), the labels, the monotone constraints, the combined rule and the hash of the
training data are those of the shipped writer, so the same rows give the same models.
"""
from __future__ import annotations

import argparse
import collections
import glob
import gzip
import hashlib
import json
import math
import os
import subprocess
import sys

import numpy as np

WRITER_VERSION = "1"
EPSILON = 0.05
FRONTS = {"XI": (0, 1), "XT": (0, 2), "IT": (1, 2), "XIT": (0, 1, 2)}
FEATS = ["dX", "dI", "dT", "kind_a", "kind_b", "same_kind", "d_tp", "d_ep", "d_dp", "d_gpus", "d_pd", "d_spec",
         "d_seqs", "d_btok", "d_pdfrac", "lcr", "lcm", "m_tot", "m_act", "c_hbm", "c_bw", "c_fp8", "d_hbm",
         "d_bw", "d_fp8", "engine", "lisl", "losl"]
MASKED = FEATS[:3]
HPS = [dict(max_depth=2, n_estimators=120), dict(max_depth=3, n_estimators=120), dict(max_depth=4, n_estimators=200)]
DEFAULT_HP = 2          # the shipped artifact's choice for every front and model
LEARNER = ("gradient-boosted trees, binary logistic, monotone in the simulator differences (simulator model only)")
TRAINING_ROLES = ("fit", "select", "validate")
EXCLUDED_ROLES = ("anchor", "held", "undetermined")
KIND = {"tp": 0, "ep": 1, "dpa": 2, "pd": 3}
METRIC_X, METRIC_I, METRIC_T = "total_tokens_per_second_per_gpu", "tpot_p90_ms", "ttft_p90_ms"
NAN = float("nan")


class Refusal(SystemExit):
    """A refusal: the fit does not run, and nothing is written."""

    def __init__(self, msg):
        super().__init__("front fit: " + msg)


# ------------------------------------------------------------------ points
POINT_COLS = ["kind", "lconc", "tp", "ep", "dp", "gpus", "pd", "spec", "seqs", "btok", "pdfrac", "m_tot", "m_act",
              "c_hbm", "c_bw", "c_fp8", "engine", "lisl", "losl"]


def num(v):
    return NAN if v is None else float(v)


class Points:
    """Columns over points. V: measured (log X, log I, -log T), higher is better. S: the simulator's prediction in
    the same convention. NaN is a value not given."""

    def __init__(self, rows):
        self.n = len(rows)
        self.id = np.array([r["id"] for r in rows], dtype=object)
        for c in ("case", "group", "unit", "role", "pair_rule", "config", "source"):
            setattr(self, c, np.array([r.get(c) for r in rows], dtype=object))
        self.ext = np.array([bool(r["external"]) for r in rows], bool)
        self.ok = np.array([bool(r["ok"]) for r in rows], bool)
        self.V = np.array([[num(v) for v in r["V"]] for r in rows], float).reshape(self.n, 3)
        self.S = np.array([[num(v) for v in r["S"]] for r in rows], float).reshape(self.n, 3)
        for c in POINT_COLS:
            setattr(self, c, np.array([num(r[c]) for r in rows], float))
        self.origin = np.array([r["origin"] for r in rows], dtype=object)    # "operator" or "base"
        self.keep = np.array([r.get("keep", True) for r in rows], bool)      # may the row train a model (DEC-2)? set by the ledger check for base rows
        self.why = np.array([r.get("why", "") for r in rows], dtype=object)  # the reason a base row is left out

    def key(self, i):
        """The configuration of a point, without its concurrency."""
        return tuple(None if v != v else round(float(v), 9) for v in (getattr(self, c)[i] for c in (
            "kind", "tp", "ep", "dp", "gpus", "pd", "spec", "seqs", "btok", "pdfrac")))


def row_of_table(d, origin="base"):
    """A points-table row (one JSON object) as a point row. `source` names the ledger source of a row that is in no InferenceX unit; the
    table's own role string is carried in `table_role` and is never what decides a row's role (see Ledger.classify)."""
    m, s = d.get("measured"), d.get("simulated")
    return dict(id=str(d["id"]), case=d["case"], group=d["group"], unit=d.get("unit"), role=d.get("role") or "not_in_ledger", source=d.get("source"),
                pair_rule=d.get("pair_rule", "all"), config=json.dumps(d.get("config")), external=bool(d.get("external", False)),
                ok=bool(d.get("ok", s is not None)),
                V=[m[0], m[1], None if m[2] is None else -m[2]] if m else [None] * 3,
                S=[s[0], s[1], None if s[2] is None else -s[2]] if s else [None] * 3,
                origin=origin, **{c: d.get(c) for c in POINT_COLS})


# ------------------------------------------------------------------ features and labels (the shipped writer's)
def ordered_pairs(keys, idx):
    """All ordered pairs (a, b), a != b, of the points idx with the same key, groups in order of first appearance."""
    by = collections.OrderedDict()
    for k in idx:
        by.setdefault(keys[k], []).append(k)
    ia, ib = [], []
    for ks in by.values():
        ks = np.array(ks)
        A, B = np.meshgrid(ks, ks, indexing="ij")
        m = A != B
        ia.append(A[m])
        ib.append(B[m])
    return (np.concatenate(ia), np.concatenate(ib)) if ia else (np.zeros(0, int), np.zeros(0, int))


def pair_features(P, ia, ib):
    """The matrix of the ordered pairs (ia[k], ib[k]), columns FEATS. The simulator enters only as differences."""
    S = P.S

    def d(col):
        return getattr(P, col)[ia] - getattr(P, col)[ib]
    cols = {
        "dX": S[ia, 0] - S[ib, 0], "dI": S[ia, 1] - S[ib, 1], "dT": -(S[ia, 2] - S[ib, 2]),
        "kind_a": P.kind[ia], "kind_b": P.kind[ib], "same_kind": (P.kind[ia] == P.kind[ib]).astype(float),
        "d_tp": d("tp"), "d_ep": d("ep"), "d_dp": d("dp"), "d_gpus": d("gpus"), "d_pd": d("pd"), "d_spec": d("spec"),
        "d_seqs": d("seqs"), "d_btok": d("btok"), "d_pdfrac": d("pdfrac"),
        "lcr": d("lconc"), "lcm": (P.lconc[ia] + P.lconc[ib]) / 2,
        "m_tot": P.m_tot[ia], "m_act": P.m_act[ia], "c_hbm": P.c_hbm[ia], "c_bw": P.c_bw[ia], "c_fp8": P.c_fp8[ia],
        "d_hbm": d("c_hbm"), "d_bw": d("c_bw"), "d_fp8": d("c_fp8"), "engine": P.engine[ia], "lisl": P.lisl[ia],
        "losl": P.losl[ia]}
    return np.column_stack([cols[f] for f in FEATS]).astype(np.float32)


def pair_labels(P, ia, ib, front, eps):
    """1 when a eps-dominates b on the front, on the measured values; 0 when not; NaN when a measurement is missing."""
    ks = list(FRONTS[front])
    D = P.V[ia][:, ks] - P.V[ib][:, ks]
    y = (D > math.log(1 + eps)).all(1).astype(float)
    y[np.isnan(D).any(1)] = np.nan
    return y


def monotone(front, use_sim):
    c = [0] * len(FEATS)
    if use_sim:
        ks = FRONTS[front]
        c[0], c[1], c[2] = (1 if 0 in ks else 0), (1 if 1 in ks else 0), (-1 if 2 in ks else 0)
    return c


class Pairs:
    """Every ordered pair of a points table, with features and labels: the rows any fit draws from. Internal rows
    (points with a simulator) come first, then external rows (points of other sources, which no simulator ran)."""

    def __init__(self, P, eps):
        inner = np.where(~P.ext)[0]
        outer = np.where(P.ext)[0]
        ia, ib = ordered_pairs(P.case, inner)
        ea, eb = ordered_pairs(P.case, outer)
        if len(ea):
            drop = (P.pair_rule[ea] == "different_config") & (P.config[ea] == P.config[eb])
            ea, eb = ea[~drop], eb[~drop]
        self.ia, self.ib = np.concatenate([ia, ea]), np.concatenate([ib, eb])
        self.n_inner = len(ia)
        self.is_ext = np.arange(len(self.ia)) >= self.n_inner
        self.X = pair_features(P, self.ia, self.ib)
        self.Y = {f: pair_labels(P, self.ia, self.ib, f, eps) for f in FRONTS}
        self.sim = self.is_ext | (P.ok[self.ia] & P.ok[self.ib])    # rows the simulator model learns from

    def rows(self, include, kind):
        """The rows of a fit whose two points are in `include` (a mask over points): the simulator model's or the fallback's."""
        m = include[self.ia] & include[self.ib]
        if kind == "model":
            m &= self.sim
        return np.where(m)[0]

    def xy(self, rows, front, kind):
        X = self.X[rows]
        if kind == "fallback":
            X = X.copy()
            X[:, :3] = np.nan
        return X, self.Y[front][rows]


# ------------------------------------------------------------------ the learner
def fit_model(X, y, front, hp, use_sim):
    import xgboost as xgb
    m = np.isfinite(y)
    yy = y[m].astype(int)
    if len(set(yy.tolist())) < 2:
        raise Refusal(f"front {front}: the training pairs have a single label ({len(yy)} labelled pairs); the models need "
                      f"pairs where one point dominates the other and pairs where none does; add measured points")
    cons = "(" + ",".join(str(v) for v in monotone(front, use_sim)) + ")"
    clf = xgb.XGBClassifier(objective="binary:logistic", tree_method="hist", max_bin=64, learning_rate=0.08,
                            min_child_weight=10, subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, n_jobs=1,
                            random_state=0, monotone_constraints=cons, verbosity=0, **hp)
    clf.fit(X[m], yy)
    return clf


def fit_all(pairs, include, hp):
    """Both models of each front on the pairs inside `include`. hp: {front: index into HPS}. -> models, fallbacks, hash, training record."""
    h = hashlib.sha256()
    h.update(json.dumps(FEATS).encode())
    models, fallbacks, record = {}, {}, {}
    for f in FRONTS:
        for kind in ("model", "fallback"):
            rows = pairs.rows(include, kind)
            X, y = pairs.xy(rows, f, kind)
            h.update(f"{kind}|{f}|{X.shape}".encode())
            h.update(np.ascontiguousarray(X, np.float32).tobytes())
            h.update(np.ascontiguousarray(y, np.float32).tobytes())
            clf = fit_model(X, y, f, HPS[hp[f]], kind == "model")
            (models if kind == "model" else fallbacks)[f] = clf
            record[f"{kind}-{f}"] = dict(rows=int(np.isfinite(y).sum()), positive_rate=float(np.nanmean(y)),
                                         max_depth=HPS[hp[f]]["max_depth"], n_estimators=HPS[hp[f]]["n_estimators"])
    return models, fallbacks, "sha256:" + h.hexdigest(), record


# ------------------------------------------------------------------ the combined rule and its grades
def combined(models, fallbacks, P, idx, front):
    """-> (pi, answered): pi[a, b] the probability that point a dominates b, from the simulator model for a pair both of whose
    points the simulator answers on the front and from the fallback otherwise, each pair normalised."""
    ks = FRONTS[front]
    S = P.S[idx]
    ans = np.isfinite(S[:, 0]) & np.isfinite(S[:, 1]) & (np.isfinite(S[:, 2]) if 2 in ks else True) & P.ok[idx]
    n = len(idx)
    A, B = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    m = A != B
    ia, ib = idx[A[m]], idx[B[m]]
    X = pair_features(P, ia, ib)
    gs = models[front].predict_proba(X)[:, 1]
    Xf = X.copy()
    Xf[:, :3] = np.nan
    gf = fallbacks[front].predict_proba(Xf)[:, 1]
    both = (ans[A] & ans[B])[m]
    g = np.zeros((n, n))
    g[m] = np.where(both, gs, gf)
    return g / np.maximum(1.0, g + g.T), ans


def on_front(pi):
    """The predicted front, as blis front computes it (decision.OnFrontSet): draw an edge q -> p when pi[q][p] > 1/2, and
    take the points of the source components, the strongly connected components no edge from another component enters.
    With no cycle that is "no other point dominates it with probability above one half"; it is never empty."""
    n = len(pi)
    e = np.nan_to_num(np.asarray(pi, float), nan=0.0) > 0.5
    np.fill_diagonal(e, False)
    reach = e | np.eye(n, dtype=bool)
    for k in range(n):
        reach |= reach[:, [k]] & reach[[k], :]
    same = reach & reach.T
    entered = (e & ~same).any(0)
    comp_entered = np.array([entered[same[v]].any() for v in range(n)])
    return ~comp_entered


def true_front(W, eps):
    t = math.log(1 + eps)
    on = np.ones(len(W), bool)
    for q in range(len(W)):
        dom = ((W - W[q]) > t).all(1)
        dom[q] = False
        on[q] = not dom.any()
    return on


def f1_of(pred, true):
    tp = int((pred & true).sum())
    p = tp / pred.sum() if pred.sum() else 0.0
    r = tp / true.sum() if true.sum() else 1.0
    return 2 * p * r / (p + r) if p + r else 0.0


class Tally:
    """The decision grades of one system over held-out cases: front F1 per front (mean over cases) and configuration order."""

    def __init__(self):
        self.f1 = {f: [] for f in FRONTS}
        self.order = {f: [0, 0] for f in FRONTS}      # named, pairs

    def add(self, front, f1, named, pairs):
        self.f1[front].append(f1)
        self.order[front][0] += named
        self.order[front][1] += pairs

    def report(self):
        return {f: dict(front_f1=float(np.mean(self.f1[f])) if self.f1[f] else None, cases=len(self.f1[f]),
                        configuration_order=(self.order[f][0] / self.order[f][1]) if self.order[f][1] else None,
                        ordered_pairs=self.order[f][1]) for f in FRONTS}


def grade_cases(P, idx_by_case, systems, eps):
    """Grade each system on the cases. systems: {name: predict(P, idx, front) -> (pi or None, pred_on, named)}, where `named(a, b)` says the
    system names a as dominating b. Every case is graded on the points whose measurements the front needs."""
    tallies = {name: Tally() for name in systems}
    tallies["all_points_rule"] = Tally()
    for case, idx in idx_by_case.items():
        for f, ks in FRONTS.items():
            ok = np.isfinite(P.V[idx][:, list(ks)]).all(1)
            sub = idx[ok]
            if len(sub) < 2:
                continue
            true_on = true_front(P.V[sub][:, list(ks)], eps)
            t = math.log(1 + eps)
            pairs = [(a, b) for a in range(len(sub)) for b in range(len(sub)) if a != b and P.lconc[sub[a]] == P.lconc[sub[b]]
                     and P.key(sub[a]) != P.key(sub[b]) and ((P.V[sub[a]][list(ks)] - P.V[sub[b]][list(ks)]) > t).all()]
            tallies["all_points_rule"].add(f, f1_of(np.ones(len(sub), bool), true_on), 0, 0)
            for name, system in systems.items():
                pred_on, named = system(P, sub, f)
                tallies[name].add(f, f1_of(pred_on, true_on), sum(1 for a, b in pairs if named(a, b)), len(pairs))
    return {name: t.report() for name, t in tallies.items()}


def system_combined(models, fallbacks):
    def run(P, sub, front):
        pi, _ = combined(models, fallbacks, P, sub, front)
        return on_front(pi), lambda a, b: pi[a, b] > pi[b, a]
    return run


def system_simulator_alone(eps):
    """The simulator's own predicted fronts, with a point it did not answer counted off the front (design 15.6). For a pair the
    measurements order, it names the point whose oriented log objectives of the front have the larger sum."""
    def run(P, sub, front):
        ks = list(FRONTS[front])
        S = P.S[sub][:, ks]
        ans = np.isfinite(S).all(1) & P.ok[sub]
        pred = np.zeros(len(sub), bool)
        if ans.any():
            pred[np.where(ans)[0]] = true_front(S[ans], eps)

        total = S.sum(1)     # sum of the oriented log objectives of this front (larger is better, so TTFT enters negatively)

        def named(a, b):
            # the point whose oriented log objectives have the larger sum; a tie, or an unanswered point, names neither
            return bool(ans[a] and ans[b] and total[a] > total[b])
        return pred, named
    return run


# ------------------------------------------------------------------ Result documents
def load_doc(path):
    raw = open(path, "rb").read()
    try:
        return json.loads(raw)
    except ValueError:
        try:
            import yaml
        except ImportError:
            raise Refusal(f"{path} is not JSON, and reading YAML needs PyYAML (pip install pyyaml); `blis run` writes JSON by default")
        return yaml.safe_load(raw)


def read_dir(path, what):
    files = sorted(p for p in glob.glob(os.path.join(path, "*")) if os.path.isfile(p) and p.rsplit(".", 1)[-1] in ("json", "yaml", "yml"))
    if not files:
        raise Refusal(f"--{what} {path} holds no .json, .yaml or .yml document")
    docs, digest = {}, hashlib.sha256()
    for p in files:
        d = load_doc(p)
        if not isinstance(d, dict) or not d.get("name"):
            raise Refusal(f"{p}: a document with no name")
        if d["name"] in docs:
            raise Refusal(f"--{what}: two documents name the point {d['name']!r}")
        docs[d["name"]] = d
        digest.update(os.path.basename(p).encode() + b"\0" + hashlib.sha256(open(p, "rb").read()).digest())
    return docs, digest.hexdigest()


def log_or_nan(x):
    return math.log(x) if x is not None and x > 0 and math.isfinite(x) else NAN


def figure(doc, mid):
    """-> the value of a cluster-scope figure, or None."""
    f = (doc.get("metrics") or {}).get(mid)
    if not f or f.get("scope") != "cluster":
        return None
    v = f.get("value")
    return v if isinstance(v, (int, float)) and v > 0 and math.isfinite(v) else None


def gpus_of_pool(pool, gpn, options):
    """The GPUs a pool occupies: its worker count from the options (an instance count), each tp x pp x pcp x dp, else its nodes' GPUs."""
    name = {"colocated": "num-instances", "prefill": "prefill-instances", "decode": "decode-instances"}.get(pool.get("role"))
    par = pool.get("parallel") or {}
    for o in options or []:
        if o.get("name") == name:
            try:
                n = int(o.get("value"))
            except (TypeError, ValueError):
                continue
            if n > 0:
                return n * max(par.get("tp") or 0, 1) * max(par.get("pp") or 0, 1) * max(par.get("pcp") or 0, 1) * max(par.get("dp") or 0, 1)
    return (pool.get("nodes") or 0) * gpn


def configuration(doc):
    """The configuration features of a Result's deployment, as `blis front` computes them (cmd/front_command.go, configure)."""
    inp = doc.get("input") or {}
    gpn = ((inp.get("scenario") or {}).get("cluster") or {}).get("gpus_per_node") or 0
    if (inp.get("packaging") or {}).get("gpus_per_node", 0) > 0:
        gpn = inp["packaging"]["gpus_per_node"]
    pools = (inp.get("deployment") or {}).get("pools") or []
    out = dict(kind=0, tp=NAN, ep=NAN, dp=NAN, gpus=NAN, pd=0.0, spec=0.0, seqs=NAN, btok=NAN, pdfrac=0.0)
    main, prefill, total = None, 0, 0
    for pl in pools:
        g = gpus_of_pool(pl, gpn, inp.get("options"))
        total += g
        if pl.get("role") == "prefill":
            prefill += g
        if main is None or pl.get("role") == "decode":
            main = pl
    if main is None:
        return out
    par = main.get("parallel") or {}
    tp, dp = max(par.get("tp") or 0, 1), par.get("dp") or 0
    expert = bool(par.get("enable_expert_parallel"))
    ep = tp * max(dp, 1) if expert else 1
    out["tp"], out["ep"], out["dp"] = log_or_nan(tp), log_or_nan(ep), log_or_nan(max(dp, 1))
    if total > 0:
        out["gpus"] = math.log(total)
    roles = {p.get("role") for p in pools}
    if "prefill" in roles and "decode" in roles:
        out["kind"], out["pd"] = KIND["pd"], 1.0
        if total > 0:
            out["pdfrac"] = prefill / total
    elif expert and dp > 1:
        out["kind"] = KIND["dpa"]
    elif expert:
        out["kind"] = KIND["ep"]
    else:
        out["kind"] = KIND["tp"]
    eng = main.get("engine") or {}
    for key, col in (("max_num_seqs", "seqs"), ("max_num_batched_tokens", "btok")):
        v = eng.get(key)
        if isinstance(v, int) and not isinstance(v, bool):
            out[col] = math.log(max(v, 1))
    if eng.get("speculative_config") is not None:
        out["spec"] = 1.0
    if any(w.get("name") == "speculative_acceptance" for w in inp.get("workload_properties") or []):
        out["spec"] = 1.0
    return out


def concurrency_of(doc):
    c = (((doc.get("frame") or {}).get("generator") or {}).get("load") or {}).get("concurrency") or 0
    return log_or_nan(c) if c > 0 else NAN


def case_of(doc):
    """(group, case): model and chip, and the workload."""
    sc = (doc.get("input") or {}).get("scenario") or {}
    gen = (doc.get("frame") or {}).get("generator") or {}
    wl = gen.get("workload") if gen.get("workload") is not None else sc.get("workload")
    group = f"{sc.get('model', '?')}|{(sc.get('cluster') or {}).get('hardware', '?')}"
    tag = hashlib.sha256(json.dumps(wl, sort_keys=True).encode()).hexdigest()[:8]
    return group, f"{group}|{tag}"


def operator_row(name, measured, simulated, mark, ctx):
    """One point of the operator's runs."""
    x, tpot, ttft = (figure(measured, m) for m in (METRIC_X, METRIC_I, METRIC_T))
    V = [math.log(x) if x else None, math.log(1000 / tpot) if tpot else None, -math.log(ttft) if ttft else None]
    S = [None, None, None]
    ok = False
    if simulated is not None and simulated.get("kind") != "Refusal":
        sx, si, st = (figure(simulated, m) for m in (METRIC_X, METRIC_I, METRIC_T))
        S = [math.log(sx) if sx else None, math.log(1000 / si) if si else None, -math.log(st) if st else None]
        ok = bool(sx and si)
    group, case = case_of(measured)
    c = configuration(measured)
    pts = dict(c, lconc=concurrency_of(measured), engine=1.0 if (measured.get("engine") or {}).get("kind") == "sglang" else 0.0,
               m_tot=None, m_act=None, c_hbm=None, c_bw=None, c_fp8=None, lisl=None, losl=None)
    for key in ("*", name):
        pts.update({k: v for k, v in (ctx.get(key) or {}).items() if v is not None})
    if math.isnan(pts["lconc"]) and simulated is not None:
        pts["lconc"] = concurrency_of(simulated)
    if not (measured.get("input") or {}).get("deployment", {}).get("pools"):
        raise Refusal(f"the measured Result {name!r} states no deployment")
    return dict(id=name, case=mark.get("case") or case, group=mark.get("group") or group, unit=mark.get("unit") or name,
                role=mark["role"], pair_rule="all", config=json.dumps(None), external=False, ok=ok, V=V, S=S,
                origin="operator", **{k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in pts.items()})


def read_roles(path, names):
    marks = json.load(open(path))
    out, bad = {}, []
    for name in names:
        m = marks.get(name)
        m = {"role": m} if isinstance(m, str) else (m or {})
        role = m.get("role")
        if role is None:
            bad.append(f"{name}: no role is marked")
        elif role in EXCLUDED_ROLES:
            bad.append(f"{name}: role {role}, a held-out row (DEC-2)")
        elif role not in TRAINING_ROLES:
            bad.append(f"{name}: role {role!r} is not one of {', '.join(TRAINING_ROLES)}")
        out[name] = m
    extra = sorted(set(marks) - set(names))
    if extra:
        bad.append(f"the roles file marks {len(extra)} names that have no measured Result: {', '.join(extra[:5])}")
    if bad:
        raise Refusal("DEC-2: a fit reads only rows marked for training. Refused:\n  " + "\n  ".join(bad))
    return out


# The case properties --context may state, as blis front --context reads them; any other key is refused (no data-source input, DEC-4).
CONTEXT_KEYS = ("m_tot", "m_act", "c_hbm", "c_bw", "c_fp8", "lisl", "losl")


def read_context(path):
    ctx = json.load(open(path))
    for name, entry in ctx.items():
        bad = sorted(set(entry or {}) - set(CONTEXT_KEYS))
        if bad:
            raise Refusal(f"--context {path}: entry {name!r} states {', '.join(bad)}; the keys are {', '.join(CONTEXT_KEYS)}")
    return ctx


def evaluator_of(doc):
    """The evaluator that made a simulated Result (design 15.5): "estimate" when it states the evaluator section of blis estimate, else "run"
    (blis run and blis replay). A refusal document has none."""
    if doc.get("kind") == "Refusal":
        return None
    return "estimate" if (doc.get("evaluator") or {}).get("command") == "estimate" else "run"


def simulated_evaluator(simulated):
    """The one evaluator of a directory of simulated documents. A stage is fitted to the values of one evaluator (design 15.5), so documents of two are refused."""
    found = sorted({e for e in map(evaluator_of, simulated.values()) if e})
    if len(found) > 1:
        raise Refusal("--simulated holds Results of more than one evaluator (" + ", ".join(found) + "); a stage is fitted to the values of one (design 15.5)")
    return found[0] if found else "run"


def read_operator(a):
    measured, mdigest = read_dir(a.measured, "measured")
    simulated, sdigest = read_dir(a.simulated, "simulated") if a.simulated else ({}, None)
    ctx = read_context(a.context) if a.context else {}
    marks = read_roles(a.roles, sorted(measured))
    stray = sorted(set(simulated) - set(measured))
    if stray:
        raise Refusal(f"--simulated holds documents with no measured run: {', '.join(stray[:5])}")
    rows = [operator_row(n, measured[n], simulated.get(n), marks[n], ctx) for n in sorted(measured)]
    return rows, dict(evaluator=simulated_evaluator(simulated), measured_sha256=mdigest, simulated_sha256=sdigest, roles_sha256=sha_file(a.roles),
                      context_sha256=sha_file(a.context) if a.context else None, points=len(rows))


# ------------------------------------------------------------------ the shipped training data, by pointer
def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


DEFAULT_LEDGER = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "catalog", "ledger"))
KEEP_ROLES = ("fit", "select")      # the roles a base row may carry into a fit (DEC-2): the fit and select jobs read them


class Ledger:
    """The ledger of a catalog (design 10.2), read to decide every base row's role, so that the table's own role string is never trusted.

    A unit's role is: anchor if it is on the published anchor list, fit if on the published fit list, otherwise select when its legacy side
    is FIT, held when its legacy side is HELD, and undetermined (it may be select, validate or held: the seed is not here) on no side.
    A unit that is in no unit list has no role. A source whose rules give only training roles and no legacy side is training-only."""

    def __init__(self, path):
        self.path = path
        try:
            self.fit, self.anchor = self._published("fit"), self._published("anchor")
            self.side, self.units = self._legacy(), self._units("inferencex")
            self.training_only, self.sources = self._rules()
        except OSError as e:
            raise Refusal(f"the ledger {path} cannot be read ({e}); --ledger names a catalog/ledger directory") from e
        if not (self.fit and self.anchor and self.units):
            raise Refusal(f"the ledger {path} holds no published fit or anchor list, or no InferenceX units")

    def _published(self, role):
        ids, on = set(), False
        for ln in open(os.path.join(self.path, "published", role + ".yaml")):
            s = ln.strip()
            if s.startswith("units:"):
                on = True
            elif on and s.startswith("- "):
                ids.add(s[2:].strip())
        return ids

    def _legacy(self):
        side = {}
        for ln in open(os.path.join(self.path, "legacy-map.yaml")):
            p = ln.split()
            if len(p) == 3 and p[0] == "-" and p[2] in ("FIT", "HELD"):
                side[p[1]] = p[2]
        return side

    def _units(self, source):
        out = set()
        with gzip.open(os.path.join(self.path, "units", source + ".jsonl.gz"), "rt") as f:
            for ln in f:
                if ln.strip():
                    out.add(json.loads(ln)["unit_id"])
        return out

    def _rules(self):
        """-> (the sources whose rules give training roles only and no legacy side, every source with a rule)."""
        roles, legacy, cur, inside = {}, set(), None, False
        for ln in open(os.path.join(self.path, "ledger.yaml")):
            if ln.startswith("rules:"):
                inside = True
                continue
            if not inside or not ln.strip() or ln.lstrip().startswith("#"):
                continue
            if not ln.startswith(" "):
                break
            head = ln.rstrip().split(":")
            if ln.startswith("  ") and not ln.startswith("   ") and ln.rstrip().endswith(":"):
                cur = head[0].strip()
                roles[cur] = []
            elif cur and ln.strip().startswith("legacy:"):
                legacy.add(cur)
            elif cur and "{role:" in ln:
                roles[cur].append(ln.split("{role:", 1)[1].split(",", 1)[0].strip())
        return {k for k, v in roles.items() if v and k not in legacy and set(v) <= set(TRAINING_ROLES)}, set(roles)

    def role(self, unit):
        """The role of an InferenceX unit, or None when the unit is in no unit list."""
        if unit not in self.units:
            return None
        if unit in self.anchor:
            return "anchor"
        if unit in self.fit:
            return "fit"
        return {"FIT": "select", "HELD": "held"}.get(self.side.get(unit), "undetermined")

    def classify(self, row):
        """-> (keep, role, why) of a base row. A row trains only when its unit is in the ledger with role fit or select (the role is the ledger's,
        and a table that states another is refused), or when it is a row of a source the ledger classifies as training-only. Any other row is left
        out, with the reason."""
        unit, source = row.get("unit"), row.get("source")
        if source:
            if source not in self.sources:
                return False, "unknown_source", "unknown_source"
            if source not in self.training_only:
                return False, "source_not_training_only", "source_not_training_only"
            if unit:
                return False, "unit_on_a_source_row", "a_training_only_source_row_names_a_unit"
            return True, "training_only_source", ""
        if not unit:
            return False, "not_in_ledger", "no_ledger_unit"
        role = self.role(unit)
        if role is None:
            return False, "not_in_ledger", "unit_not_in_the_ledger"
        if row.get("role") not in (role, None):
            raise Refusal(f"DEC-2: the table says row {row.get('id')!r} has role {row.get('role')!r}, and the ledger says its unit has role {role}")
        return role in KEEP_ROLES, role, "" if role in KEEP_ROLES else role


def read_base(pointer_path, ledger=None):
    """Read the table a pointer names, after checking its digest. -> (rows, record). The rows are used and dropped; the artifact keeps the pointer and digest.
    Every row is checked against the ledger (DEC-2): its `keep`, `role` and `why` are the ledger's."""
    ptr = json.load(open(pointer_path))
    if ptr.get("kind") != "TrainingDataPointer" or not ptr.get("sha256"):
        raise Refusal(f"{pointer_path}: not a TrainingDataPointer with a sha256")
    path = ptr.get("path")
    if not path:
        raise Refusal(f"{pointer_path}: names no local path; fetch the table it describes and set \"path\"")
    path = path if os.path.isabs(path) else os.path.join(os.path.dirname(os.path.abspath(pointer_path)), path)
    if not os.path.exists(path):
        raise Refusal(f"the training table {path} is not there; the pointer holds its digest ({ptr['sha256']}) and not its rows")
    got = sha_file(path)
    if got != ptr["sha256"]:
        raise Refusal(f"the training table {path} has sha256 {got}, and its pointer says {ptr['sha256']}")
    ledger = ledger or Ledger(DEFAULT_LEDGER)
    opener = gzip.open if path.endswith(".gz") else open
    rows, left_out = [], collections.Counter()
    with opener(path, "rt") as f:
        for ln in f:
            if ln.strip():
                d = json.loads(ln)
                keep, role, why = ledger.classify(d)
                r = row_of_table(d, "base")
                r.update(keep=keep, role=role, why=why)
                left_out[why] += 0 if keep else 1
                rows.append(r)
    return rows, dict(pointer=ptr, table_sha256=got, rows=len(rows), left_out_by_reason={k: v for k, v in sorted(left_out.items()) if v})


def case_context(P, names=None):
    """The case figures the base table's rows carry, by model and by chip (the stage's `case_context`): what each model and chip had in the
    training rows, so that `blis front` gives a candidate the same figures. A model with no size in the table is listed with null sizes (the
    trees were fitted with it missing). `names` is the pointer's `case_names`: {"models": {key: [catalog names]}, "chips": {...}}."""
    names = names or {}
    models, chips = {}, {}
    fin = lambda v: None if v != v else float(v)
    for k in np.where(P.origin == "base")[0]:
        if "|" not in P.group[k]:
            continue
        model, chip = P.group[k].split("|", 1)
        if model.startswith("other:"):
            continue
        m = (fin(P.m_tot[k]), fin(P.m_act[k]))
        c = (fin(P.c_hbm[k]), fin(P.c_bw[k]), fin(P.c_fp8[k]))
        for table, key, val, what in ((models, model, m, "model"), (chips, chip, c, "chip")):
            if table.setdefault(key, val) != val:
                raise Refusal(f"the table gives the {what} {key!r} two sets of case figures, {table[key]} and {val}")
    out_models = {k: dict(m_tot=v[0], m_act=v[1], **({"names": sorted(names["models"][k])} if k in names.get("models", {}) else {})) for k, v in sorted(models.items())}
    out_chips = {k: dict(c_hbm=v[0], c_bw=v[1], c_fp8=v[2], **({"names": sorted(names["chips"][k])} if k in names.get("chips", {}) else {}))
                 for k, v in sorted(chips.items()) if None not in v}
    return dict(models=out_models, chips=out_chips)


# The configuration dimensions `blis front` compares (decision.SupportDimensions) that are columns of the training table, with the column, how its
# value is read (a logarithm is exponentiated; a code is named) and how it is recorded. A dimension that is not a column of the table (the
# instance count, the router configuration, the scheduler settings) cannot have been learned, so it is never listed: it did not vary in training.
KIND_NAMES = {0: "tp", 1: "ep", 2: "dpa", 3: "pd"}
ENGINE_NAMES = {0: "vllm", 1: "sglang"}
SUPPORT_COLUMNS = {"layout_kind": ("kind", KIND_NAMES), "concurrency": ("lconc", "log"), "tp": ("tp", "log"), "ep": ("ep", "log"),
                   "dp": ("dp", "log"), "pd": ("pd", None), "speculative": ("spec", None), "max_num_seqs": ("seqs", "log"),
                   "max_num_batched_tokens": ("btok", "log"), "engine": ("engine", ENGINE_NAMES)}


def training_support(P, used):
    """The training support of the stage (DEC-5): each dimension that is a column of the table and that varied within a training case, with its
    range. `used` marks the points that trained a model. A dimension varied when some case has two values of it among its used points (a missing
    value is not a value)."""
    out = {}
    for dim, (col, how) in sorted(SUPPORT_COLUMNS.items()):
        v = getattr(P, col)
        ok = used & ~np.isnan(v)
        cases = {}
        for k in np.where(ok)[0]:
            cases.setdefault(P.case[k], set()).add(round(float(v[k]), 9))
        if not any(len(x) > 1 for x in cases.values()):
            continue
        vals = v[ok]
        if isinstance(how, dict):
            out[dim] = dict(values=[how.get(int(x), str(int(x))) for x in sorted(set(vals.tolist()))])
        else:
            if how == "log":
                vals = np.exp(vals)
            out[dim] = dict(min=float(f"{vals.min():.6g}"), max=float(f"{vals.max():.6g}"))
    return dict(dimensions=out)


def excluded_points(P):
    """DEC-2: the points left out of every fit, those whose row the ledger does not place in a training role. The pairs are still formed over
    every point, so the rows keep the order they have in the shipped writer. -> mask of points left out."""
    return ~P.keep


def role_check(P, used):
    """DEC-2: a held or anchor unit among the inputs fails the fit."""
    bad = [(P.unit[k], P.role[k]) for k in used if P.role[k] in ("held", "anchor")]
    if bad:
        raise Refusal(f"role check failed: {len(bad)} input points of role held or anchor, first {bad[0]}")


# ------------------------------------------------------------------ certification (design 15.7)
ALPHA = 0.10
MIN_PAIRS = 30
REGIMES = ("fixed_length", "other")     # the workload regimes: both points state their lengths, or not (a trace or agentic workload)
KINDS = ("one_setting", "several")      # the pair kinds: same engine and differing in at most one setting, or differing in several
STRATA = tuple(f"{r}/{k}" for r in REGIMES for k in KINDS)     # a bound is estimated in each stratum
SETTING_COLS = ("kind", "tp", "ep", "dp", "pd", "spec", "seqs", "btok", "pdfrac")   # the settings a pair may differ in (the GPU count follows from them)
OBJ_NAMES = "XIT"


def lengths_stated(P):
    """bool over points: the point's workload has fixed input and output lengths. A trace or agentic workload states none (the stage's lisl and losl are missing)."""
    return np.isfinite(P.lisl) & np.isfinite(P.losl)


class CasePairs:
    """The unordered pairs of one case that a bound is estimated on or certifies: two points with different configurations at the same concurrency, both
    with a prediction and a measurement on every objective of the front. For pair k: i[k] < j[k] are the points, D the predicted difference of i less j
    on each objective (log scale, oriented, higher better), M the measured one, sep the separating error |(pred_i - meas_i) - (pred_j - meas_j)| on each
    objective, and fixed whether both points state their lengths. Measured dominance is not asked of a pair: the bound serves every pair the rule certifies,
    and choosing the pairs by their measured relation would choose the pairs in which the prediction failed (design 15.7)."""

    def __init__(self, P, idx, front, same_role=False):
        ks = list(FRONTS[front])
        idx = np.asarray(idx)
        sim, meas = np.where(P.ok[idx][:, None], P.S[idx][:, ks], np.nan), P.V[idx][:, ks]
        cfg = np.asarray([str(P.key(k)) for k in idx], dtype=object)
        conc = P.lconc[idx]
        n = len(idx)
        err = sim - meas
        fin = np.isfinite(err).all(axis=1) & np.isfinite(meas).all(axis=1)
        ii, jj = np.triu_indices(n, 1)
        m = fin[ii] & fin[jj] & (cfg[ii] != cfg[jj]) & (conc[ii] == conc[jj])
        if same_role:      # a training pair is read under one role (design 15.4, D2)
            m &= P.role[idx][ii] == P.role[idx][jj]
        ii, jj = ii[m], jj[m]
        self.i, self.j = idx[ii], idx[jj]
        self.D, self.M = sim[ii] - sim[jj], meas[ii] - meas[jj]
        self.sep = np.abs(err[ii] - err[jj])
        st = lengths_stated(P)
        self.fixed = st[self.i] & st[self.j]
        self.case = P.case[idx[0]] if len(idx) else None
        r = lambda col, a: np.where(np.isnan(getattr(P, col)[a]), -1e18, np.round(getattr(P, col)[a], 9))
        ndiff = sum((r(c, self.i) != r(c, self.j)).astype(int) for c in SETTING_COLS)
        one = (ndiff <= 1) & (r('engine', self.i) == r('engine', self.j))
        self.stratum = np.array([f"{'fixed_length' if f else 'other'}/{'one_setting' if o else 'several'}" for f, o in zip(self.fixed, one)], dtype=object)

    def __len__(self):
        return len(self.i)


def certified_relation(D, e, b):
    """The relation the rule certifies for pairs with predicted differences D (rows; i less j) and per-objective bounds b: +1 when i is certified to
    dominate j, -1 when j is, 0 when neither is (each order certified non-dominating) and NaN when the pair is not certified. Theorem 1's condition,
    objective by objective: dominance needs every objective's margin above that objective's bound, non-dominance needs one objective's."""
    D, b = np.asarray(D, float), np.asarray(b, float)
    dom_ij, dom_ji = ((D - e) > b).all(axis=1), ((-D - e) > b).all(axis=1)
    nd_ij, nd_ji = ((e - D) > b).any(axis=1), ((e + D) > b).any(axis=1)
    return np.where(dom_ij, 1.0, np.where(dom_ji, -1.0, np.where(nd_ij & nd_ji, 0.0, np.nan)))


def measured_relation(M, e):
    """+1 when i is measured above j by more than the tolerance on every objective, -1 for j above i, else 0."""
    return np.where((M > e).all(axis=1), 1.0, np.where((-M > e).all(axis=1), -1.0, 0.0))


def calibration_case(case):
    """True when the case is on the calibration side of the split: a fixed half of the cases by a hash of the name, so no case is on both sides."""
    return hashlib.sha256(("conformal|" + str(case)).encode()).digest()[0] & 1 == 1


def conformal_bound(by_case, alpha, min_pairs):
    """Per-objective bounds by split conformal prediction, from the separating errors of the pairs of one stratum, `by_case` a list of (case, sep) with sep
    pairs x objectives. The cases are split in two by calibration_case. The scale of each objective is the median of its separating error on the pairs of
    the other half; a pair's score is the largest of its errors over their scales; the bound is the scale times the ceil((n + 1)(1 - alpha))-th smallest score
    of the n calibration pairs. A new pair exchangeable with the calibration pairs then has, on every objective at once, a separating error within its bound
    with probability at least 1 - alpha. None when fewer than min_pairs calibration pairs, or when n is too small for the rank to exist."""
    cal = [e for c, e in by_case if calibration_case(c) and len(e)]
    fit = [e for c, e in by_case if not calibration_case(c) and len(e)]
    if not cal or not fit:
        return None
    cal, fit = np.concatenate(cal), np.concatenate(fit)
    n = len(cal)
    rank = math.ceil((n + 1) * (1 - alpha))
    if n < min_pairs or rank > n:
        return None
    scale = np.maximum(np.median(fit, axis=0), 1e-6)
    scores = np.sort((cal / scale).max(axis=1))
    return [float(v) for v in scores[rank - 1] * scale]


def quantile_bound(by_case, alpha, min_pairs):
    """Per-objective bounds from the separating errors of the pairs of one stratum, `by_case` a list of (case, sep) with sep pairs x objectives; None below
    min_pairs pairs. Each bound is the order statistic at or above the 1 - g quantile of its objective's errors, the same level g for every objective; g is the
    largest of 41 levels from alpha down to alpha over the number of objectives for which at most a share alpha of the pairs has an error above its bound on
    SOME objective. So the theorem's condition, which needs every objective's error below its margin, fails for at most alpha of the training pairs, and no
    objective is held to the error of the worst one."""
    sep = np.concatenate([e for _, e in by_case if len(e)]) if by_case else np.zeros((0, 1))
    if len(sep) < min_pairs:
        return None
    k = sep.shape[1]
    q = lambda g: np.array([float(np.quantile(sep[:, c], 1 - g, method="higher")) for c in range(k)])
    for step in range(41):
        b = q(alpha - (alpha - alpha / k) * step / 40)
        if (sep > b).any(axis=1).mean() <= alpha:
            return [float(v) for v in b]
    return [float(v) for v in q(alpha / k)]


BOUND_METHODS = {"quantile": quantile_bound, "conformal": conformal_bound}
BOUND_METHOD = "quantile"       # set by --bound-method


def bound_of(by_case, alpha, min_pairs):
    return BOUND_METHODS[BOUND_METHOD](by_case, alpha, min_pairs)


def cases_of(P, mask):
    by = collections.OrderedDict()
    for k in np.where(mask & ~P.ext)[0]:
        by.setdefault(P.case[k], []).append(k)
    return by


def pair_cases(P, include, front):
    """CasePairs of each case of the points `include` marks (cases of the simulator's points only)."""
    out = []
    for idx in cases_of(P, include).values():
        cp = CasePairs(P, idx, front, same_role=True)
        if len(cp):
            out.append(cp)
    return out


def stratum_pairs(cps, name):
    """[(case, sep)] of the pairs of the stratum, one entry for each case that has some."""
    return [(c.case, c.sep[c.stratum == name]) for c in cps if (c.stratum == name).any()]


def certify_outcomes(cps, bounds, eps):
    """The pairs of the CasePairs `cps` that the bounds (stratum -> per-objective bounds, or None) certify, and how many of those have a relation other than
    the measured one. Counted by stratum and in all, with the pairs one point of which is measured to dominate the other (the measured winners)."""
    t = collections.Counter()
    for c in cps:
        for name in STRATA:
            sel = c.stratum == name
            if not sel.any():
                continue
            truth = measured_relation(c.M[sel], eps)
            b = bounds.get(name)
            rel = np.full(int(sel.sum()), np.nan) if b is None else certified_relation(c.D[sel], eps, b)
            cert = ~np.isnan(rel)
            wrong = cert & (rel != truth)
            win = truth != 0
            for key, v in (("pairs", np.ones(len(rel), bool)), ("certified", cert), ("wrong", wrong), ("certified_dominance", cert & (rel != 0)),
                           ("wrong_dominance", wrong & (rel != 0)), ("winners", win), ("winners_certified", win & cert),
                           ("winners_certified_right", win & cert & (rel == truth))):
                t[f"{key}_{name}"] += int(v.sum())
                t[key] += int(v.sum())
    return dict(t)


def wilson(k, n, z=1.959964):
    """The Wilson score interval of k out of n, as [low, high]; None when n is 0."""
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [(c - r) / d, (c + r) / d]


def certification_bounds(P, include, alpha, min_pairs, eps):
    """The certification of an artifact (DEC-2: the points `include` marks as training rows, and nothing else): per front and stratum (workload regime and
    pair kind), the per-objective bounds and the pairs behind them. `eps` is unused by the bounds (separating errors do not depend on the tolerance) and kept for the callers."""
    out = {}
    for f in FRONTS:
        cps = pair_cases(P, include, f)
        strata = {}
        for name in STRATA:
            by_case = stratum_pairs(cps, name)
            b = bound_of(by_case, alpha, min_pairs)
            strata[name] = dict(bounds=None if b is None else {OBJ_NAMES[o]: v for o, v in zip(FRONTS[f], b)},
                                pairs=int(sum(len(e) for _, e in by_case)))
        out[f] = dict(strata=strata)
    return dict(alpha=alpha, min_pairs=min_pairs, fronts=out)


def bounds_by_stratum(cert, front):
    """The per-objective bound vectors of one front of a certification, by stratum (None where the stratum has none), in the order of the front's objectives."""
    out = {}
    for name, r in cert["fronts"][front]["strata"].items():
        out[name] = None if r["bounds"] is None else [r["bounds"][OBJ_NAMES[o]] for o in FRONTS[front]]
    return out


class CertTally:
    def __init__(self):
        self.t = {f: collections.Counter() for f in FRONTS}

    def add(self, front, o):
        for k, v in o.items():
            self.t[front][k] += v

    def add_fold(self, P, cases, bounds, eps):
        """Count what a fold's bounds certify among the pairs of the held-out cases, which no bound of the fold was estimated on."""
        for f in FRONTS:
            cps = [cp for cp in (CasePairs(P, idx, f) for idx in cases.values()) if len(cp)]
            self.add(f, certify_outcomes(cps, bounds_by_stratum(bounds, f), eps))

    def report(self):
        out = {}
        for f, c in self.t.items():
            by = {}
            for name in STRATA:
                n, k, w = c["pairs_" + name], c["certified_" + name], c["wrong_" + name]
                by[name] = dict(pairs=n, certified=k, certified_wrong=w, share_certified=(k / n) if n else None,
                                error_rate=(w / k) if k else None, error_rate_wilson95=wilson(w, k))
            n, k, w = c["pairs"], c["certified"], c["wrong"]
            out[f] = dict(pairs=n, certified=k, certified_wrong=w, share_certified=(k / n) if n else None, error_rate=(w / k) if k else None,
                          error_rate_wilson95=wilson(w, k), certified_dominance=c["certified_dominance"], wrong_dominance=c["wrong_dominance"],
                          measured_winners=c["winners"], winners_certified=c["winners_certified"], winners_certified_right=c["winners_certified_right"],
                          share_of_winners_certified_right=(c["winners_certified_right"] / c["winners"]) if c["winners"] else None, strata=by)
        return out


# ------------------------------------------------------------------ cross-validation (DEC-5)
def folds_of(keys, n_folds):
    """Hold-out parts of the sorted keys: one key each, or n_folds parts by hash of the key (the order of the shipped pipeline)."""
    ks = sorted(set(keys))
    if not n_folds or n_folds >= len(ks):
        return [{k} for k in ks]
    ks.sort(key=lambda s: hashlib.sha256(("l2-folds|" + s).encode()).hexdigest())
    return [set(ks[j::n_folds]) for j in range(n_folds)]


def fold_masks(P, key_col, fold, base_only):
    """(left out, graded) for one fold. Training leaves out every row of the fold's units, whatever its origin: an operator's
    held-out group is also left out where the base table has rows of it (#2767). Grading reads the fold's operator points in
    an operator's refit, and the fold's decision points when the fit is on the base table alone."""
    in_fold = np.array([key_col[k] in fold for k in range(P.n)])
    graded = in_fold & (~P.ext if base_only else (P.origin == "operator"))
    return in_fold, graded


def select_hp(P, pairs, include, graded_keys, key_col, n_folds, eps):
    """Per front, the hyper-parameters with the best mean held-out front F1 of the combined rule over inner folds of the operator's units."""
    folds = folds_of([key_col[k] for k in np.where(include & (P.origin == "operator"))[0]], n_folds)
    if len(folds) < 2:
        return {f: DEFAULT_HP for f in FRONTS}, None
    score = {(h, f): [] for h in range(len(HPS)) for f in FRONTS}
    for fold in folds:
        left_out, graded = fold_masks(P, key_col, fold, False)
        inc = include & ~left_out
        cases = case_index(P, np.where(include & graded)[0])
        for h in range(len(HPS)):
            models, fallbacks, _, _ = fit_all(pairs, inc, {f: h for f in FRONTS})
            g = grade_cases(P, cases, {"decision_stage": system_combined(models, fallbacks)}, eps)["decision_stage"]
            for f in FRONTS:
                if g[f]["front_f1"] is not None:
                    score[(h, f)].append(g[f]["front_f1"])
    best, votes = {}, {}
    for f in FRONTS:
        means = [np.mean(score[(h, f)]) if score[(h, f)] else -1.0 for h in range(len(HPS))]
        best[f] = int(np.argmax(means)) if max(means) >= 0 else DEFAULT_HP
        votes[f] = means
    return best, votes


def case_index(P, idx):
    by = collections.OrderedDict()
    for k in idx:
        by.setdefault(P.case[k], []).append(k)
    return {c: np.array(v) for c, v in by.items()}


def load_replaced(path):
    """The artifact being replaced, as a system to grade. None when `none` is given."""
    import xgboost as xgb
    art = json.load(open(os.path.join(path, "artifact.json")))
    if art.get("features") != FEATS:
        raise Refusal(f"--replaces {path}: its features are not the {len(FEATS)} this writer fits")
    models, fallbacks = {}, {}
    for f in FRONTS:
        for d, fn in ((models, "model-"), (fallbacks, "fallback-")):
            c = xgb.XGBClassifier()
            c.load_model(os.path.join(path, fn + f + ".json"))
            d[f] = c
    return system_combined(models, fallbacks), art


def cross_validate(P, pairs, include, a, hp, eps):
    """Fit without each held-out unit and grade the combined rule there. -> the grades and the record of folds.

    The units held out are the operator's (an operator's refit), or, when the fit has no operator points (the shipped stage, fitted on the
    base table alone), the model-chip groups (or cases) of the table's own decision points. A fold removes every row of its units from the
    fit, whatever its origin: the decision points, the external rows and, in an operator's refit, the base table's rows of the same units
    (fold_masks). It grades the fit on the held-out units' points (the operator's, or the base table's decision points whatever their ledger
    role): grading reads no training row of the fold's fit, and no fold's model sees the cases it is graded on."""
    base_only = not (P.origin == "operator").any()
    key_col = P.group if a.cv_by == "group" else P.case
    domain = ~P.ext if base_only else (P.origin == "operator")
    keys = sorted(set(key_col[np.where(domain & (include | base_only))[0]]))
    if len(keys) < 2:
        raise Refusal(f"DEC-5: the fit must be graded on held-out units, and the points hold {len(keys)} {a.cv_by}(s); "
                      f"give runs of at least two {'model-chip groups' if a.cv_by == 'group' else 'cases'}, or grade by case with --cv-by case")
    folds = folds_of(keys, a.folds)
    out = {"decision_stage": Tally(), "simulator_alone": Tally(), "all_points_rule": Tally()}
    cert = CertTally()
    held_cases, record = {}, []
    sim_only = system_simulator_alone(eps)
    for fold in folds:
        left_out, graded = fold_masks(P, key_col, fold, base_only)
        inc = include & ~left_out
        fold_hp = hp
        if a.select_hyper_parameters:
            fold_hp, _ = select_hp(P, pairs, inc, None, key_col, a.folds, eps)
        models, fallbacks, _, _ = fit_all(pairs, inc, fold_hp)
        cases = case_index(P, np.where(graded)[0] if base_only else np.where(include & graded)[0])
        cert.add_fold(P, cases, certification_bounds(P, inc, a.alpha, a.min_pairs, math.log(1 + eps)), math.log(1 + eps))
        g = grade_cases(P, cases, {"decision_stage": system_combined(models, fallbacks), "simulator_alone": sim_only}, eps)
        held_cases.update(cases)
        record.append(dict(held_out=sorted(fold), points=int(sum(len(v) for v in cases.values())), cases=len(cases)))
        for name in ("decision_stage", "simulator_alone", "all_points_rule"):
            for f in FRONTS:
                r = g[name][f]
                t = out[name]
                if r["front_f1"] is not None:
                    t.f1[f] += [r["front_f1"]] * r["cases"]
                t.order[f][0] += round((r["configuration_order"] or 0) * r["ordered_pairs"])
                t.order[f][1] += r["ordered_pairs"]
    grades = {name: t.report() for name, t in out.items()}
    grades["certification"] = dict(alpha=a.alpha, min_pairs=a.min_pairs, fronts=cert.report())
    replaced = None
    if a.replaces != "none":
        system, _ = load_replaced(a.replaces)
        replaced = grade_cases(P, held_cases, {"replaced_artifact": system}, eps)["replaced_artifact"]
        grades["replaced_artifact"] = replaced
    return grades, dict(by=a.cv_by, folds=record, held_out_cases=len(held_cases),
                        held_out_points=int(sum(len(v) for v in held_cases.values())), replaced=a.replaces,
                        graded_on="the decision points of the held-out units, each graded by the model fitted without its unit" if base_only else "the operator's held-out points")


# ------------------------------------------------------------------ the artifact
def writer_commit(override):
    here = os.path.dirname(os.path.abspath(__file__))
    if override:
        if len(override) != 40 or any(c not in "0123456789abcdef" for c in override):
            raise Refusal("--writer-commit is 40 lower-case hex digits")
        return override
    try:
        sha = subprocess.run(["git", "-C", here, "log", "-1", "--format=%H", "--", here], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", here, "diff", "--quiet", "HEAD", "--", here]).returncode != 0
    except (OSError, subprocess.CalledProcessError):
        sha, dirty = "", False
    if len(sha) != 40:
        raise Refusal("the writer is not in a git checkout, so there is no commit to record; pass --writer-commit")
    if dirty:
        raise Refusal("the writer differs from the commit it would record: commit it, or pass --writer-commit")
    return sha


def write_artifact(out, models, fallbacks, digest, role_counts, eps, commit, chosen, grades, certification, context=None, support=None, evaluator="run"):
    """Write the models and artifact.json. DEC-5: an artifact is written only with the held-out grades of every front."""
    if not grades or "decision_stage" not in grades or any(grades["decision_stage"].get(f, {}).get("front_f1") is None for f in FRONTS):
        raise Refusal("DEC-5: no held-out grade for every front, so no artifact is written")
    os.makedirs(out, exist_ok=True)
    for f in FRONTS:
        models[f].save_model(os.path.join(out, f"model-{f}.json"))
        fallbacks[f].save_model(os.path.join(out, f"fallback-{f}.json"))
    art = dict(kind="DecisionArtifact", schema_version=4, **({"evaluator": evaluator} if evaluator != "run" else {}), epsilon=eps, training_data_hash=digest, role_counts=role_counts,
               writer_commit=commit, features=list(FEATS), fallback_masked_features=list(MASKED), certification=certification,
               **({"case_context": context} if context else {}), **({"training_support": support} if support is not None else {}), chosen=dict(chosen, grades=grades))
    with open(os.path.join(out, "artifact.json"), "w") as f:
        json.dump(art, f, indent=1)
        f.write("\n")
    return art


def default_replaces():
    here = os.path.dirname(os.path.abspath(__file__))
    p = os.path.normpath(os.path.join(here, "..", "..", "decision", "artifact"))
    return p if os.path.exists(os.path.join(p, "artifact.json")) else None


def run(a):
    eps = a.epsilon
    commit = writer_commit(a.writer_commit)
    rows, op_rec = read_operator(a) if a.measured else ([], None)
    base_rec = None
    if a.base:
        brows, base_rec = read_base(a.base, Ledger(a.ledger))
        rows = brows + rows
    if not rows:
        raise Refusal("there is nothing to fit: give --measured, or --base alone to write the shipped stage")
    evaluator = (op_rec or {}).get("evaluator", "run")
    if base_rec and evaluator != "run":
        raise Refusal(f"--base holds the simulated values of blis run and --simulated those of blis {evaluator}; a stage is fitted to the values of one evaluator (design 15.5)")
    P = Points(rows)
    pairs = Pairs(P, eps)
    left_out = excluded_points(P)
    include = ~left_out
    dropped = int(left_out.sum())
    all_rows = pairs.rows(include, "fallback")
    used = sorted(set(pairs.ia[all_rows].tolist()) | set(pairs.ib[all_rows].tolist()))
    role_check(P, used)
    units = {}
    for k in used:
        units[P.unit[k] or "rec:" + P.id[k]] = P.role[k]
    counts = collections.Counter(units.values())
    if a.measured and not any(P.origin[k] == "operator" for k in used):
        raise Refusal("none of the operator's points forms a pair with another: a case needs at least two points")
    hp, votes = {f: DEFAULT_HP for f in FRONTS}, None
    if a.select_hyper_parameters:
        hp, votes = select_hp(P, pairs, include, None, P.group if a.cv_by == "group" else P.case, a.folds, eps)
    grades, cv = cross_validate(P, pairs, include, a, hp, eps)     # DEC-5: graded before anything is written
    models, fallbacks, digest, training = fit_all(pairs, include, hp)
    certification = certification_bounds(P, include, a.alpha, a.min_pairs, math.log(1 + eps))
    import xgboost
    chosen = dict(learner=LEARNER, hyper_parameters_simulator_model={f: HPS[hp[f]] for f in FRONTS},
                  hyper_parameters_fallback={f: HPS[hp[f]] for f in FRONTS}, training=training,
                  ledger=dict(units_by_role=dict(counts), rows_left_out=dropped,
                              rows_left_out_by_reason=(base_rec or {}).get("left_out_by_reason", {}),
                              rule="a base row trains only when its unit is in the ledger with role fit or select, or it is a row of a source the ledger classifies as training-only"),
                  sources=dict(operator=op_rec, base=base_rec and dict(pointer=base_rec["pointer"], table_sha256=base_rec["table_sha256"], rows=base_rec["rows"])),
                  cross_validation=cv,
                  writer=dict(tool="frontfit", version=WRITER_VERSION, xgboost=xgboost.__version__, numpy=np.__version__))
    if votes:
        chosen["inner_fold_mean_f1_by_hyper_parameters"] = {f: [float(v) for v in votes[f]] for f in FRONTS}
    art = write_artifact(a.out, models, fallbacks, digest, dict(fit=counts.get("fit", 0), select=counts.get("select", 0),
                         validate=counts.get("validate", 0)), eps, commit, chosen, grades, certification,
                         case_context(P, (base_rec["pointer"].get("case_names") if base_rec else None)),
                         training_support(P, np.isin(np.arange(P.n), used)), evaluator)
    return art


def parser():
    ap = argparse.ArgumentParser(prog="blis front fit", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--measured", help="directory of the measured Result documents")
    ap.add_argument("--simulated", help="directory of the simulator's Result or refusal documents, matched by name")
    ap.add_argument("--roles", help="JSON file marking each point's role: fit, select or validate")
    ap.add_argument("--context", help="JSON file of case properties, as `blis front --context`")
    ap.add_argument("--base", help="pointer to the shipped training data's points table (with no --measured: fit the shipped stage from it alone)")
    ap.add_argument("--ledger", default=DEFAULT_LEDGER, help="the catalog/ledger directory every base row is checked against (default: this checkout's)")
    ap.add_argument("--out", help="directory to write the artifact into")
    ap.add_argument("--add-certification", metavar="DIR", help="give the artifact in DIR the version 4 certification from the training data named by --base, and change no model (a version 2 or 3 artifact becomes 4)")
    ap.add_argument("--add-training-support", metavar="DIR", help="add the training support to the artifact in DIR from the training data named by --base, and change nothing else")
    ap.add_argument("--replaces", default=None, help="the artifact this one would replace, graded beside it (default: the shipped one; none)")
    ap.add_argument("--cv-by", choices=("group", "case"), default="group", help="hold out whole model-chip groups (default) or whole cases")
    ap.add_argument("--folds", type=int, default=0, help="number of hold-out parts; 0 holds out one unit at a time")
    ap.add_argument("--select-hyper-parameters", action="store_true", help="choose each front's hyper-parameters on inner folds; default: the shipped artifact's")
    ap.add_argument("--alpha", type=float, default=ALPHA, help="certification level: the bounds are the 1 - alpha quantiles of the separating errors of the training pairs, calibrated so that at most a share alpha of them has an error above its bound on some objective")
    ap.add_argument("--bound-method", choices=sorted(BOUND_METHODS), default="quantile",
                    help="how a stratum's bounds come from its separating errors: quantile (default), or split conformal with the cases split in two (held-out groups did not keep its level)")
    ap.add_argument("--min-pairs", type=int, default=MIN_PAIRS, help="fewest training pairs a front's bound may rest on; below it the front certifies nothing")
    ap.add_argument("--epsilon", type=float, default=EPSILON, help="dominance tolerance of the labels; blis front must use the same")
    ap.add_argument("--writer-commit", help="the commit to record (40 hex digits); default: the git commit of this tool")
    return ap


def certification_grades(P, include, alpha, min_pairs, eps, by, folds):
    """The held-out grades of the certification of a stage fitted on the base table alone: for each fold (the sets of keys, model-chip groups or cases, that
    cross-validation held out), the bounds estimated without the fold's points, and what they certify among the fold's own pairs."""
    key_col = P.group if by == "group" else P.case
    tally, e = CertTally(), math.log(1 + eps)
    for fold in folds:
        left_out, graded = fold_masks(P, key_col, set(fold), True)
        tally.add_fold(P, case_index(P, np.where(graded)[0]), certification_bounds(P, include & ~left_out, alpha, min_pairs, e), e)
    return dict(alpha=alpha, min_pairs=min_pairs, fronts=tally.report())


def add_certification(a):
    """Give an artifact its certification of the current form (version 4), from the training rows of its own training data: bounds for each objective
    of each front and workload regime, and the held-out grades of those bounds on the folds the artifact was cross-validated on. The models are not touched.
    An artifact that has none (version 2) or the single bound of a front (version 3) is replaced; a stage fitted with an operator's points is refused, since
    its folds hold points this table does not."""
    if not a.base:
        raise Refusal("--add-certification reads the training data the artifact was fitted on: give --base")
    path = os.path.join(a.add_certification, "artifact.json")
    art = json.load(open(path))
    if art.get("schema_version") not in (2, 3):
        raise Refusal(f"{path}: only a version 2 or 3 artifact can be given the version 4 certification")
    cv = (art.get("chosen") or {}).get("cross_validation") or {}
    if (art.get("chosen") or {}).get("sources", {}).get("operator") or not cv.get("folds"):
        raise Refusal(f"{path}: the artifact was not fitted on the base table alone, or records no cross-validation folds")
    rows, rec = read_base(a.base, Ledger(a.ledger))
    P = Points(rows)
    left_out = excluded_points(P)
    art["certification"] = certification_bounds(P, ~left_out, a.alpha, a.min_pairs, math.log(1 + art["epsilon"]))
    art["schema_version"] = 4
    chosen = art.setdefault("chosen", {})
    chosen["grades"]["certification"] = certification_grades(P, ~left_out, a.alpha, a.min_pairs, art["epsilon"], cv["by"], [f["held_out"] for f in cv["folds"]])
    chosen["certification_source"] = dict(pointer=rec["pointer"], table_sha256=rec["table_sha256"], rows=rec["rows"], rows_left_out=int(left_out.sum()),
                                          writer=dict(tool="frontfit", version=WRITER_VERSION, commit=writer_commit(a.writer_commit)))
    with open(path, "w") as f:
        json.dump(art, f, indent=1)
        f.write("\n")
    return art


def add_training_support(a):
    """Give an artifact written without a training support the support of its own training data, and change nothing else: the models, the
    certification and every other field are left as they are. The rows that trained it are the rows of the table that form a pair."""
    if not a.base:
        raise Refusal("--add-training-support reads the training data the artifact was fitted on: give --base")
    path = os.path.join(a.add_training_support, "artifact.json")
    art = json.load(open(path))
    if "training_support" in art:
        raise Refusal(f"{path}: the artifact already records its training support")
    rows, rec = read_base(a.base, Ledger(a.ledger))
    P = Points(rows)
    include = ~excluded_points(P)
    pairs = Pairs(P, art["epsilon"])
    sel = pairs.rows(include, "fallback")
    used = np.isin(np.arange(P.n), sorted(set(pairs.ia[sel].tolist()) | set(pairs.ib[sel].tolist())))
    art["training_support"] = training_support(P, used)
    with open(path, "w") as f:
        json.dump(art, f, indent=1)
        f.write("\n")
    return art


def main(argv=None):
    global BOUND_METHOD
    a = parser().parse_args(argv)
    BOUND_METHOD = a.bound_method
    if a.add_training_support:
        art = add_training_support(a)
        print(f"wrote {a.add_training_support}/artifact.json: training support {json.dumps(art['training_support'])}")
        return
    if a.add_certification:
        art = add_certification(a)
        print(f"wrote {a.add_certification}/artifact.json: certification {json.dumps(art['certification'])}")
        return
    for flag in ("out",) + (("measured", "roles") if not a.base else ()):
        if not getattr(a, flag):
            raise Refusal(f"--{flag.replace('_', '-')} is required")
    if a.measured and not a.roles:
        raise Refusal("--roles is required with --measured")
    if a.replaces is None:
        a.replaces = default_replaces() or "none"
    if not a.measured:
        a.replaces = "none"     # a stage fitted on the base table alone is graded out of fold only: the stage it replaces was fitted on those cases
    if not (0 < a.alpha < 1) or a.min_pairs < 1:
        raise Refusal("--alpha is in (0, 1) and --min-pairs at least 1")
    if not (0 < a.epsilon < 1):
        raise Refusal("--epsilon is in (0, 1)")
    art = run(a)
    g = art["chosen"]["grades"]
    print(f"wrote {a.out}: training data {art['training_data_hash']}, role counts {art['role_counts']}")
    for f in FRONTS:
        r = g["decision_stage"][f]
        s = g["simulator_alone"][f]
        print(f"  {f}: held-out front F1 {r['front_f1']:.3f} (simulator alone {s['front_f1'] if s['front_f1'] is None else round(s['front_f1'], 3)}), "
              f"configuration order {r['configuration_order']}")


if __name__ == "__main__":
    main()
