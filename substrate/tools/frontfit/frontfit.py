# Original to this repository.
"""blis front fit: refit the decision stage's artifact on an operator's measured runs.

    python3 -I frontfit.py --measured DIR --simulated DIR --roles roles.json --out DIR
        [--blis BLIS | --registry FILE] [--base POINTER.json] [--ledger DIR] [--replaces DIR|none] [--cv-by group|case]
        [--folds N] [--epsilon 0.05] [--writer-commit HEX]
    python3 -I frontfit.py --base POINTER.json --out DIR --blis BLIS [--ledger DIR] --replaces none [--writer-commit HEX]     (the shipped stage)

The writer of substrate/decision/artifact/ (design 15.4), for anyone's runs. It reads

  --measured   a directory of Result documents (JSON, or YAML when PyYAML is installed) of measured runs,
               one per point: the deployment is the Result's input, the objectives are its figures
               total_tokens_per_second_per_gpu, tpot_p90_ms (interactivity is 1000 over it: InferenceX's
               statistic, the P90 over requests of each request's time per output token) and ttft_p90_ms at
               cluster scope. Each point's seven case figures are what `blis front figures` derives from the catalog and the
               Result (#2776): the writer computes none of them, so training and serving use one function.
  --simulated  the simulator's Result (or a refusal document) for each point, matched by name. A point with no
               document, or with a refusal, is a point the simulator did not answer: only the fallback model
               learns from it.
  --roles      {"<name>": "fit" | "select" | "validate"}, or an object {"role", "unit", "case", "group"}. Every
               point must be marked a training role; a point marked held or anchor, or not marked, is refused (DEC-2).
  --blis       the blis binary: `blis metrics --json` is the metric registry every objective is checked against (DEV-8), and
               `blis front figures` derives the case figures. `blis front fit` gives its own. --registry FILE is the
               registry's output, for a run with no binary.
  --base       a pointer to the shipped training data's points table, {"kind": "TrainingDataPointer", "path",
               "sha256", "case_names", "objective_sets", ...}. The table stays where it is: it is read, its digest is checked, and
               the artifact records the pointer and digest, never the rows. Every row names its ledger unit (a row with none is
               refused, DEC-2), and is checked against the ledger (--ledger, default this checkout's catalog/ledger), whatever
               role the table states: a row trains only when its unit is in the ledger with role fit (a fit reads fit pairs only),
               its role select is read by the select job alone, and a table that states another role is refused. Every row
               names its objective set (#2773): what its X, I and T are, as registry metrics at a scope with the version of each
               definition; rows of one case state each objective alike, or the table is refused, and a case whose objective is not
               the stage's (a median, say) is not paired on a front that uses it. Every row's case figures are held to the function's
               output for its model and chip (the pointer's `case_names`). With no --measured the base table alone is fitted and
               graded out of fold: each model-chip group (or case) of its decision points is held out of every row, the models are fitted
               on the rest, and the group is graded by the models that did not see it. This is how the shipped stage is written.

It writes DIR/artifact.json (schema version 3, with the certification bounds) and DIR/model-<front>.json and DIR/fallback-<front>.json for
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
MS_PER_S = 1000.0     # the one conversion between a figure in milliseconds and a rate per second (DEV-8): interactivity = MS_PER_S / (P90 time per output token in ms)

# The stage's three objectives, as registry metrics at a scope (design 8.7, DEV-8). A training value is comparable with another only when its
# metric, definition and scope are the same (#2773): the registry's `interactivity_p90` is 1000 over `tpot_p90_ms`, the P90 over requests of each
# request's time per output token (design 15.1); a median is another metric, `interactivity_p50`, and is never compared with it.
OBJECTIVES = ("X", "I", "T")
STAGE_OBJECTIVES = {"X": dict(metric="total_tokens_per_second_per_gpu", scope="cluster"),
                    "I": dict(metric="interactivity_p90", scope="cluster"),
                    "T": dict(metric="ttft_p90_ms", scope="cluster")}


class Refusal(SystemExit):
    """A refusal: the fit does not run, and nothing is written."""

    def __init__(self, msg):
        super().__init__("front fit: " + msg)


# ------------------------------------------------------------------ the metric registry and objective descriptors (#2773)
def definition_sha(defn):
    """The version of a registry definition: the SHA-256 of its canonical JSON. A definition that changes meaning has another version."""
    return hashlib.sha256(json.dumps(defn, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load_registry(blis=None, path=None):
    """-> {metric id: definition}, from `blis metrics --json` (the build's registry, DEV-8): read from --registry FILE, or by running --blis.
    The writer keeps no table of metric definitions of its own (X7)."""
    if path:
        raw = open(path).read()
    elif blis:
        try:
            raw = subprocess.run([blis, "metrics", "--json"], capture_output=True, text=True, check=True).stdout
        except (OSError, subprocess.CalledProcessError) as e:
            raise Refusal(f"{blis} metrics --json failed ({e}); --blis names a blis binary, --registry the output of `blis metrics --json`") from e
    else:
        raise Refusal("the metric registry is needed to check what each training value is: give --registry FILE (the output of `blis metrics --json`) "
                      "or --blis PATH (`blis front fit` gives it)")
    try:
        defs = json.loads(raw)["metrics"]
        return {d["id"]: d for d in defs}
    except (ValueError, KeyError, TypeError) as e:
        raise Refusal(f"the metric registry is not the output of `blis metrics --json`: {e}") from e


def stage_descriptors(registry):
    """The descriptor of each of the stage's objectives: registry metric, scope and the definition's version."""
    out = {}
    for k, d in STAGE_OBJECTIVES.items():
        if d["metric"] not in registry:
            raise Refusal(f"the registry has no metric {d['metric']!r}, the stage's objective {k}")
        out[k] = dict(d, definition_sha256=definition_sha(registry[d["metric"]]))
    return out


def read_objective_sets(sets, registry, where):
    """The pointer's objective sets: for each set name, the descriptor of X, I and T: {metric, scope, definition_sha256}. A descriptor whose metric
    the registry holds must state the version of the definition it was written against, and the registry's must be the same (a mismatch is refused
    naming the set and objective); a set may state `metric: null` for a statistic the registry does not define, which then matches nothing."""
    out = {}
    for name, desc in sorted((sets or {}).items()):
        if set(desc) != set(OBJECTIVES):
            raise Refusal(f"{where}: objective set {name!r} describes {sorted(desc)}, and must describe each of {', '.join(OBJECTIVES)}")
        out[name] = {}
        for k in OBJECTIVES:
            d = desc[k]
            if set(d) - {"metric", "scope", "definition_sha256", "note"} or "scope" not in d or "metric" not in d:
                raise Refusal(f"{where}: objective set {name!r}, objective {k}: a descriptor states metric, scope and definition_sha256 (and a note), got {sorted(d)}")
            if d["metric"] is not None:
                if d["metric"] not in registry:
                    raise Refusal(f"{where}: objective set {name!r}, objective {k}: the registry has no metric {d['metric']!r}")
                want = definition_sha(registry[d["metric"]])
                if d.get("definition_sha256") != want:
                    raise Refusal(f"{where}: objective set {name!r}, objective {k}: the definition of {d['metric']} has version {want} in this registry and the "
                                  f"table says {d.get('definition_sha256')!r}: a figure is compared only with the same definition (DEV-8)")
            out[name][k] = dict(d)
    return out


# ------------------------------------------------------------------ points
POINT_COLS = ["kind", "lconc", "tp", "ep", "dp", "gpus", "pd", "spec", "seqs", "btok", "pdfrac", "m_tot", "m_act",
              "c_hbm", "c_bw", "c_fp8", "engine", "lisl", "losl"]


def num(v):
    return NAN if v is None else float(v)


class Points:
    """Columns over points. V: measured (log X, log I, -log T), higher is better. S: the simulator's prediction in
    the same convention. NaN is a value not given."""

    def __init__(self, rows, sets=None, stage=None):
        """sets: {name: {X, I, T: descriptor}} (the pointer's objective sets); stage: the stage's descriptors. A row names its set in `objectives`;
        without `sets` every objective of every row is the stage's (a table built in memory, a test)."""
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
        self.oset = np.array([r.get("objectives") for r in rows], dtype=object)
        # adm[k, j]: row k states objective j as the stage defines it (same registry metric, definition version and scope)
        self.adm = np.ones((self.n, 3), bool)
        if sets is not None:
            for k, name in enumerate(self.oset):
                if name not in sets:
                    raise Refusal(f"row {self.id[k]!r} (source {self.source[k]!r}) names the objective set {name!r}, which the pointer does not define; "
                                  f"a row states what each of its objectives is (#2773)")
                for j, o in enumerate(OBJECTIVES):
                    self.adm[k, j] = _same_descriptor(sets[name][o], stage[o])

    def key(self, i):
        """The configuration of a point, without its concurrency."""
        return tuple(None if v != v else round(float(v), 9) for v in (getattr(self, c)[i] for c in (
            "kind", "tp", "ep", "dp", "gpus", "pd", "spec", "seqs", "btok", "pdfrac")))


def _same_descriptor(a, b):
    return a.get("metric") is not None and (a["metric"], a["scope"], a.get("definition_sha256")) == (b["metric"], b["scope"], b["definition_sha256"])


def check_case_descriptors(P, sets):
    """Every row of one case states each objective with the same descriptor: a case that mixes a median with a P90 (or a request with a cluster
    figure) would label a pair dominated because two unlike statistics were treated as one (#2773). Refused, naming the source, the row and the
    objective."""
    first = {}
    for k in range(P.n):
        desc = sets[P.oset[k]] if sets is not None and P.oset[k] in sets else None
        if desc is None:
            continue
        ref = first.setdefault(P.case[k], (k, desc))
        for o in OBJECTIVES:
            if desc[o] != ref[1][o]:
                j = ref[0]
                raise Refusal(f"case {P.case[k]!r} mixes statistics: row {P.id[k]!r} (source {P.source[k]!r}) states objective {o} as "
                              f"{desc[o].get('metric')} at scope {desc[o]['scope']}, and row {P.id[j]!r} (source {P.source[j]!r}) as "
                              f"{ref[1][o].get('metric')} at scope {ref[1][o]['scope']}; a pair is labelled only between values of one definition (#2773, DEV-8)")


def row_of_table(d, origin="base"):
    """A points-table row (one JSON object) as a point row. `source` names the ledger source of a row that is in no InferenceX unit; the
    table's own role string is carried in `table_role` and is never what decides a row's role (see Ledger.classify)."""
    m, s = d.get("measured"), d.get("simulated")
    return dict(id=str(d["id"]), case=d["case"], group=d["group"], unit=d.get("unit"), role=d.get("role") or "not_in_ledger", source=d.get("source"),
                pair_rule=d.get("pair_rule", "all"), config=json.dumps(d.get("config")), external=bool(d.get("external", False)), objectives=d.get("objectives"),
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
    (points with a simulator) come first, then external rows (points of other sources, which no simulator ran).

    A pair joins two points of one case that hold the same role (D2): a pair of a fit point and a select point is never formed, so each pair is read
    under one role and a fit reads fit pairs only (DEC-2, #2750). A pair is labelled on a front only when both points state each objective of the
    front as the stage defines it (#2773); otherwise its label there is missing and no model reads it."""

    def __init__(self, P, eps):
        inner = np.where(~P.ext)[0]
        outer = np.where(P.ext)[0]
        keys = np.array([f"{c}\x1f{r}" for c, r in zip(P.case, P.role)], dtype=object)
        ia, ib = ordered_pairs(keys, inner)
        ea, eb = ordered_pairs(keys, outer)
        if len(ea):
            drop = (P.pair_rule[ea] == "different_config") & (P.config[ea] == P.config[eb])
            ea, eb = ea[~drop], eb[~drop]
        self.ia, self.ib = np.concatenate([ia, ea]), np.concatenate([ib, eb])
        self.role = P.role[self.ia]
        self.n_inner = len(ia)
        self.is_ext = np.arange(len(self.ia)) >= self.n_inner
        self.X = pair_features(P, self.ia, self.ib)
        self.Y = {}
        for f, ks in FRONTS.items():
            y = pair_labels(P, self.ia, self.ib, f, eps)
            ok = P.adm[self.ia][:, list(ks)].all(1) & P.adm[self.ib][:, list(ks)].all(1)
            y[~ok] = np.nan
            self.Y[f] = y
        self.sim = self.is_ext | (P.ok[self.ia] & P.ok[self.ib])    # rows the simulator model learns from

    def rows(self, include, kind, roles=("fit",)):
        """The rows of a fit whose two points are in `include` (a mask over points) and whose role is in `roles`: the simulator model's or the
        fallback's. A fit reads role fit; selection reads role select (design 15.4)."""
        m = include[self.ia] & include[self.ib] & np.isin(self.role, roles)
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


def hp_of(hp, kind, front):
    """The index into HPS of one model: hp is {front: index} (both models of the front) or {(kind, front): index}."""
    return hp[(kind, front)] if (kind, front) in hp else hp[front]


def fit_all(pairs, include, hp):
    """Both models of each front, fitted on the fit-role pairs inside `include` and on nothing else (design 15.4: a fit reads the role fit; a
    select or validate pair is read only by its own job below). hp: see hp_of. -> models, fallbacks, hash, training record."""
    h = hashlib.sha256()
    h.update(json.dumps(FEATS).encode())
    models, fallbacks, record = {}, {}, {}
    for f in FRONTS:
        for kind in ("model", "fallback"):
            rows = pairs.rows(include, kind, ("fit",))
            X, y = pairs.xy(rows, f, kind)
            h.update(f"{kind}|{f}|{X.shape}".encode())
            h.update(np.ascontiguousarray(X, np.float32).tobytes())
            h.update(np.ascontiguousarray(y, np.float32).tobytes())
            hpk = HPS[hp_of(hp, kind, f)]
            clf = fit_model(X, y, f, hpk, kind == "model")
            (models if kind == "model" else fallbacks)[f] = clf
            record[f"{kind}-{f}"] = dict(rows=int(np.isfinite(y).sum()), positive_rate=float(np.nanmean(y)),
                                         max_depth=hpk["max_depth"], n_estimators=hpk["n_estimators"])
    return models, fallbacks, "sha256:" + h.hexdigest(), record


def log_loss(y, p):
    p = np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12)
    y = np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


SELECT_MIN = 100      # fewest labelled select pairs a model's form is chosen on; below it the form is the default and the record says so


def select_job(pairs, include):
    """The select job (design 15.4): each model's form is chosen among HPS by the log loss, on the select-role pairs, of the model fitted on the
    fit-role pairs. Select pairs enter nothing else. A model with fewer than SELECT_MIN labelled select pairs (or only one label among them) keeps the
    default form, and the record says why. -> ({(kind, front): index}, the record)."""
    hp, record = {}, {}
    for f in FRONTS:
        for kind in ("model", "fallback"):
            sel = pairs.rows(include, kind, ("select",))
            Xs, ys = pairs.xy(sel, f, kind)
            m = np.isfinite(ys)
            rec = dict(select_pairs=int(m.sum()), loss=None)
            if m.sum() >= SELECT_MIN and len(set(ys[m].tolist())) == 2:
                X, y = pairs.xy(pairs.rows(include, kind, ("fit",)), f, kind)
                loss = [log_loss(ys[m], fit_model(X, y, f, HPS[h], kind == "model").predict_proba(Xs[m])[:, 1]) for h in range(len(HPS))]
                best = min(range(len(HPS)), key=lambda h: (loss[h], h != DEFAULT_HP))
                rec.update(loss=loss, chosen=best)
            else:
                best = DEFAULT_HP
                rec.update(chosen=best, reason=f"fewer than {SELECT_MIN} labelled select pairs, or one label among them: the default form")
            hp[(kind, f)] = best
            record[f"{kind}-{f}"] = rec
    return hp, record


def error_job(pairs, include, models, fallbacks):
    """The error job (design 15.4): the typical error of the fitted models, on the validate-role pairs only. Nothing is fitted or chosen on them."""
    out = {}
    for f in FRONTS:
        for kind, d in (("model", models), ("fallback", fallbacks)):
            rows = pairs.rows(include, kind, ("validate",))
            X, y = pairs.xy(rows, f, kind)
            m = np.isfinite(y)
            if not m.any():
                out[f"{kind}-{f}"] = dict(validate_pairs=0, log_loss=None, accuracy=None)
                continue
            p = d[f].predict_proba(X[m])[:, 1]
            out[f"{kind}-{f}"] = dict(validate_pairs=int(m.sum()), log_loss=log_loss(y[m], p), accuracy=float(((p > 0.5) == (y[m] > 0.5)).mean()))
    return out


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
            ok = np.isfinite(P.V[idx][:, list(ks)]).all(1) & P.adm[idx][:, list(ks)].all(1)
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


OPERATOR_SET = "stage"      # an operator's point states its objectives as the stage defines them: they are read from the figures of the stage's own metrics


def run_blis(blis, args, what):
    """Run `blis ARGS` and return its standard output, or refuse with its standard error."""
    try:
        return subprocess.run([blis, *args], capture_output=True, text=True, check=True).stdout
    except OSError as e:
        raise Refusal(f"{what}: cannot run {blis} ({e})") from e
    except subprocess.CalledProcessError as e:
        raise Refusal(f"{what}: `blis {' '.join(args[:3])} ...` failed: {(e.stderr or '').strip()[-1500:]}") from e


def results_figures(blis, paths):
    """-> {point name: {figure: value or None}}: the seven case figures of each Result, as `blis front figures` derives them (#2776). The writer
    computes none of them itself, so training and serving cannot diverge."""
    if not blis:
        raise Refusal("a point's case figures are derived by `blis front figures`: give --blis PATH (`blis front fit` gives it)")
    out = {}
    for i in range(0, len(paths), 100):
        doc = json.loads(run_blis(blis, ["front", "figures", *paths[i:i + 100]], "the case figures"))
        out.update(doc["points"])
    return out


def operator_row(name, measured, simulated, mark, figs):
    """One point of the operator's runs. figs: its seven case figures (results_figures)."""
    x, tpot, ttft = (figure(measured, m) for m in (METRIC_X, METRIC_I, METRIC_T))
    V = [math.log(x) if x else None, math.log(MS_PER_S / tpot) if tpot else None, -math.log(ttft) if ttft else None]
    S = [None, None, None]
    ok = False
    if simulated is not None and simulated.get("kind") != "Refusal":
        sx, si, st = (figure(simulated, m) for m in (METRIC_X, METRIC_I, METRIC_T))
        S = [math.log(sx) if sx else None, math.log(MS_PER_S / si) if si else None, -math.log(st) if st else None]
        ok = bool(sx and si)
    group, case = case_of(measured)
    c = configuration(measured)
    pts = dict(c, lconc=concurrency_of(measured), engine=1.0 if (measured.get("engine") or {}).get("kind") == "sglang" else 0.0, **figs)
    if math.isnan(pts["lconc"]) and simulated is not None:
        pts["lconc"] = concurrency_of(simulated)
    if not (measured.get("input") or {}).get("deployment", {}).get("pools"):
        raise Refusal(f"the measured Result {name!r} states no deployment")
    return dict(id=name, case=mark.get("case") or case, group=mark.get("group") or group, unit=mark.get("unit") or name,
                role=mark["role"], pair_rule="all", config=json.dumps(None), external=False, ok=ok, V=V, S=S, objectives=OPERATOR_SET,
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


def read_operator(a, blis):
    measured, mdigest = read_dir(a.measured, "measured")
    simulated, sdigest = read_dir(a.simulated, "simulated") if a.simulated else ({}, None)
    marks = read_roles(a.roles, sorted(measured))
    stray = sorted(set(simulated) - set(measured))
    if stray:
        raise Refusal(f"--simulated holds documents with no measured run: {', '.join(stray[:5])}")
    paths = {glob_name: p for p, glob_name in ((p, load_doc(p).get("name")) for p in sorted(glob.glob(os.path.join(a.measured, "*"))) if os.path.isfile(p) and p.rsplit(".", 1)[-1] in ("json", "yaml", "yml"))}
    figs = results_figures(blis, [paths[n] for n in sorted(measured)])
    rows = [operator_row(n, measured[n], simulated.get(n), marks[n], figs[n]) for n in sorted(measured)]
    return rows, dict(measured_sha256=mdigest, simulated_sha256=sdigest, roles_sha256=sha_file(a.roles), points=len(rows))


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
            self._source_units = {}
        except OSError as e:
            raise Refusal(f"the ledger {path} cannot be read ({e}); --ledger names a catalog/ledger directory") from e
        if not (self.fit and self.anchor and self.units):
            raise Refusal(f"the ledger {path} holds no published fit or anchor list, or no InferenceX units")

    def source_units(self, source):
        """The unit ids of a training-only source, read when a row of it is first classified."""
        if source not in self._source_units:
            try:
                self._source_units[source] = self._units(source)
            except OSError as e:
                raise Refusal(f"the ledger {self.path} has no unit list for the source {source!r} ({e})") from e
        return self._source_units[source]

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
        """-> (keep, role, why) of a base row. Every row names a ledger unit, or it is refused (DEC-2: a point with no ledger unit is refused, never kept
        and never silently left out). A row trains only when its unit is in the ledger with role fit or select (the role is the ledger's, and a table that
        states another is refused); a row of a training-only source needs its unit on the published fit list to be a fit row, and no such list holds one
        yet, so its role is undetermined. Any other row is left out of every fit, with the reason."""
        unit, source = row.get("unit"), row.get("source")
        if not unit:
            raise Refusal(f"DEC-2: row {row.get('id')!r} (source {source or 'inferencex'}) names no ledger unit; a point with no ledger unit is refused. "
                          f"Give it the unit of the measurement it states, or leave it out of the table")
        if source:
            if source not in self.sources:
                raise Refusal(f"DEC-2: row {row.get('id')!r} names the source {source!r}, which the ledger does not list")
            if source not in self.training_only:
                raise Refusal(f"DEC-2: row {row.get('id')!r} names the source {source!r}, which the ledger does not classify as training-only")
            if unit not in self.source_units(source):
                raise Refusal(f"DEC-2: row {row.get('id')!r}: unit {unit} is not a unit of the source {source!r} in the ledger")
            role = "fit" if unit in self.fit else "undetermined"
            if row.get("role") not in (role, None):
                raise Refusal(f"DEC-2: the table says row {row.get('id')!r} has role {row.get('role')!r}, and the ledger says its unit has role {role}")
            return role in KEEP_ROLES, role, "" if role in KEEP_ROLES else "training_only_unit_role_not_published"
        role = self.role(unit)
        if role is None:
            raise Refusal(f"DEC-2: row {row.get('id')!r}: unit {unit} is not in the ledger's unit list; a point with no ledger unit is refused")
        if row.get("role") not in (role, None):
            raise Refusal(f"DEC-2: the table says row {row.get('id')!r} has role {row.get('role')!r}, and the ledger says its unit has role {role}")
        return role in KEEP_ROLES, role, "" if role in KEEP_ROLES else role


def read_base(pointer_path, ledger=None, registry=None):
    """Read the table a pointer names, after checking its digest. -> (rows, record, sets). The rows are used and dropped; the artifact keeps the pointer and digest.
    Every row is checked against the ledger (DEC-2): its `keep`, `role` and `why` are the ledger's, and a row with no ledger unit is refused. The pointer
    states the objective sets (#2773), checked against the registry; a row names the set that says what each of its objectives is."""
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
    if not ptr.get("objective_sets"):
        raise Refusal(f"{pointer_path}: the pointer states no objective_sets, so no row says what its objectives are (#2773)")
    sets = read_objective_sets(ptr["objective_sets"], registry, pointer_path)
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
    return rows, dict(pointer=ptr, table_sha256=got, rows=len(rows), left_out_by_reason={k: v for k, v in sorted(left_out.items()) if v}), sets


def derived_figures(blis, names):
    """-> ({model key: (m_tot, m_act)}, {chip key: (c_hbm, c_bw, c_fp8)}): what `blis front figures` derives from the catalog for the table's model and chip keys
    (the pointer's `case_names`; a chip key with no names is a catalog name itself). The names that stand for one key must agree: a quantised variant of a
    model has the same sizes, and a drafter's graph is not the model's."""
    if not blis:
        raise Refusal("the case figures of the table's models and chips are checked against `blis front figures`: give --blis PATH (`blis front fit` gives it)")
    mnames = {k: sorted(v) for k, v in (names.get("models") or {}).items()}
    cnames = {k: sorted(v) for k, v in (names.get("chips") or {}).items()}
    cnames = {k: cnames.get(k, [k]) for k in sorted(set(cnames) | set(CHIP_KEYS))}
    args = ["front", "figures"] + [x for v in mnames.values() for n in v for x in ("--model", n)] + [x for v in cnames.values() for n in v for x in ("--chip", n)]
    doc = json.loads(run_blis(blis, args, "the catalog figures of the table's models and chips"))
    models, chips = {}, {}
    for key, ns in mnames.items():
        vals = {n: (doc["models"][n]["m_tot"], doc["models"][n]["m_act"]) for n in ns}
        if max(abs(a - b) for v in vals.values() for a, b in zip(v, next(iter(vals.values())))) > 1e-3:
            raise Refusal(f"the table's model {key!r} stands for catalog names whose figures differ: {vals}")
        models[key] = next(iter(vals.values()))
    for key, ns in cnames.items():
        vals = {n: (doc["chips"][n]["c_hbm"], doc["chips"][n]["c_bw"], doc["chips"][n]["c_fp8"]) for n in ns}
        if len(set(vals.values())) > 1:
            raise Refusal(f"the table's chip {key!r} stands for catalog names whose figures differ: {vals}")
        chips[key] = next(iter(vals.values()))
    return models, chips


CHIP_KEYS = ("h100", "h200", "b200", "b300", "gb200", "gb300")     # the chips of the training table; each is a catalog name unless the pointer's case_names says otherwise
FIGURE_TOL = 1e-9


def check_row_figures(P, models, chips):
    """The table's case figures are the ones `blis front` derives (#2776): a base row whose model or chip figures differ from what the function gives for its
    model and chip is refused, naming the row and the figure. A row whose model or chip the pointer does not name cannot be checked and is refused."""
    for k in np.where(P.origin == "base")[0]:
        if "|" not in P.group[k]:
            raise Refusal(f"row {P.id[k]!r}: group {P.group[k]!r} is not model|chip")
        model, chip = P.group[k].split("|", 1)
        if model not in models or chip not in chips:
            raise Refusal(f"row {P.id[k]!r} (source {P.source[k]!r}): its {'model ' + repr(model) if model not in models else 'chip ' + repr(chip)} "
                          f"is in the pointer's case_names under no catalog name, so its case figures cannot be checked against the catalog (#2776)")
        for name, got, want in (("m_tot", P.m_tot[k], models[model][0]), ("m_act", P.m_act[k], models[model][1]), ("c_hbm", P.c_hbm[k], chips[chip][0]),
                                ("c_bw", P.c_bw[k], chips[chip][1]), ("c_fp8", P.c_fp8[k], chips[chip][2])):
            if not abs(got - want) <= FIGURE_TOL:      # a NaN fails the test too
                raise Refusal(f"row {P.id[k]!r} (source {P.source[k]!r}): {name} is {got} in the table and the catalog gives {want} for {model if name[0] == 'm' else chip}; "
                              f"the table's figures are the function's (blis front figures), so training and use cannot diverge (#2776)")


def case_context(P, names, models, chips):
    """The case figures the stage was fitted on, by model and by chip (the artifact's `case_context`): a record, never an input of `blis front`, equal to
    the figures the function derives for every model and chip of the training data (check_row_figures held every row to them)."""
    used_models = sorted({g.split("|", 1)[0] for g in P.group[P.origin == "base"]} & set(models))
    used_chips = sorted({g.split("|", 1)[1] for g in P.group[P.origin == "base"]} & set(chips))
    out_models = {k: dict(m_tot=models[k][0], m_act=models[k][1], names=sorted(names["models"][k])) for k in used_models}
    out_chips = {k: dict(c_hbm=chips[k][0], c_bw=chips[k][1], c_fp8=chips[k][2], **({"names": sorted(names["chips"][k])} if k in (names.get("chips") or {}) else {}))
                 for k in used_chips}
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


# ------------------------------------------------------------------ certification (protocol 62)
ALPHA = 0.10
MIN_PAIRS = 30


def eligible(M, cfg, conc, eps):
    """bool (n, n), True at [i, j] when i is measured above j by more than eps on every objective, the configurations differ and the concurrency is the same."""
    D = M[:, None, :] - M[None, :, :]
    dom = (D > eps).all(axis=2)
    cfg = np.asarray(cfg, dtype=object)
    conc = np.asarray(conc, float)
    return dom & (cfg[:, None] != cfg[None, :]) & (conc[:, None] == conc[None, :])


def separating(P, M):
    """(n, n): max over objectives of |d_i - d_j|, d = prediction - measurement; NaN where a point has no prediction."""
    E = np.asarray(P, float) - np.asarray(M, float)
    return np.abs(E[:, None, :] - E[None, :, :]).max(axis=2)


def margins(P, eps):
    """(n, n) ordered margin of the pair (i, j) from the predictions: min_k(D_k - eps) when i is predicted to dominate j, else max_k(eps - D_k)."""
    P = np.asarray(P, float)
    D = P[:, None, :] - P[None, :, :]
    return np.where((D > eps).all(axis=2), (D - eps).min(axis=2), (eps - D).max(axis=2))


def training_errors(P, M, cfg, conc, eps):
    """The separating errors of the eligible pairs of one case in which both points have a prediction and a measurement."""
    s = separating(P, M)
    return s[eligible(M, cfg, conc, eps) & np.isfinite(s)]


def bound_of(values, alpha, min_pairs):
    """The (1 - alpha) quantile, the smallest order statistic at or above it; None below min_pairs values."""
    v = np.asarray(values, float)
    return None if len(v) < min_pairs else float(np.quantile(v, 1 - alpha, method="higher"))


def certify_outcomes(P, M, cfg, conc, bound, eps):
    """For one case: the eligible pairs, how many are certified (both points answered, min of the two margins above the bound, strictly) and how many
    of those have the measured relation as the predicted one."""
    el = np.triu(eligible(M, cfg, conc, eps) | eligible(M, cfg, conc, eps).T, 1)
    P = np.asarray(P, float)
    ans = np.isfinite(P).all(axis=1)
    Dp, Dm = P[:, None, :] - P[None, :, :], M[:, None, :] - M[None, :, :]
    lab = np.where((Dm > eps).all(axis=2), 1, np.where((Dm < -eps).all(axis=2), -1, 0))
    with np.errstate(invalid="ignore"):
        pred = np.where((Dp > eps).all(axis=2), 1, np.where((Dp < -eps).all(axis=2), -1, 0))
        mu = margins(P, eps)
        cert = (ans[:, None] & ans[None, :]) & (np.minimum(mu, mu.T) > bound) if bound is not None else np.zeros_like(el)
    correct = (pred == lab) & (lab != 0)
    return dict(eligible=int(el.sum()), certified=int((el & cert).sum()), certified_correct=int((el & cert & correct).sum()))


def front_arrays(P, idx, front):
    """The predictions, measurements, configurations and concurrencies of the points idx on the front's objectives."""
    ks = list(FRONTS[front])
    sim = np.where(P.ok[idx][:, None], P.S[idx][:, ks], np.nan)
    return sim, P.V[idx][:, ks], [str(P.key(k)) for k in idx], P.lconc[idx]


def cases_of(P, mask):
    by = collections.OrderedDict()
    for k in np.where(mask & ~P.ext)[0]:
        by.setdefault(P.case[k], []).append(k)
    return by


def certification_bounds(P, include, alpha, min_pairs, eps):
    """The certification of an artifact (DEC-2: the fit-role points `include` marks, and nothing else): per front, the bound and the
    pairs behind it. A point that does not state the front's objectives as the stage defines them is not in the front's sample (#2773)."""
    out = {}
    fit_points = include & (P.role == "fit")        # the bound is estimated from the fit-role pairs of a case, as a model is: a quantile of a sample is a fit
    for f in FRONTS:
        errs = []
        ks = list(FRONTS[f])
        for idx in cases_of(P, fit_points).values():
            idx = np.array([k for k in idx if P.adm[k, ks].all()])
            if len(idx) < 2:
                continue
            sim, meas, cfg, conc = front_arrays(P, idx, f)
            errs.append(training_errors(sim, meas, cfg, conc, eps))
        errs = np.concatenate(errs) if errs else np.zeros(0)
        out[f] = dict(bound=bound_of(errs, alpha, min_pairs), pairs=int(len(errs)))
    return dict(alpha=alpha, min_pairs=min_pairs, fronts=out)


class CertTally:
    def __init__(self):
        self.t = {f: collections.Counter() for f in FRONTS}

    def add(self, front, o):
        for k, v in o.items():
            self.t[front][k] += v

    def report(self):
        return {f: dict(eligible_pairs=c["eligible"], certified=c["certified"], certified_correct=c["certified_correct"],
                        share_certified=(c["certified"] / c["eligible"]) if c["eligible"] else None,
                        accuracy_certified=(c["certified_correct"] / c["certified"]) if c["certified"] else None) for f, c in self.t.items()}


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
        models, fallbacks, _, _ = fit_all(pairs, inc, hp)
        cases = case_index(P, np.where(graded)[0] if base_only else np.where(include & graded)[0])
        fold_cert = certification_bounds(P, inc, a.alpha, a.min_pairs, math.log(1 + eps))
        for f in FRONTS:
            for idx in cases.values():
                sim, meas, cfg, conc = front_arrays(P, idx, f)
                cert.add(f, certify_outcomes(sim, meas, cfg, conc, fold_cert["fronts"][f]["bound"], math.log(1 + eps)))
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


def write_artifact(out, models, fallbacks, digest, role_counts, eps, commit, chosen, grades, certification, context=None, support=None):
    """Write the models and artifact.json. DEC-5: an artifact is written only with the held-out grades of every front."""
    if not grades or "decision_stage" not in grades or any(grades["decision_stage"].get(f, {}).get("front_f1") is None for f in FRONTS):
        raise Refusal("DEC-5: no held-out grade for every front, so no artifact is written")
    os.makedirs(out, exist_ok=True)
    for f in FRONTS:
        models[f].save_model(os.path.join(out, f"model-{f}.json"))
        fallbacks[f].save_model(os.path.join(out, f"fallback-{f}.json"))
    art = dict(kind="DecisionArtifact", schema_version=3, epsilon=eps, training_data_hash=digest, role_counts=role_counts,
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
    blis = a.blis or os.environ.get("BLIS_FRONTFIT_BLIS")
    registry = load_registry(blis, a.registry)
    stage = stage_descriptors(registry)
    sets = {OPERATOR_SET: stage}
    rows, op_rec = read_operator(a, blis) if a.measured else ([], None)
    base_rec, base_sets = None, {}
    if a.base:
        brows, base_rec, base_sets = read_base(a.base, Ledger(a.ledger), registry)
        sets.update(base_sets)
        rows = brows + rows
    if not rows:
        raise Refusal("there is nothing to fit: give --measured, or --base alone to write the shipped stage")
    P = Points(rows, sets, stage)
    check_case_descriptors(P, sets)
    figures = None
    if a.base:
        names = base_rec["pointer"].get("case_names")
        if not names:
            raise Refusal(f"{a.base}: the pointer states no case_names, so the table's case figures cannot be checked against the catalog (#2776)")
        figures = derived_figures(blis, names)
        check_row_figures(P, *figures)
    pairs = Pairs(P, eps)
    left_out = excluded_points(P)
    include = ~left_out
    dropped = int(left_out.sum())
    all_rows = pairs.rows(include, "fallback", ("fit", "select", "validate"))
    used = sorted(set(pairs.ia[all_rows].tolist()) | set(pairs.ib[all_rows].tolist()))
    role_check(P, used)
    units = {}
    for k in used:
        units[P.unit[k] or "rec:" + P.id[k]] = P.role[k]
    counts = collections.Counter(units.values())
    if a.measured and not any(P.origin[k] == "operator" for k in used):
        raise Refusal("none of the operator's points forms a pair with another of its role: a case needs at least two points of one role")
    hp, selection = select_job(pairs, include)            # the select job: forms chosen on select pairs only
    grades, cv = cross_validate(P, pairs, include, a, hp, eps)     # DEC-5: graded before anything is written
    models, fallbacks, digest, training = fit_all(pairs, include, hp)
    error = error_job(pairs, include, models, fallbacks)           # the error job: validate pairs only
    certification = certification_bounds(P, include, a.alpha, a.min_pairs, math.log(1 + eps))
    import xgboost
    chosen = dict(learner=LEARNER, hyper_parameters_simulator_model={f: HPS[hp[("model", f)]] for f in FRONTS},
                  hyper_parameters_fallback={f: HPS[hp[("fallback", f)]] for f in FRONTS}, training=training, selection=selection, error=error,
                  objectives=dict(stage=stage, rows_by_objective_set=_rows_by_set(P)),
                  ledger=dict(units_by_role=dict(counts), rows_left_out=dropped,
                              rows_left_out_by_reason=(base_rec or {}).get("left_out_by_reason", {}),
                              rule="every row names a ledger unit, or it is refused; a fit reads the units of role fit, and a pair joins two points of one role; "
                                   "the select job reads role select and the error job role validate"),
                  sources=dict(operator=op_rec, base=base_rec and dict(pointer=base_rec["pointer"], table_sha256=base_rec["table_sha256"], rows=base_rec["rows"])),
                  cross_validation=cv,
                  writer=dict(tool="frontfit", version=WRITER_VERSION, xgboost=xgboost.__version__, numpy=np.__version__))
    context = case_context(P, base_rec["pointer"]["case_names"], *figures) if figures else None
    fit_rows = pairs.rows(include, "fallback")              # the support is that of the points that trained a model: the fit-role pairs
    fit_used = set(pairs.ia[fit_rows].tolist()) | set(pairs.ib[fit_rows].tolist())
    art = write_artifact(a.out, models, fallbacks, digest, dict(fit=counts.get("fit", 0), select=counts.get("select", 0),
                         validate=counts.get("validate", 0)), eps, commit, chosen, grades, certification, context,
                         training_support(P, np.isin(np.arange(P.n), sorted(fit_used))))
    return art


def _rows_by_set(P):
    """How many points of each source state each objective set, and which of the stage's objectives each set matches (what a training value means)."""
    out = collections.OrderedDict()
    for k in range(P.n):
        key = f"{P.source[k] or ('external' if P.ext[k] else 'decision')}|{P.oset[k]}"
        e = out.setdefault(key, dict(points=0, admitted_objectives=[o for o, ok in zip(OBJECTIVES, P.adm[k]) if ok]))
        e["points"] += 1
    return dict(out)


def parser():
    ap = argparse.ArgumentParser(prog="blis front fit", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--measured", help="directory of the measured Result documents")
    ap.add_argument("--simulated", help="directory of the simulator's Result or refusal documents, matched by name")
    ap.add_argument("--roles", help="JSON file marking each point's role: fit, select or validate")
    ap.add_argument("--blis", help="a blis binary: it derives each point's case figures (`blis front figures`) and states the metric registry (`blis metrics --json`); "
                    "`blis front fit` gives its own (default: $BLIS_FRONTFIT_BLIS)")
    ap.add_argument("--registry", help="the output of `blis metrics --json`, instead of running --blis for it")
    ap.add_argument("--base", help="pointer to the shipped training data's points table (with no --measured: fit the shipped stage from it alone)")
    ap.add_argument("--ledger", default=DEFAULT_LEDGER, help="the catalog/ledger directory every base row is checked against (default: this checkout's)")
    ap.add_argument("--out", help="directory to write the artifact into")
    ap.add_argument("--add-training-support", metavar="DIR", help="add the training support to the artifact in DIR from the training data named by --base, and change nothing else")
    ap.add_argument("--replaces", default=None, help="the artifact this one would replace, graded beside it (default: the shipped one; none)")
    ap.add_argument("--cv-by", choices=("group", "case"), default="group", help="hold out whole model-chip groups (default) or whole cases")
    ap.add_argument("--folds", type=int, default=0, help="number of hold-out parts; 0 holds out one unit at a time")
    ap.add_argument("--alpha", type=float, default=ALPHA, help="certification level: a pair is certified when its margin exceeds the 1 - alpha quantile of the separating error of the training pairs")
    ap.add_argument("--min-pairs", type=int, default=MIN_PAIRS, help="fewest training pairs a front's bound may rest on; below it the front certifies nothing")
    ap.add_argument("--epsilon", type=float, default=EPSILON, help="dominance tolerance of the labels; blis front must use the same")
    ap.add_argument("--writer-commit", help="the commit to record (40 hex digits); default: the git commit of this tool")
    return ap


def add_training_support(a):
    """Give an artifact written without a training support the support of its own training data, and change nothing else: the models, the
    certification and every other field are left as they are. The rows that trained it are the fit-role rows of the table that form a pair."""
    if not a.base:
        raise Refusal("--add-training-support reads the training data the artifact was fitted on: give --base")
    path = os.path.join(a.add_training_support, "artifact.json")
    art = json.load(open(path))
    if "training_support" in art:
        raise Refusal(f"{path}: the artifact already records its training support")
    registry = load_registry(a.blis or os.environ.get("BLIS_FRONTFIT_BLIS"), a.registry)
    stage = stage_descriptors(registry)
    rows, rec, sets = read_base(a.base, Ledger(a.ledger), registry)
    P = Points(rows, sets, stage)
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
    a = parser().parse_args(argv)
    if a.add_training_support:
        art = add_training_support(a)
        print(f"wrote {a.add_training_support}/artifact.json: training support {json.dumps(art['training_support'])}")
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
