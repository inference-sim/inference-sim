"""The 28 pair features, the combined rule and the front rule, in Python and independent of the Go code: the expected values of the stage's tests are written with it,
and gen_parity.py checks it against testdata/features.json (written by the training pipeline) before it writes anything."""
import math
import numpy as np

FEATS = ["dX", "dI", "dT", "kind_a", "kind_b", "same_kind", "d_tp", "d_ep", "d_dp", "d_gpus", "d_pd", "d_spec", "d_seqs", "d_btok", "d_pdfrac", "lcr", "lcm",
         "m_tot", "m_act", "c_hbm", "c_bw", "c_fp8", "d_hbm", "d_bw", "d_fp8", "engine", "lisl", "losl"]
NAN = float("nan")


def v(x):
    return NAN if x is None else float(x)


def pair_features(a, b):
    """a, b: point dicts as in features.json (None is missing)."""
    g = lambda p, k: v(p.get(k))
    d = lambda k: g(a, k) - g(b, k)
    return [g(a, "sim_log_x") - g(b, "sim_log_x"), g(a, "sim_log_i") - g(b, "sim_log_i"), g(a, "sim_log_t") - g(b, "sim_log_t"),
            g(a, "kind"), g(b, "kind"), float(g(a, "kind") == g(b, "kind")), d("tp"), d("ep"), d("dp"), d("gpus"), d("pd"), d("spec"), d("seqs"), d("btok"), d("pdfrac"),
            d("lconc"), (g(a, "lconc") + g(b, "lconc")) / 2, g(a, "m_tot"), g(a, "m_act"), g(a, "c_hbm"), g(a, "c_bw"), g(a, "c_fp8"), d("c_hbm"), d("c_bw"), d("c_fp8"),
            g(a, "engine"), g(a, "lisl"), g(a, "losl")]


def answered(p, front):
    ks = {"XI": "xi", "XT": "xt", "IT": "it", "XIT": "xit"}[front]
    need = {"x": "x" in ks, "i": "i" in ks, "t": "t" in ks}
    ok = lambda k: math.isfinite(v(p.get("sim_log_" + k)))
    return all(ok(k) for k, n in need.items() if n)


def on_front(pi, placed):
    """Points of the source components of the graph with an edge q -> p when pi[q][p] > 1/2 (Kosaraju)."""
    n = len(pi)
    edge = lambda q, p: q != p and placed[q] and placed[p] and pi[q][p] > 0.5
    seen, order = [False] * n, []

    def visit(x):
        seen[x] = True
        for w in range(n):
            if not seen[w] and edge(x, w):
                visit(w)
        order.append(x)
    for x in range(n):
        if placed[x] and not seen[x]:
            visit(x)
    comp = [-1] * n

    def label(x, c):
        comp[x] = c
        for w in range(n):
            if comp[w] < 0 and edge(w, x):
                label(w, c)
    nc = 0
    for x in reversed(order):
        if comp[x] < 0:
            label(x, nc); nc += 1
    entered = [False] * nc
    for q in range(n):
        for p in range(n):
            if edge(q, p) and comp[q] != comp[p]:
                entered[comp[p]] = True
    return [bool(placed[x] and not entered[comp[x]]) for x in range(n)]


def combined(models, fallbacks, points, front):
    """-> (pi, answered): pi[a][b] the probability that a dominates b, the simulator model for a pair both of whose points the simulator answers on the front, else the fallback (with dX, dI, dT missing), each pair normalised."""
    n = len(points)
    ans = [answered(p, front) for p in points]
    g = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            x = np.array([pair_features(points[i], points[j])], np.float32)
            if ans[i] and ans[j]:
                g[i, j] = models[front].predict_proba(x)[0, 1]
            else:
                x[:, :3] = np.nan
                g[i, j] = fallbacks[front].predict_proba(x)[0, 1]
    return g / np.maximum(1.0, g + g.T), ans


def front_score(pi):
    q = 1.0 - pi
    np.fill_diagonal(q, 1.0)
    return q.prod(0)
