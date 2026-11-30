import sys

import numpy as np

from .algo_params import (M, TOL, calibrate_rows, cell_table, fit_grid, rule_args, score_rule, size_str)

# F4: ibcast scatterv + allgatherv (recursive exchange): a knomial scatter with radix SK, then a
# recexch allgatherv with radix AKs below m0 and AKl from m0 on (the const form: AKs = AKl).
# 0 = flat (k = p). The composition with the radix rule's allgather (allgatherv_k from the
# allgather map at m/p) did not beat constants; it is not offered.

# bump whenever theta() gives other values for the same constants (tests/test_param_scatterv_allgatherv.py)
VERSION = 1
SCOPED = True
_P = [("scatterv_k", "SCATTERV_KVAL"), ("allgatherv_k", "ALLGATHERV_RECEXCH_KVAL")]
ALGS = {("ibcast", "tsp_scatterv_allgatherv"): {"params": _P},
        # the same function and CVARs (an alias)
        ("ibcast", "tsp_scatterv_recexch_allgatherv"): {"params": _P,
                                                        "twin": ("ibcast", "tsp_scatterv_allgatherv")}}
NAMES = ["SK", "AKs", "AKl", "m0"]
CONSTS = set(NAMES)
# one site's calibration per node scope (host buffers): a start, and the synthetic tests' truth
DEFAULTS = {"single": dict(SK=8, AKs=3, AKl=16, m0=2 * M), "multi": dict(SK=8, AKs=3, AKl=3, m0=0)}
KS = [2, 3, 4, 8, 16, 0]
GRID = {"const": {"SK": [2, 3, 4, 8, 0], "AKs": KS},
        "two": {"SK": [2, 3, 4, 8, 0], "AKs": KS, "AKl": KS, "m0": [8 * 4 ** i for i in range(1, 13)]}}


def source(op, alg):
    if (op, alg) not in ALGS:
        raise ValueError("scatterv_allgatherv rule: not for %s %s" % (op, alg))
    return ALGS[(op, alg)].get("twin", (op, alg))


def params(op, alg):
    source(op, alg)
    return ALGS[(op, alg)]["params"]


def family(op, alg):
    return source(op, alg)


def consts_for(op, alg, scope, **fixed):
    source(op, alg)
    return dict(DEFAULTS[scope], **fixed)


def validate(op, alg, c):
    source(op, alg)
    if set(c) != set(NAMES):
        raise ValueError("scatterv_allgatherv rule: constants %s expected, got %s" % (", ".join(NAMES), ", ".join(sorted(c))))
    for n in ("SK", "AKs", "AKl"):
        # scatterv_k < 2 asserts (knomial); allgatherv_k <= 1 never ends building the schedule
        if not isinstance(c[n], int) or c[n] == 1 or c[n] < 0:
            raise ValueError("scatterv_allgatherv rule: %s = %r (0 = flat, else >= 2)" % (n, c[n]))


def theta(c, op, alg, p, m, ppn=None):
    p, m = np.broadcast_arrays(np.asarray(p, float), np.asarray(m, float))

    def k(v):
        v = np.asarray(v, float)
        return np.where((v == 0) | (v >= p), p, v).astype(np.int64)
    return {"scatterv_k": k(np.full(p.shape, float(c["SK"]))),
            "allgatherv_k": k(np.where(m < c["m0"], float(c["AKs"]), float(c["AKl"])))}


def kstr(k):
    return "p" if k == 0 else str(k)


def describe(c, op=None, alg=None):
    ag = (f"allgatherv_k = {kstr(c['AKs'])}" if c["AKs"] == c["AKl"] or c["m0"] <= 0 else
          f"allgatherv_k = {kstr(c['AKs'])} below {size_str(c['m0'])}, else {kstr(c['AKl'])}")
    return f"scatterv_k = {kstr(c['SK'])}; {ag}"


def check(c, cvar_values, device):
    return None


# ---- calibration ------------------------------------------------------------------------------

def add_args(g):
    rule_args(g)


def candidates(op, alg, p, m):
    sks = [k for k in (2, 3, 4, 8) if k < p] + [p]
    aks = [k for k in (2, 3, 4, 5, 6, 8, 16, 32) if k < p] + [p]
    out = [{"scatterv_k": 2, "allgatherv_k": 2}]
    for sk in sks:
        for ak in aks:
            th = {"scatterv_k": sk, "allgatherv_k": ak}
            if th not in out:
                out.append(th)
    return out


def calibrate(ctx, op, alg, scope, fixed, args):
    return calibrate_rows(ctx, op, alg, scope, args, candidates)


def canon(th, p, m):
    def k(v):
        v = int(v)
        return "p" if v >= p or p <= 2 else v
    return (("scatterv_k", k(th.get("scatterv_k", 2))), ("allgatherv_k", k(th.get("allgatherv_k", 2))))


def show(key, cell):
    d = dict(key)
    return f"sk={d['scatterv_k']} ak={d['allgatherv_k']}"


def table(measurements):
    return cell_table(measurements, canon)


def default_keys(op, alg, tab):
    return keys_of(dict(SK=2, AKs=2, AKl=2, m0=0), op, alg, tab, list(range(len(tab))))


def keys_of(c, op, alg, tab, idx):
    th = theta(c, op, alg, tab.p[idx], tab.m[idx])
    return [canon({k: v[j] for k, v in th.items()}, tab.p[i], tab.m[i]) for j, i in enumerate(idx)]


def fit(op, alg, scope, measurements, fixed, args):
    pct = getattr(args, "pct", 98)
    if source(op, alg) != (op, alg):
        raise ValueError("%s %s takes the map of %s %s: calibrate that one" % ((op, alg) + source(op, alg)))
    tab = table(measurements)
    if not len(tab):
        raise ValueError("no cells with two or more (scatterv_k, allgatherv_k) measured")
    res = {}
    for form, grid in GRID.items():
        g = {k: [fixed[k]] if k in fixed else v for k, v in grid.items()}
        if form == "const":
            if "AKl" in fixed or "m0" in fixed:
                continue

            def pred(c, idx):
                return keys_of(dict(c, AKl=c["AKs"], m0=0), op, alg, tab, idx)
            b = fit_grid(tab, pred, g, pct=pct)
            res[form] = (b[0], dict(b[1], AKl=b[1]["AKs"], m0=0), b[2]) if b else None
        else:
            res[form] = fit_grid(tab, lambda c, idx: keys_of(c, op, alg, tab, idx), g, pct=pct)
    have = [f for f in GRID if res.get(f)]
    if not have:
        raise ValueError("no constants fit: the rule's k were not measured at enough cells")
    top = min(res[f][0][0] for f in have)
    form = next(f for f in have if res[f][0][0] <= top * (1 + TOL))
    consts = res[form][1]
    rep, lines = score_rule(sys.modules[__name__], op, alg, scope, measurements, consts, pct,
                            {"form": form, "forms": {f: res[f][0][0] for f in have}})
    return consts, rep, lines
