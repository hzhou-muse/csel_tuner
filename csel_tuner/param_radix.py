import itertools
import sys
import warnings

import numpy as np

from . import sched_model
from .algo_params import (K, M, TOL, calibrate_rows, cell_table, fit_grid, rule_args, score_rule, size_str)

# F1: the radix k of the recursive-exchange, brucks and knomial gather/scatter algorithms, in one
# of four forms per node scope (`form`, docs/param_maps.md):
#   const  k = K
#   two    k = Ks below m0, Kl from m0 on
#   count  k = argmin over the candidates of R + a msgs + (m / B) (vol + g red)   (schedule counts)
#   topo   k = argmin of the topology model: per phase a latency (1 across nodes, a_loc within),
#          mm per message, the busiest node's cross-node bytes over Bnet and the sent bytes over
#          Bloc = r Bnet; plus g (reduction) and h (malloc'ed bytes) per byte   (needs ppn)
# K = 0 is flat (k = p); k >= p acts as k = p, written as p. single_phase_recv = spr (recexch).

# bump whenever theta() gives other values for the same constants (tests/test_param_radix.py pins them)
VERSION = 1
SCOPED = True
_K = {"recexch": "RECEXCH_KVAL", "brucks": "BRUCKS_KVAL", "tree": "TREE_KVAL"}
ALGS = {
    ("allreduce", "recexch"): {"params": [("k", _K["recexch"]), ("single_phase_recv", "RECEXCH_SINGLE_PHASE_RECV")],
                               "sched": "recexch_allreduce"},
    ("allgather", "recexch_doubling"): {"params": [("k", _K["recexch"]),
                                                   ("single_phase_recv", "RECEXCH_SINGLE_PHASE_RECV")],
                                        "sched": "recexch_allgather", "max_k": 8},
    ("allgather", "k_brucks"): {"params": [("k", _K["brucks"])], "sched": "brucks_allgather"},
    ("alltoall", "k_brucks"): {"params": [("k", _K["brucks"])], "sched": "brucks_alltoall"},
    ("igather", "tsp_tree"): {"params": [("k", _K["tree"])], "sched": "tree_gather"},
    ("iscatter", "tsp_tree"): {"params": [("k", _K["tree"])], "sched": "tree_scatter"},
    # nonblocking twins: their blocking twin's map (same schedule)
    ("iallreduce", "tsp_recexch"): {"params": [("k", _K["recexch"])], "twin": ("allreduce", "recexch")},
    ("iallreduce", "tsp_recexch_single_buffer"): {"params": [("k", _K["recexch"])], "twin": ("allreduce", "recexch")},
    ("iallreduce", "tsp_recexch_multiple_buffer"): {"params": [("k", _K["recexch"])],
                                                    "twin": ("allreduce", "recexch")},
    ("iallgather", "tsp_recexch_doubling"): {"params": [("k", _K["recexch"])], "twin": ("allgather", "recexch_doubling")},
    ("iallgatherv", "tsp_recexch_doubling"): {"params": [("k", _K["recexch"])],
                                              "twin": ("allgather", "recexch_doubling")},
    ("iallgather", "tsp_brucks"): {"params": [("k", _K["brucks"])], "twin": ("allgather", "k_brucks")},
    ("iallgatherv", "tsp_brucks"): {"params": [("k", _K["brucks"])], "twin": ("allgather", "k_brucks")},
    ("ialltoall", "tsp_brucks"): {"params": [("k", _K["brucks"]), ("buffer_per_phase", "BRUCKS_BUFFER_PER_NBR")],
                                  "twin": ("alltoall", "k_brucks")},
}
FORMS = {"const": ["K"], "two": ["Ks", "Kl", "m0"], "count": ["a", "B", "g"],
         "topo": ["a_loc", "Bnet", "r", "g", "w", "h", "mm"]}
CONSTS = {"form", "spr"} | {n for names in FORMS.values() for n in names}
# the k candidates of the argmin forms and the fit: below p, then p (flat)
KGRID = [2, 3, 4, 5, 6, 8, 16, 32]
# one site's calibration per algorithm and node scope (host buffers): a start, and the synthetic
# tests' truth; calibrate on yours (docs/param_maps.md)
DEFAULTS = {
    ("allreduce", "recexch", "single"): dict(form="const", K=2, spr=1),
    ("allreduce", "recexch", "multi"): dict(form="topo", a_loc=0.5, Bnet=1 * M, r=16, g=1, w=1, h=2, mm=0.3, spr=1),
    ("allgather", "recexch_doubling", "single"): dict(form="two", Ks=2, Kl=0, m0=2 * K, spr=1),
    ("allgather", "recexch_doubling", "multi"): dict(form="two", Ks=2, Kl=0, m0=2 * K, spr=1),
    ("allgather", "k_brucks", "single"): dict(form="two", Ks=5, Kl=0, m0=2 * K),
    ("allgather", "k_brucks", "multi"): dict(form="two", Ks=3, Kl=16, m0=32),
    ("alltoall", "k_brucks", "single"): dict(form="count", a=1, B=1 * K, g=0),
    ("alltoall", "k_brucks", "multi"): dict(form="count", a=0.125, B=256 * K, g=0),
    ("igather", "tsp_tree", "single"): dict(form="const", K=16),
    ("igather", "tsp_tree", "multi"): dict(form="count", a=2, B=256, g=0),
    ("iscatter", "tsp_tree", "single"): dict(form="const", K=16),
    ("iscatter", "tsp_tree", "multi"): dict(form="two", Ks=16, Kl=32, m0=2 * K),
}
POW4 = [1 << i for i in range(2, 27, 2)]
GRID = {"const": {"K": KGRID + [0]},
        "two": {"Ks": KGRID + [0], "Kl": KGRID + [0], "m0": [8 * 4 ** i for i in range(1, 13)]},
        "count": {"a": [0, 0.0625, 0.125, 0.25, 0.5, 1, 2], "B": POW4, "g": [0, 0.5, 1, 2]},
        "topo": {"a_loc": [0.1, 0.5], "Bnet": [1 << i for i in range(4, 24, 2)], "r": [1, 16], "g": [0, 1],
                 "w": [0, 1], "h": [0, 2], "mm": [0, 0.1, 0.3]}}


def source(op, alg):
    if (op, alg) not in ALGS:
        raise ValueError("radix rule: not for %s %s (%s)" % (op, alg, ", ".join("%s %s" % k for k in ALGS)))
    return ALGS[(op, alg)].get("twin", (op, alg))


def spec(op, alg):
    return ALGS[source(op, alg)]


def params(op, alg):
    source(op, alg)
    return ALGS[(op, alg)]["params"]


def family(op, alg):
    return source(op, alg)


def has_spr(op, alg):
    return any(n == "single_phase_recv" for n, _ in spec(op, alg)["params"])


def consts_for(op, alg, scope, **fixed):
    src = source(op, alg)
    base = DEFAULTS[src + (scope,)]
    if "form" in fixed and fixed["form"] not in FORMS:
        raise ValueError("radix rule: form %r (one of %s)" % (fixed["form"], ", ".join(FORMS)))
    if "form" in fixed and fixed["form"] != base["form"]:
        base = dict({"form": fixed["form"]}, **{k: v for k, v in base.items() if k == "spr"})
        base.update({k: GRID[fixed["form"]][k][0] for k in FORMS[fixed["form"]]})
    return dict(base, **fixed)


def kmax_ok(sp, k, p):
    # allgather recexch k > 8 asserts unless p is a power of k (R4); flat (k = p) is fine
    mk = sp.get("max_k")
    if not mk or k <= mk or k >= p:
        return True
    q = 1
    while q < p:
        q *= k
    return q == p


def validate(op, alg, c):
    sp = spec(op, alg)
    form = c.get("form")
    if form not in FORMS:
        raise ValueError("radix rule: form %r (one of %s)" % (form, ", ".join(FORMS)))
    want = set(FORMS[form]) | {"form"} | ({"spr"} if "single_phase_recv" in [n for n, _ in sp["params"]] else set())
    if set(c) != want:
        raise ValueError("radix rule, form %s: constants %s expected, got %s"
                         % (form, ", ".join(sorted(want)), ", ".join(sorted(c))))
    for name in ("K", "Ks", "Kl"):
        if name in c and (not isinstance(c[name], int) or c[name] == 1 or c[name] < 0):
            raise ValueError("radix rule: %s = %r (0 = flat, else >= 2)" % (name, c[name]))
        if name in c and sp.get("max_k") and c[name] > sp["max_k"]:
            raise ValueError("radix rule: %s = %d above %d for %s %s (MPICH asserts unless p is a power of k, R4)"
                             % (name, c[name], sp["max_k"], *source(op, alg)))
    if form == "topo" and sp.get("sched") not in sched_model.SCHED:
        raise ValueError("radix rule: no schedule replay for %s %s" % source(op, alg))
    if "spr" in c and c["spr"] not in (0, 1):
        raise ValueError("radix rule: spr in 0, 1")


def needs_ppn(c):
    return c.get("form") == "topo"


def kcands(sp, p):
    return [k for k in KGRID if k < p and kmax_ok(sp, k, p)] + [p]


def model_k(c, sp, p, m, ppn):
    # the argmin form at one (p, ppn) for an array of m
    m = np.asarray(m, float)
    if p <= 2:
        return np.full(m.shape, 2)
    ks = kcands(sp, p)
    T = np.empty((len(ks), len(m)))
    for i, k in enumerate(ks):
        if c["form"] == "count":
            R, msgs, vol, red = sched_model.counts(sp["sched"], p, k)
            T[i] = R + c["a"] * msgs + (m / c["B"]) * (vol + c["g"] * red)
        else:
            T[i] = topo_time(c, sp["sched"], p, k, int(ppn), m)
    # ties go to the smaller k; a relative tolerance keeps float noise from flipping them
    best = T.min(axis=0)
    first = np.argmax(T <= best * (1 + 1e-9) + 1e-300, axis=0)
    return np.array(ks)[first]


def topo_terms(sched, p, k, ppn):
    ph, red = sched_model.features(sched, p, k, ppn)
    n_cross = sum(1 for x in ph if x[0])
    return (n_cross, len(ph) - n_cross, sum(x[4] for x in ph), sum(x[1] for x in ph), sum(x[2] for x in ph),
            sum(x[3] for x in ph), red)


def topo_time(c, sched, p, k, ppn, m):
    n_cross, n_loc, nm, xn, xm, xr, red = topo_terms(sched, p, k, ppn)
    bloc = c["Bnet"] * c["r"]
    w = c["w"]
    agg = w * min(ppn, p) + (1 - w)
    alloc = sched_model.alloc_units(sched, p, k, m, c.get("spr", 0))
    return (n_cross + c["a_loc"] * n_loc + c["mm"] * nm + m * xn / c["Bnet"] + m * (w * xm + (1 - w) * xr) / bloc
            + c["g"] * m * red * agg / bloc + c["h"] * m * alloc * agg / bloc)


def kvalue(c, sp, p, m, ppn):
    form = c["form"]
    if form == "topo" and ppn is None:
        raise ValueError("radix rule, form topo: theta needs ppn")
    p, m = np.broadcast_arrays(np.asarray(p, float), np.asarray(m, float))
    ppn = np.broadcast_to(np.asarray(p if ppn is None else ppn, float), p.shape)
    if form == "const":
        k = np.full(p.shape, float(c["K"]))
    elif form == "two":
        k = np.where(m < c["m0"], float(c["Ks"]), float(c["Kl"]))
    else:
        k = np.empty(p.shape)
        for pv, qv in set(zip(p.ravel().tolist(), ppn.ravel().tolist())):
            sel = (p == pv) & (ppn == qv)
            k[sel] = model_k(c, sp, int(pv), m[sel], int(qv))
    k = np.where((k == 0) | (k >= p), p, k)
    return np.where(p <= 2, 2, k).astype(np.int64)


def theta(c, op, alg, p, m, ppn=None):
    k = kvalue(c, spec(op, alg), p, m, ppn)
    out = {"k": k}
    names = [n for n, _ in params(op, alg)]
    if "single_phase_recv" in names:
        out["single_phase_recv"] = np.zeros_like(k) + int(c.get("spr", 0))
    if "buffer_per_phase" in names:
        out["buffer_per_phase"] = np.zeros_like(k)
    return out


def kstr(k):
    return "p" if k == 0 else str(k)


def describe(c, op=None, alg=None):
    form = c["form"]
    spr = f"; single_phase_recv={c['spr']}" if "spr" in c else ""
    if form == "const":
        return f"k = {kstr(c['K'])}{spr}"
    if form == "two":
        return f"k = {kstr(c['Ks'])} below {size_str(c['m0'])}, else {kstr(c['Kl'])}{spr}"
    if form == "count":
        return f"k = argmin_k R + {c['a']:g} msgs + m/{size_str(c['B'])} (vol + {c['g']:g} red){spr}"
    return ("k = argmin_k topology model (a_loc=%g, Bnet=%s, r=%g, g=%g, w=%g, h=%g, mm=%g)%s"
            % (c["a_loc"], size_str(c["Bnet"]), c["r"], c["g"], c["w"], c["h"], c["mm"], spr))


def check(c, cvar_values, device):
    return None


# ---- calibration ------------------------------------------------------------------------------

def add_args(g):
    rule_args(g)


def candidates(op, alg, p, m):
    sp = spec(op, alg)
    out = []
    for k in kcands(sp, p):
        if has_spr(op, alg):
            out += [{"k": k, "single_phase_recv": 0}, {"k": k, "single_phase_recv": 1}]
        else:
            out.append({"k": k})
    if {"k": 2} not in out and not has_spr(op, alg):
        out.insert(0, {"k": 2})
    return out


def calibrate(ctx, op, alg, scope, fixed, args):
    return calibrate_rows(ctx, op, alg, scope, args, candidates)


def canon(th, p, m):
    k = int(th.get("k", 2))
    out = [("k", "p" if k >= p or p <= 2 else k)]
    if "single_phase_recv" in th:
        out.append(("single_phase_recv", int(th["single_phase_recv"])))
    return tuple(out)


def show(key, cell):
    d = dict(key)
    return f"k={d['k']}" + (f" spr={d['single_phase_recv']}" if "single_phase_recv" in d else "")


def table(measurements):
    return cell_table(measurements, canon)


def default_keys(op, alg, tab):
    c = dict({"form": "const", "K": 2}, **({"spr": 0} if has_spr(op, alg) else {}))
    return keys_of(c, op, alg, tab, list(range(len(tab))))


def keys_of(c, op, alg, tab, idx):
    th = theta(c, op, alg, tab.p[idx], tab.m[idx], tab.ppn[idx])
    return [canon({k: v[j] for k, v in th.items()}, tab.p[i], tab.m[i]) for j, i in enumerate(idx)]


def fit_form(tab, op, alg, form, fixed, pct):
    sp = spec(op, alg)
    grid = dict(GRID[form])
    if form in ("const", "two") and sp.get("max_k"):
        grid = {k: [x for x in v if k == "m0" or x <= sp["max_k"]] for k, v in grid.items()}
    grid = {k: [fixed[k]] if k in fixed else v for k, v in grid.items()}
    if has_spr(op, alg):
        grid["spr"] = [fixed["spr"]] if "spr" in fixed else [0, 1]
    base = {"form": form}
    if form in ("count", "topo"):
        return fit_model(tab, op, alg, form, grid, base, pct)
    return fit_grid(tab, lambda c, idx: keys_of(c, op, alg, tab, idx), grid, pct=pct, base=base)


def fit_model(tab, op, alg, form, grid, base, pct):
    # the argmin forms, vectorized: the model time of every candidate k at every cell, per
    # constant set; then the predicted k's regret
    sp = spec(op, alg)
    cells = tab.cells
    kc = [kcands(sp, c["p"]) for c in cells]
    nk = max(len(x) for x in kc)
    # regret of (cell, candidate index, spr)
    sprs = grid.get("spr", [None])
    Rk = {s: np.full((len(cells), nk), np.nan) for s in sprs}
    for i, c in enumerate(cells):
        for j, k in enumerate(kc[i]):
            for s in sprs:
                th = {"k": k} if s is None else {"k": k, "single_phase_recv": s}
                Rk[s][i, j] = tab.regret(i, canon(th, c["p"], c["m"]))
    m = tab.m
    names = [n for n in grid if n != "spr"]
    best = None
    if form == "count":
        terms = np.full((4, len(cells), nk), np.nan)
        for i, c in enumerate(cells):
            for j, k in enumerate(kc[i]):
                terms[:, i, j] = sched_model.counts(sp["sched"], c["p"], k)
    else:
        terms = np.full((7, len(cells), nk), np.nan)
        for i, c in enumerate(cells):
            for j, k in enumerate(kc[i]):
                terms[:, i, j] = topo_terms(sp["sched"], c["p"], k, c["ppn"])
    small_p = np.array([c["p"] <= 2 for c in cells])
    alloc_of = {}
    for s in sprs:
        a = np.zeros((len(cells), nk))
        if form == "topo":
            for i, cl in enumerate(cells):
                for j, k in enumerate(kc[i]):
                    a[i, j] = sched_model.alloc_units(sp["sched"], cl["p"], k, np.float64(cl["m"]), s or 0)
        alloc_of[s] = a
    for vals in itertools.product(*(grid[n] for n in names)):
        c = dict(base, **dict(zip(names, vals)))
        for s in sprs:
            if form == "count":
                R, msgs, vol, red = terms
                T = R + c["a"] * msgs + (m[:, None] / c["B"]) * (vol + c["g"] * red)
            else:
                n_cross, n_loc, nm, xn, xm, xr, red = terms
                bloc = c["Bnet"] * c["r"]
                agg = (c["w"] * np.minimum(tab.ppn, tab.p) + (1 - c["w"]))[:, None]
                alloc = alloc_of[s]
                mm = m[:, None]
                T = (n_cross + c["a_loc"] * n_loc + c["mm"] * nm + mm * xn / c["Bnet"]
                     + mm * (c["w"] * xm + (1 - c["w"]) * xr) / bloc + c["g"] * mm * red * agg / bloc
                     + c["h"] * mm * alloc * agg / bloc)
            T = np.where(np.isnan(T), np.inf, T)
            tmin = T.min(axis=1, keepdims=True)
            j = np.argmax(T <= tmin * (1 + 1e-9) + 1e-300, axis=1)
            j = np.where(small_p, 0, j)
            r = Rk[s][np.arange(len(cells)), j]
            ok = ~np.isnan(r)
            if not ok.any() or (~ok).sum() > 0.05 * len(r):
                continue
            sc = (round(float(np.percentile(r[ok], pct)), 3), float(np.mean(np.log(r[ok]))))
            if best is None or sc < best[0]:
                cc = dict(c, spr=s) if s is not None else c
                best = (sc, cc, r[ok])
    return best


def fit(op, alg, scope, measurements, fixed, args):
    pct = getattr(args, "pct", 98)
    sp = spec(op, alg)
    if source(op, alg) != (op, alg):
        raise ValueError("%s %s takes the map of %s %s: calibrate that one" % ((op, alg) + source(op, alg)))
    tab = table(measurements)
    if not len(tab):
        raise ValueError("no cells with two or more k measured")
    forms = [fixed["form"]] if "form" in fixed else [f for f in FORMS if f != "topo" or sp.get("sched")]
    res = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for form in forms:
            res[form] = fit_form(tab, op, alg, form, {k: v for k, v in fixed.items() if k != "form"}, pct)
    have = [f for f in forms if res.get(f)]
    if not have:
        raise ValueError("no constants fit: the rule's k were not measured at enough cells")
    top = min(res[f][0][0] for f in have)
    form = next(f for f in have if res[f][0][0] <= top * (1 + TOL))
    consts = res[form][1]
    rep, lines = score_rule(sys.modules[__name__], op, alg, scope, measurements, consts, pct,
                            {"form": form, "forms": {f: res[f][0][0] for f in have}})
    return consts, rep, lines
