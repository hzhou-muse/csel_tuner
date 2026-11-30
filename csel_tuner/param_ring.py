import sys

import numpy as np

from .algo_params import (K, M, calibrate_rows, canon_chunk, cell_table, choose, chunk_grid, fit_grid, nearest,
                          pow2, rule_args, score_rule, size_str)

# F3: the ring chunk of ibcast and ireduce tsp_ring (a chain 0 -> 1 -> ... -> p-1 of n blocks,
# p - 2 + n rounds). chunk_size = clamp(pow2(sqrt(A m / (p-1)^P)), F, C), one block when >= m.
# P = 1 is the ring's own form (a deeper chain wants smaller blocks); P = 0 is circ_graph's.

# bump whenever theta() gives other values for the same constants (tests/test_param_ring.py pins them)
VERSION = 1
SCOPED = True
ALGS = {("ibcast", "tsp_ring"): {"params": [("chunk_size", "RING_CHUNK_SIZE")]},
        ("ireduce", "tsp_ring"): {"params": [("chunk_size", "RING_CHUNK_SIZE"),
                                             ("buffer_per_child", "TREE_BUFFER_PER_CHILD")]}}
NAMES = ["A", "F", "C", "P"]
CONSTS = set(NAMES)
# one site's calibration per algorithm and node scope (host buffers): a start, and the synthetic
# tests' truth; calibrate on yours (docs/param_maps.md)
DEFAULTS = {("ibcast", "single"): dict(A=1 * K, F=4 * K, C=64 * K, P=0),
            ("ibcast", "multi"): dict(A=64 * K, F=4 * K, C=1 * M, P=1),
            ("ireduce", "single"): dict(A=4 * K, F=4 * K, C=64 * K, P=1),
            ("ireduce", "multi"): dict(A=16 * K, F=4 * K, C=64 * K, P=1)}
FORMS = {"sqrt": 0, "sqrtp": 1}
GRID = {"sqrt": {"A": [1 << i for i in range(6, 22, 2)]}, "sqrtp": {"A": [1 << i for i in range(8, 26, 2)]},
        "F": [4 * K, 16 * K, 64 * K], "C": [64 * K, 256 * K, 1 * M, 4 * M]}


def params(op, alg):
    return ALGS[spec_key(op, alg)]["params"]


def spec_key(op, alg):
    if (op, alg) not in ALGS:
        raise ValueError("ring rule: not for %s %s (%s)" % (op, alg, ", ".join("%s %s" % k for k in ALGS)))
    return (op, alg)


def family(op, alg):
    return (op, alg)


def consts_for(op, alg, scope, **fixed):
    spec_key(op, alg)
    return dict(DEFAULTS[(op, scope)], **fixed)


def validate(op, alg, c):
    spec_key(op, alg)
    if set(c) != set(NAMES):
        raise ValueError("ring rule: constants %s expected, got %s" % (", ".join(NAMES), ", ".join(sorted(c))))
    if c["P"] not in (0, 1) or min(c["A"], c["F"], c["C"]) <= 0 or c["F"] > c["C"]:
        raise ValueError("ring rule: A, F, C > 0, F <= C and P in 0, 1 (%s)" % c)


def chunk(c, p, m):
    p, m = np.asarray(p, float), np.asarray(m, float)
    depth = np.maximum(p - 1, 1.0) ** c["P"]
    ch = np.clip(pow2(np.sqrt(float(c["A"]) * m / depth)), float(c["F"]), float(c["C"]))
    return np.where(ch >= m, 0.0, ch)


def theta(c, op, alg, p, m, ppn=None):
    ch = chunk(c, p, m).astype(np.int64)
    out = {"chunk_size": ch}
    if op == "ireduce":
        out["buffer_per_child"] = np.zeros_like(ch)
    return out


def describe(c, op=None, alg=None):
    depth = " / (p-1)" if c["P"] else ""
    return (f"chunk_size = clamp(pow2(sqrt({size_str(c['A'])} m{depth})), {size_str(c['F'])}, "
            f"{size_str(c['C'])}), one block when >= m")


def check(c, cvar_values, device):
    return None


# ---- calibration ------------------------------------------------------------------------------

def add_args(g):
    rule_args(g)


def candidates(op, alg, p, m):
    extra = {"buffer_per_child": 0} if op == "ireduce" else {}
    return [dict(chunk_size=ch, **extra) for ch in [0] + chunk_grid(m)]


def calibrate(ctx, op, alg, scope, fixed, args):
    return calibrate_rows(ctx, op, alg, scope, args, candidates)


def canon(th, p, m):
    return (("chunk_size", canon_chunk(th.get("chunk_size", 0), m)),)


def keys_of(c, op, alg, tab, idx):
    ch = chunk(c, tab.p[idx], tab.m[idx])
    return [canon({"chunk_size": x}, None, m) for x, m in zip(ch, tab.m[idx])]


def table(measurements):
    return cell_table(measurements, canon, nearest("chunk_size"))


def default_keys(op, alg, tab):
    return [canon({"chunk_size": 0}, None, c["m"]) for c in tab.cells]


def show(key, cell):
    ch = dict(key)["chunk_size"]
    return f"chunk {size_str(ch)}" if ch else "one block"


def fit(op, alg, scope, measurements, fixed, args):
    pct = getattr(args, "pct", 98)
    tab = table(measurements)
    if not len(tab):
        raise ValueError("no cells with two or more chunks measured")
    res = {}
    for form, P in FORMS.items():
        if "P" in fixed and fixed["P"] != P:
            continue
        grid = {"A": GRID[form]["A"], "F": GRID["F"], "C": GRID["C"]}
        grid = {k: [fixed[k]] if k in fixed else v for k, v in grid.items()}
        res[form] = fit_grid(tab, lambda c, idx: keys_of(c, op, alg, tab, idx), grid, pct=pct, base={"P": P})
    form = choose(res, list(FORMS))
    if form is None:
        raise ValueError("no constants fit: the rule's chunks were not measured at enough cells")
    consts = res[form][1]
    rep, lines = score_rule(sys.modules[__name__], op, alg, scope, measurements, consts, pct,
                            {"form": form, "forms": {f: r[0][0] for f, r in res.items() if r}})
    return consts, rep, lines
