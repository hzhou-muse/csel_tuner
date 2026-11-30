import warnings

import sys

import numpy as np

from .algo_params import (K, M, MISS, TOL, calibrate_rows, canon_chunk, cell_table, chunk_grid, nearest, pow2,
                          rule_args, score_rule, size_str)

# F2: trees by message size. Below m0 a (tree_type, k) for latency, from m0 on another one for
# bandwidth, the pipelined algorithms with a chunk from m0 on:
#   m <  m0: tree_type = tts, k = ks, chunk_size = Cs (the algorithm's default)
#   m >= m0: tree_type = ttl, k = kl, chunk_size = clamp(pow2(sqrt(A m)), F, C) (A = 0: Cs)
# k = 0 is flat (k = p); kary k = 1 is a chain. is_non_blocking = nb (bcast); recv_pre_posted and
# buffer_per_child stay 0 (no effect found). Topology tree types are left out (they need a
# coordinates file; MPICH crashes without one, R1).

# bump whenever theta() gives other values for the same constants (tests/test_param_tree.py pins them)
VERSION = 1
SCOPED = True
TYPES = ["kary", "knomial_1", "knomial_2"]
_TREE = [("tree_type", "TREE_TYPE"), ("k", "TREE_KVAL")]
ALGS = {
    ("bcast", "tree"): {"params": _TREE + [("is_non_blocking", "IS_NON_BLOCKING")], "chunk": False},
    ("bcast", "pipelined_tree"): {"params": _TREE + [("is_non_blocking", "IS_NON_BLOCKING"),
                                                     ("chunk_size", "TREE_PIPELINE_CHUNK_SIZE"),
                                                     ("recv_pre_posted", "RECV_PRE_POST")], "chunk": True},
    # the blocking allreduce tree does not pipeline: chunk_size 0
    ("allreduce", "tree"): {"params": _TREE + [("chunk_size", "TREE_PIPELINE_CHUNK_SIZE"),
                                               ("buffer_per_child", "TREE_BUFFER_PER_CHILD")], "chunk": False},
    ("ireduce", "tsp_tree"): {"params": _TREE + [("chunk_size", "TREE_PIPELINE_CHUNK_SIZE"),
                                                 ("buffer_per_child", "TREE_BUFFER_PER_CHILD")], "chunk": True},
    # nonblocking twins: their blocking twin's map (same schedule)
    ("ibcast", "tsp_tree"): {"params": _TREE + [("chunk_size", "TREE_PIPELINE_CHUNK_SIZE")],
                             "twin": ("bcast", "pipelined_tree")},
    ("iallreduce", "tsp_tree"): {"params": _TREE + [("chunk_size", "TREE_PIPELINE_CHUNK_SIZE"),
                                                    ("buffer_per_child", "TREE_BUFFER_PER_CHILD")],
                                 "twin": ("allreduce", "tree")},
}
NAMES = ["m0", "tts", "ks", "ttl", "kl", "A", "F", "C", "Cs", "nb"]
CONSTS = set(NAMES)
CS = {("bcast", "pipelined_tree"): 8 * K}        # MPICH's default chunk below m0; else 0


def _t(m0, tts, ks, ttl, kl, A=0, F=4 * K, C=64 * K, Cs=0, nb=1):
    return dict(m0=m0, tts=tts, ks=ks, ttl=ttl, kl=kl, A=A, F=F, C=C, Cs=Cs, nb=nb)


# one site's calibration per algorithm and node scope (host buffers): a start, and the synthetic
# tests' truth; calibrate on yours (docs/param_maps.md)
DEFAULTS = {
    ("bcast", "tree", "single"): _t(128 * K, "knomial_2", 4, "knomial_1", 0),
    ("bcast", "tree", "multi"): _t(32 * M, "knomial_2", 16, "knomial_1", 4),
    ("bcast", "pipelined_tree", "single"): _t(128 * K, "knomial_2", 4, "kary", 2, 4 * K, 4 * K, 256 * K, 8 * K),
    ("bcast", "pipelined_tree", "multi"): _t(2 * K, "knomial_2", 8, "knomial_1", 4, 16 * K, 4 * K, 256 * K, 8 * K),
    ("allreduce", "tree", "single"): _t(2 * K, "knomial_1", 2, "kary", 3),
    ("allreduce", "tree", "multi"): _t(128 * K, "knomial_2", 4, "knomial_1", 16),
    ("ireduce", "tsp_tree", "single"): _t(32, "kary", 2, "kary", 2, 1 * K, 16 * K, 64 * K),
    ("ireduce", "tsp_tree", "multi"): _t(32, "kary", 2, "kary", 2, 16 * K, 4 * K, 256 * K),
}
# the fit's grids; m0 = NEVER is one tree for every size
NEVER = 1 << 40
KS = [1, 2, 3, 4, 8, 16, 0]
M0 = [8 * 4 ** i for i in range(0, 12)] + [NEVER]
GRID_A = [256, 1 * K, 4 * K, 16 * K, 64 * K, 256 * K]
GRID_F = [4 * K, 16 * K, 64 * K]
GRID_C = [64 * K, 256 * K, 1 * M, 4 * M]
# the trees measured with chunks (the default tree, a chain, binary, 4-nomial)
CHUNK_TREES = [("kary", 1), ("kary", 2), ("knomial_1", 2), ("knomial_1", 4)]


def source(op, alg):
    if (op, alg) not in ALGS:
        raise ValueError("tree rule: not for %s %s (%s)" % (op, alg, ", ".join("%s %s" % k for k in ALGS)))
    return ALGS[(op, alg)].get("twin", (op, alg))


def params(op, alg):
    source(op, alg)
    return ALGS[(op, alg)]["params"]


def family(op, alg):
    return source(op, alg)


def consts_for(op, alg, scope, **fixed):
    src = source(op, alg)
    return dict(DEFAULTS[src + (scope,)], **fixed)


def validate(op, alg, c):
    src = source(op, alg)
    if set(c) != set(NAMES):
        raise ValueError("tree rule: constants %s expected, got %s" % (", ".join(NAMES), ", ".join(sorted(c))))
    for tt, k in ((c["tts"], c["ks"]), (c["ttl"], c["kl"])):
        if tt not in TYPES:
            raise ValueError("tree rule: tree type %r (one of %s)" % (tt, ", ".join(TYPES)))
        if not isinstance(k, int) or k < 0 or (k == 1 and tt != "kary"):
            raise ValueError("tree rule: k = %r for %s (0 = flat, 1 = chain for kary only, else >= 2)" % (k, tt))
    if c["nb"] not in (0, 1) or c["A"] < 0 or min(c["F"], c["C"]) <= 0 or c["F"] > c["C"]:
        raise ValueError("tree rule: nb in 0, 1, A >= 0, F, C > 0 and F <= C (%s)" % c)
    if c["A"] and not ALGS[src]["chunk"]:
        raise ValueError("tree rule: %s %s does not pipeline: A = 0" % src)


def kval(k, p):
    return np.where(k == 0, p, k)


def chunk(c, m):
    m = np.asarray(m, float)
    if not c["A"]:
        return np.full(m.shape, float(c["Cs"]))
    return np.clip(pow2(np.sqrt(float(c["A"]) * m)), float(c["F"]), float(c["C"]))


def theta(c, op, alg, p, m, ppn=None):
    p, m = np.broadcast_arrays(np.asarray(p, float), np.asarray(m, float))
    small = m < c["m0"]
    out = {"tree_type": np.where(small, c["tts"], c["ttl"]),
           "k": kval(np.where(small, c["ks"], c["kl"]), p).astype(np.int64)}
    names = [n for n, _ in params(op, alg)]
    if "chunk_size" in names:
        ch = np.where(small, float(c["Cs"]), chunk(c, m)) if ALGS[source(op, alg)]["chunk"] else np.zeros(m.shape)
        out["chunk_size"] = np.where(ch >= m, 0.0, ch).astype(np.int64)
    zero = np.zeros(m.shape, np.int64)
    if "is_non_blocking" in names:
        out["is_non_blocking"] = zero + int(c["nb"])
    for flag in ("recv_pre_posted", "buffer_per_child"):
        if flag in names:
            out[flag] = zero
    return out


def tree_str(tt, k):
    return f"{tt} k={'p' if k == 0 else k}"


def describe(c, op=None, alg=None):
    large = tree_str(c["ttl"], c["kl"])
    if c["A"]:
        large += f", chunk=clamp(pow2(sqrt({size_str(c['A'])} m)), {size_str(c['F'])}, {size_str(c['C'])})"
    small = tree_str(c["tts"], c["ks"]) + (f", chunk {size_str(c['Cs'])}" if c["Cs"] else "")
    nb = f"; is_non_blocking={c['nb']}" if op == "bcast" else ""
    if c["m0"] >= NEVER:
        return small + nb
    if c["m0"] <= 0:
        return large + nb
    return f"m < {size_str(c['m0'])}: {small}; else {large}{nb}"


def check(c, cvar_values, device):
    return None


# ---- calibration ------------------------------------------------------------------------------

def add_args(g):
    rule_args(g)


def tree_ks(p, tt):
    top = p - 1 if tt == "kary" else p          # kary k >= p-1 and knomial k >= p are flat
    return [k for k in KS if k and (k > 1 or tt == "kary") and k < top] + [max(top, 2 if tt != "kary" else 1)]


def candidates(op, alg, p, m):
    spec = ALGS[(op, alg)]
    names = [n for n, _ in spec["params"]]
    base = {n: 0 for n in names if n in ("recv_pre_posted", "buffer_per_child")}
    if "chunk_size" in names:
        base["chunk_size"] = CS.get((op, alg), 0)
    if "is_non_blocking" in names:
        base["is_non_blocking"] = 1
    out = []

    def add(**kw):
        th = dict(base, **kw)
        if th not in out:
            out.append(th)
    dflt = "knomial_1" if op == "allreduce" else "kary"
    add(tree_type=dflt, k=2)
    for tt in TYPES:
        for k in tree_ks(p, tt):
            add(tree_type=tt, k=k)
    if "is_non_blocking" in names and m <= 128 * K:
        add(tree_type=dflt, k=2, is_non_blocking=0)
    if spec.get("chunk"):
        for tt, k in CHUNK_TREES:
            # a k at or above p is that tree's flat one: measured as such, so a rule with it has a time
            for ch in chunk_grid(m):
                add(tree_type=tt, k=min(k, tree_ks(p, tt)[-1]), chunk_size=ch)
    return out


def calibrate(ctx, op, alg, scope, fixed, args):
    return calibrate_rows(ctx, op, alg, scope, args, candidates)


def canon(th, p, m):
    tt, k = th.get("tree_type", "kary"), int(th.get("k", 2))
    if (tt == "kary" and k >= p - 1) or (tt != "kary" and k >= p):
        k = "p"
    if p <= 2:
        tt, k = "kary", "p"
    if k == "p":
        tt = "kary" if tt == "kary" else "knomial"      # flat knomial_1 and _2 differ in child order only
    out = [("tree_type", tt), ("k", k)]
    if "is_non_blocking" in th:
        out.append(("is_non_blocking", int(th["is_non_blocking"])))
    if "chunk_size" in th:
        out.append(("chunk_size", canon_chunk(th["chunk_size"], m)))
    return tuple(out)


def show(key, cell):
    d = dict(key)
    s = f"{d['tree_type']} k={d['k']}"
    if d.get("chunk_size"):
        s += f" c={size_str(d['chunk_size'])}"
    if d.get("is_non_blocking") == 0:
        s += " nb=0"
    return s


def keys_of(c, op, alg, tab, idx):
    th = theta(c, op, alg, tab.p[idx], tab.m[idx])
    return [canon({k: v[j] for k, v in th.items()}, tab.p[i], tab.m[i]) for j, i in enumerate(idx)]


def table(measurements):
    return cell_table(measurements, canon, nearest("chunk_size"))


def default_keys(op, alg, tab):
    c = dict(consts_for(op, alg, "single"), m0=NEVER, tts="knomial_1" if op == "allreduce" else "kary", ks=2,
             nb=1, A=0)
    return keys_of(c, op, alg, tab, list(range(len(tab))))


class options:
    # the regret of each (tree part) option at every cell; nan where it was not measured
    def __init__(self, tab, consts, op, alg):
        self.consts, self.rows = consts, []
        idx = list(range(len(tab)))
        R = [tab.regrets(keys_of(c, op, alg, tab, idx)) for c in consts]
        self.R = np.array(R) if R else np.zeros((0, len(tab)))

    def best(self, mask, pct):
        if not mask.any() or not len(self.consts):
            return None
        R = self.R[:, mask]
        miss = np.isnan(R).sum(axis=1)
        ok = miss <= MISS * mask.sum()
        if not ok.any():
            return None
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p = np.nanpercentile(R, pct, axis=1)
            g = np.nanmean(np.log(R), axis=1)
        p, g = np.where(ok, np.round(p, 3), np.inf), np.where(ok, g, np.inf)
        i = int(np.lexsort((g, p))[0])
        return i


def fit_form(tab, op, alg, base, fixed, chunked, pct):
    # staged: for each m0, the best small-m tree on the cells below it and the best large-m tree
    # (with its chunk constants) on the cells from it on; then the m0 (and nb) of the best total
    src = source(op, alg)
    nbs = [fixed["nb"]] if "nb" in fixed else ([1, 0] if src[0] == "bcast" else [1])
    pairs = [(tt, k) for tt in TYPES for k in KS if k != 1 or tt == "kary"]

    def keep(c, names):
        return all(c[x] == fixed[x] for x in names if x in fixed)
    chunks = [dict(A=a, F=f, C=cc) for a in GRID_A for f in GRID_F for cc in GRID_C if f <= cc] if chunked else [{"A": 0}]
    chunks = [d for d in chunks if keep(d, ("A", "F", "C"))]
    best = None
    for nb in nbs:
        small = [dict(base, tts=tt, ks=k, ttl=tt, kl=k, m0=NEVER, nb=nb, A=0) for tt, k in pairs]
        large = [dict(base, tts=tt, ks=k, ttl=tt, kl=k, m0=0, nb=nb, **d) for tt, k in pairs for d in chunks]
        S = options(tab, [c for c in small if keep(c, ("tts", "ks"))], op, alg)
        L = options(tab, [c for c in large if keep(c, ("ttl", "kl"))], op, alg)
        for m0 in ([fixed["m0"]] if "m0" in fixed else M0):
            lo, hi = tab.m < m0, tab.m >= m0
            si = S.best(lo, pct) if lo.any() else None
            li = L.best(hi, pct) if hi.any() else None
            if (lo.any() and si is None) or (hi.any() and li is None):
                continue
            if li is None:                              # every cell below m0: one tree
                c = dict(S.consts[si], m0=NEVER)
            elif si is None:                            # every cell from m0 on
                c = dict(L.consts[li], m0=0)
            else:
                g = L.consts[li]
                c = dict(S.consts[si], m0=m0, ttl=g["ttl"], kl=g["kl"], A=g["A"], F=g["F"], C=g["C"])
            parts = [S.R[si, lo]] if si is not None else []
            parts += [L.R[li, hi]] if li is not None else []
            r = np.concatenate(parts)
            r = r[~np.isnan(r)]
            sc = (round(float(np.percentile(r, pct)), 3), float(np.mean(np.log(r))))
            if best is None or sc < best[0]:
                best = (sc, c, r)
    return best


def fit(op, alg, scope, measurements, fixed, args):
    pct = getattr(args, "pct", 98)
    src = source(op, alg)
    if src != (op, alg):
        raise ValueError(f"{op} {alg} takes the map of {src[0]} {src[1]}: calibrate that one")
    tab = table(measurements)
    if not len(tab):
        raise ValueError("no cells with two or more trees measured")
    base = consts_for(op, alg, scope, **{k: v for k, v in fixed.items() if k in ("Cs",)})
    forms = {"tree2": False, "tree2_chunk": True} if ALGS[src]["chunk"] else {"tree2": False}
    if fixed.get("A") == 0:
        forms = {"tree2": False}
    res = {f: fit_form(tab, op, alg, base, fixed, ch, pct) for f, ch in forms.items()}
    have = [f for f in forms if res[f]]
    if not have:
        raise ValueError("no constants fit: the rule's trees were not measured at enough cells")
    top = min(res[f][0][0] for f in have)
    form = next(f for f in have if res[f][0][0] <= top * (1 + TOL))
    consts = res[form][1]
    rep, lines = score_rule(sys.modules[__name__], op, alg, scope, measurements, consts, pct,
                            {"form": form, "forms": {f: res[f][0][0] for f in have}})
    return consts, rep, lines
