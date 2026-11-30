import hashlib
import importlib
import itertools
import json
import math
import re

import numpy as np

K = 1 << 10
M = 1 << 20
# node scopes of a scoped rule: one constant set for one-node layouts, one for several nodes
SCOPES = ("single", "multi")
# the rule modules, in the order rule_of() searches them for an algorithm
RULES = ["circ_graph", "ring", "tree", "radix", "scatterv_allgatherv"]


def scope_of(nodes):
    return "single" if int(nodes) == 1 else "multi"


class param_map:
    def __init__(self, alg, rule_name, consts, fit=None, op=None):
        self.mod = rule(rule_name)
        self.alg, self.rule, self.op = alg, rule_name, op
        self.version = self.mod.VERSION
        self.fit = fit or {}
        self.scoped = getattr(self.mod, "SCOPED", False)
        if self.scoped:
            if set(consts) != set(SCOPES):
                raise ValueError("param map %s of %s: constants per node scope (%s) expected, got %s"
                                 % (rule_name, alg, ", ".join(SCOPES), ", ".join(sorted(consts))))
            self.consts = {s: const_values(consts[s]) for s in SCOPES}
        else:
            self.consts = const_values(consts)
        for c in self.sets():
            self.mod.validate(op, alg, c)

    @classmethod
    def default(cls, op, alg, rule_name=None, **consts):
        name = rule_name or rule_of(op, alg)
        mod = rule(name)
        if getattr(mod, "SCOPED", False):
            c = {s: mod.consts_for(op, alg, s, **scoped_fixed(consts, s)) for s in SCOPES}
        else:
            c = mod.consts_for(op, alg, None, **consts)
        return cls(alg, name, c, op=op)

    def sets(self):
        return [self.consts[s] for s in SCOPES] if self.scoped else [self.consts]

    @property
    def params(self):
        return [name for name, _ in self.mod.params(self.op, self.alg)]

    @property
    def needs_ppn(self):
        need = getattr(self.mod, "needs_ppn", None)
        return self.scoped or bool(need and any(need(c) for c in self.sets()))

    @property
    def hash(self):
        text = json.dumps({"rule": self.rule, "version": self.version, "consts": self.consts}, sort_keys=True)
        return hashlib.sha256(text.encode()).hexdigest()[:16]

    def to_dict(self):
        d = {"rule": self.rule, "version": self.version, "consts": self.consts, "hash": self.hash}
        if self.fit:
            d["fit"] = self.fit
        return d

    @classmethod
    def from_dict(cls, alg, d, op=None):
        pm = cls(alg, d["rule"], d["consts"], d.get("fit"), op)
        if d.get("version") != pm.version:
            raise ValueError("param map %s of %s: made with %s rule version %s, this csel_tuner has version %d; "
                             "refit it (bin/algoparam --refit) and measure the algorithm again"
                             % (d.get("hash", "?"), alg, d["rule"], d.get("version", "(none)"), pm.version))
        if d.get("hash") and d["hash"] != pm.hash:
            raise ValueError("param map of %s: its hash %s does not match its constants (%s; edited?)"
                             % (alg, d["hash"], pm.hash))
        return pm

    def theta_arrays(self, p, m, ppn=None):
        if not self.scoped:
            return self.mod.theta(self.consts, self.op, self.alg, p, m, ppn)
        if ppn is None:
            raise ValueError("%s: the %s map has a constant set per node scope; theta needs ppn" % (self.alg, self.rule))
        p, m, ppn = np.broadcast_arrays(np.asarray(p, float), np.asarray(m, float), np.asarray(ppn, float))
        one = ppn >= p
        ts = self.mod.theta(self.consts["single"], self.op, self.alg, p, m, ppn)
        tm = self.mod.theta(self.consts["multi"], self.op, self.alg, p, m, ppn)
        return {k: np.where(one, ts[k], tm[k]) for k in ts}

    def theta(self, p, m, ppn=None):
        return {k: plain(v) for k, v in self.theta_arrays(p, m, ppn).items()}

    def cvars(self, op):
        return {name: cvar_name(op, cv) for name, cv in self.mod.params(self.op or op, self.alg)}

    def req_cvars(self, op, p, m, ppn=None):
        th = self.theta(p, m, ppn)
        return {"cvar." + cv: th[name] for name, cv in self.cvars(op).items()}

    def check(self, cvar_values, device):
        w = [x for x in (self.mod.check(c, cvar_values, device) for c in self.sets()) if x]
        return f"{self.alg}: {w[0]}" if w else None

    def describe(self):
        if self.scoped:
            body = "; ".join(f"{s}: {self.mod.describe(self.consts[s], self.op, self.alg)}" for s in SCOPES)
        else:
            body = self.mod.describe(self.consts, self.op, self.alg)
        return f"{self.rule} v{self.version}: {body}"


def cvar_name(op, cv):
    return "MPIR_CVAR_ALLTOALL_THROTTLE" if cv == "THROTTLE" else "MPIR_CVAR_%s_%s" % (op.upper(), cv)


def plain(v):
    v = np.asarray(v).item()
    return v if isinstance(v, str) else int(v)


def const_value(v):
    if isinstance(v, str):
        return v
    f = float(v)
    return int(f) if f == int(f) else f


def const_values(consts):
    return {k: const_value(v) for k, v in consts.items()}


def parse_const(s):
    s = str(s).strip()
    try:
        return parse_size(s)
    except ValueError:
        pass
    try:
        return const_value(float(s))
    except ValueError:
        return s


def scoped_fixed(fixed, scope):
    out = {k: v for k, v in fixed.items() if "." not in k}
    out.update({k.split(".", 1)[1]: v for k, v in fixed.items() if k.startswith(scope + ".")})
    return out


def theta_of_req(req, op, pm):
    out = {name: plain(req["cvar." + cv]) for name, cv in pm.cvars(op).items() if "cvar." + cv in req}
    return out or None


def model_maps(model):
    return {x.name: x.algo.theta for x in model.models.values() if isinstance(x.algo.theta, param_map)}


def load_maps(path, op, launch):
    from .kinds import is_device
    from . import model_file
    from .variant import param_variant
    units = [u for u in model_file.load(path) if isinstance(u, param_variant) and u.coll == op]
    same = [u for u in units if u.launch == launch] or [u for u in units if is_device(u.launch) == is_device(launch)]
    out = {}
    for u in same:
        out.update({x.name: x.fit for x in u.models.values() if isinstance(x.fit, param_map)})
    return out


_RULES = {}


def rule(name):
    if name not in _RULES:
        if not re.match(r"^[a-z][a-z0-9_]*$", str(name)):
            raise ValueError("param map rule %r: not a rule name" % (name,))
        try:
            _RULES[name] = importlib.import_module("csel_tuner.param_" + name)
        except ModuleNotFoundError as e:
            if e.name != "csel_tuner.param_" + name:
                raise
            raise ValueError("param map rule %r: no module csel_tuner/param_%s.py" % (name, name)) from None
    return _RULES[name]


def rule_of(op, alg):
    for name in RULES:
        if (op, alg) in rule(name).ALGS:
            return name
    return alg


def mapped_algs():
    return {key: name for name in RULES for key in rule(name).ALGS}


def parse_size(s):
    s = str(s).strip()
    mult = {"K": K, "M": M, "G": 1 << 30}.get(s[-1:].upper(), 1)
    body = s[:-1] if mult > 1 else s
    if not re.match(r"^[0-9]+(\.[0-9]*)?$", body) or (mult == 1 and "." in body):
        raise ValueError("not a size: %r" % s)
    return int(float(body) * mult)


def size_str(v):
    v = int(v)
    for unit, f in (("G", 1 << 30), ("M", M), ("K", K)):
        if v >= f and v % f == 0:
            return "%d%s" % (v // f, unit)
    return str(v)


def pow2(x):
    return 2.0 ** np.floor(np.log2(np.maximum(x, 1.0)) + 0.5)


def score(r, pct=98):
    return (round(float(np.percentile(r, pct)), 3), float(np.mean(np.log(r))))


def stats(r):
    r = np.asarray(r, float)
    if not len(r):
        return {}
    return {"max": round(float(r.max()), 3), "p90": round(float(np.percentile(r, 90)), 3),
            "median": round(float(np.median(r)), 3), "geomean": round(float(np.exp(np.mean(np.log(r)))), 3),
            "n": int(len(r))}


def fmt_stats(s):
    return f"max {s['max']:.3f} p90 {s['p90']:.3f} median {s['median']:.3f} geomean {s['geomean']:.3f}" if s else "-"


# ---- calibration and fit, shared by the scoped rules ---------------------------------------
#
# A calibration measures, at rows of layouts and sizes, a set of candidate theta per point (the
# MPICH default among them). A cell is one (layout, size); a theta's regret there is its time over
# the cell's best measured theta. A rule's constants are fitted on a grid minimizing the p98 regret
# over the cells, then the mean log regret; a candidate whose theta was not measured at more than
# MISS of the cells is skipped. Several forms of one rule are compared and the simplest within TOL
# of the best p98 is kept (run-to-run noise is a few percent).

MISS = 0.05
TOL = 0.05
SIZES = "8,128,2K,32K,512K,8M,64M"


def default_rows(nodes, ppn, sizes=SIZES):
    rows = [f"1xP:{sizes}"]
    if nodes > 1:
        rows.append(f"NxP:{sizes}")
        rows.append(f"Nx1:{sizes}")
    return ";".join(rows)


def parse_rows(text, nodes, ppn):
    out = []
    for part in filter(None, (x.strip() for x in text.split(";"))):
        lay, _, sizes = part.partition(":")
        n, _, q = lay.strip().upper().partition("X")
        n = nodes if n == "N" else int(n)
        q = ppn if q == "P" else int(q)
        out.append(((n, q), [parse_size(s) for s in sizes.split(",") if s.strip()]))
    return out


def scope_rows(rows, scope):
    return [(lay, ms) for lay, ms in rows if scope is None or scope_of(lay[0]) == scope]


class cell_table:
    def __init__(self, measurements, canon, snap=None):
        by = {}
        for r in measurements:
            th = r.get("params")
            if not th:
                continue
            p = r["N"] * r["ppn"]
            key = canon(th, p, r["m"])
            jobs = by.setdefault((r["N"], r["ppn"], r["m"]), {}).setdefault(key, {})
            t, j = float(np.median(r["t_us"])), r.get("job", 0)
            jobs[j] = min(jobs.get(j, math.inf), t)
        self.cells = []
        for (n, q, m), d in sorted(by.items()):
            # equivalent theta of one launch: the least; repeats in separate launches: their geometric mean
            t = {k: float(np.exp(np.mean(np.log(list(v.values()))))) for k, v in d.items()}
            if len(t) > 1:
                self.cells.append({"N": n, "ppn": q, "p": n * q, "m": m, "t": t, "best": min(t.values())})
        self.snap = snap
        self.p = np.array([c["p"] for c in self.cells], float)
        self.m = np.array([c["m"] for c in self.cells], float)
        self.ppn = np.array([c["ppn"] for c in self.cells], float)

    def __len__(self):
        return len(self.cells)

    def regret(self, i, key):
        c = self.cells[i]
        t = c["t"].get(key)
        if t is None and self.snap is not None:
            t = self.snap(c, key)
        return t / c["best"] if t is not None else math.nan

    def regrets(self, keys, idx=None):
        idx = range(len(self)) if idx is None else idx
        return np.array([self.regret(i, k) for i, k in zip(idx, keys)])

    def best_key(self, i):
        t = self.cells[i]["t"]
        return min(t, key=t.get)


def nearest(field):
    # a theta whose `field` (a chunk size) was not measured takes the measured one nearest in log2
    # with the other parameters equal; chunks <= 0 or >= m are one block
    def eff(v, m):
        return float(m) if v <= 0 or v >= m else float(v)

    def snap(cell, key):
        d = dict(key)
        if field not in d:
            return None
        rest = [(k, v) for k, v in key if k != field]
        best = None
        for k2, t in cell["t"].items():
            d2 = dict(k2)
            if [(k, v) for k, v in k2 if k != field] != rest:
                continue
            gap = abs(math.log2(eff(d2[field], cell["m"])) - math.log2(eff(d[field], cell["m"])))
            if best is None or gap < best[0]:
                best = (gap, t)
        return best[1] if best else None
    return snap


def evaluate(tab, keys, idx=None):
    r = tab.regrets(keys, idx)
    ok = ~np.isnan(r)
    return r[ok], int((~ok).sum())


def fit_grid(tab, predict, grid, idx=None, pct=98, base=None):
    idx = list(range(len(tab))) if idx is None else list(idx)
    names = list(grid)
    best = None
    for vals in itertools.product(*(grid[n] for n in names)):
        c = dict(base or {}, **dict(zip(names, vals)))
        try:
            keys = predict(c, idx)
        except ValueError:
            continue
        r, miss = evaluate(tab, keys, idx)
        if not len(r) or miss > MISS * len(idx):
            continue
        s = score(r, pct)
        if best is None or s < best[0]:
            best = (s, c, r)
    return best


def choose(results, order, tol=TOL):
    # results: {form: (score, consts, regrets)}; the simplest form within tol of the best p98
    have = [f for f in order if results.get(f)]
    if not have:
        return None
    top = min(results[f][0][0] for f in have)
    return next(f for f in have if results[f][0][0] <= top * (1 + tol))


def oracle(tab, pct=98):
    # the per-layout oracle: at each layout the one theta (measured at all its cells) with the least
    # p98 regret there, then mean log regret
    out = []
    for lay in sorted({(c["N"], c["ppn"]) for c in tab.cells}):
        idx = [i for i, c in enumerate(tab.cells) if (c["N"], c["ppn"]) == lay]
        common = set.intersection(*[set(tab.cells[i]["t"]) for i in idx])
        best = None
        for key in common:
            r = np.array([tab.cells[i]["t"][key] / tab.cells[i]["best"] for i in idx])
            s = score(r, pct)
            if best is None or s < best[0]:
                best = (s, r)
        if best is not None:
            out += list(best[1])
    return np.array(out)


def fit_report(tab, consts, keys, default_keys, pct, extra=None, label=None):
    r, miss = evaluate(tab, keys)
    d, dmiss = evaluate(tab, default_keys)
    o = oracle(tab, pct)
    rep = dict({"cells": len(tab), "pct": pct, "regret": stats(r), "default_regret": stats(d),
                "oracle_regret": stats(o), "missing": miss,
                "layouts": sorted({"%dx%d" % (c["N"], c["ppn"]) for c in tab.cells})}, **(extra or {}))
    lines = [f"  {label or ''}{len(tab)} cells; regret: rule {fmt_stats(stats(r))}; "
             f"MPICH default {fmt_stats(stats(d))}; per-layout oracle {fmt_stats(stats(o))}"
             + (f"; {miss} cells without the rule's theta" if miss else "")]
    return rep, lines


def score_rule(mod, op, alg, scope, measurements, consts, pct=98, extra=None):
    # the map's regret at the measured cells (the fit's report, or a held-out score)
    tab = mod.table(measurements)
    if not len(tab):
        raise ValueError("no cells with two or more theta measured")
    idx = list(range(len(tab)))
    keys, dflt = mod.keys_of(consts, op, alg, tab, idx), mod.default_keys(op, alg, tab)
    rep, lines = fit_report(tab, consts, keys, dflt, pct, extra, label=f"{scope}: " if scope else "")
    if extra and extra.get("forms"):
        lines.append("  forms (p%g regret): " % pct + ", ".join(f"{f} {v:.3f}" for f, v in extra["forms"].items())
                     + f"; chosen {extra['form']} (the simplest within 5%)")
    return rep, lines + cell_lines(tab, keys, dflt, mod.show)


def cell_lines(tab, keys, default_keys, show):
    lines = ["  %-8s %8s  %-28s %-28s %7s %7s" % ("layout", "m", "best", "rule", "rule", "default")]
    for i, c in enumerate(tab.cells):
        lines.append("  %-8s %8s  %-28s %-28s %7.3f %7.3f" % (
            "%dx%d" % (c["N"], c["ppn"]), size_str(c["m"]), show(tab.best_key(i), c), show(keys[i], c),
            tab.regret(i, keys[i]), tab.regret(i, default_keys[i])))
    return lines


REDUCTIONS = {"reduce", "allreduce", "ireduce", "iallreduce", "reduce_scatter", "ireduce_scatter",
              "reduce_scatter_block", "ireduce_scatter_block"}


def sizes_for(op):
    # reductions stop at 8M: their large sizes cost the most and add little to a fit
    return "8,128,2K,32K,512K,8M" if op in REDUCTIONS else SIZES


def rule_args(g):
    g.add_argument("--rows", help="LAYOUT:SIZES;... (default 1xP, NxP and Nx1 at --sizes)")
    g.add_argument("--sizes", help="the sizes of the default rows (default %s; reductions up to 8M)" % SIZES)
    g.add_argument("--pct", type=float, default=98)


def calibrate_rows(ctx, op, alg, scope, args, candidates):
    rows = args.rows or default_rows(ctx.nodes, ctx.ppn, args.sizes or sizes_for(op))
    for lay, ms in scope_rows(parse_rows(rows, ctx.nodes, ctx.ppn), scope):
        for m in ms:
            ctx.run(lay, m, candidates(op, alg, lay[0] * lay[1], m))
    return {"rows": rows}


def chunk_grid(m):
    # m/n for n = 2..16 and the fixed 4K..4M below m (the studies' grid); 0 is one block
    g = {m // n for n in (2, 4, 8, 16) if m // n >= 8} | {c for c in (4 * K, 16 * K, 64 * K, 256 * K, M, 4 * M) if c < m}
    return sorted(g)


def canon_chunk(c, m, elem=8):
    # MPICH: a chunk <= 0, >= m or below one element is one block
    c = int(c)
    return 0 if c <= 0 or c >= m or c < elem else c
