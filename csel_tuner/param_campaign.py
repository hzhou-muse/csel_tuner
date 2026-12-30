import copy
import math
import os
import re
import sys
import time

import numpy as np

from . import model_file
from .algo_params import X_OF, param_tree
from .coll_algo import catalog, catalog_entry, coll_algo, theta_str
from .layouts import axis_values, size_grid
from .param_candidates import TABLE, TWINS, canon_theta, combos, cvar_name, param
from .run_unit import Journal, live
from .server import ServerError
from .synthetic import param_server
from .tree import CSEL_NAME, cond_depth, fit, parse_features
from .variant import default_tags, find, param_variant, tag_str

VERSION = "algoparam 1.0"
PARAM_FEATURES = list(X_OF)         # comm_size, msg_size, num_nodes, ppn
# settings a resumed job must keep (the requests depend on them)
SAME_ON_RESUME = ["algs", "launch", "nodes", "ppn", "max_m", "synthetic", "seed", "screen", "keep_tol", "cap",
                  "sizes_per_octave", "batches"]


# ---- what is tuned: an algorithm, its parameters and candidates -----------------------------------


class tuned:
    def __init__(self, op, alg, entry=None):
        self.op, self.alg = op, alg
        if (op, alg) in TABLE:
            self.params, self.src = TABLE[(op, alg)], (op, alg)
        else:                       # a twin measured on its own: its twin's values, its own CVARs
            self.src, cvars = TWINS[(op, alg)]
            self.params = [param(x.name, cvars[x.name], x.default, x.values, x.kind)
                           for x in TABLE[self.src] if x.name in cvars]
        self.entry = entry or catalog_entry(op, alg, {})
        self.candidates = combos(self.src, self.params)
        self.default = {x.name: x.default for x in self.params}

    @property
    def name(self):
        return "%s:%s" % (self.op, self.alg)

    def canon(self, theta, p, m):
        return canon_theta(self.src, self.params, {x.name: theta[x.name] for x in self.params}, p, m)

    def cvars(self, theta):
        return {"cvar." + cvar_name(self.op, x.cvar): theta[x.name] for x in self.params}


def tuned_algs(a):
    if a.algs == "all":
        names = list(TABLE)
    else:
        names = []
        for item in filter(None, a.algs.split(",")):
            op, _, alg = item.partition(":")
            if (op, alg) not in TABLE and (op, alg) not in TWINS:
                sys.exit(f"--algs {item}: not in the candidate table (csel_tuner/param_candidates.py)")
            if (op, alg) in TWINS and item not in a.own_twins.split(","):
                sys.exit(f"--algs {item}: a twin of {':'.join(TWINS[(op, alg)][0])} takes its fit; to measure it on "
                         "its own, also give it in --own-twins")
            names.append((op, alg))
    names += [tuple(x.split(":", 1)) for x in a.own_twins.split(",") if x and tuple(x.split(":", 1)) not in names]
    cat = catalog.load(a.catalog) if a.catalog else None
    out = []
    for op, alg in names:
        entry = None
        if cat is not None:
            entry = next((x for x in cat.algorithms(op) if x.name == alg), None)
            if entry is None:
                print(f"{op} {alg}: not in {a.catalog}; skipped", file=sys.stderr)
                continue
        t = tuned(op, alg, entry)
        if entry is not None:
            have = {n: c for n, c in zip(entry.extra_params, entry.cvar_params) if "=" not in n}
            want = {x.name: x.cvar for x in t.params}
            # a param tree gives all of an algorithm's parameters (MPICH: all or none); a twin's others
            # come from its recorded leaf parameters
            if any(have.get(n) != c for n, c in want.items()) or ((op, alg) in TABLE and have != want):
                sys.exit(f"{op} {alg}: the catalog's parameters {have} are not the candidate table's {want}")
        out.append(t)
    return out


# ---- the grid --------------------------------------------------------------------------------


def spread(values, k):
    if len(values) <= k:
        return list(values)
    return sorted({values[int(round(i * (len(values) - 1) / (k - 1)))] for i in range(k)})


def thin(sizes, per_octave):
    unit = sizes[0] if sizes[0] > 0 else 1
    keep = set(size_grid(sizes[-1], per_octave=per_octave, unit=unit))
    return [m for m in sizes if m in keep] or list(sizes)


class grid:
    def __init__(self, layouts, sizes, a, over_limit=None):
        ok = lambda n, q, m: over_limit is None or not over_limit(n * q, m)
        self.sizes = thin(sizes, a.sizes_per_octave)
        self.full = [(n, q, m) for n, q in layouts for m in self.sizes if ok(n, q, m)]
        ns = sorted({n for n, _ in layouts})
        qs = sorted({q for _, q in layouts})
        sn, sq = spread(ns, a.screen_nodes), spread(qs, a.screen_ppn)
        lay = [(n, q) for n in sn for q in sq if (n, q) in layouts]
        self.screen = [(n, q, m) for n, q in lay for m in self.sizes[::2] if ok(n, q, m)]


def points(cells):
    X = {k: [] for k in ("N", "ppn", "p", "m", "pof2")}
    for n, q, m in cells:
        p = n * q
        for k, v in (("N", n), ("ppn", q), ("p", p), ("m", m), ("pof2", float(p & (p - 1) == 0))):
            X[k].append(v)
    return {k: np.array(v, float) for k, v in X.items()}


# ---- the transports ----------------------------------------------------------------------------


class live_transport:
    def __init__(self, a):
        self.a, self.shared, self.ops, self.meta = a, {}, {}, {}

    def op(self, op):
        if op not in self.ops:
            ua = copy.copy(self.a)
            ua.op, ua.algs, ua.inplace, ua.counts, ua.model, ua.inner_selection = op, ["?"], False, "uniform", None, None
            ua.grid_nodes, ua.exclude_algs, ua.switch, ua.sync, ua.rewarm_gap = None, "", "request", "call", 0.05
            ua.ptrees = {}          # the theta comes with each request (measurer)
            send, make_req, _, layouts, sizes, _, _, _, meta, _ = live(ua, self.shared)
            self.meta = meta
            self.ops[op] = (send, make_req, layouts, list(sizes), getattr(ua, "over_limit", None))
        return self.ops[op]

    def alive(self):
        srv = self.shared.get("srv")
        return srv is None or srv.p.poll() is None

    def restart(self):
        self.shared["srv"].restart()

    def close(self, wait=30):
        if self.shared.get("srv"):
            self.shared["srv"].close(wait=wait)


class synthetic_transport:
    # --synthetic-crash KEY=VALUE,...: a request with all these fields (cvar.* included) kills the server,
    # which then refuses every request until a restart (tests the crash handling)
    def __init__(self, a):
        self.srv = param_server(a.launch, a.seed, a.noise)
        self.a = a
        self.meta = {"synthetic": {"seed": a.seed, "noise": a.noise}, "library": "synthetic"}
        self.crash = dict(kv.split("=", 1) for kv in filter(None, (getattr(a, "synthetic_crash", "") or "").split(",")))
        self.dead = False

    def send(self, reqs, occurrences=None, timeout_ok=False):
        if self.dead:
            raise ServerError("server exited with 1")
        for r in reqs:
            if self.crash and all(str(r.get(k)) == v for k, v in self.crash.items()):
                self.dead = True
                raise ServerError("server closed its output; exit code 1")
        return self.srv.send(reqs, occurrences, timeout_ok)

    def alive(self):
        return not self.dead

    def restart(self):
        self.dead = False

    def op(self, op):
        a = self.a
        layouts = [(n, q) for n in axis_values(a.nodes) for q in axis_values(a.ppn) if n * q > 1]

        def make_req(n, ppn, alg, m):
            return {"op": op, "alg": alg, "m": m, "p": n * ppn, "ppn": ppn, "batches": a.batches}
        return self.send, make_req, layouts, size_grid(a.max_m), None

    def close(self, wait=30):
        pass


# ---- measuring -----------------------------------------------------------------------------


SKIP_OPS = {">=": lambda a, b: a >= b, "<=": lambda a, b: a <= b, ">": lambda a, b: a > b,
            "<": lambda a, b: a < b, "=": lambda a, b: a == b}


def parse_skip(rules):
    # --skip OP:ALG:COND[&COND...], COND PARAM(>=|<=|>|<|=)VALUE: candidates whose theta at a cell (after the
    # canon) matches every COND are not sent there (a known crash); journaled as "skipped", counted as failed.
    # PARAM is a parameter of the algorithm or a field of the cell: m, p, N, ppn
    out = []
    for rule in rules or []:
        f = rule.split(":", 2)
        if len(f) != 3 or not f[2]:
            raise ValueError(f"--skip {rule}: OP:ALG:PARAM>=VALUE[&...]")
        conds = []
        for c in f[2].split("&"):
            mt = re.fullmatch(r"(\w+)(>=|<=|>|<|=)(.+)", c)
            if not mt:
                raise ValueError(f"--skip {rule}: condition {c!r} is not PARAM(>=|<=|>|<|=)VALUE")
            v = mt.group(3)
            try:
                v = int(v)
            except ValueError:
                pass
            conds.append((mt.group(1), mt.group(2), v))
        out.append((f[0], f[1], conds, rule))
    return out


def skip_rule(rules, op, alg, th, cell):
    for o, al, conds, rule in rules:
        if o != op or al != alg:
            continue
        x = dict(cell, **th)
        if all(k in x and type(x[k]) is type(v) and SKIP_OPS[c](x[k], v) for k, c, v in conds):
            return rule
    return None


class measurer:
    def __init__(self, a, transport, journal):
        self.a, self.tr, self.journal = a, transport, journal
        self.n_sent = self.n_cached = self.n_guarded = self.n_crashes = self.n_skipped = 0
        self.skip = parse_skip(getattr(a, "skip", None))
        self.max_crashes = getattr(a, "max_crashes", 20)
        self.wall_us = 0.0
        self.deadline = time.time() + a.deadline if a.deadline else None
        self.max_req_s = getattr(a, "max_req_s", None)

    def cell(self, t, n, q, m, thetas, skip=None):
        # the time of each distinct theta at one cell (None: it failed): [(theta, rep)]
        # skip: {index: predicted s}, thetas the guard leaves out unless the journal has them
        send, make_req, *_ = self.tr.op(t.op)
        reqs = [dict(make_req(n, q, t.alg, m), **t.cvars(th)) for th in thetas]
        out = [None] * len(reqs)
        todo = []
        for i, r in enumerate(reqs):
            rep = self.journal.take(r)
            rule = skip_rule(self.skip, t.op, t.alg, thetas[i],
                                                 {"m": m, "p": n * q, "N": n, "ppn": q}) if rep is None else None
            if rule:
                rep = {"status": "skipped", "msg": "left out by --skip " + rule, "wall_us": 0.0}
                self.journal.write({"req": r, "rep": rep})
                self.n_skipped += 1
                out[i] = rep
            elif rep is None and skip and i in skip:
                rep = {"status": "guarded", "msg": "request predicted %.3g s, above --max-req-s %g"
                       % (skip[i], self.max_req_s), "wall_us": 0.0}
                self.journal.write({"req": r, "rep": rep})
                self.n_guarded += 1
                out[i] = rep
            elif rep is None:
                todo.append(i)
            else:
                out[i] = rep
                self.n_cached += 1
                if rep.get("status") == "guarded":
                    self.n_guarded += 1
                elif rep.get("status") == "skipped":
                    self.n_skipped += 1
        if todo:
            if self.deadline and time.time() > self.deadline:
                raise Deadline()
            try:
                reps = send([reqs[i] for i in todo], [0] * len(todo))
            except ServerError:
                reps = self.one_by_one(send, [reqs[i] for i in todo])
            for i, rep in zip(todo, reps):
                out[i] = rep
                self.journal.write({"req": reqs[i], "rep": rep})
            self.journal.flush()
            self.n_sent += len(reps)
            if len(reps) < len(todo):
                raise Stop("%d server crashes, more than --max-crashes %d" % (self.n_crashes, self.max_crashes))
        for rep in out:
            self.wall_us += float(rep.get("wall_us", 0.0))
        return list(zip(thetas, out))

    def restart(self):
        try:
            self.tr.restart()
        except ServerError as e:
            raise Stop("the server does not restart: %s" % (str(e).splitlines()[0] if str(e) else "error"))

    def one_by_one(self, send, reqs):
        # after a batch failed: which theta fails. A dead server is restarted before each request, so a crash
        # is blamed on the request that caused it, not on the ones after it. Stops (a short list) past
        # --max-crashes.
        reps = []
        for r in reqs:
            if not self.tr.alive():
                self.restart()
            try:
                reps += send([r], [0])
            except ServerError as e:
                msg = str(e).splitlines()[0] if str(e) else "error"
                if not self.tr.alive():
                    self.n_crashes += 1
                    msg = "server crashed: " + msg
                    print(f"warning: {msg} at {r}", file=sys.stderr)
                reps.append({"status": "error", "msg": msg, "wall_us": 0.0})
                if self.n_crashes > self.max_crashes:
                    break
        return reps

    def cells(self, t, x, cells, cands, job):
        # measure every candidate (each distinct theta once per cell) at the cells into model x.
        # With --max-req-s, a candidate whose request at the next size of a layout is predicted (its last
        # request's wall time, scaled by the size ratio) above the limit is left out there and at every larger
        # size of that layout: the cells come per layout, smallest size first. It counts as failed in the fit.
        last = {}                       # (N, ppn, candidate) -> (m, request wall s, measured or predicted)
        for n, q, m in cells:
            distinct, owners = {}, {}
            for c in cands:
                th = t.canon(c, n * q, m)
                k = theta_str(th)
                distinct.setdefault(k, th)
                owners.setdefault(k, []).append(theta_str(c))
            keys = list(distinct)
            skip = {}
            if self.max_req_s is not None:
                for i, k in enumerate(keys):
                    pred = [last[(n, q, c)][1] * m / last[(n, q, c)][0] for c in owners[k] if (n, q, c) in last]
                    if len(pred) == len(owners[k]) and min(pred) > self.max_req_s:
                        skip[i] = min(pred)
            for i, (th, rep) in enumerate(self.cell(t, n, q, m, [distinct[k] for k in keys], skip)):
                st = rep.get("status")
                for c in owners[keys[i]]:
                    if st == "ok":
                        last[(n, q, c)] = (m, float(rep.get("wall_us", 0.0)) / 1e6)
                    elif st == "guarded":
                        last[(n, q, c)] = (m, skip.get(i, 2 * self.max_req_s if self.max_req_s else math.inf))
                if st == "ok":
                    x.data.add_meas(job, n, q, m, rep["t_us"], rep["wall_us"], theta=th)
                else:
                    x.data.add_precheck(job, n, q, False, "theta %s: %s" % (theta_str(th), rep.get("msg", "")))


class Stop(Exception):
    pass


class Deadline(Stop):
    def __init__(self):
        super().__init__("deadline")


# ---- from measurements to a tree -----------------------------------------------------------------


def table(t, x, cells, cands):
    # T[cell, candidate]: the least time (median of a request's batches) over the launches; nan if none
    by = {}
    for r in x.data.meas:
        k = (r["N"], r["ppn"], r["m"], theta_str(r["theta"]))
        v = float(np.median(r["t_us"]))
        by[k] = min(by.get(k, math.inf), v)
    T = np.full((len(cells), len(cands)), np.nan)
    for i, (n, q, m) in enumerate(cells):
        for j, c in enumerate(cands):
            T[i, j] = by.get((n, q, m, theta_str(t.canon(c, n * q, m))), np.nan)
    return T


def regrets(T):
    best = np.nanmin(np.where(np.isfinite(T), T, np.nan), axis=1, keepdims=True)
    return T / best


def prune(T, cands, keep_tol, cap, always=()):
    # every candidate within keep_tol of a cell's best somewhere; above cap a greedy regret set cover
    R = regrets(T)
    R = np.where(np.isfinite(R), R, np.inf)
    near = [j for j in range(len(cands)) if (R[:, j] <= 1 + keep_tol).any()]
    keep = list(near)
    if len(keep) > cap:
        cost = lambda S: float(np.sum(np.log(R[:, S].min(axis=1))))
        keep = []
        while len(keep) < cap:
            keep.append(min((j for j in near if j not in keep), key=lambda j: cost(keep + [j])))
        better = True
        while better:               # then swaps while one lowers the total regret
            better = False
            for i in range(len(keep)):
                for j in near:
                    if j not in keep and cost(keep[:i] + [j] + keep[i + 1:]) < cost(keep) - 1e-12:
                        keep[i], better = j, True
    for j in always:
        if j not in keep:
            keep.append(j)
    kept = R[:, keep].min(axis=1)
    finite = kept[np.isfinite(kept)]
    return sorted(keep), {"screen_cells": int(len(R)), "candidates": len(cands), "near": len(near),
                          "kept": len(keep), "dropped": [theta_str(cands[j]) for j in range(len(cands)) if j not in keep],
                          "worst_kept_regret": round(float(finite.max()), 4) if len(finite) else None}


def tree_json(node, survivors, names):
    if node.split is None:
        return {"theta": dict(survivors[node.alg])}
    f, thr, left, right, _ = node.split
    a, b = tree_json(left, survivors, names), tree_json(right, survivors, names)
    if a == b:
        return a
    return {"cond": names[f], "le": int(thr), "then": a, "else": b}


def stats(r):
    r = np.asarray([x for x in r if np.isfinite(x)], float)
    if not len(r):
        return None
    return {"geomean": round(float(np.exp(np.mean(np.log(r)))), 4), "p90": round(float(np.quantile(r, 0.9)), 4),
            "max": round(float(r.max()), 4), "n": int(len(r))}


def fit_param_tree(t, x, cells, survivors, a, feats):
    T = table(t, x, cells, survivors)
    ok = np.isfinite(T).any(axis=1)
    if not ok.any():
        raise ValueError("%s: no measurement at any cell" % t.name)
    cells = [c for c, k in zip(cells, ok) if k]
    T = T[ok]
    L = np.log2(T)
    bad = ~np.isfinite(L)
    if bad.any():                       # a failed theta costs twice the slowest at its cell
        top = np.nanmax(np.where(bad, np.nan, L), axis=1) + 1
        L[bad] = top[np.nonzero(bad)[0]]
    R = L - L.min(axis=1, keepdims=True)
    R[R <= math.log2(1 + a.tie)] = 0.0       # ties within the noise cost nothing
    X = points(cells)
    root, path = fit(X, R, feats, a)
    names = CSEL_NAME
    tree = tree_json(root, survivors, names)
    lay = sorted({(n, q) for n, q, _ in cells})
    domain = {"N": [min(n for n, _ in lay), max(n for n, _ in lay)], "ppn": sorted({q for _, q in lay}),
              "p": [min(n * q for n, q in lay), max(n * q for n, q in lay)],
              "m": [min(m for _, _, m in cells), max(m for _, _, m in cells)], "launch": a.launch}
    scaling = []
    for s in a.scale:
        name, axis, b = s.split(":")
        px = next((y for y in t.params if y.name == name), None)
        if px is None:
            continue
        pos = [v for v in px.values if isinstance(v, (int, float)) and v > 0]
        scaling.append({"param": name, "axis": axis, "shape": "pow", "b": float(b), "edge": domain[axis][1],
                        "lo": min(pos), "hi": max(pos)})
    Rt = 2 ** (L - L.min(axis=1, keepdims=True))
    pick = [root_pick(root, X, i) for i in range(len(cells))]
    tree_r = [Rt[i, j] for i, j in enumerate(pick)]
    d = survivors.index(t.default) if t.default in survivors else None
    report = {"cells": len(cells), "survivors": [theta_str(c) for c in survivors], "leaves": len(root.leaves()),
              "depth": cond_depth(root), "full_leaves": path[0][0], "regret": stats(tree_r),
              "default_regret": stats(Rt[:, d]) if d is not None else None}
    pt = param_tree([y.name for y in t.params], tree, [names[f] for f in feats], domain, scaling, report)
    return pt, cells, Rt, pick


def root_pick(root, X, i):
    node = root
    while node.split is not None:
        f, thr, left, right, _ = node.split
        node = left if X[f][i] <= thr else right
    return node.alg


def features(a):
    # MPICH's params- subtrees test only these threshold conditions
    try:
        feats = parse_features(a.features or ",".join(PARAM_FEATURES))
    except ValueError as e:
        sys.exit(f"--features: {e}")
    bad = [CSEL_NAME[f] for f in feats if CSEL_NAME[f] not in PARAM_FEATURES]
    if bad or a.size_condition != "msg_size":
        sys.exit(f"--features/--size-condition: a param tree tests only {', '.join(PARAM_FEATURES)}"
                 + (f", not {', '.join(bad)}" if bad else f", not {a.size_condition}"))
    return feats


# ---- one algorithm ----------------------------------------------------------------------------


class measured_grid:
    # the cells an earlier campaign measured (--refit)
    def __init__(self, cells):
        self.full, self.screen = list(cells), []
        self.sizes = sorted({m for _, _, m in cells})


def run_alg(t, m, a, job, u):
    # an algorithm of the --model file is measured again at its survivors (another launch), or refit
    x = u.models.get(t.alg)
    again = x is not None and bool(x.data.meas)
    if x is None:
        x = u.model(coll_algo(t.entry))
    if a.refit:
        if not again:
            sys.exit(f"--refit: {t.name} has no measurements in {a.model}")
        cells = sorted({(r["N"], r["ppn"], r["m"]) for r in x.data.meas})
        g = measured_grid(cells)
    else:
        send, make_req, layouts, sizes, over = m.tr.op(t.op)
        g = grid(layouts, sizes, a, over)
    lines = []
    g0 = m.n_guarded if m is not None else 0
    s0 = m.n_skipped if m is not None else 0
    if again:
        if x.fit is None or "survivors" not in x.fit.report:
            sys.exit(f"--model: {t.name} has no fit to take its survivors from")
        survivors = [c for c in t.candidates if theta_str(c) in x.fit.report["survivors"]]
        screen = x.fit.report.get("screen")
    elif len(t.candidates) <= a.cap:
        survivors, screen = list(t.candidates), {"skipped": "%d candidates, cap %d" % (len(t.candidates), a.cap)}
    else:
        if not a.refit:
            m.cells(t, x, g.screen, t.candidates, job)
        T = table(t, x, g.screen, t.candidates)
        d = t.candidates.index(t.default)
        keep, screen = prune(T, t.candidates, a.keep_tol, a.cap, always=[d])
        survivors = [t.candidates[j] for j in keep]
        lines.append(f"  screen: {len(g.screen)} cells x {len(t.candidates)} candidates; {screen['near']} within "
                     f"{a.keep_tol:.0%} of a cell's best somewhere, {len(keep)} kept (the default among them); "
                     f"worst regret of the kept set at the screen cells {screen['worst_kept_regret']}")
    if not a.refit:
        m.cells(t, x, g.full, survivors, job)
    feats = features(a)
    pt, cells, Rt, pick = fit_param_tree(t, x, g.full, survivors, a, feats)
    pt.report["screen"] = screen
    x.fit = pt
    r, dr = pt.report["regret"], pt.report["default_regret"]
    lines.append(f"  full: {len(cells)} cells ({len(set((n, q) for n, q, _ in cells))} layouts x {len(g.sizes)} "
                 f"sizes) x {len(survivors)} survivors")
    lines.append(f"  tree: {pt.report['leaves']} leaves, depth {pt.report['depth']} (unpruned "
                 f"{pt.report['full_leaves']}); regret against the best survivor per cell: geomean {r['geomean']} "
                 f"p90 {r['p90']} max {r['max']}" + (f"; MPICH default: geomean {dr['geomean']} p90 {dr['p90']} "
                                                     f"max {dr['max']}" if dr else ""))
    lines.append("  " + pt.describe())
    if m is not None and m.n_guarded > g0:
        lines.append(f"  guard: {m.n_guarded - g0} requests left out (predicted above --max-req-s {m.max_req_s:g} s, "
                     f"at a layout's larger sizes), counted as failed")
    if m is not None and m.n_skipped > s0:
        lines.append(f"  skip: {m.n_skipped - s0} requests left out by --skip, counted as failed")
    return x, lines


def run(a):
    algs = tuned_algs(a)
    if not algs:
        sys.exit("--algs: nothing to tune")
    features(a)                     # refused before anything is measured
    old = model_file.load(a.out) if os.path.exists(a.out) else []
    base = model_file.load(a.model) if a.model else None
    if any(not isinstance(u, param_variant) for u in old + (base or [])):
        sys.exit(f"{a.out if not base else a.model}: not a parameter file (collparam/2)")
    journal = Journal(a.log, a.resume)
    # a reply is a function of its request alone (cell, theta): take every request the journal answers, in any
    # order, not only its prefix (e.g. a rerun with a larger --cap from a journal of the same points)
    journal.salvage = bool(a.resume)
    settings = {k: getattr(a, k) for k in SAME_ON_RESUME if k not in ("algs", "screen")}
    settings.update(algs=[t.name for t in algs], screen=[a.screen_nodes, a.screen_ppn], tool=VERSION,
                    start=round(time.time(), 3), base=model_file.sha256_of(a.model)[:16] if a.model else None)
    if getattr(a, "max_req_s", None) is not None:     # only when given; not a resume key (guarded requests stay)
        settings["max_req_s"] = a.max_req_s
    if getattr(a, "skip", None):                      # likewise: skipped requests are journaled as such
        settings["skip"] = a.skip
    if journal.jobs:
        diff = [k for k in SAME_ON_RESUME + ["base"] if journal.jobs[0].get(k) != settings.get(k)]
        if diff:
            sys.exit("--resume: the journal's run differs in " + ", ".join(diff))
    journal.write({"job": settings})
    journal.flush()
    tr = None if a.refit else synthetic_transport(a) if a.synthetic else live_transport(a)
    m = measurer(a, tr, journal)
    units, stopped = {}, None
    try:
        for t in algs:
            tags = default_tags(t.op, a.launch)
            u = units.get(t.op)
            if u is None:
                u = units[t.op] = param_variant(tags)
                prev = find(base, tags) if base is not None else None
                if prev is not None:
                    u.merge(prev)
                u.job = u.add_job({k: settings[k] for k in ("start", "tool", "nodes", "ppn", "launch")})
            print(f"{t.op} {t.alg}: {len(t.candidates)} candidates ({', '.join(x.name for x in t.params)})",
                  file=sys.stderr)
            x, lines = run_alg(t, m, a, u.job, u)
            for line in lines:
                print(line)
    except Stop as e:
        stopped = str(e)
        print(f"stopped ({stopped}); the journal keeps what was measured (--resume continues)", file=sys.stderr)
    finally:
        if tr is not None:
            tr.close()
    meta = tr.meta if tr is not None else {}
    for u in units.values():
        u.jobs[u.job].update(end=round(time.time(), 3), **{k: meta.get(k) for k in ("library", "hosts", "synthetic")
                                                            if meta.get(k) is not None})
        lays = sorted({(r["N"], r["ppn"]) for x in u.models.values() for r in x.data.meas})
        u.layouts = lays
        u.domain = {"N": [min(n for n, _ in lays), max(n for n, _ in lays)] if lays else [],
                    "ppn": [min(q for _, q in lays), max(q for _, q in lays)] if lays else []}
        u.runs.append({"mode": "algoparam", "settings": settings, "stop": stopped or "done",
                       "algs": [x.name for x in u.models.values() if x.fit is not None],
                       "n_sent": m.n_sent, "n_journal": m.n_cached})
        if a.refit:
            u.jobs.pop(u.job)       # a refit measured nothing
            u.runs[-1]["mode"] = "algoparam --refit"
    if stopped:
        return 1
    for u in units.values():
        u.models = {k: x for k, x in u.models.items() if x.fit is not None}
        prev = find(old, u.tags)
        if prev is not None:
            # the --out file's other algorithms win over the --model base's copies of them (a later launch of
            # a sibling algorithm must not put the base's back); this run's algorithms win over both
            mine = {t.alg for t in algs if t.op == u.coll and t.alg in u.models}
            part = copy.deepcopy(prev)
            part.models = {k: x for k, x in prev.models.items() if k not in mine}
            for k in part.models:
                u.models.pop(k, None)
            u.merge(part)
            old.remove(prev)
        old.append(u)
    model_file.save(a.out, old)
    print(f"{a.out}: " + "; ".join(f"{tag_str(u.tags)}: {', '.join(u.models)}" for u in units.values())
          + f"; {m.n_sent} requests sent, {m.n_cached} from the journal, {m.wall_us / 1e6:.1f} s of server time")
    return 0


# ---- planning launches (Q19) ------------------------------------------------------------------


def plan(a):
    algs = tuned_algs(a)
    layouts = [(n, q) for n in axis_values(a.nodes) for q in axis_values(a.ppn) if n * q > 1]
    g = grid(layouts, size_grid(a.max_m), a)
    rows = []
    for t in algs:
        c = len(t.candidates)
        screen = 0 if c <= a.cap else len(g.screen) * c
        full = len(g.full) * min(c, a.cap + 1)
        rows.append((t.name, c, screen, full, (screen + full) * a.req_s * a.nodes / 3600))
    print(f"grid: {len(g.full)} cells ({len(layouts)} layouts x {len(g.sizes)} sizes); screen {len(g.screen)} cells; "
          f"at most {a.cap} survivors and the default; {a.req_s} s per request (--req-s), {a.nodes} nodes")
    for name, c, s, f, nh in rows:
        print(f"  {name}: {c} candidates; requests at most: screen {s}, full {f}; {nh:.2f} node-h")
    if a.max_node_h:
        launches = []
        for name, c, s, f, nh in sorted(rows, key=lambda r: -r[4]):
            if nh > a.max_node_h:
                print(f"  {name}: {nh:.2f} node-h, more than --max-node-h alone: a launch of its own (resume it)")
            for L in launches:
                if L[0] + nh <= a.max_node_h:
                    L[0] += nh
                    L[1].append(name)
                    break
            else:
                launches.append([nh, [name]])
        for i, (nh, names) in enumerate(launches):
            print(f"launch {i + 1}: {nh:.2f} node-h: --algs {','.join(names)}")
    print("total %.2f node-h" % sum(r[4] for r in rows))
