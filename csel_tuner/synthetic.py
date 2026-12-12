import json
import math
import zlib

import numpy as np

from .param_candidates import cvar_name, cvars_of, params_of, twin_of

# A stand-in for the benchmark server that answers requests from made-up cost curves, for testing
# the tool's logic without a cluster. The numbers mean nothing about MPICH.
#
# Each algorithm draws, from (seed, launch kind, op, name), one cost model of the pool, its
# constants and its noise level; each numeric parameter CVAR in a request draws an optimum. The
# draw depends only on those, so an algorithm keeps its curve whichever algorithms a run lists.

COST_MODELS = ["binomial", "scatter_doubling", "scatter_ring", "pipelined"]

SETUP_US = 7500.0       # billed wall time of a request: setup + WALL_PER_BATCH * batches * t
WALL_PER_BATCH = 1.6


def cost_binomial(c, n, ppn, m):
    return c["o"] + c["A"] + c["B"] * m


def cost_scatter_doubling(c, n, ppn, m):
    return c["o"] + 2 * c["A"] + 2 * m * (c["bi"] * (1 - 1 / ppn) + c["be"] * (1 - 1 / n))


def cost_scatter_ring(c, n, ppn, m):
    p = n * ppn
    a, b = (c["ae"], c["be"]) if n > 1 else (c["ai"], c["bi"])
    return c["o"] + c["A"] + (p - 1) * a + m * (c["bi"] * (1 - 1 / ppn) + c["be"] * (1 - 1 / n) + b * (1 - 1 / p))


def cost_pipelined(c, n, ppn, m):
    levels, k = math.log2(n) + math.log2(ppn), c["k"]
    return c["o"] + (levels + k - 1) * (c["A"] + c["B"] * m / k) / levels


COST = {"binomial": cost_binomial, "scatter_doubling": cost_scatter_doubling, "scatter_ring": cost_scatter_ring,
        "pipelined": cost_pipelined}


def rng_of(*parts):
    return np.random.default_rng([zlib.crc32(" ".join(map(str, parts)).encode())])


def log_uniform(rng, lo, hi):
    return float(math.exp(rng.uniform(math.log(lo), math.log(hi))))


# restrictions on the layout: the set conditions of the catalog; any other runs everywhere
LAYOUT_RULES = {
    "pof2": lambda n, ppn: n * ppn & (n * ppn - 1) == 0,
    "hierarchical": lambda n, ppn: n > 1 and ppn > 1,
    "MPIDI_CH4_release_gather": lambda n, ppn: n == 1,
}


class synthetic_server:
    def __init__(self, op, kind, seed, batches=5, restrictions=None, costs=None):
        self.op, self.kind, self.seed, self.batches = op, kind, seed, batches
        self.restrictions = restrictions or {}      # {alg: [restriction names]}
        self.costs = costs or {}                    # {alg: cost model}, instead of the draw
        self.algs, self.params = {}, {}

    def alg(self, name):
        if name not in self.algs:
            rng = rng_of(self.seed, self.kind, self.op, name)
            model = COST_MODELS[int(rng.integers(len(COST_MODELS)))]
            ai = log_uniform(rng, 0.2, 1.0)
            bi = log_uniform(rng, 2e-5, 1e-4)
            c = {"model": self.costs.get(name, model), "o": log_uniform(rng, 0.2, 2.0), "ai": ai,
                 "ae": ai * log_uniform(rng, 2, 10), "bi": bi, "be": bi * log_uniform(rng, 1.5, 5),
                 "k": int(rng.integers(4, 33)), "sigma": log_uniform(rng, 0.005, 0.03)}
            self.algs[name] = c
        return self.algs[name]

    def param(self, name, cvar):
        key = (name, cvar)
        if key not in self.params:
            rng = rng_of(self.seed, self.kind, self.op, name, cvar)
            self.params[key] = (rng.uniform(1, 10), rng.uniform(0.02, 0.2))     # log2(theta* + 1), weight
        return self.params[key]

    def truth(self, name, n, ppn, m, cvars=None):
        c = self.alg(name)
        A = c["ai"] * math.log2(ppn) + c["ae"] * math.log2(n)
        B = c["bi"] * math.log2(ppn) + c["be"] * math.log2(n)
        t = COST[c["model"]](dict(c, A=A, B=B), n, ppn, m)
        for cvar, v in sorted((cvars or {}).items()):
            if isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0:
                opt, w = self.param(name, cvar)
                t *= 1 + w * (math.log2(v + 1) - opt) ** 2
        return t

    def runs(self, name, n, ppn, inplace=False):
        rs = self.restrictions.get(name, [])
        if ("inplace" in rs and not inplace) or ("not_inplace" in rs and inplace):
            return False
        return all(LAYOUT_RULES[r](n, ppn) for r in rs if r in LAYOUT_RULES)

    @staticmethod
    def cvars_of(req):
        return {k[len("cvar."):]: v for k, v in req.items() if k.startswith("cvar.")}

    def one(self, req, k):
        n, ppn = req["p"] // req["ppn"], req["ppn"]
        t = self.truth(req["alg"], n, ppn, req["m"], self.cvars_of(req))
        key = json.dumps({x: v for x, v in req.items() if x != "tag"}, sort_keys=True)
        rng = rng_of(self.seed, key, k)
        t *= math.exp(rng.normal(0, self.alg(req["alg"])["sigma"]))
        return t, SETUP_US + WALL_PER_BATCH * req.get("batches", self.batches) * t

    def send(self, reqs, occurrences, timeout_ok=False):
        out = []
        for r, k in zip(reqs, occurrences):
            t, wall = self.one(r, k)
            out.append({"status": "ok", "t_us": [t], "wall_us": wall})
        return out

    def probe(self, req):
        ok = self.runs(req["alg"], req["p"] // req["ppn"], req["ppn"], bool(req.get("inplace")))
        return {"status": "ok" if ok else "error", "msg": "" if ok else "synthetic: restriction does not hold",
                "wall_us": 0.0}



# ---- parameter ground truth (algoparam --synthetic) ----------------------------------------------
#
# The best theta of each tuned algorithm is a known table: per parameter one candidate value per
# region, the regions a message-size band (<= 2K, <= 256K, larger), one node or several, and up to
# 3 ranks per node or more. A region is a box of CSEL conditions, so a tree can recover the truth
# exactly. A request's time is the algorithm's synthetic curve times a penalty per parameter away
# from the truth, 1 + w |log2(v + 1) - log2(v* + 1)| on the values as they act at the point (a chunk
# that is one block counts as m, k >= p as p).

BANDS = (2048, 262144)
PENALTY = 0.15


class param_truth:
    def __init__(self, seed=0):
        self.seed = seed

    def region(self, n, ppn, m):
        return (sum(m > b for b in BANDS), int(n > 1), int(ppn >= 4))

    def best(self, op, alg, n, ppn, m):
        src = twin_of(op, alg) or (op, alg)
        out = {}
        for x in params_of(*src):
            rng = rng_of(self.seed, "truth", src[0], src[1], x.name, *self.region(n, ppn, m))
            out[x.name] = x.values[int(rng.integers(len(x.values)))]
        return out

    def penalty(self, op, alg, n, ppn, m, theta):
        src = twin_of(op, alg) or (op, alg)
        best, p, f = self.best(op, alg, n, ppn, m), n * ppn, 1.0
        for x in params_of(*src):
            if x.name not in theta:
                continue

            def eff(v):
                v = x.canon(v, p, m)
                return m if x.kind == "chunk" and v == 0 else v
            a, b = eff(theta[x.name]), eff(best[x.name])
            if isinstance(a, str) or isinstance(b, str):        # an enum: wrong costs one step
                f *= 1 + PENALTY * (a != b)
            else:
                f *= 1 + PENALTY * abs(math.log2(a + 1) - math.log2(b + 1))
        return f


class param_server:
    def __init__(self, launch, seed=0, noise=0.01):
        self.truth, self.noise, self.seed = param_truth(seed), noise, seed
        self.curves = {}
        self.launch = launch

    def time(self, req, exact=False):
        op, alg, m, p, ppn = req["op"], req["alg"], req["m"], req["p"], req["ppn"]
        if op not in self.curves:
            self.curves[op] = synthetic_server(op, self.launch, self.seed)
        theta = {name: req["cvar." + cvar_name(op, cv)] for name, cv in (cvars_of(op, alg) or {}).items()
                 if "cvar." + cvar_name(op, cv) in req}
        n = p // ppn
        t = self.curves[op].truth(alg, n, ppn, m) * self.truth.penalty(op, alg, n, ppn, m, theta)
        if not exact and self.noise:
            key = json.dumps({x: v for x, v in req.items() if x != "tag"}, sort_keys=True)
            t *= math.exp(rng_of(self.seed, key).normal(0, self.noise))
        return t

    def send(self, reqs, occurrences=None, timeout_ok=False):
        out = []
        for r in reqs:
            t = self.time(r)
            out.append({"status": "ok", "t_us": [t] * 3, "wall_us": SETUP_US + WALL_PER_BATCH * r.get("batches", 5) * t})
        return out
