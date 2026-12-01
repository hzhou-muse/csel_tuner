import hashlib
import json
import math

from .coll_algo import catalog_entry
from .param_candidates import TABLE, TWINS, cvar_name, cvars_of

# An algorithm's parameters as a function of the point: theta(p, m, N, ppn), a regret decision tree
# over CSEL conditions fitted by algoparam (design.md section 12), with the trained domain and an
# optional scaling rule per numeric parameter past the domain. Inside the tree's reach a point takes
# its leaf's theta; beyond the domain the edge leaf's (the tree holds the edge), unless a scaling
# rule extends it. MPICH evaluates it as a params- subtree, which may test only the threshold
# conditions comm_size, num_nodes, ppn and msg_size.

KIND = "tree"
X_OF = {"comm_size": "p", "msg_size": "m", "num_nodes": "N", "ppn": "ppn"}
SHAPES = ("pow",)       # the scaling shapes: pow, theta(x) = theta(x_edge) (x / x_edge)^b


class param_tree:
    def __init__(self, params, tree, features, domain, scaling=(), report=None):
        self.params, self.tree, self.features = list(params), tree, list(features)
        self.domain, self.scaling = dict(domain), [dict(s) for s in scaling]
        self.report = report or {}
        for f in self.features:
            if f not in X_OF:
                raise ValueError("param tree: feature %r (one of %s)" % (f, ", ".join(X_OF)))
        for s in self.scaling:
            check_scaling(s, self.params)
        for c in self.conds():
            if c not in self.features:
                raise ValueError("param tree: a split on %s, not one of its features" % c)
        for th in self.leaves():
            if set(th) != set(self.params):
                raise ValueError("param tree: a leaf sets %s, the tree's parameters are %s"
                                 % (sorted(th), self.params))

    def body(self):
        return {"kind": KIND, "params": self.params, "features": self.features, "domain": self.domain,
                "tree": self.tree, "scaling": self.scaling}

    @property
    def hash(self):
        return hashlib.sha256(json.dumps(self.body(), sort_keys=True).encode()).hexdigest()[:16]

    def key(self):
        return "%s@%s" % (KIND, self.hash)

    def to_dict(self):
        return dict(self.body(), hash=self.hash, **({"report": self.report} if self.report else {}))

    @classmethod
    def from_dict(cls, d):
        if d.get("kind") != KIND:
            raise ValueError("not a param tree (kind %r)" % d.get("kind"))
        t = cls(d["params"], d["tree"], d["features"], d["domain"], d.get("scaling", ()), d.get("report"))
        if d.get("hash") and d["hash"] != t.hash:
            raise ValueError("param tree: its hash %s does not match its content (%s; edited?)" % (d["hash"], t.hash))
        return t

    # ---- evaluation ------------------------------------------------------------

    def leaf(self, x):
        node = self.tree
        while "cond" in node:
            node = node["then"] if x[X_OF[node["cond"]]] <= node["le"] else node["else"]
        return node["theta"]

    def theta(self, x, params=None):
        th = dict(self.leaf(x))
        for s in self.scaling:
            th[s["param"]] = scaled(s, th[s["param"]], x[s["axis"]])
        return {k: v for k, v in th.items() if params is None or k in params}

    def leaves(self, node=None):
        node = self.tree if node is None else node
        if "cond" in node:
            return self.leaves(node["then"]) + self.leaves(node["else"])
        return [node["theta"]]

    def conds(self, node=None):
        node = self.tree if node is None else node
        return {node["cond"]} | self.conds(node["then"]) | self.conds(node["else"]) if "cond" in node else set()

    def size(self, node=None):
        node = self.tree if node is None else node
        return 1 + self.size(node["then"]) + self.size(node["else"]) if "cond" in node else 1

    def outside(self, x):
        # the domain's axes x lies beyond (where the edge theta, or a scaling rule, applies)
        d = self.domain
        out = [a for a in ("N", "p", "m") if a in d and not d[a][0] <= x[a] <= d[a][1]]
        if "ppn" in d and x["ppn"] not in d["ppn"] and not d["ppn"][0] <= x["ppn"] <= d["ppn"][-1]:
            out.append("ppn")
        return out

    def describe(self):
        th = {json.dumps(t, sort_keys=True) for t in self.leaves()}
        d = self.domain
        return ("%s: %d leaves, %d distinct theta, features %s; domain N %s, ppn %s, m %s"
                % (self.key(), len(self.leaves()), len(th), ",".join(self.features), d.get("N"),
                   d.get("ppn"), d.get("m")) + ("; scaling %s" % ", ".join(
                       "%s ~ %s^%g" % (s["param"], s["axis"], s["b"]) for s in self.scaling) if self.scaling else ""))


def check_scaling(s, params):
    if s.get("shape") not in SHAPES:
        raise ValueError("param tree: scaling shape %r (one of %s)" % (s.get("shape"), ", ".join(SHAPES)))
    if s.get("param") not in params or s.get("axis") not in ("p", "N", "m"):
        raise ValueError("param tree: scaling %r: a tree parameter along p, N or m" % (s,))
    for k in ("b", "edge", "lo", "hi"):
        if not isinstance(s.get(k), (int, float)):
            raise ValueError("param tree: scaling %r: %s is not a number" % (s, k))


def scaled(s, v, x):
    # one example shape (Q7): past the edge, a power of the axis, rounded to a power of two, clamped
    if x <= s["edge"] or not isinstance(v, (int, float)) or v <= 0:
        return v
    y = v * (x / s["edge"]) ** s["b"]
    return int(min(max(2 ** round(math.log2(max(y, 1))), s["lo"]), s["hi"]))


def scale_steps(s, upto):
    # the axis values past the edge where the scaled theta may change: the edge times powers of two
    out, x = [], s["edge"]
    while x < upto:
        out.append(x)
        x *= 2
    return out


# ---- the fits for a run ------------------------------------------------------------


def point(p, m, N, ppn):
    return {"p": p, "m": m, "N": N, "ppn": ppn, "pof2": float(p & (p - 1) == 0)}


class mapped:
    # an algorithm measured or written at a param tree: the fit, the parameters it takes from it (a
    # twin takes its own), their CVARs in its collective
    def __init__(self, op, alg, fit, source=None):
        self.op, self.alg, self.fit = op, alg, fit
        self.source = source or (op, alg)
        cv = cvars_of(op, alg) or {}
        self.cvars = {name: cvar_name(op, c) for name, c in cv.items() if name in fit.params}
        if not self.cvars:
            raise ValueError("%s %s: none of the fit's parameters (%s) is its own" % (op, alg, ", ".join(fit.params)))

    def theta(self, x):
        return self.fit.theta(x, self.cvars)

    def req_cvars(self, x):
        return {"cvar." + self.cvars[k]: v for k, v in self.theta(x).items()}


def fits_in(units, op, launch, tags=None):
    # {alg: mapped} for one unit: its collective's own fits at this launch kind, then each twin's
    # from its blocking twin's unit; a unit whose other tags match beats one that only shares coll
    # and launch (tags: the measured unit's)
    def unit_of(coll):
        same = [u for u in units if u.coll == coll and u.launch == launch]
        exact = [u for u in same if all(u.tags.get(k) == v for k, v in (tags or {}).items()
                                        if k not in ("coll", "datatype"))]
        return (exact or same or [None])[0]
    out = {}
    own = unit_of(op)
    for x in (own.models.values() if own is not None else ()):
        if x.fit is not None:
            out[x.name] = mapped(op, x.name, x.fit)
    for (top, talg), ((sop, salg), _) in TWINS.items():
        if top != op or talg in out:
            continue
        src = unit_of(sop)
        x = next((y for y in (src.models.values() if src is not None else ()) if y.name == salg), None)
        if x is not None and x.fit is not None:
            out[talg] = mapped(op, talg, x.fit, (sop, salg))
    return out


# ---- measuring by CVAR -----------------------------------------------------------------------


def clearing_json(inner=None):
    # MPICH applies an algorithm's parameter CVARs only when it has no params- tree, so a launch that
    # sets parameters by CVAR loads the built-in trees of every tuned algorithm cleared ({}: its -0
    # and -0-gpu); an inner selection's own params- trees stay, so inner calls run as that tuning file
    # would (build it from the same param release as --param-map)
    leaves = {catalog_entry(op, alg, {}).leaf for op, alg in list(TABLE) + list(TWINS)}
    out = dict(inner or {})
    for leaf in sorted(leaves):
        for suffix in ("-0", "-0-gpu"):
            out.setdefault("name=params-" + leaf + suffix, {})
    return out
