import hashlib
import json
import math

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
