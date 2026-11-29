import hashlib
import importlib
import json
import re

import numpy as np

K = 1 << 10
M = 1 << 20

class param_map:
    def __init__(self, alg, rule_name, consts, fit=None):
        self.mod = rule(rule_name)
        self.alg, self.rule, self.consts = alg, rule_name, {k: int(v) for k, v in consts.items()}
        self.version = self.mod.VERSION
        self.fit = fit or {}
        missing = set(self.mod.DEFAULTS) - set(self.consts)
        if missing:
            raise ValueError("param map %s: constants %s missing" % (rule_name, ", ".join(sorted(missing))))

    @classmethod
    def default(cls, op, alg, rule_name=None, **consts):
        rule_name = rule_name or alg
        return cls(alg, rule_name, rule(rule_name).consts_for(op, **consts))

    @property
    def params(self):
        return self.mod.PARAMS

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
    def from_dict(cls, alg, d):
        pm = cls(alg, d["rule"], d["consts"], d.get("fit"))
        if d.get("version") != pm.version:
            raise ValueError("param map %s of %s: made with %s rule version %s, this csel_tuner has version %d; "
                             "refit it (bin/algoparam --refit) and measure the algorithm again"
                             % (d.get("hash", "?"), alg, d["rule"], d.get("version", "(none)"), pm.version))
        if d.get("hash") and d["hash"] != pm.hash:
            raise ValueError("param map of %s: its hash %s does not match its constants (%s; edited?)"
                             % (alg, d["hash"], pm.hash))
        return pm

    def theta_arrays(self, p, m):
        return self.mod.theta(self.consts, p, m)

    def theta(self, p, m):
        return {k: int(v) for k, v in self.theta_arrays(p, m).items()}

    def cvars(self, op):
        return {name: "MPIR_CVAR_%s_%s" % (op.upper(), cv) for name, cv in zip(self.params, self.mod.CVAR_PARAMS)}

    def req_cvars(self, op, p, m):
        th = self.theta(p, m)
        return {"cvar." + cv: th[name] for name, cv in self.cvars(op).items()}

    def check(self, cvar_values, device):
        w = self.mod.check(self.consts, cvar_values, device)
        return f"{self.alg}: {w}" if w else None

    def describe(self):
        return f"{self.rule} v{self.version}: {self.mod.describe(self.consts)}"


def theta_of_req(req, op, pm):
    out = {name: int(req["cvar." + cv]) for name, cv in pm.cvars(op).items() if "cvar." + cv in req}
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


def parse_size(s):
    s = str(s).strip()
    mult = {"K": K, "M": M, "G": 1 << 30}.get(s[-1:].upper(), 1)
    return int(float(s[:-1] if mult > 1 else s) * mult)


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
