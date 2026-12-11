import hashlib
import json
import re

from .kinds import canon_condition

INNER_RE = re.compile(r"([\w$-]+)@(\w+)(?:\[(\w+)=([01])\])?$")
# the general algorithms of a blocking collective: model name -> (function, inner calls if the catalog has none)
GENERAL = {"nb": ("MPIR_Coll_nb", "i$coll-intra@comm"),
           "buffer_swap": ("MPIR_Coll_buffer_swap", "$coll-intra@comm[gpu_local=0]")}


def theta_str(theta):
    return ",".join("%s:%s" % (k, json.dumps(theta[k], separators=(",", ":"))) for k in sorted(theta))


def parse_theta(text):
    out = {}
    for kv in text.split(","):
        k, _, x = kv.partition(":")
        out[k] = json.loads(x)
    return out


class coll_algo:
    def __init__(self, entry, theta=None, inner=None, restrictions=None, pmap=None):
        self.coll, self.entry, self.tree = entry.op, entry, None
        self.theta = dict(theta) if theta is not None else None
        self.pmap = pmap            # algo_params.param_tree: its tuned parameters per point
        self.inner = inner
        self.restrictions = list(entry.restrictions if restrictions is None else restrictions)
        if inner is not None and not inner.is_auto:
            raise ValueError("%s: inner is the auto algorithm of its inner calls, not %s" % (entry.name, inner.key()))

    @classmethod
    def auto(cls, coll, tree=None, restrictions=()):
        self = cls.__new__(cls)
        self.coll, self.entry, self.theta, self.inner, self.pmap = coll, None, None, None, None
        self.tree = None if tree is None else tree_text(tree)
        self.restrictions = list(restrictions)
        return self

    @property
    def is_auto(self):
        return self.entry is None

    @property
    def name(self):
        return "auto" if self.entry is None else self.entry.name

    @property
    def leaf(self):
        return None if self.entry is None else self.entry.leaf

    @property
    def is_compositional(self):
        return self.entry is not None and bool(self.entry.inner)

    def key(self):
        out = [self.name]
        if isinstance(self.theta, dict) and self.theta:
            out.append("theta=" + theta_str(self.theta))
        if self.pmap is not None:
            out.append("map=" + self.pmap.key())
        if self.inner is not None:
            out.append("inner=" + (file_hash(self.inner.tree) if self.inner.tree is not None else "auto"))
        if self.tree is not None:
            out.append("tree=" + file_hash(self.tree))
        return " ".join(out)

    def mask(self, bits):
        return restriction_mask(self.restrictions, bits)

    def allowed(self, bits, s):
        return self.mask(bits) & ~s == 0

    def __eq__(self, other):
        return isinstance(other, coll_algo) and (self.coll, self.key()) == (other.coll, other.key())

    def __hash__(self):
        return hash((self.coll, self.key()))

    def __repr__(self):
        return "coll_algo(%s %s)" % (self.coll, self.key())


def parse_tree_restrictions(tree, coll, entries):
    trees = {k[len("name="):]: v for k, v in json.loads(tree).items() if k.startswith("name=")}
    by_leaf = {e.leaf: e for e in entries}
    seen, leaves = set(), set()

    def walk(obj):
        if isinstance(obj, str):
            if obj.startswith("call=") and obj[5:] not in seen and obj[5:] in trees:
                seen.add(obj[5:])
                walk(trees[obj[5:]])
            return
        for k, sub in obj.items():
            if k.startswith("algorithm="):
                leaves.add(k[len("algorithm="):])
            else:
                walk(sub)
    for name in sorted(trees):
        if name.startswith(coll + "-intra-") and name not in seen:
            seen.add(name)
            walk(trees[name])
    if not leaves:
        return []
    common = None
    for leaf in sorted(leaves):
        r = set(by_leaf[leaf].restrictions) if leaf in by_leaf else set()
        common = r if common is None else common & r
    return sorted(common)


def restriction_mask(restrictions, bits):
    m = 0
    for r in restrictions:
        if r in bits:
            m |= 1 << bits.index(r)
    return m


def tree_text(text):
    return text if text.endswith("\n") else text + "\n"


def file_hash(text):
    return hashlib.sha256(text.encode()).hexdigest()[:16]


class catalog:
    def __init__(self, sections, conditions, indexed=None):
        self.sections = sections        # "bcast-intra" -> [(name, {key: value})]
        self.conditions = conditions    # name -> takes a threshold
        self.indexed = indexed          # {index: restriction} from a restrictions: section

    @classmethod
    def load(cls, path):
        sections, conditions, indexed, cur, alg = {}, {}, {}, None, None
        for raw in open(path):
            line = raw.rstrip("\n")
            s = line.strip()
            if not s or s.startswith(("#", "/*", "*")):
                continue
            indent = len(line) - len(line.lstrip(" "))
            if indent == 0:
                cur = s.rstrip(":")
                sections.setdefault(cur, [])
                alg = None
            elif cur == "restrictions":
                m = re.match(r"(\d+)\s+-\s+(\w+):", s)
                if not m:
                    raise ValueError("%s: restriction entry is not 'index - name: func': %s" % (path, s))
                name = canon_condition(m.group(2))
                indexed[int(m.group(1))] = name
                conditions[name] = False
            elif cur == "conditions":
                name = s.split(":", 1)[0].strip()
                m = re.match(r"(\w+)\((\w+)\)$", name)
                conditions[m.group(1) if m else name] = bool(m)
            elif indent == 4:
                alg = (s, {})
                sections[cur].append(alg)
            elif alg is not None and ":" in s:
                k, v = s.split(":", 1)
                alg[1][k.strip()] = v.strip()
        sections.pop("restrictions", None)
        if indexed and sorted(indexed) != list(range(len(indexed))):
            raise ValueError("%s: restriction indices are not 0..%d" % (path, len(indexed) - 1))
        return cls(sections, conditions, indexed or None)

    def algorithms(self, op, kind="intra", nb=True):
        sec = "%s-%s" % (op, kind)
        if sec not in self.sections:
            raise KeyError("no section %s in coll_algorithms.txt" % sec)
        out = [catalog_entry(op, n, k) for n, k in self.sections[sec] if k.get("disabled", "0").strip() != "1"]
        if kind == "intra" and not op.startswith("i"):
            general = dict(self.sections.get("general", []))
            for name, (func, inner) in GENERAL.items():
                if (name == "nb" and nb) or func in general:
                    keys = dict(general.get(func, {}))
                    keys.setdefault("inner", inner)
                    out.append(catalog_entry(op, name, dict(keys, func_name=func)))
        return out

    def entry(self, op, name):
        for x in self.algorithms(op):
            if x.name == name:
                return x
        raise KeyError("%s: no algorithm %s in coll_algorithms.txt" % (op, name))

    def has_inner(self):
        return any("inner" in keys for sec, algs in self.sections.items() if sec != "general"
                   for _, keys in algs)

    def restriction_bits(self):
        if self.indexed:
            bits = [self.indexed[k] for k in range(len(self.indexed))]
        else:
            bits = [c for c, thresh in self.conditions.items() if not thresh]
        for sec in self.sections.values():
            for _, keys in sec:
                for r in keys.get("restrictions", "").split(","):
                    r = r.strip()
                    if r.startswith("!") and r[1:] in bits and r not in bits:
                        bits.append(r)
        return bits

    def check(self, op, kind="intra"):
        bits = self.restriction_bits()
        for a in self.algorithms(op, kind):
            for r in a.restrictions:
                if r not in bits:
                    raise KeyError("%s: restriction %s is not a listed non-threshold condition" % (a.name, r))


class catalog_entry:
    def __init__(self, op, name, keys):
        self.op, self.name, self.keys = op, name, keys
        self.restrictions = [canon_condition(r.strip()) for r in keys.get("restrictions", "").split(",") if r.strip()]
        self.extra_params = [p.strip() for p in keys.get("extra_params", "").split(",") if p.strip()]
        self.cvar_params = [p.strip() for p in keys.get("cvar_params", "").split(",") if p.strip()]
        # inner: the calls a compositional algorithm makes through the selection
        self.inner = [inner_call.parse(x, op) for x in keys.get("inner", "").split(",") if x.strip()]
        # the CSEL leaf name, as MPICH's maint/gen_coll.py get_algo_funcname() forms it
        coll, kind = op[0].upper() + op[1:], "allcomm" if "allcomm" in keys else "intra"
        if op.startswith("i") and name.startswith("tsp_"):
            leaf = "MPIR_TSP_%s_sched_%s_%s" % (coll, kind, name[4:])
        else:
            leaf = "MPIR_%s_%s_%s" % (coll, kind, name)
        self.leaf = keys.get("func_name") or leaf

    def params(self, cvar_values):
        out, missing = {}, []
        for name, cvar in zip(self.extra_params, self.cvar_params):
            if "=" in name:
                continue
            full = "MPIR_CVAR_%s_%s" % (self.op.upper(), cvar)
            if cvar == "THROTTLE":
                full = "MPIR_CVAR_ALLTOALL_THROTTLE"
            if full in cvar_values:
                out[name] = cvar_values[full]
            else:
                missing.append(full)
        return out, missing

    def mask(self, bits):
        return restriction_mask(self.restrictions, bits)

    def allowed(self, bits, s):
        return self.mask(bits) & ~s == 0

    def __repr__(self):
        return "catalog_entry(%s%s)" % (self.name, ", " + ",".join(self.restrictions) if self.restrictions else "")


class inner_call:
    def __init__(self, section, comm, cond=None):
        self.section, self.comm, self.cond = section, comm, cond or {}

    @classmethod
    def parse(cls, text, coll):
        m = INNER_RE.match(text.replace(" ", ""))
        if not m:
            raise ValueError("inner %s is not <section>@<communicator>[k=v]" % text)
        cond = {canon_condition(m.group(3)): int(m.group(4))} if m.group(3) else {}
        return cls(m.group(1).replace("$coll", coll), m.group(2), cond)

    def __eq__(self, other):
        return (self.section, self.comm, self.cond) == (other.section, other.comm, other.cond)

    def __str__(self):
        return "%s@%s%s" % (self.section, self.comm, "".join("[%s=%d]" % kv for kv in self.cond.items()))

    __repr__ = __str__
