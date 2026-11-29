"""The identity of a measurable algorithm, and the catalog it comes from.

    cat = catalog.load("coll_algorithms.txt")          # MPICH's src/mpi/coll/coll_algorithms.txt
    x = coll_algo(cat.entry("bcast", "binomial"))      # a catalog algorithm
    x.key()                                            # "binomial"
    coll_algo(cat.entry("bcast", "circ_graph"), theta=param_map.default("bcast", "circ_graph")).key()
                                                       # "circ_graph map=circ_graph@9c1e0b7d4a2f6e13"
    coll_algo(cat.entry("bcast", "smp"), inner=coll_algo.auto("bcast", tree_text)).key()
                                                       # "smp inner=3fa2c1d09b7e4a55"
    x.mask(bits), x.leaf                               # 0, "MPIR_Bcast_intra_binomial"

coll_algo: the full identity of something measurable; a different theta or inner selection is a
different coll_algo (docs/design.md, section 15).
    - catalog: a catalog_entry, a theta (None, a point {param: value} or an algo_params.param_map)
      and, for a compositional entry, inner: the auto coll_algo its inner calls select with
    - auto: MPICH's selection itself, with a tree (a tuning file's text) or none (the built-in one)
    - restrictions: declared; a catalog entry's own, an auto algorithm's given or
      parse_tree_restrictions()
    - key(): the @algo header arguments of a model file
catalog: the parsed coll_algorithms.txt; builds catalog_entry objects
catalog_entry: one algorithm of a collective (name, leaf, restrictions, inner calls, parameters)
inner_call: one inner call of a compositional entry (section@communicator[condition=value])
"""
import hashlib
import json
import re

from .kinds import canon_condition

INNER_RE = re.compile(r"([\w$-]+)@(\w+)(?:\[(\w+)=([01])\])?$")
# the general algorithms of a blocking collective: model name -> (function, inner calls if the catalog has none)
GENERAL = {"nb": ("MPIR_Coll_nb", "i$coll-intra@comm"),
           "buffer_swap": ("MPIR_Coll_buffer_swap", "$coll-intra@comm[gpu_local=0]")}


class coll_algo:
    """The identity of a measurable algorithm of one collective: a catalog entry with its theta and
    inner selection, or MPICH's selection itself (auto) with its tree."""

    def __init__(self, entry, theta=None, inner=None, restrictions=None):
        """entry: a catalog_entry; theta: None, {param: value} or a param_map; inner: the auto
        coll_algo of a compositional entry's inner calls; restrictions: the entry's by default."""
        self.coll, self.entry, self.tree = entry.op, entry, None
        self.theta = dict(theta) if isinstance(theta, dict) else theta
        self.inner = inner
        self.restrictions = list(entry.restrictions if restrictions is None else restrictions)
        if inner is not None and not inner.is_auto:
            raise ValueError("%s: inner is the auto algorithm of its inner calls, not %s" % (entry.name, inner.key()))

    @classmethod
    def auto(cls, coll, tree=None, restrictions=()):
        """MPICH's selection for coll: with tree (a tuning file's text) or the built-in one (None)."""
        self = cls.__new__(cls)
        self.coll, self.entry, self.theta, self.inner = coll, None, None, None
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
        """The @algo header arguments: name, then theta (theta=p:v,... or map=rule@hash), then inner
        (inner=<tree hash>); for auto, tree=<tree hash>."""
        out = [self.name]
        if isinstance(self.theta, dict) and self.theta:
            out.append("theta=" + ",".join("%s:%s" % (k, json.dumps(self.theta[k])) for k in sorted(self.theta)))
        elif self.theta is not None and not isinstance(self.theta, dict):
            out.append("map=%s@%s" % (self.theta.rule, self.theta.hash))
        if self.inner is not None:
            out.append("inner=" + (file_hash(self.inner.tree) if self.inner.tree is not None else "auto"))
        if self.tree is not None:
            out.append("tree=" + file_hash(self.tree))
        return " ".join(out)

    def mask(self, bits):
        """The OR of the restrictions' bits (bits: the restriction names, bit k = bits[k])."""
        return restriction_mask(self.restrictions, bits)

    def allowed(self, bits, s):
        """Whether it runs in the restriction set s: its mask a subset of s."""
        return self.mask(bits) & ~s == 0

    def __eq__(self, other):
        return isinstance(other, coll_algo) and (self.coll, self.key()) == (other.coll, other.key())

    def __hash__(self):
        return hash((self.coll, self.key()))

    def __repr__(self):
        return "coll_algo(%s %s)" % (self.coll, self.key())


def parse_tree_restrictions(tree, coll, entries):
    """The default restrictions of auto for coll under tree: those every leaf it can reach has (the
    AND of the leaves' masks). entries: the collective's catalog_entry objects; a leaf none of
    them names counts as unrestricted. tree: a tuning file's text (subtrees "name=<section>")."""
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
    """A tuning file's text as a coll_algo keeps it: with a final newline; file_hash names it."""
    return text if text.endswith("\n") else text + "\n"


def file_hash(text):
    return hashlib.sha256(text.encode()).hexdigest()[:16]


class catalog:
    """MPICH's coll_algorithms.txt.

    An algorithm's restrictions are conditions that must hold for it to run. The restrictive
    conditions are the file's `restrictions:` section, each listed with its index ("11 -
    MPIDI_CH4_release_gather: ..."), one numbering for every collective; files before that section
    have them as the non-threshold entries of `conditions:`, numbered in file order. An algorithm's
    mask is the OR of its restrictions' bits (0: unrestricted), and it runs in a restriction set S
    (the mask of the conditions that are true) when its mask is a subset of S. MPICH files from
    before restrictions became positive-only use `!c` (e.g. `!inplace`); each such restriction is
    read as a condition of its own, numbered after the listed ones.

    The general algorithms nb (MPIR_Coll_nb, the blocking call through its nonblocking form) and
    buffer_swap (MPIR_Coll_buffer_swap, device buffers swapped for host buffers) run for every
    blocking collective; their inner calls are written relative to the caller ($coll, comm, [k=v])
    and filled in per collective. Catalogs without those inner keys get the same calls (GENERAL)."""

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
        """The op's catalog_entry objects in file order, then for a blocking op the general ones:
        nb (implied for every blocking op) and buffer_swap (if the file lists it). Both are
        compositional: nb on the op's nonblocking tree, buffer_swap on its host tree. Algorithms
        with "disabled: 1" are left out: MPICH refuses them, forced or in a tuning file."""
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
        """The op's catalog_entry of that name; KeyError if it has none."""
        for x in self.algorithms(op):
            if x.name == name:
                return x
        raise KeyError("%s: no algorithm %s in coll_algorithms.txt" % (op, name))

    def has_inner(self):
        """Whether any algorithm outside the general section has an inner key (older catalogs
        have none)."""
        return any("inner" in keys for sec, algs in self.sections.items() if sec != "general"
                   for _, keys in algs)

    def restriction_bits(self):
        """The restrictive (non-threshold) conditions in file order, then the
        old-style negated restrictions in order of first use: bit k = [k]."""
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
        """Every restriction of the op's algorithms is a restrictive condition."""
        bits = self.restriction_bits()
        for a in self.algorithms(op, kind):
            for r in a.restrictions:
                if r not in bits:
                    raise KeyError("%s: restriction %s is not a listed non-threshold condition" % (a.name, r))


class catalog_entry:
    """One algorithm of a collective in the catalog: its name, the CSEL leaf, restrictions, the
    inner calls of a compositional one, and its leaf parameters (extra_params, cvar_params)."""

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
        """The leaf parameters at the CVAR values the measurements ran with: ({name: value}, [missing
        CVARs]). Each non-constant extra_params entry takes the value of MPIR_CVAR_<COLL>_<cvar_param>
        (maint/gen_coll.py get_algo_extra_args); "name=value" entries are constants, not in the leaf."""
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
    """An inner call: the section it selects from, the communicator (node_comm, node_roots_comm,
    or comm: the caller's own) and the restrictions it sets, e.g. {"gpu_local": 0}."""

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
