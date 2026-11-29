"""The model file: units of measurements with their provenance, and the fits derived from them.
Written and read as collmodel/6 text (.model, modelfile.py), the only format; older JSON files
(collmodel/3, /4, /5) convert once with tools/convert_legacy.py. A file may include others and
override some of their units (ModelFile).

    f = ModelFile.load("models.model")    # every unit, with those of the files it includes
    m = f.unit({"coll": "bcast"})         # the one unit these tags select
    m = Model.load("bcast.model")         # the same, for a file of one unit (or Model.load(path, sel))
    m.predict("binomial", 8, 96)          # log2 T at every grid size
    m.sets()                              # {restriction mask: [layouts]}
    f.put(m); f.save("models.model")      # add or replace the unit with m's tags

A unit is one model: one collective measured one way, named by its tags
(tag_str): coll, variant (the input-condition assignment, kinds.py),
datatype, launch (the buffers' memory, today host or device) and, for the
v-operations, counts. A unit is self-contained: its jobs, inner selection
files and runs are its own, so units copy between files unchanged.

`data` is the source of truth: every measurement (algorithm, N, ppn, m, the
repetitions, wall time, job, the inner selection it ran under, anchor
flag), the precheck results, the jobs and the inner selection files. `fit`
holds each algorithm's curve at each layout where it was sampled (log2 T
on the size grid, as the sampler left it: measured sizes exactly, the rest
interpolated or, where pruned, the cross-layout prediction corrected by the
measured residuals) and the penalty a(m) of its LayoutModel. An algorithm's
model across layouts is a single.LayoutModel over all its curves, built on
load from the stored a (a file of fit version 1 refits it). See
docs/design.md, section 12.
"""
import datetime
import hashlib
import json
import os

import numpy as np

from .kinds import canon_condition, datatype, is_v, run_variant
from .restrict import infer_mask, mem_known
from .single import LayoutModel

FORMAT = "collmodel/6"          # the text .model file (modelfile.py); the only format (older: tools/convert_legacy.py)
FIT_VERSION = 2          # 2: the penalty a(m) of each algorithm stored; 1 refits it on load


def default_tags(coll, launch="host", inplace=False, counts="uniform"):
    """A unit's tags from how mpisrv measured it (MPI_SUM, its datatype for the collective)."""
    tags = {"coll": coll, "variant": run_variant(coll, inplace), "datatype": datatype(coll), "launch": launch}
    if is_v(coll):
        tags["counts"] = counts
    return tags


def tag_key(tags):
    return json.dumps(tags, sort_keys=True)


def tag_str(tags):
    """e.g. "allgatherv inplace=1 datatype=byte counts=linear launch=host"."""
    v = " ".join("%s=%s" % kv for kv in sorted(tags.get("variant", {}).items()))
    rest = " ".join("%s=%s" % (k, tags[k]) for k in sorted(tags) if k not in ("coll", "variant"))
    return " ".join(x for x in (tags.get("coll", "?"), v, rest) if x)


def tags_match(tags, sel):
    """sel: {key: value} over the tags and the variant's conditions (values compared as strings)."""
    for k, v in (sel or {}).items():
        have = tags.get(k, tags.get("variant", {}).get(k))
        if have is None or str(have) != str(v):
            return False
    return True


def parse_sel(text):
    """"coll=bcast,inplace=1" -> {"coll": "bcast", "inplace": "1"}."""
    out = {}
    for kv in filter(None, (text or "").split(",")):
        k, eq, v = kv.partition("=")
        if not eq:
            raise ValueError("%s: need KEY=VALUE" % kv)
        out[k.strip()] = v.strip()
    return out


def file_hash(text):
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def inner_text(text):
    """A tuning file loaded for inner calls as a model keeps it: with a final newline (a .model file
    holds it in a verbatim block); its hash names it."""
    return text if text.endswith("\n") else text + "\n"


def lay_key(lay):
    return "%dx%d" % lay


class Model:
    """One unit."""

    def __init__(self, op, sizes, layouts, domain, conditions=(), algorithms=None, mem="host", tags=None):
        """layouts: every allowed (N, ppn); algorithms: {name: {"leaf", "restrictions",
        "mask", "inner"}} (a catalog's view; leaf None: MPIR_<Coll>_intra_<name>);
        mem: the buffers' memory kind, "host" or "device" (the launch tag); tags: the unit's
        tags, default_tags(op, mem) for those left out."""
        self.tags = dict(default_tags(op, mem), **(tags or {}))
        if self.tags["coll"] != op or self.tags["launch"] != mem:
            raise ValueError("tags %s do not match op %s, mem %s" % (tag_str(self.tags), op, mem))
        self.sizes = [int(x) for x in sizes]
        self.layouts = sorted(tuple(l) for l in layouts)
        self.domain = domain
        self.conditions = list(conditions)
        self.algorithms = dict(algorithms or {})
        self.masks = {}                 # layout -> restriction mask (conditions true there)
        self.left_out = []              # algorithms that fail without a restriction
        self.notes = []
        self.jobs = []                  # [{...}], a measurement's "job" is an index here
        self.measurements = []          # [{"alg", "N", "ppn", "m", "t_us", "wall_us", "job", "inner"?, "anchor"?,
        #                                 "growth"?, "params"?}]
        self.prechecks = []             # [{"alg", "N", "ppn", "ok", "msg", "job"}]
        self.inner_files = {}           # hash -> content of a tuning file loaded for inner calls
        self.curves = {}                # alg -> {layout: log2 T on the grid}
        self.penalty = {}               # alg -> {intra: a(m) or None}, its LayoutModel's (fit cache)
        self._inner_at = None           # (alg, N, ppn) -> inner selection, built by inner_at
        self.fit_inner = {}             # compositional alg -> hash of the inner selection its curves ran under
        self.runs = []                  # per collmodel run: settings, stop, estimate (results, not model)
        self._lm = {}

    @property
    def op(self):
        return self.tags["coll"]

    @property
    def mem(self):
        return self.tags["launch"]

    # ---- file ----------------------------------------------------------

    @classmethod
    def load(cls, path, sel=None):
        """The unit of the file that sel ({tag: value}) selects; without sel, the file's only unit."""
        return ModelFile.load(path).unit(sel)

    def save(self, path):
        """A file of just this unit."""
        ModelFile([self]).save(path)

    @classmethod
    def from_dict(cls, d, path="", tags=None):
        """A unit from its dict (modelfile.read; tags given: those of a collmodel/4 file, for
        tools/convert_legacy.py)."""
        tags = tags or d["tags"]
        conditions = [canon_condition(c) for c in d["conditions"]]
        for info in d["algorithms"].values():
            if info.get("restrictions"):
                info["restrictions"] = [canon_condition(r) for r in info["restrictions"]]
        self = cls(tags["coll"], d["sizes"], d["layouts"], d["domain"], conditions, d["algorithms"],
                   tags["launch"], tags)
        self.masks = {(n, q): m for n, q, m in d["layout_masks"]}
        self.left_out = d.get("left_out", [])
        self.notes = d.get("notes", [])
        data = d["data"]
        self.jobs, self.measurements = data["jobs"], data["measurements"]
        self.prechecks, self.inner_files = data["prechecks"], data["inner_files"]
        fit = d["fit"]
        if fit.get("version") not in (1, FIT_VERSION):
            raise ValueError("%s: fit version %s, this tool has %d" % (path, fit.get("version"), FIT_VERSION))
        self.curves = {a: {(c["N"], c["ppn"]): np.array(c["log2_t"]) for c in cs} for a, cs in fit["curves"].items()}
        for a, p in fit.get("penalty", {}).items():     # version 1 has none: refitted when needed
            self.penalty[a] = {True: p["intra"], False: p["inter"]}
        self.fit_inner = fit.get("inner", {})
        self.runs = d.get("runs", [])
        return self

    def to_dict(self):
        """The unit as a dict, what modelfile.dumps writes (the unit of a collmodel/5 file)."""
        r = lambda v: [round(float(x), 6) for x in v]
        rn = lambda v: None if v is None else r(v)
        for a, cs in self.curves.items():
            if cs and a not in self.penalty:
                self.layout_model(a)
        return {
            "tags": self.tags, "what": "%s-latency" % self.op,
            "sizes": self.sizes, "domain": self.domain, "layouts": [list(l) for l in self.layouts],
            "conditions": self.conditions, "algorithms": self.algorithms,
            "layout_masks": [[l[0], l[1], self.masks.get(l, 0)] for l in self.layouts],
            "left_out": self.left_out, "notes": self.notes,
            "data": {"jobs": self.jobs, "measurements": self.grouped(self.measurements),
                     "prechecks": self.grouped(self.prechecks), "inner_files": self.inner_files},
            "fit": {"version": FIT_VERSION, "inner": self.fit_inner,
                    "curves": {a: [{"N": l[0], "ppn": l[1], "log2_t": r(c)} for l, c in sorted(cs.items())]
                               for a, cs in self.curves.items()},
                    "penalty": {a: {"intra": rn(p[True]), "inter": rn(p[False])}
                                for a, p in sorted(self.penalty.items()) if self.curves.get(a)}},
            "runs": self.runs,
        }

    # ---- data ----------------------------------------------------------

    def grouped(self, records):
        """Records grouped by algorithm (the catalog's order, then by first appearance), each
        algorithm's in their order: how a .model file lists them (modelfile.py)."""
        order = {a: i for i, a in enumerate(self.algorithms)}
        for r in records:
            order.setdefault(r["alg"], len(order))
        return sorted(records, key=lambda r: order[r["alg"]])

    def add_job(self, job):
        self.jobs.append(job)
        return len(self.jobs) - 1

    def add_measurement(self, job, alg, n, ppn, m, t_us, wall_us, inner=None, anchor=False, growth=False,
                        params=None):
        """anchor: a drift anchor (remeasured point of an earlier job); growth: a growth anchor
        (collmodel --growth-anchors, a fixed point for scaling fits). The fit skips both.
        params: the algorithm parameters the request set (e.g. a param map's), if any."""
        rec = {"alg": alg, "N": n, "ppn": ppn, "m": int(m), "t_us": [round(float(t), 4) for t in t_us],
               "wall_us": round(float(wall_us), 1), "job": job}
        if inner:
            rec["inner"] = inner
        if params:
            rec["params"] = dict(params)
        if anchor:
            rec["anchor"] = True
        if growth:
            rec["growth"] = True
        self._inner_at = None
        self.measurements.append(rec)

    def add_precheck(self, job, alg, n, ppn, ok, msg=""):
        msg = " ".join(str(msg).split())        # one line, for the .model file
        self.prechecks.append({"alg": alg, "N": n, "ppn": ppn, "ok": bool(ok), "msg": msg, "job": job})

    def add_inner_file(self, text):
        """The hash of a tuning file loaded for inner calls (inner_text)."""
        text = inner_text(text)
        h = file_hash(text)
        self.inner_files[h] = text
        return h

    def inner_at(self, alg, lay):
        """The inner selection a compositional algorithm's curve at lay ran under: that of its
        latest measurement there (a model grown over several jobs mixes them), else fit_inner."""
        if self._inner_at is None:
            self._inner_at = {}
            for r in self.measurements:
                if r.get("inner") and not r.get("anchor") and not r.get("growth"):
                    self._inner_at[(r["alg"], r["N"], r["ppn"])] = r["inner"]
        return self._inner_at.get((alg, lay[0], lay[1]), self.fit_inner.get(alg))

    def feasible(self):
        """{layout: set of algorithms that ran there}, the latest precheck of each (alg, layout)."""
        last = {}
        for p in self.prechecks:
            last[(p["alg"], p["N"], p["ppn"])] = p["ok"]
        out = {l: set() for l in self.layouts}
        for (a, n, q), ok in last.items():
            if ok:
                out.setdefault((n, q), set()).add(a)
        return out

    def prechecked(self, alg, lay):
        return any(p["alg"] == alg and (p["N"], p["ppn"]) == tuple(lay) for p in self.prechecks)

    def values(self, alg, lay, inner=None):
        """{grid index: [log2 of each measurement's median]} of an algorithm at a
        layout, drift and growth anchors excluded; for a compositional algorithm
        only those under the given inner selection."""
        idx = {m: i for i, m in enumerate(self.sizes)}
        out = {}
        for r in self.measurements:
            if r["alg"] != alg or (r["N"], r["ppn"]) != tuple(lay) or r.get("anchor") or r.get("growth") \
                    or r["m"] not in idx:
                continue
            if self.is_compositional(alg) and r.get("inner") != inner:
                continue
            out.setdefault(idx[r["m"]], []).append(float(np.log2(np.median(r["t_us"]))))
        return out

    # ---- algorithms and sets -------------------------------------------

    def mask_of(self, alg):
        return self.algorithms.get(alg, {}).get("mask", 0)

    def is_compositional(self, alg):
        return bool(self.algorithms.get(alg, {}).get("inner"))

    def allowed(self, alg, mask):
        return self.mask_of(alg) & ~mask == 0

    def leaf(self, alg):
        x = self.algorithms.get(alg, {}).get("leaf")
        if x:
            return x
        Op = self.op[0].upper() + self.op[1:]
        if self.op.startswith("i") and alg.startswith("tsp_"):     # gen_coll.py's name for tsp algorithms
            return "MPIR_TSP_%s_sched_intra_%s" % (Op, alg[4:])
        return "MPIR_%s_intra_%s" % (Op, alg)

    def extend_layouts(self, lays):
        """Layouts beyond the model's (a job on a larger allocation)."""
        self.layouts = sorted(set(self.layouts) | {tuple(l) for l in lays})
        self.domain["N"][1] = max(self.domain["N"][1], max(n for n, _ in self.layouts))

    def trim_layouts(self, lays):
        """Forget those of lays where nothing was measured (a run cut short)."""
        have = set(self.measured_layouts())
        self.layouts = [l for l in self.layouts if l in have or l not in {tuple(x) for x in lays}]
        self.domain["N"][1] = max(n for n, _ in self.layouts)

    def anchor_mask(self, lay, algs):
        """The conditions at a layout outside the model (growth anchors only), from its precheck."""
        on, off = mem_known(self.conditions, self.mem)
        m, _ = infer_mask(self.feasible().get(tuple(lay), set()), algs, self.conditions)
        self.masks[tuple(lay)] = (m | on) & ~off
        return self.masks[tuple(lay)]

    def update_masks(self, algs):
        """Masks from the precheck: the conditions true at each layout, inferred
        from which of the algorithms (catalog Alg objects) ran. Returns notes."""
        feas, notes = self.feasible(), []
        on, off = mem_known(self.conditions, self.mem)
        for lay in self.layouts:
            m, undecided = infer_mask(feas.get(lay, set()), algs, self.conditions)
            undecided &= ~(on | off)
            self.masks[lay] = (m | on) & ~off
            if undecided:
                notes.append("N=%d ppn=%d: conditions %s not decided by the algorithms, taken as false" % (
                    lay[0], lay[1], ",".join(self.conditions[k] for k in range(len(self.conditions))
                                             if undecided >> k & 1)))
        return notes

    def sets(self):
        """{mask: [layouts]}: set 0 is every layout (the run-time fallback); a set S != 0
        the layouts whose mask is exactly S."""
        out = {0: list(self.layouts)}
        for lay in self.layouts:
            m = self.masks.get(lay, 0)
            if m:
                out.setdefault(m, []).append(lay)
        return out

    def set_algs(self, mask):
        """The modeled algorithms allowed in a set: their mask a subset of it."""
        return [a for a in self.algorithms if a in self.curves and self.curves[a] and self.allowed(a, mask)
                and a not in self.left_out]

    def measured_layouts(self):
        return sorted({l for cs in self.curves.values() for l in cs})

    # ---- fit -------------------------------------------------------------

    def set_curve(self, alg, lay, curve):
        self.curves.setdefault(alg, {})[tuple(lay)] = np.asarray(curve, float)
        self._lm.pop(alg, None)
        self.penalty.pop(alg, None)

    def drop_curves(self, alg):
        self.curves.pop(alg, None)
        self._lm.pop(alg, None)
        self.penalty.pop(alg, None)

    def layout_model(self, alg):
        """The algorithm's LayoutModel, from the stored penalty if there is one (else fitted, and
        its penalty stored)."""
        if alg not in self._lm:
            lm = LayoutModel(self.curves[alg], a=self.penalty.get(alg))
            self.penalty[alg] = dict(lm.a)
            self._lm[alg] = lm
        return self._lm[alg]

    def predict(self, alg, n, ppn):
        """log2 T of an algorithm at every grid size of a layout."""
        return self.layout_model(alg).predict(n, ppn)


class ModelFile:
    """The units of a model file: its own (local) units and those of the files it includes.

    `include PATH [sha256=HEX]` lines (modelfile.py) name other model files, resolved depth-first
    in order, relative to the including file. A later unit overrides an earlier one with the same
    tags (tag_key) as a whole: those of later includes override earlier ones, the file's own units
    every included one. `units` is the result; `overrides` records each replacement, `origin` the
    file each included unit came from. save() writes the include lines and the local units only."""

    def __init__(self, units=(), includes=()):
        self.local = list(units)            # this file's own units
        self.includes = [dict(i) for i in includes]     # [{"path": as written, "sha256": hex or None}]
        self.included = []                  # the included files' units, resolved, in order
        self.path = None                    # the file loaded
        self.origin = {}                    # tag_key -> the file a unit of `included` came from
        self.overrides = []                 # [{"tags", "file", "replaced", "library"}], see report_lines

    @property
    def units(self):
        """Every unit: the included ones, a local unit in place of the one it overrides, then the
        other local units."""
        local = {tag_key(u.tags): u for u in self.local}
        out = [local.pop(tag_key(u.tags), u) for u in self.included]
        return out + [u for u in self.local if tag_key(u.tags) in local]

    def is_local(self, tags):
        k = tag_key(tags)
        return any(tag_key(u.tags) == k for u in self.local)

    def origin_of(self, tags):
        """The file the unit with these tags comes from (this file's path for a local one)."""
        return self.path if self.is_local(tags) else self.origin.get(tag_key(tags))

    @staticmethod
    def format_of(path):
        """The format of the file at path: "collmodel/6" (also gzipped), the "format" of a JSON
        file (an older model file: tools/convert_legacy.py), or None for another file; OSError if
        it cannot be read."""
        from . import modelfile
        with open(path, "rb") as f:
            head = f.read(64)
        if head[:2] == b"\x1f\x8b" or modelfile.is_text_model(head):
            return FORMAT
        try:
            d = json.load(open(path))
        except ValueError:
            return None
        return d.get("format") if isinstance(d, dict) else None

    @classmethod
    def load(cls, path, _stack=()):
        """The file's units with those of its includes (ValueError: not collmodel/6, an include
        missing, changed (sha256) or in a cycle, a unit twice in one file)."""
        from . import modelfile
        real = os.path.realpath(path)
        if real in _stack:
            raise ValueError("%s: include cycle: %s" % (path, " -> ".join(_stack[_stack.index(real):] + (real,))))
        fmt = cls.format_of(path)
        if fmt != FORMAT:
            raise ValueError("%s: %s; the tools read only %s: convert it once with tools/convert_legacy.py"
                             % (path, "a %s file" % fmt if fmt else "not a model file", FORMAT))
        units, includes = modelfile.read_all(path)
        self = cls([Model.from_dict(u, path) for u in units], includes)
        self.path = path
        self.resolve(_stack + (real,))
        return self

    def resolve(self, _stack=()):
        """Load the included files (paths relative to self.path) into included, origin and
        overrides; ValueError as load."""
        path = self.path
        self.included, self.origin, self.overrides = [], {}, []
        if not _stack:
            _stack = (os.path.realpath(path),)
        seen = {}
        for u in self.local:
            k = tag_key(u.tags)
            if k in seen:
                raise ValueError("%s: unit %s twice" % (path, tag_str(u.tags)))
            seen[k] = u
        at = {}                             # tag_key -> index in self.included
        for inc in self.includes:
            sub_path = os.path.normpath(os.path.join(os.path.dirname(path), inc["path"]))
            try:
                if inc.get("sha256"):
                    have = hashlib.sha256(open(sub_path, "rb").read()).hexdigest()
                    if have != inc["sha256"]:
                        raise ValueError("%s: include %s: its sha256 is %s, not %s (the file changed)"
                                         % (path, inc["path"], have, inc["sha256"]))
                sub = ModelFile.load(sub_path, _stack)
            except OSError as e:
                raise ValueError("%s: include %s: %s" % (path, inc["path"], e))
            self.overrides += [o for o in sub.overrides if o not in self.overrides]
            for u in sub.units:
                k, src = tag_key(u.tags), sub.origin_of(u.tags)
                if k not in at:
                    at[k] = len(self.included)
                    self.included.append(u)
                elif os.path.realpath(self.origin[k]) != os.path.realpath(src):
                    self._override(self.included[at[k]], self.origin[k], u, src)
                    self.included[at[k]] = u
                self.origin[k] = src
        for k, u in seen.items():
            if k in at:
                self._override(self.included[at[k]], self.origin[k], u, path)

    def _override(self, old, old_file, new, new_file):
        libs = [sorted({j["library"] for j in u.jobs if j.get("library")}) for u in (old, new)]
        self.overrides.append({"tags": dict(new.tags), "file": new_file, "replaced": old_file,
                               "library": libs if libs[0] and libs[1] and libs[0] != libs[1] else None})

    def report_lines(self):
        """One line per overridden unit, and a warning where the two units' jobs ran other MPICH
        libraries (MPI_Get_library_version, where recorded)."""
        out = []
        for o in self.overrides:
            out.append("override: %s from %s replaces the unit of %s" % (tag_str(o["tags"]), o["file"], o["replaced"]))
            if o["library"]:
                out.append("warning: %s: the replaced unit ran %s, the new one %s"
                           % (tag_str(o["tags"]), " | ".join(o["library"][0]), " | ".join(o["library"][1])))
        return out

    def flat(self):
        """The same units without includes (every unit local): a self-contained file."""
        return ModelFile(self.units)

    def save(self, path):
        """Always as collmodel/6 text, whatever the path's extension: the include lines and the
        local units. A relative include of a file loaded from another directory is rewritten
        relative to path (it names the same file)."""
        from . import modelfile
        created = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        includes = self.includes
        if self.path and os.path.dirname(os.path.abspath(self.path)) != os.path.dirname(os.path.abspath(path)):
            old, new = (os.path.dirname(os.path.abspath(x)) for x in (self.path, path))
            includes = [dict(i, path=i["path"] if os.path.isabs(i["path"]) else
                             os.path.relpath(os.path.join(old, i["path"]), new)) for i in self.includes]
        text = modelfile.dumps([u.to_dict() for u in self.local], created, includes)
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            f.write(text)
        os.replace(tmp, path)

    def select(self, sel=None):
        return [u for u in self.units if tags_match(u.tags, sel)]

    def unit(self, sel=None):
        """The one unit sel selects (ValueError if none or several, listing the units)."""
        found = self.select(sel)
        if len(found) == 1:
            return found[0]
        units = "; ".join(tag_str(u.tags) for u in self.units) or "none"
        raise ValueError("%s units select %s (the file's units: %s)"
                         % ("no" if not found else "several", ",".join("%s=%s" % kv for kv in (sel or {}).items())
                            or "the only unit", units))

    def get(self, tags):
        k = tag_key(tags)
        return next((u for u in self.units if tag_key(u.tags) == k), None)

    def put(self, unit):
        """Make the unit a local one, replacing a local unit with the same tags or overriding an
        included one; True if it replaced or overrides one."""
        k = tag_key(unit.tags)
        for i, u in enumerate(self.local):
            if tag_key(u.tags) == k:
                self.local[i] = unit
                return True
        self.local.append(unit)
        return any(tag_key(u.tags) == k for u in self.included)

    def add_include(self, target, at):
        """Include the model file target in this file, to be written at path at: its path relative
        to at, and its sha256. False if the file includes target already."""
        base = os.path.dirname(os.path.abspath(at))
        if any(os.path.realpath(os.path.join(base, i["path"])) == os.path.realpath(target) for i in self.includes):
            return False
        self.includes.append({"path": os.path.relpath(os.path.abspath(target), base),
                              "sha256": hashlib.sha256(open(target, "rb").read()).hexdigest()})
        return True
