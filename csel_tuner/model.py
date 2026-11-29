"""The model file: its variants (variant.py), and the files it includes. Written and read as
collmodel/6 text (.model, modelfile.py), the only format; older JSON files (collmodel/3, /4, /5)
convert once with tools/convert_legacy.py. A file may include others and override some of their
variants (ModelFile).

    f = ModelFile.load("models.model")    # every variant, with those of the files it includes
    v = f.unit({"coll": "bcast"})         # the one variant these tags select
    f.put(v); f.save("models.model")      # add or replace the variant with v's tags

variant_from_v6 / variant_to_v6 convert a variant to and from the unit dict of a collmodel/6 file
(modelfile.py): there, a unit has one @algo section per algorithm name, its records naming the
inner selection they ran under, and info its catalog entry, theta ("params" or "param_map").
"""
import datetime
import hashlib
import json
import os

import numpy as np

from .algo_model import algo_fit
from .algo_params import param_map
from .coll_algo import catalog_entry, coll_algo, file_hash
from .kinds import RECIPES, canon_condition
from .variant import select_variant, tag_key, tag_str, tags_match

FORMAT = "collmodel/6"          # the text .model file (modelfile.py); the only format (older: tools/convert_legacy.py)
FIT_VERSION = 2          # 2: the penalty a(m) of each algorithm stored; 1 refits it on load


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
        self = cls([variant_from_v6(u, path) for u in units], includes)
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
        text = modelfile.dumps([variant_to_v6(u) for u in self.local], created, includes)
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


# ---- collmodel/6 unit dicts --------------------------------------------------------


def variant_from_v6(d, path=""):
    """A select_variant from a collmodel/6 unit dict (modelfile.read). An algorithm's records under
    other inner selections than its curves' go to models of their own (one coll_algo per inner
    selection); its prechecks to the model with its curves (else its first)."""
    tags = {k: v for k, v in d["tags"].items() if k != "variant"}
    tags.update(d["tags"].get("variant", {}))
    tags = dict({"coll": tags.pop("coll")}, **tags)
    op = tags["coll"]
    v = select_variant(tags, d["layouts"], d["domain"], [canon_condition(c) for c in d["conditions"]])
    v.masks = {(n, q): m for n, q, m in d["layout_masks"]}
    v.notes, v.runs = list(d.get("notes", [])), list(d.get("runs", []))
    data, fit = d["data"], d["fit"]
    v.jobs = list(data["jobs"])
    if fit.get("version") not in (1, FIT_VERSION):
        raise ValueError("%s: fit version %s, this tool has %d" % (path, fit.get("version"), FIT_VERSION))
    trees = data["inner_files"]
    names = list(d["algorithms"])
    for r in data["measurements"] + data["prechecks"]:
        if r["alg"] not in names:
            names.append(r["alg"])
    for a in list(fit["curves"]) + list(fit.get("penalty", {})) + list(fit.get("inner", {})):
        if a not in names:
            names.append(a)
    for name in names:
        info = d["algorithms"].get(name) or {}
        keys = {}
        if info.get("leaf"):
            keys["func_name"] = info["leaf"]
        if info.get("restrictions"):
            keys["restrictions"] = ",".join(canon_condition(r) for r in info["restrictions"])
        if info.get("inner"):
            keys["inner"] = ",".join(info["inner"])
        entry = catalog_entry(op, name, keys)
        stale = None
        try:
            theta = param_map.from_dict(name, info["param_map"]) if info.get("param_map") else info.get("params")
        except ValueError:
            if tags.get("kind") != "param_map":
                raise
            theta, stale = None, info["param_map"]     # a param-map unit of another rule version: --refit
        fit_inner = fit.get("inner", {}).get(name)

        def algo_under(h):
            if not entry.inner or h is None:
                return coll_algo(entry, theta)
            if h not in trees:
                raise ValueError("%s: %s: inner selection %s is not in the unit" % (path, name, h))
            return coll_algo(entry, theta, inner=coll_algo.auto(op, trees[h]))
        primary = v.model(algo_under(fit_inner))
        if stale is not None:
            primary.stale_map = stale
        for r in data["measurements"]:
            if r["alg"] == name:
                x = v.model(algo_under(r.get("inner"))) if entry.inner else primary
                x.data.meas.append({k: val for k, val in r.items() if k not in ("alg", "inner")})
        for r in data["prechecks"]:
            if r["alg"] == name:
                primary.data.pre.append({k: val for k, val in r.items() if k != "alg"})
        if fit["curves"].get(name):
            # a curve belongs to the inner selection of the latest measurement at its layout, else fit_inner's
            at = {}
            for r in data["measurements"]:
                if r["alg"] == name and r.get("inner") and not r.get("anchor") and not r.get("growth"):
                    at[(r["N"], r["ppn"])] = r["inner"]
            p = fit.get("penalty", {}).get(name)
            owners = {}
            for c in fit["curves"][name]:
                lay = (c["N"], c["ppn"])
                x = v.model(algo_under(at.get(lay, fit_inner))) if entry.inner else primary
                owners.setdefault(x.key(), (x, {}))[1][lay] = np.array(c["log2_t"])
            for x, curves in owners.values():
                pen = None if p is None or len(owners) > 1 else {True: p["intra"], False: p["inter"]}
                x.fit = algo_fit(d["sizes"], curves, pen)
    return v


def variant_to_v6(v):
    """The collmodel/6 unit dict of a select_variant (what modelfile.dumps writes): one section per
    algorithm name, its models' curves together (fitted()); ValueError for two models of one name
    under the same inner selection."""
    r6 = lambda x: [round(float(y), 6) for y in x]
    rn = lambda x: None if x is None else r6(x)
    fitted = v.fitted()
    tags = {"coll": v.coll, "variant": {k: v.tags[k] for k in RECIPES if k in v.tags}}
    tags.update({k: val for k, val in v.tags.items() if k != "coll" and k not in RECIPES})
    algorithms, meas, pre, trees = {}, [], [], {}
    fit = {"version": FIT_VERSION, "inner": {}, "curves": {}, "penalty": {}}
    for name in v.names():
        xs = v.by_name(name)
        main = fitted.get(name) or xs[0]
        e, algo = main.algo.entry, main.algo
        info = {"leaf": e.keys.get("func_name"), "restrictions": algo.restrictions,
                "mask": algo.mask(v.conditions), "inner": [str(i) for i in e.inner]}
        if isinstance(algo.theta, dict):
            info["params"] = algo.theta
        elif algo.theta is not None:
            info["param_map"] = algo.theta.to_dict()
        elif getattr(main, "stale_map", None):
            info["param_map"] = main.stale_map
        algorithms[name] = info
        inner_of = {}
        for x in xs:
            h = None
            if x.algo.inner is not None and x.algo.inner.tree is not None:
                h = file_hash(x.algo.inner.tree)
                trees[h] = x.algo.inner.tree
            if h in inner_of:
                raise ValueError("%s: %s: models %s and %s in one collmodel/6 section"
                                 % (tag_str(v.tags), name, inner_of[h].key(), x.key()))
            inner_of[h] = x
            meas += [dict(r, alg=name, **({"inner": h} if h else {})) for r in x.data.meas]
            pre += [dict(r, alg=name) for r in x.data.pre]
        if name in fitted:
            f = fitted[name].fit
            last = [x for x in xs if x.has_fit][-1]
            h = next((k for k, x in inner_of.items() if x is last), None)
            if h:
                fit["inner"][name] = h
            fit["curves"][name] = [{"N": l[0], "ppn": l[1], "log2_t": r6(c)} for l, c in sorted(f.curves.items())]
            p = f.layout_model().a
            fit["penalty"][name] = {"intra": rn(p[True]), "inter": rn(p[False])}
    return {
        "tags": tags, "what": "%s-latency" % v.coll,
        "sizes": v.sizes, "domain": v.domain, "layouts": [list(l) for l in v.layouts],
        "conditions": v.conditions, "algorithms": algorithms,
        "layout_masks": [[l[0], l[1], v.masks.get(l, 0)] for l in v.layouts],
        "left_out": v.left_out(), "notes": v.notes,
        "data": {"jobs": v.jobs, "measurements": meas, "prechecks": pre, "inner_files": trees},
        "fit": fit, "runs": v.runs,
    }
