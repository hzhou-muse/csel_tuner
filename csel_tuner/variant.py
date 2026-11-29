"""The context of one collective under one variant: the frame, jobs and runs its algorithm models
share, and the restriction sets.

    v = select_variant(default_tags("bcast"), layouts, domain, conditions)
    x = v.model(coll_algo(entry))          # the variant's algo_model of that algorithm (new: empty)
    v.update_masks(algos); v.sets()        # {restriction mask: [layouts]}
    v.set_models(mask)                     # the fitted models allowed in a set
    v.merge(later)                         # a later block of the same variant onto this one

coll_variant: one collective under one variant (docs/design.md, section 15)
    - tags: coll and every condition that defines a performance model (variant: the input
      conditions, launch, datatype, counts), flat; tag_key(tags) names it
    - frame: layouts, domain, conditions (the restriction names, bit k = conditions[k])
    - jobs (one per execution), runs (one per collmodel run), notes
    - models {coll_algo key: model_class}; sizes: the grid of their fits
select_variant(coll_variant): for selection; masks per layout (from the prechecks) -> sets()
param_variant(coll_variant): for a parameter model; its models are algo_param_model
tags: default_tags(), tag_key(), tag_str(), tags_match(), parse_sel(), input_conditions()
"""
import json

from .algo_model import algo_data, algo_fit, algo_model, algo_param_model
from .kinds import RECIPES, datatype, is_v, run_variant
from .restrict import infer_mask, mem_known


class coll_variant:
    """One collective under one variant: the frame and records its algorithm models share."""

    model_class = None

    def __init__(self, tags, layouts=(), domain=None, conditions=()):
        self.tags = dict(tags)
        self.layouts = sorted(tuple(l) for l in layouts)
        self.domain = domain if domain is not None else {}
        self.conditions = list(conditions)
        self.models = {}                # coll_algo key -> model_class, in the order added
        self.jobs = []                  # [{...}], a record's "job" is an index here
        self.runs = []                  # one per collmodel run: settings, stop, estimate
        self.notes = []
        self.origin = None              # the file it was loaded from (model_file)

    @property
    def coll(self):
        return self.tags["coll"]

    op = coll

    @property
    def launch(self):
        return self.tags["launch"]

    mem = launch

    def key(self):
        return tag_key(self.tags)

    # ---- models ----------------------------------------------------------

    def model(self, algo):
        """The model (model_class) of a coll_algo, added (empty) if the variant has none."""
        k = algo.key()
        if k not in self.models:
            self.models[k] = self.model_class(algo)
        return self.models[k]

    def add(self, x):
        """Add a model (replacing one with its key)."""
        self.models[x.key()] = x
        return x

    def by_name(self, name):
        """The models of the algorithm of that name (several: other theta or inner selections)."""
        return [x for x in self.models.values() if x.name == name]

    def names(self):
        """The algorithm names, in the order of their first model."""
        return list(dict.fromkeys(x.name for x in self.models.values()))

    @property
    def sizes(self):
        """The size grid of the models' fits ([] without a fit); ValueError if they differ."""
        grids = {tuple(x.fit.sizes) for x in self.models.values() if getattr(x.fit, "sizes", None)}
        if len(grids) > 1:
            raise ValueError("%s: its fits have %d size grids" % (tag_str(self.tags), len(grids)))
        return list(grids.pop()) if grids else []

    def add_job(self, job):
        self.jobs.append(job)
        return len(self.jobs) - 1

    def records(self, kind="meas"):
        """Every model's records of a kind ("meas" or "precheck"), each with its model: [(model, rec)]."""
        return [(x, r) for x in self.models.values() for r in getattr(x.data, kind)]

    # ---- frame -----------------------------------------------------------

    def extend_layouts(self, lays):
        """Layouts beyond the variant's (a job on a larger allocation)."""
        self.layouts = sorted(set(self.layouts) | {tuple(l) for l in lays})
        self.domain["N"][1] = max(self.domain["N"][1], max(n for n, _ in self.layouts))

    def trim_layouts(self, lays):
        """Forget those of lays where nothing was fitted (a run cut short)."""
        have = set(self.measured_layouts())
        drop = {tuple(x) for x in lays} - have
        self.layouts = [l for l in self.layouts if l not in drop]
        self.domain["N"][1] = max(n for n, _ in self.layouts)

    def measured_layouts(self):
        """The layouts where some model has a curve."""
        return sorted({l for x in self.models.values() if x.fit is not None for l in getattr(x.fit, "curves", {})})

    # ---- merge -----------------------------------------------------------

    def merge(self, later):
        """A later block of the same variant onto this one: its jobs and runs appended (a job or run
        both have, once; its job indices mapped), each model merged onto the one with its key
        (model_class.merge) or added, layouts and domain the union. ValueError if the tags differ or
        the conditions do not extend each other."""
        if later.key() != self.key():
            raise ValueError("merge: %s onto %s" % (tag_str(later.tags), tag_str(self.tags)))
        if later.conditions != self.conditions:
            short, long_ = sorted((self.conditions, later.conditions), key=len)
            if long_[:len(short)] != short:
                raise ValueError("%s: conditions %s and %s" % (tag_str(self.tags), self.conditions, later.conditions))
            self.conditions = list(long_)
        jobmap = {}                     # later's job index -> this one's (a job both have: once)
        for i, j in enumerate(later.jobs):
            if j in self.jobs:
                jobmap[i] = self.jobs.index(j)
            else:
                jobmap[i] = len(self.jobs)
                self.jobs.append(j)
        for r in later.runs:
            r = dict(r, jobs=[jobmap[j] for j in r["jobs"]]) if "jobs" in r else r
            if r not in self.runs:
                self.runs.append(r)
        self.notes += [n for n in later.notes if n not in self.notes]
        for k, x in later.models.items():
            if k in self.models:
                self.models[k].merge(x, jobmap)
            else:
                y = self.model_class(x.algo, fit=x.fit)
                y.data.merge(x.data, jobmap, y.meas_key)
                self.models[k] = y
        self.layouts = sorted(set(self.layouts) | set(later.layouts))
        for k, (lo, hi) in later.domain.items():
            if k in self.domain:
                self.domain[k] = [min(self.domain[k][0], lo), max(self.domain[k][1], hi)]
            else:
                self.domain[k] = [lo, hi]

    def __repr__(self):
        return "%s(%s)" % (type(self).__name__, tag_str(self.tags))


class select_variant(coll_variant):
    """A coll_variant for selection: each layout's restriction mask (the conditions true there,
    from the prechecks) and the restriction sets they form."""

    model_class = algo_model

    def __init__(self, tags, layouts=(), domain=None, conditions=()):
        super().__init__(tags, layouts, domain, conditions)
        self.masks = {}                 # layout -> restriction mask
        self._views = {}                # name -> (signature, joint algo_model), fitted()

    def merge(self, later):
        """coll_variant.merge, then the masks from the merged prechecks (later's where none)."""
        super().merge(later)
        self.masks.update(later.masks)
        if any(x.data.precheck for x in self.models.values()):
            self.update_masks([x.algo for x in self.models.values()])

    def refit(self):
        """Every fit from its model's data (algo_fit.refit, on its grid), so the fits a model file
        holds are a function of its data. A model without a fit (left out, or measured under an
        earlier inner selection) stays without one; a fit without plain measurements (imported)
        stays as it is."""
        for x in self.models.values():
            if x.fit is not None and x.data.plain():
                x.fit = algo_fit.refit(x.data, x.fit.sizes)

    def fitted(self):
        """{name: algo_model} of the algorithms with curves, the view selection uses: a name's one
        fitted model, or of several (other inner selections at other layouts) a joint view, their
        curves together (a later model's at a layout where two have one)."""
        out = {}
        for name in self.names():
            xs = [x for x in self.by_name(name) if x.has_fit]
            if len(xs) == 1:
                out[name] = xs[0]
            elif xs:
                out[name] = self._joint(name, xs)
        return out

    def _joint(self, name, xs):
        sig = tuple((x.key(), tuple((l, id(c)) for l, c in sorted(x.fit.curves.items()))) for x in xs)
        have = self._views.get(name)
        if have is None or have[0] != sig:
            if len({tuple(x.fit.sizes) for x in xs}) > 1:
                raise ValueError("%s: the fits of %s have other size grids" % (tag_str(self.tags), name))
            curves = {}
            for x in xs:
                curves.update(x.fit.curves)
            data = algo_data([r for x in xs for r in x.data.meas], [r for x in xs for r in x.data.precheck])
            have = self._views[name] = (sig, algo_model(xs[-1].algo, data, algo_fit(xs[-1].fit.sizes, curves)))
        return have[1]

    def owner(self, name, lay):
        """The model of that name with a curve at lay (the latest), else None."""
        xs = [x for x in self.by_name(name) if x.has_fit and tuple(lay) in x.fit.curves]
        return xs[-1] if xs else None

    def current(self, name):
        """The model of that name with curves, else its latest model, else None."""
        xs = self.by_name(name)
        fit = [x for x in xs if x.has_fit]
        return fit[-1] if fit else xs[-1] if xs else None

    def predict(self, name, n, ppn):
        """log2 T of the fitted model of that name at every grid size of a layout (KeyError: none)."""
        return self.fitted()[name].predict(n, ppn)

    def mask_of(self, name):
        """The restriction mask of the algorithm of that name (current())."""
        x = self.current(name)
        return x.algo.mask(self.conditions) if x else 0

    def leaf(self, name):
        return self.current(name).algo.leaf

    def left_out(self):
        """The names of the algorithms with a failed precheck their restrictions do not explain
        (algo_model.left_out): never selected, and kept without a fit (update_masks)."""
        return sorted({x.name for x in self.models.values() if x.left_out(self.conditions, self.masks)})

    def feasible(self):
        """{layout: names of the algorithms that ran there}: the latest precheck of each model."""
        out = {l: set() for l in self.layouts}
        for x in self.models.values():
            for lay, ok in x.data.last_prechecks().items():
                if ok:
                    out.setdefault(lay, set()).add(x.name)
        return out

    def prechecked(self, name, lay):
        return any(x.data.prechecked(lay) for x in self.by_name(name))

    def anchor_mask(self, lay, algs):
        """The conditions at a layout outside the variant (growth anchors only), from its precheck."""
        on, off = mem_known(self.conditions, self.launch)
        m, _ = infer_mask(self.feasible().get(tuple(lay), set()), algs, self.conditions)
        self.masks[tuple(lay)] = (m | on) & ~off
        return self.masks[tuple(lay)]

    def update_masks(self, algs):
        """Masks from the prechecks: the conditions true at each layout, inferred from which of the
        algorithms (catalog_entry or coll_algo objects) ran; then the fit of an algorithm that is
        left out under them is dropped (selection never uses it; its measurements can refit it).
        Returns notes."""
        feas, notes = self.feasible(), []
        on, off = mem_known(self.conditions, self.launch)
        for lay in self.layouts:
            m, undecided = infer_mask(feas.get(lay, set()), algs, self.conditions)
            undecided &= ~(on | off)
            self.masks[lay] = (m | on) & ~off
            if undecided:
                notes.append("N=%d ppn=%d: conditions %s not decided by the algorithms, taken as false" % (
                    lay[0], lay[1], ",".join(self.conditions[k] for k in range(len(self.conditions))
                                             if undecided >> k & 1)))
        for x in self.models.values():
            if x.fit is not None and x.left_out(self.conditions, self.masks):
                x.fit = None
                notes.append("%s: left out (a precheck failed where its restrictions hold); its fit dropped"
                             % x.key())
        return notes

    def sets(self):
        """{mask: [layouts]}: set 0 is every layout (the run-time fallback); a set S != 0 the
        layouts whose mask is exactly S."""
        out = {0: list(self.layouts)}
        for lay in self.layouts:
            m = self.masks.get(lay, 0)
            if m:
                out.setdefault(m, []).append(lay)
        return out

    def set_models(self, mask):
        """The fitted models allowed in a set (their mask a subset of it), none left out."""
        return [x for x in self.fitted().values()
                if x.algo.allowed(self.conditions, mask) and not x.left_out(self.conditions, self.masks)]

    def set_algs(self, mask):
        """The names of set_models(mask)."""
        return [x.name for x in self.set_models(mask)]


class param_variant(coll_variant):
    """A coll_variant of a parameter model file: its models are algo_param_model."""

    model_class = algo_param_model


# ---- a collection of variants ------------------------------------------------------


def select(variants, sel=None):
    """The variants whose tags match sel ({tag: value})."""
    return [v for v in variants if tags_match(v.tags, sel)]


def one(variants, sel=None):
    """The one variant sel selects (ValueError if none or several, listing the variants)."""
    found = select(variants, sel)
    if len(found) == 1:
        return found[0]
    raise ValueError("%s units select %s (the file's units: %s)"
                     % ("no" if not found else "several", ",".join("%s=%s" % kv for kv in (sel or {}).items())
                        or "the only unit", "; ".join(tag_str(v.tags) for v in variants) or "none"))


def find(variants, tags):
    """The variant with these tags, or None."""
    k = tag_key(tags)
    return next((v for v in variants if v.key() == k), None)


def put(variants, v):
    """Replace the variant with v's tags by v, else append it; True if it replaced one."""
    for i, u in enumerate(variants):
        if u.key() == v.key():
            variants[i] = v
            return True
    variants.append(v)
    return False


# ---- tags ------------------------------------------------------------------------


def default_tags(coll, launch="host", inplace=False, counts="uniform"):
    """A variant's tags from how mpisrv measured it (MPI_SUM, its datatype for the collective)."""
    tags = dict({"coll": coll}, **run_variant(coll, inplace))
    tags.update(datatype=datatype(coll), launch=launch)
    if is_v(coll):
        tags["counts"] = counts
    return tags


def input_conditions(tags):
    """{input condition: value} of a variant's tags (kinds.RECIPES)."""
    return {k: tags[k] for k in RECIPES if k in tags}


def tag_key(tags):
    return json.dumps(tags, sort_keys=True)


def tag_str(tags):
    """e.g. "allgatherv inplace=1 counts=linear datatype=byte launch=host": coll, the input
    conditions, the other tags."""
    v = " ".join("%s=%s" % (k, tags[k]) for k in sorted(input_conditions(tags)))
    rest = " ".join("%s=%s" % (k, tags[k]) for k in sorted(tags) if k != "coll" and k not in RECIPES)
    return " ".join(x for x in (tags.get("coll", "?"), v, rest) if x)


def tags_match(tags, sel):
    """sel: {key: value} over the tags (values compared as strings)."""
    for k, v in (sel or {}).items():
        if k not in tags or str(tags[k]) != str(v):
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
