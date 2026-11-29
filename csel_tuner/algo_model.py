"""The performance model of one algorithm under its variant: what was measured and what was fitted.

    x = algo_model(coll_algo(entry))                   # empty: no data, no fit
    x.data.add_meas(job, 2, 4, 1024, t_us, wall_us)    # a measurement (N=2, ppn=4, m=1024)
    x.data.add_precheck(job, 2, 4, True)               # a precheck
    x.fit = algo_fit.refit(x.data, sizes)              # curves through the measurements
    x.predict(8, 96)                                   # log2 T at every size of x.fit.sizes
    x.merge(later)                                     # later measurements replace earlier ones, then refit

Two kinds of model, each everything known about one coll_algo in its variant (docs/design.md,
section 15): algo (the coll_algo; key() is its key in the variant), data and fit, independent and
either empty.
algo_model: for selection, the algorithm's time; its theta is part of algo; fit = algo_fit
algo_param_model: for a parameter model file; each measurement carries its parameters; fit = param_map
algo_data: the records: meas (measurements) and precheck (prechecks)
    - merge(): measurements by the model's meas_key; a later block replaces all earlier ones at a
      key, prechecks by layout
algo_fit: curves {layout: log2 T on its size grid} and the penalty -> single.LayoutModel
    - refit(): the curves as a function of the measurements alone, independent of the order they
      were taken in (docs/design.md, section 12.6): the fit of a model file is refit(data)
"""
import numpy as np

from .single import LayoutModel, pchip_log

PRIOR_MIN = 3       # other layouts of its class that give a layout a cross-layout prior (refit)


class algo_model:
    """The time model of one coll_algo under its variant, for selection: algo, data (algo_data) and
    fit (algo_fit or None)."""

    def __init__(self, algo, data=None, fit=None):
        self.algo = algo
        self.data = data if data is not None else algo_data()
        self.fit = fit

    def key(self):
        return self.algo.key()

    @property
    def name(self):
        return self.algo.name

    @staticmethod
    def meas_key(r):
        return (r["N"], r["ppn"], r["m"], record_kind(r))

    def merge(self, later, jobmap=None):
        """later's records onto this one's (algo_data.merge; later's job indices mapped by jobmap,
        {} or None: kept). Curves never merge: later's fit replaces this one's where later has every
        measurement key this one has (it was fitted on all of them, e.g. a later block of the whole
        variant); with measurements in both otherwise, the curves are refit on the grid (this
        fit's, else later's)."""
        mine = {self.meas_key(r) for r in self.data.meas}
        covers = mine <= {self.meas_key(r) for r in later.data.meas}
        grid = (self.fit or later.fit).sizes if (self.fit or later.fit) else None
        self.data.merge(later.data, jobmap, self.meas_key)
        if later.fit is not None and covers:
            self.fit = later.fit
        elif mine and later.data.meas and grid is not None:
            self.fit = algo_fit.refit(self.data, grid)
        elif later.fit is not None:
            self.fit = later.fit

    @property
    def has_fit(self):
        return self.fit is not None and bool(self.fit.curves)

    def set_curve(self, lay, curve, sizes):
        """A curve at lay on the grid sizes, into the fit (made on the first curve)."""
        if self.fit is None:
            self.fit = algo_fit(sizes)
        elif list(sizes) != self.fit.sizes:
            raise ValueError("%s: a curve on another size grid" % self.key())
        self.fit.set_curve(lay, curve)

    def left_out(self, bits, masks):
        """Whether its latest precheck failed at a layout whose restriction mask allows it (a failure
        its restrictions do not explain; an unrestricted algorithm: any failure). bits: the
        condition names; masks: {layout: mask}, 0 where it has none."""
        return any(not ok and self.algo.allowed(bits, masks.get(lay, 0))
                   for lay, ok in self.data.last_prechecks().items())

    def predict(self, n, ppn):
        return self.fit.predict(n, ppn)

    def __repr__(self):
        return "algo_model(%s)" % self.key()


class algo_param_model:
    """The parameter model of one coll_algo (the name alone) under its variant: algo, data
    (algo_data; each measurement carries the parameters it ran with, "params") and fit (the
    param_map calibrated from them, or None)."""

    def __init__(self, algo, data=None, fit=None):
        self.algo = algo
        self.data = data if data is not None else algo_data()
        self.fit = fit

    def key(self):
        return self.algo.key()

    @property
    def name(self):
        return self.algo.name

    @staticmethod
    def meas_key(r):
        return (r["N"], r["ppn"], r["m"], record_kind(r), tuple(sorted((r.get("params") or {}).items())))

    def merge(self, later, jobmap=None):
        """later's records onto this one's (algo_data.merge); later's map, if any, replaces this one's."""
        self.data.merge(later.data, jobmap, self.meas_key)
        if later.fit is not None:
            self.fit = later.fit

    def __repr__(self):
        return "algo_param_model(%s)" % self.key()


def record_kind(r):
    """plain, anchor (a drift anchor) or growth (a growth anchor); the fit uses plain ones only."""
    return "anchor" if r.get("anchor") else "growth" if r.get("growth") else "plain"


class algo_data:
    """The records of one algorithm: meas [{"N", "ppn", "m", "t_us", "wall_us", "job", "anchor"?,
    "growth"?, "params"?}] and precheck [{"N", "ppn", "ok", "msg", "job"}], each in its order. "job" is
    an index into the variant's jobs."""

    def __init__(self, meas=None, precheck=None):
        self.meas = list(meas or [])
        self.precheck = list(precheck or [])

    def add_meas(self, job, n, ppn, m, t_us, wall_us, anchor=False, growth=False, params=None):
        """anchor: a drift anchor (an earlier job's point remeasured); growth: a growth anchor (a
        fixed point for scaling fits); params: the parameters the request set, if any."""
        rec = {"N": n, "ppn": ppn, "m": int(m), "t_us": [round(float(t), 4) for t in t_us],
               "wall_us": round(float(wall_us), 1), "job": job}
        if params:
            rec["params"] = dict(params)
        if anchor:
            rec["anchor"] = True
        if growth:
            rec["growth"] = True
        self.meas.append(rec)
        return rec

    def add_precheck(self, job, n, ppn, ok, msg=""):
        msg = " ".join(str(msg).split())        # one line, for the model file
        rec = {"N": n, "ppn": ppn, "ok": bool(ok), "msg": msg, "job": job}
        self.precheck.append(rec)
        return rec

    def plain(self, lay=None):
        """The plain measurements (no anchors), at lay if given."""
        return [r for r in self.meas if record_kind(r) == "plain" and (lay is None or (r["N"], r["ppn"]) == tuple(lay))]

    def values(self, lay, sizes):
        """{grid index: [log2 of each measurement's median]} at a layout, plain measurements at
        sizes of the grid only."""
        idx = {m: i for i, m in enumerate(sizes)}
        out = {}
        for r in self.plain(lay):
            if r["m"] in idx:
                out.setdefault(idx[r["m"]], []).append(float(np.log2(np.median(r["t_us"]))))
        return out

    def layouts(self):
        """The layouts with plain measurements."""
        return sorted({(r["N"], r["ppn"]) for r in self.plain()})

    def last_prechecks(self):
        """{layout: ok} of the latest precheck at each layout."""
        return {(p["N"], p["ppn"]): p["ok"] for p in self.precheck}

    def prechecked(self, lay):
        return tuple(lay) in self.last_prechecks()

    def merge(self, later, jobmap, key):
        """later's records onto these, its job indices mapped by jobmap ({later index: index}; None:
        kept): a measurement key (key(r), the model's meas_key) where later has any loses all of its
        earlier records; a layout where later has a precheck loses the earlier ones."""
        jm = (lambda j: j) if jobmap is None else jobmap.__getitem__
        moved = [dict(r, job=jm(r["job"])) for r in later.meas]
        drop = {key(r) for r in moved}
        self.meas = [r for r in self.meas if key(r) not in drop] + moved
        moved = [dict(r, job=jm(r["job"])) for r in later.precheck]
        drop = {(r["N"], r["ppn"]) for r in moved}
        self.precheck = [r for r in self.precheck if (r["N"], r["ppn"]) not in drop] + moved

    def jobs(self):
        return {r["job"] for r in self.meas + self.precheck}


class algo_fit:
    """Curves {layout: log2 T at every size of the grid} and, cached, the penalty a(m) of their
    LayoutModel (docs/design.md, section 12.1)."""

    def __init__(self, sizes, curves=None, penalty=None):
        self.sizes = [int(x) for x in sizes]
        self.curves = {tuple(l): np.asarray(c, float) for l, c in (curves or {}).items()}
        self.penalty = penalty          # {intra (bool): a(m) or None}, or None: fit on use
        self._lm = None

    @classmethod
    def refit(cls, data, sizes):
        """The curves of data's plain measurements on the grid, a function of the data alone (not
        of the order it was taken in; docs/design.md, section 12.6). The base layouts are those
        measured at both ends of the grid: their own curves are PCHIP (log-log) through the medians
        of each size, interpolation only. Every layout's curve is then the cross-layout prediction
        from the other base layouts (their LayoutModel, its penalty fitted once on all base curves;
        of its class, single-node or not, where that has PRIOR_MIN, else of all) corrected by the
        residuals at its measured sizes, held constant beyond them; with fewer base layouts, its
        own curve (a base layout's, or a partial one's held constant beyond its measured sizes):
        never an extrapolation of a layout's own points."""
        lx = np.log2(np.maximum(np.asarray(sizes, float), 1))
        last = len(sizes) - 1
        pts = {}
        for lay in data.layouts():
            v = data.values(lay, sizes)
            if v:
                k = sorted(v)
                pts[lay] = (k, [float(np.median(v[i])) for i in k])
        own = {lay: pchip_log(lx[k], y, np.clip(lx, lx[k[0]], lx[k[-1]])) for lay, (k, y) in pts.items()}
        base = {lay: own[lay] for lay, (k, _) in pts.items() if k[0] == 0 and k[-1] == last}
        a = LayoutModel(base).a if len(base) > PRIOR_MIN else None
        curves = {}
        for lay, (k, y) in pts.items():
            rest = {l: c for l, c in base.items() if l != lay}
            same = {l: c for l, c in rest.items() if (l[0] == 1) == (lay[0] == 1)}
            rest = same if len(same) >= PRIOR_MIN else rest
            if a is None or len(rest) < PRIOR_MIN:
                curves[lay] = own[lay]
                continue
            prior = LayoutModel(rest, a=a).predict(*lay)
            xq = np.clip(lx, lx[k[0]], lx[k[-1]])
            curves[lay] = pchip_log(lx[k], [yi - prior[i] for i, yi in zip(k, y)], xq) + prior
        return cls(sizes, curves)

    def set_curve(self, lay, curve):
        self.curves[tuple(lay)] = np.asarray(curve, float)
        self.penalty, self._lm = None, None

    def layouts(self):
        return sorted(self.curves)

    def layout_model(self):
        """The LayoutModel of the curves, from the stored penalty if there is one (else fitted, and
        its penalty kept)."""
        if self._lm is None:
            self._lm = LayoutModel(self.curves, a=self.penalty)
            self.penalty = dict(self._lm.a)
        return self._lm

    def predict(self, n, ppn):
        """log2 T at every grid size of a layout."""
        return self.layout_model().predict(n, ppn)
