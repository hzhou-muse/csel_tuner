import numpy as np

from .single import LayoutModel, pchip_log

PRIOR_MIN = 3       # other layouts of its class that give a layout a cross-layout prior (refit)


class algo_model:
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
        # docs/model_file.md, "Loading": curves never merge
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
        if self.fit is None:
            self.fit = algo_fit(sizes)
        elif list(sizes) != self.fit.sizes:
            raise ValueError("%s: a curve on another size grid" % self.key())
        self.fit.set_curve(lay, curve)

    def left_out(self, bits, masks):
        return any(not ok and self.algo.allowed(bits, masks.get(lay, 0))
                   for lay, ok in self.data.last_prechecks().items())

    def predict(self, n, ppn):
        return self.fit.predict(n, ppn)

    def __repr__(self):
        return "algo_model(%s)" % self.key()


class param_model:
    # one algorithm's parameter campaign (a collparam/2 unit): measurements per (theta, layout, size)
    # and the fitted param tree
    def __init__(self, algo, data=None, fit=None):
        self.algo = algo
        self.data = data if data is not None else algo_data()
        self.fit = fit

    def key(self):
        return self.algo.name

    @property
    def name(self):
        return self.algo.name

    @staticmethod
    def meas_key(r):
        return (r["N"], r["ppn"], r["m"], record_kind(r), tuple(sorted(r["theta"].items())))

    def merge(self, later, jobmap=None):
        self.data.merge(later.data, jobmap, self.meas_key)
        if later.fit is not None:
            self.fit = later.fit

    def __repr__(self):
        return "param_model(%s)" % self.name


def record_kind(r):
    return "anchor" if r.get("anchor") else "growth" if r.get("growth") else "plain"


class algo_data:
    def __init__(self, meas=None, precheck=None):
        self.meas = list(meas or [])
        self.precheck = list(precheck or [])

    def add_meas(self, job, n, ppn, m, t_us, wall_us, anchor=False, growth=False, theta=None):
        rec = {"N": n, "ppn": ppn, "m": int(m), "t_us": [round(float(t), 4) for t in t_us],
               "wall_us": round(float(wall_us), 1), "job": job}
        if theta is not None:
            rec["theta"] = dict(theta)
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
        return [r for r in self.meas if record_kind(r) == "plain" and (lay is None or (r["N"], r["ppn"]) == tuple(lay))]

    def values(self, lay, sizes):
        idx = {m: i for i, m in enumerate(sizes)}
        out = {}
        for r in self.plain(lay):
            if r["m"] in idx:
                out.setdefault(idx[r["m"]], []).append(float(np.log2(np.median(r["t_us"]))))
        return out

    def layouts(self):
        return sorted({(r["N"], r["ppn"]) for r in self.plain()})

    def last_prechecks(self):
        return {(p["N"], p["ppn"]): p["ok"] for p in self.precheck}

    def prechecked(self, lay):
        return tuple(lay) in self.last_prechecks()

    def merge(self, later, jobmap, key):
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
    def __init__(self, sizes, curves=None, penalty=None):
        self.sizes = [int(x) for x in sizes]
        self.curves = {tuple(l): np.asarray(c, float) for l, c in (curves or {}).items()}
        self.penalty = penalty          # {intra (bool): a(m) or None}, or None: fit on use
        self._lm = None

    @classmethod
    def refit(cls, data, sizes):
        # the rule and why: docs/design.md, section 11.6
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
        if self._lm is None:
            self._lm = LayoutModel(self.curves, a=self.penalty)
            self.penalty = dict(self._lm.a)
        return self._lm

    def predict(self, n, ppn):
        return self.layout_model().predict(n, ppn)
