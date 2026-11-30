import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "tools"))

from csel_tuner.algo_params import param_map  # noqa: E402
from csel_tuner.coll_algo import catalog_entry, coll_algo  # noqa: E402
from csel_tuner import model_file  # noqa: E402
from csel_tuner.variant import default_tags, one, select_variant  # noqa: E402


def variant(coll, layouts, domain=None, conditions=(), launch="host", tags=None, algorithms=None):
    v = select_variant(tags or default_tags(coll, launch), layouts, {} if domain is None else domain, conditions)
    for name, info in (algorithms or {}).items():
        model(v, name, info)
    return v


def model(v, name, info=None, tree=None):
    info = info or {}
    keys = {}
    if info.get("leaf"):
        keys["func_name"] = info["leaf"]
    if info.get("restrictions"):
        keys["restrictions"] = ",".join(info["restrictions"])
    if info.get("inner"):
        keys["inner"] = ",".join(info["inner"])
    theta = param_map.from_dict(name, info["param_map"], v.coll) if info.get("param_map") else info.get("params")
    entry = catalog_entry(v.coll, name, keys)
    inner = coll_algo.auto(v.coll, tree) if tree and entry.inner else None
    return v.model(coll_algo(entry, theta, inner))


def named(v, name):
    return v.current(name) or model(v, name)


def load(path, sel=None):
    return one(model_file.load(path), sel)


def save(path, *variants, includes=()):
    model_file.save(path, list(variants), includes)


def measurements(v):
    return [dict(r, alg=x.name) for x, r in v.records()]


def curves(v):
    return {n: x.fit.curves for n, x in v.fitted().items()}


def synthetic(*args, check=True):
    import subprocess
    alloc = ([] if "--nodes" in args else ["--nodes", "32"]) + ([] if "--ppn" in args else ["--ppn", "96"])
    return subprocess.run([sys.executable, os.path.join(REPO, "bin", "collmodel"), "--synthetic", *alloc, *args],
                          check=check, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)


def true_regret(path, seed=0, best_of=None):
    import numpy as np
    from csel_tuner.synthetic import synthetic_server
    m = load(path)
    srv = synthetic_server(m.coll, m.launch, seed)
    algs = list(m.fitted())
    t = lambda names, n, q: np.array([[srv.truth(a, n, q, s) for s in m.sizes] for a in names])
    lr = []
    for n, q in m.layouts:
        P = np.array([m.predict(a, n, q) for a in algs])
        best = t(best_of or algs, n, q).min(axis=0)
        lr += list(np.log(t(algs, n, q)[np.argmin(P, axis=0), np.arange(len(m.sizes))] / best))
    return float(np.exp(np.mean(lr)))
