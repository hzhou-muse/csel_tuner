"""Building variants and models in tests: algorithms named as the old model file's info dicts did."""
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
    """A select_variant; algorithms: {name: info} as model() takes them."""
    v = select_variant(tags or default_tags(coll, launch), layouts, {} if domain is None else domain, conditions)
    for name, info in (algorithms or {}).items():
        model(v, name, info)
    return v


def model(v, name, info=None, tree=None):
    """The variant's model of an algorithm, from an info dict {"leaf", "restrictions", "inner",
    "params" (a theta point), "param_map" (its to_dict())}; tree: the inner selection's text of a
    compositional one."""
    info = info or {}
    keys = {}
    if info.get("leaf"):
        keys["func_name"] = info["leaf"]
    if info.get("restrictions"):
        keys["restrictions"] = ",".join(info["restrictions"])
    if info.get("inner"):
        keys["inner"] = ",".join(info["inner"])
    theta = param_map.from_dict(name, info["param_map"]) if info.get("param_map") else info.get("params")
    entry = catalog_entry(v.coll, name, keys)
    inner = coll_algo.auto(v.coll, tree) if tree and entry.inner else None
    return v.model(coll_algo(entry, theta, inner))


def named(v, name):
    """The variant's current model of that name, else a new one of a bare entry."""
    return v.current(name) or model(v, name)


def load(path, sel=None):
    """The one variant of a model file that sel selects."""
    return one(model_file.load(path), sel)


def save(path, *variants, includes=()):
    model_file.save(path, list(variants), includes)


def measurements(v):
    """Every measurement of the variant with its algorithm's name ("alg"), model by model."""
    return [dict(r, alg=x.name) for x, r in v.records()]


def curves(v):
    """{name: {layout: curve}} of the fitted models."""
    return {n: x.fit.curves for n, x in v.fitted().items()}
