"""algo_model: data and fit apart (either empty), the refit from measurements (the same curve as
the sampler's without a prior), the merge of a later block (measurements by key, prechecks by
layout, curves refit), left_out, and an algo_param_model's key with its parameters."""
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from csel_tuner.algo_model import algo_fit, algo_model, algo_param_model  # noqa: E402
from csel_tuner.coll_algo import catalog_entry, coll_algo  # noqa: E402
from csel_tuner.single import GridSampler, LayoutModel  # noqa: E402

SIZES = [1, 2, 4, 8, 16, 32, 64, 128, 256]


def t_of(m, n=1):
    return 5.0 + 0.01 * m * n


def test_empty_and_refit():
    x = algo_model(coll_algo(catalog_entry("bcast", "binomial", {})))
    assert x.key() == "binomial" and x.fit is None and not x.has_fit and not x.data.meas
    lay = (2, 4)
    g = GridSampler(lambda ms: [t_of(m) for m in ms], SIZES, step=4).run()
    for i in sorted(g.vals):
        x.data.add_meas(0, *lay, SIZES[i], [2 ** v for v in g.vals[i]], 10.0)
    x.data.add_meas(0, *lay, 3, [99.0], 1.0)                  # off the grid: not in the fit
    x.data.add_meas(0, *lay, 4, [1e6], 1.0, anchor=True)      # anchors: not in the fit
    x.fit = algo_fit.refit(x.data, SIZES)
    assert np.allclose(x.fit.curves[lay], g.curve())
    assert x.fit.layouts() == [lay] and x.data.layouts() == [lay]
    # a fit alone (no data) predicts
    y = algo_model(x.algo, fit=algo_fit(SIZES, {(1, 2): np.zeros(len(SIZES)), (1, 8): np.ones(len(SIZES))}))
    assert not y.data.meas and y.predict(1, 2).tolist() == [0.0] * len(SIZES)


def test_refit_from_data():
    """refit(data): order-independent; a layout measured over part of the grid takes the shape of the
    base layouts (measured at both ends) beyond its points, not an extrapolation of its own."""
    import random
    x = algo_model(coll_algo(catalog_entry("bcast", "binomial", {})))
    base = [(2, 1), (2, 4), (4, 1), (4, 4), (8, 2)]
    for n, q in base:
        for m in SIZES:
            x.data.add_meas(0, n, q, m, [t_of(m, n * q)], 1.0)
    for m in SIZES[:3]:                                     # pruned above m=4 at (8, 4)
        x.data.add_meas(1, 8, 4, m, [2 * t_of(m, 32)], 1.0)
    fit = algo_fit.refit(x.data, SIZES)
    random.Random(1).shuffle(x.data.meas)
    again = algo_fit.refit(x.data, SIZES)
    assert all(np.array_equal(fit.curves[l], again.curves[l]) for l in fit.curves)
    own = {l: fit.curves[l] for l in base}
    prior = LayoutModel(own, a=LayoutModel(own).a).predict(8, 4)
    c = fit.curves[(8, 4)]
    assert np.allclose(c[:3], np.log2([2 * t_of(m, 32) for m in SIZES[:3]]))     # its measurements
    assert np.allclose(c[3:] - prior[3:], c[2] - prior[2])  # beyond: the prior, its last residual kept
    assert np.allclose(fit.curves[(4, 4)], np.log2([t_of(m, 16) for m in SIZES]), atol=0.01)


def test_merge():
    algo = coll_algo(catalog_entry("bcast", "binomial", {}))
    a, b = algo_model(algo), algo_model(algo)
    for m in SIZES:
        a.data.add_meas(0, 2, 4, m, [t_of(m)], 1.0)
        a.data.add_meas(0, 2, 4, m, [t_of(m)], 1.0)            # repeats within a block stay
    a.data.add_meas(0, 2, 4, 8, [t_of(8)], 1.0, growth=True)
    a.data.add_precheck(0, 2, 4, True)
    a.data.add_precheck(0, 4, 4, False, "no")
    a.fit = algo_fit.refit(a.data, SIZES)
    b.data.add_meas(1, 2, 4, 8, [t_of(8) * 2], 1.0)
    b.data.add_meas(1, 4, 4, 8, [t_of(8, 4)], 1.0)
    b.data.add_precheck(1, 4, 4, True)
    a.merge(b, {1: 4})
    at8 = [r for r in a.data.meas if (r["N"], r["ppn"], r["m"]) == (2, 4, 8)]
    assert len(at8) == 2 and {r.get("growth", False) for r in at8} == {True, False}
    assert [r["t_us"] for r in at8 if not r.get("growth")] == [[t_of(8) * 2]]
    assert sum(1 for r in a.data.meas if (r["N"], r["ppn"], r["m"]) == (2, 4, 4)) == 2
    assert a.data.last_prechecks() == {(2, 4): True, (4, 4): True} and len(a.data.precheck) == 2
    assert {r["job"] for r in a.data.meas if r["N"] == 4} == {4}
    # the curves were refit from the merged measurements: (2, 4) moved at m=8
    assert a.fit.layouts() == [(2, 4), (4, 4)]
    assert abs(2 ** a.fit.curves[(2, 4)][SIZES.index(8)] - t_of(8) * 2) < 1e-9
    # a later fit without measurements replaces the earlier one
    c = algo_model(algo, fit=algo_fit(SIZES, {(1, 2): np.zeros(len(SIZES))}))
    a.merge(c)
    assert a.fit is c.fit


def test_left_out():
    bits = ["hierarchical"]
    x = algo_model(coll_algo(catalog_entry("bcast", "binomial", {})))
    assert not x.left_out(bits, {})
    x.data.add_precheck(0, 1, 2, False)
    assert x.left_out(bits, {})             # unrestricted: any failure
    x.data.add_precheck(1, 1, 2, True)           # the latest precheck counts
    assert not x.left_out(bits, {})
    y = algo_model(coll_algo(catalog_entry("bcast", "smp", {"restrictions": "hierarchical"})))
    y.data.add_precheck(0, 1, 2, False)
    assert not y.left_out(bits, {(1, 2): 0})    # expected: its restriction does not hold there
    assert y.left_out(bits, {(1, 2): 1})        # unexpected: it holds, and the algorithm failed


def test_param_model():
    algo = coll_algo(catalog_entry("bcast", "circ_graph", {}))
    a, b = algo_param_model(algo), algo_param_model(algo)
    a.data.add_meas(0, 2, 4, 64, [1.0], 1.0, params={"chunk_size": 1})
    a.data.add_meas(0, 2, 4, 64, [2.0], 1.0, params={"chunk_size": 2})
    b.data.add_meas(0, 2, 4, 64, [3.0], 1.0, params={"chunk_size": 2})
    a.merge(b, {0: 1})
    assert sorted((r["params"]["chunk_size"], r["t_us"][0]) for r in a.data.meas) == [(1, 1.0), (2, 3.0)]


if __name__ == "__main__":
    test_empty_and_refit()
    test_refit_from_data()
    test_merge()
    test_left_out()
    test_param_model()
    print("ok")
