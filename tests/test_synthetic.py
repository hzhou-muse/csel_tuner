import json
import os
import subprocess
import sys
import tempfile

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "tests"))
from csel_tuner import model_file  # noqa: E402
from helpers import synthetic  # noqa: E402


def test_v2_then_tree():
    with tempfile.TemporaryDirectory() as d:
        model, tuning = os.path.join(d, "m.model"), os.path.join(d, "t.json")
        synthetic("--out", model, "--algs", "binomial,tree,pipelined_tree", "--budget-node-h", "0.3")
        vs = model_file.load(model)
        assert model_file.format_of(model) == "collmodel/7" and len(vs) == 1 and len(vs[0].fitted()) == 3 \
            and vs[0].records()
        from csel_tuner.algo_model import algo_fit
        for x in vs[0].models.values():                     # the file's fit is a function of its data
            again = algo_fit.refit(x.data, x.fit.sizes)
            assert sorted(again.curves) == x.fit.layouts()
            assert all(np.allclose(again.curves[l], x.fit.curves[l], atol=1e-5) for l in again.curves)
        subprocess.run([sys.executable, os.path.join(REPO, "bin", "colltree"), model, "--out", tuning],
                       check=True, stdout=subprocess.DEVNULL)
        t = json.load(open(tuning))
        assert list(t) == ["name=bcast-intra-0"]           # MPICH's call=auto reaches it


def test_server():
    from csel_tuner.synthetic import synthetic_server
    a = synthetic_server("bcast", "host", 0, restrictions={"rg": ["MPIDI_CH4_release_gather"], "smp": ["hierarchical"],
                                                            "pf": ["pof2"], "ip": ["inplace"]})
    b = synthetic_server("bcast", "host", 0, costs={"x": "scatter_ring"})
    a.alg("y")
    assert a.alg("x") == dict(b.alg("x"), model=a.alg("x")["model"])     # independent of order and of overrides
    assert b.alg("x")["model"] == "scatter_ring"
    assert synthetic_server("bcast", "gpu", 0).alg("x") != a.alg("x")
    # a parameter has its optimum at theta*
    opt = 2 ** a.param("x", "K")[0] - 1
    ts = {v: a.truth("x", 2, 4, 1024, {"K": v}) for v in (opt / 4, opt, opt * 4)}
    assert ts[opt] == min(ts.values()) and abs(ts[opt] - a.truth("x", 2, 4, 1024)) < 1e-9
    req = lambda alg, n, q, **kw: dict(op="bcast", alg=alg, m=1024, p=n * q, ppn=q, batches=5, **kw)
    ok = lambda r: a.probe(r)["status"] == "ok"
    assert ok(req("rg", 1, 8)) and not ok(req("rg", 2, 4))
    assert ok(req("smp", 2, 4)) and not ok(req("smp", 1, 8)) and not ok(req("smp", 4, 1))
    assert ok(req("pf", 2, 4)) and not ok(req("pf", 3, 4))
    assert ok(req("ip", 2, 4, inplace=1)) and not ok(req("ip", 2, 4))
    # a reply's noise depends on the request and its occurrence only
    r = req("x", 2, 4)
    c = synthetic_server("bcast", "host", 0)
    assert a.send([r, r], [0, 1]) == c.send([r, r], [0, 1]) and a.one(r, 0) != a.one(r, 1)


if __name__ == "__main__":
    test_server()
    test_v2_then_tree()
    print("ok")
