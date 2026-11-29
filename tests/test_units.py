"""Model files of several units: tags, selection, the round trip, JSON files refused (they convert
with tools/convert_legacy.py, test_convert.py), put() replacing by tags, collmodel --merge, and the
fit cache (the stored penalty)."""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "tools"))
from csel_tuner import model_file  # noqa: E402
from csel_tuner.kinds import RECIPES  # noqa: E402
from csel_tuner.variant import default_tags, find, one, parse_sel, put, tag_str, tags_match  # noqa: E402
from v6 import variant_to_v6  # noqa: E402
from helpers import load, named, variant  # noqa: E402


def unit(coll, inplace=False, counts="uniform", mem="host", t=1.0):
    tags = default_tags(coll, mem, inplace, counts)
    m = variant(coll, [(1, 2)], {"N": [1, 1], "ppn": [1, 2], "m": [1, 2]}, ["inplace"], tags=tags)
    j = m.add_job({"start": 0})
    named(m, "ring").data.add_meas(j, 1, 2, 1, [t], 10.0)
    named(m, "ring").set_curve((1, 2), [t, t + 1], [1, 2])
    return m


def test_tags():
    assert default_tags("bcast") == {"coll": "bcast", "datatype": "byte", "launch": "host"}
    t = default_tags("allreduce", inplace=True)
    assert {k: t[k] for k in RECIPES} == {"inplace": 1, "builtin_op": 1, "commutative": 1} and t["datatype"] == "int"
    assert default_tags("ialltoallv", counts="onebig")["counts"] == "onebig"
    assert "counts" not in default_tags("alltoall")
    assert tags_match(t, {"coll": "allreduce", "inplace": "1"}) and not tags_match(t, {"inplace": 0})
    assert not tags_match(t, {"counts": "uniform"})
    assert parse_sel("coll=bcast, launch=device") == {"coll": "bcast", "launch": "device"}
    assert tag_str(default_tags("allgatherv", counts="linear")) == \
        "allgatherv inplace=0 counts=linear datatype=byte launch=host"


def test_file():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "m.model")
        f = [unit("allreduce"), unit("allreduce", True), unit("bcast", mem="device")]
        model_file.save(path, f)
        assert model_file.format_of(path) == "collmodel/7"
        g = model_file.load(path)
        assert [u.tags for u in g] == [u.tags for u in f]
        v5 = os.path.join(tmp, "m.json")      # a collmodel/5 JSON file: refused, naming the converter
        json.dump({"format": "collmodel/5", "units": [variant_to_v6(u) for u in f]}, open(v5, "w"))
        try:
            model_file.load(v5)
            assert False
        except ValueError as e:
            assert "collmodel/5" in str(e) and "tools/convert_legacy.py" in str(e), e
        u = one(g, {"inplace": 1})
        assert u.op == "allreduce" and u.mem == "host" and np.allclose(u.fitted()["ring"].fit.curves[(1, 2)], [1, 2])
        assert load(path, {"coll": "bcast"}).mem == "device"
        for sel in (None, {"coll": "allreduce"}, {"coll": "scan"}):
            try:
                one(g, sel)
                assert False, sel
            except ValueError:
                pass
        assert put(g, unit("allreduce", True, t=5.0)) and len(g) == 3
        assert find(g, default_tags("allreduce", inplace=True)).current("ring").data.meas[0]["t_us"] == [5.0]
        assert not put(g, unit("scan")) and len(g) == 4


def test_fit_cache():
    """The penalty a(m) is stored: a loaded model predicts as the fresh fit did, without fit_a; a
    changed curve drops it; a file of fit version 1 (no penalty) refits on load."""
    from csel_tuner import single
    sizes = [1, 2, 4, 8]
    lays = [(1, p) for p in (2, 3, 4, 6, 8, 12, 16)]
    m = variant("bcast", lays, {"N": [1, 1], "ppn": [2, 16], "m": [1, 8]})
    for n, p in lays:   # a non-pof2 penalty, so a(m) is fitted (not None)
        named(m, "ring").set_curve((n, p), np.log2(np.array(sizes) * p * (1 + 0.5 * single.sigma(p))), sizes)
    fresh = m.predict("ring", 1, 10)
    assert named(m, "ring").fit.penalty[True] is not None
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "m.model")
        model_file.save(path, [m])
        text = open(path).read()
        assert "\n      penalty intra 0" in text and "\n      penalty inter -\n" in text
        fit_a, single.LayoutModel.fit_a = single.LayoutModel.fit_a, None     # fails if called
        try:
            assert np.allclose(load(path).predict("ring", 1, 10), fresh)
        finally:
            single.LayoutModel.fit_a = fit_a
        g = load(path)
        named(g, "ring").set_curve((1, 16), named(g, "ring").fit.curves[(1, 16)] + 1, sizes)
        assert named(g, "ring").fit.penalty is None
        open(path, "w").write("".join(x for x in text.splitlines(True) if "penalty" not in x))    # none stored
        assert np.allclose(load(path).predict("ring", 1, 10), fresh)


def test_merge():
    with tempfile.TemporaryDirectory() as tmp:
        a, b, c, out = (os.path.join(tmp, x) for x in ("a.model", "b.model", "c.model", "out.model"))
        model_file.save(a, [unit("allreduce"), unit("bcast")])
        model_file.save(b, [unit("bcast"), unit("allreduce", True)])
        model_file.save(c, [unit("bcast", t=3.0)])
        run = lambda *files: subprocess.run([sys.executable, os.path.join(REPO, "bin", "collmodel"),
                                             *sum((["--merge", x] for x in files), []), "--out", out],
                                            capture_output=True, text=True)
        r = run(a, b)
        assert r.returncode == 0, r.stderr
        assert sorted(tag_str(u.tags) for u in model_file.load(out)) == sorted(
            tag_str(u.tags) for u in (unit("allreduce"), unit("allreduce", True), unit("bcast")))
        r = run(a, c)
        assert r.returncode != 0 and "also in" in r.stderr


def test_carry_model_units():
    """collmodel --model A --out B: B includes A and holds the run's unit and its own (which merge
onto A's)."""
    from csel_tuner import run_unit
    with tempfile.TemporaryDirectory() as tmp:
        a, b = os.path.join(tmp, "a.model"), os.path.join(tmp, "b.model")
        model_file.save(a, [unit("bcast"), unit("ibcast"), unit("scan")])
        model_file.save(b, [unit("scan", t=7.0)])
        run_unit.write_unit(b, unit("bcast", t=3.0), a)
        report = []
        f = model_file.load(b, report)
        includes, blocks, _ = model_file.read(b)
        assert sorted(u.op for u in f) == ["bcast", "ibcast", "scan"]
        assert [i["path"] for i in includes] == ["a.model"] and sorted(u.op for u in blocks) == ["bcast", "scan"]
        assert len(report) == 2, report
        assert find(f, default_tags("bcast")).current("ring").data.meas[0]["t_us"] == [3.0]
        assert find(f, default_tags("scan")).current("ring").data.meas[0]["t_us"] == [7.0]


if __name__ == "__main__":
    test_carry_model_units()
    test_tags()
    test_file()
    test_fit_cache()
    test_merge()
    print("ok")
