"""The converters: tools/convert_legacy.py turns JSON model files (collmodel/4 and /5) and
tools/convert_v6.py collmodel/6 files into collmodel/7 with the same units, and colltree builds the
same tuning file from the converted file as it did reading the old one (an algorithm under two inner
selections split into two, a param-map unit into a collparam/1 file). The tools refuse the old
formats, naming the converter."""
import io
import json
import os
import subprocess
import sys
import tempfile
from contextlib import redirect_stderr, redirect_stdout
from importlib.machinery import SourceFileLoader

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "tests"))
sys.path.insert(0, os.path.join(REPO, "tools"))
import v6  # noqa: E402
from csel_tuner import model_file  # noqa: E402
from v6 import variant_from_v6, variant_to_v6  # noqa: E402
from csel_tuner.variant import default_tags  # noqa: E402
from helpers import load  # noqa: E402
from test_gpu import colltree, gpu_model, host_model  # noqa: E402

cv = SourceFileLoader("convert_legacy", os.path.join(REPO, "tools", "convert_legacy.py")).load_module()


def convert(*argv):
    with redirect_stdout(io.StringIO()):
        cv.main(list(argv))


def legacy_load(path):
    """How the tools read an older model file (a JSON one before collmodel/6 became the only format,
    csel_tuner 3450ba8; a collmodel/6 one, with its includes, before collmodel/7)."""
    if model_file.format_of(path) == "collmodel/6":
        return [variant_from_v6(u, path) for u in v6.resolve(path)]
    d = json.load(open(path))
    if d["format"] == "collmodel/4":
        return [variant_from_v6(dict(d, tags=cv.v4_tags(d)), path)]
    assert d["format"] == "collmodel/5"
    return [variant_from_v6(u, path) for u in d["units"]]


def tree_via_legacy(argv):
    load = model_file.load
    model_file.load = lambda path, report=None, _stack=(): legacy_load(path)
    try:
        return colltree(argv)
    finally:
        model_file.load = load


def v5_units():
    """A host unit of fit version 1 (no penalty: refitted on load) and a gpu unit of version 2."""
    h, g = variant_to_v6(host_model()), variant_to_v6(gpu_model())
    h["fit"]["version"] = 1
    del h["fit"]["penalty"]
    return [json.loads(json.dumps(u)) for u in (h, g)]


def test_v5_same_tree():
    with tempfile.TemporaryDirectory() as tmp:
        old, new, t_old, t_new = (os.path.join(tmp, x) for x in ("m.json", "m.model", "t_old.json", "t_new.json"))
        json.dump({"format": "collmodel/5", "units": v5_units()}, open(old, "w"))
        out_old = tree_via_legacy([old, "--out", t_old, "--node-aware"])
        convert(old, "--out", new)
        text = open(new).read()
        assert all("\n      penalty intra " in x for x in text.split("@unit")[1:])     # version 1: fitted, stored
        out_new = colltree([new, "--out", t_new, "--node-aware"])
        assert open(t_old, "rb").read() == open(t_new, "rb").read()
        assert out_old.replace(t_old, "T").replace(old, "M") == out_new.replace(t_new, "T").replace(new, "M")
        # the units are the JSON file's, and predict the same
        for a, b in zip(legacy_load(old), model_file.load(new)):
            assert model_file.dumps([a], created="-") == model_file.dumps([b], created="-")
            for alg in a.fitted():
                assert np.array_equal(a.predict(alg, 3, 5), b.predict(alg, 3, 5))


def test_v4():
    """A collmodel/4 file is one unit: its op and mem, inplace and counts from its jobs, host from
    before the mem field existed; colltree's tree is the same."""
    with tempfile.TemporaryDirectory() as tmp:
        old, new, t_old, t_new = (os.path.join(tmp, x) for x in ("v4.json", "v4.model", "t1.json", "t2.json"))
        d = variant_to_v6(host_model())
        del d["tags"]
        d.update(format="collmodel/4", op="bcast", mem="host")
        d["fit"]["version"] = 1
        del d["fit"]["penalty"]
        json.dump(d, open(old, "w"))
        tree_via_legacy([old, "--out", t_old])
        convert(old, "--out", new)
        colltree([new, "--out", t_new])
        assert open(t_old, "rb").read() == open(t_new, "rb").read()

        from test_units import unit
        d = variant_to_v6(unit("alltoallv", True, "linear"))
        del d["tags"]
        d.update(format="collmodel/4", op="alltoallv", mem="device")
        d["data"]["jobs"] = [{"start": 0, "inplace": True, "counts": "linear"}]
        json.dump(d, open(old, "w"))
        convert(old, "--out", new)
        assert load(new).tags == default_tags("alltoallv", "device", True, "linear")
        d["data"]["jobs"] = [{"start": 0}]
        del d["mem"]
        json.dump(d, open(old, "w"))
        os.unlink(new)
        convert(old, "--out", new)
        assert load(new).tags == default_tags("alltoallv")


def test_combine_and_errors():
    """Several inputs into one file; a unit in two inputs must agree; a collmodel/6 file goes to
    the other converter; the tools refuse JSON and name the converter."""
    with tempfile.TemporaryDirectory() as tmp:
        v5, m6, out, bad = (os.path.join(tmp, x) for x in ("a.json", "b.json", "out.model", "bad.json"))
        units = v5_units()
        json.dump({"format": "collmodel/5", "units": units[:1]}, open(v5, "w"))
        json.dump({"format": "collmodel/5", "units": units[1:]}, open(m6, "w"))
        convert(v5, m6, v5, "--out", out)          # the same unit twice: once
        assert [u.mem for u in model_file.load(out)] == ["host", "gpu"]
        v6.write(os.path.join(tmp, "six.model"), units, "T")
        r = subprocess.run([sys.executable, os.path.join(REPO, "tools", "convert_legacy.py"),
                            os.path.join(tmp, "six.model"), "--out", os.path.join(tmp, "x.model")],
                           capture_output=True, text=True)
        assert r.returncode != 0 and "convert_v6.py" in r.stderr, r.stderr
        other = json.loads(json.dumps(units[0]))
        other["notes"] = ["changed"]
        json.dump({"format": "collmodel/5", "units": [other]}, open(bad, "w"))
        r = subprocess.run([sys.executable, os.path.join(REPO, "tools", "convert_legacy.py"), v5, bad,
                            "--out", os.path.join(tmp, "x.model")], capture_output=True, text=True)
        assert r.returncode != 0 and "also in" in r.stderr, r.stderr
        for argv in ([v5, "--out", os.path.join(tmp, "t.json")],):
            err = io.StringIO()
            with redirect_stderr(err):
                try:
                    colltree(argv)
                    assert False
                except SystemExit as e:
                    assert "tools/convert_legacy.py" in str(e) and "collmodel/5" in str(e), e
        r = subprocess.run([sys.executable, os.path.join(REPO, "bin", "collmodel"), "--convert", v5, "--out", out],
                           capture_output=True, text=True)
        assert r.returncode != 0 and "tools/convert_legacy.py" in r.stderr, r.stderr


def test_v6():
    """collmodel/6 to /7: includes flattened; the same tuning file; smp measured under two inner
    selections becomes two algorithms (each with its curves); a param-map unit goes to the
    collparam/1 file, and is refused without --params-out; the tools refuse collmodel/6."""
    from test_collection import OLD_INNER, bcast, ibcast
    from test_params import param_unit
    cv6 = SourceFileLoader("convert_v6", os.path.join(REPO, "tools", "convert_v6.py")).load_module()
    with tempfile.TemporaryDirectory() as tmp:
        p = lambda x: os.path.join(tmp, x)
        b = variant_to_v6(bcast())
        # nb's curves at two layouts ran under another tree, as a model grown over job sizes has it
        other = json.dumps({"name=ibcast-intra-0": {"algorithm=MPIR_Ibcast_intra_sched_fast": {}}}) + "\n"
        h = v6.file_hash(other)
        b["data"]["inner_files"][h] = other
        old_h = b["fit"]["inner"]["nb"]
        for lay in ((2, 1), (2, 2)):
            b["data"]["measurements"].append({"alg": "nb", "N": lay[0], "ppn": lay[1], "m": 1, "t_us": [1.0],
                                              "wall_us": 1.0, "job": 0, "inner": h})
        b["data"]["jobs"] = [{"start": 0}]
        v6.write(p("base.model"), [variant_to_v6(ibcast())], "T")
        v6.write(p("old.model"), [b], "T", [{"path": "base.model", "sha256": None}])
        pu = variant_to_v6(param_unit())
        pu["tags"] = dict(pu["tags"], kind="param_map")
        v6.write(p("maps6.model"), [pu], "T")
        tree_via_legacy([p("old.model"), "--out", p("t_old.json")])
        with redirect_stdout(io.StringIO()):
            cv6.main([p("old.model"), "--out", p("new.model")])
        colltree([p("new.model"), "--out", p("t_new.json")])
        assert open(p("t_old.json"), "rb").read() == open(p("t_new.json"), "rb").read()
        vs = model_file.load(p("new.model"))
        assert [v.coll for v in vs] == ["ibcast", "bcast"] and "include" not in open(p("new.model")).read()
        nb = vs[1].by_name("nb")
        assert sorted(x.algo.inner.tree for x in nb) == sorted([OLD_INNER + "\n", other])
        new_nb = [x for x in nb if x.algo.inner.tree == other][0]
        assert set(new_nb.fit.curves) == {(2, 1), (2, 2)} and old_h not in new_nb.key()
        try:
            cv6.main([p("maps6.model"), "--out", p("x.model")])
            assert False
        except SystemExit as e:
            assert "--params-out" in str(e), e
        with redirect_stdout(io.StringIO()):
            cv6.main([p("maps6.model"), "--out", p("x.model"), "--params-out", p("maps.model")])
        assert model_file.format_of(p("maps.model")) == "collparam/1"
        (u,) = model_file.load(p("maps.model"))
        assert u.by_name("circ_graph")[0].fit.consts == param_map_consts(pu)
        assert all("params" in r for r in u.by_name("circ_graph")[0].data.meas)
        try:
            model_file.load(p("old.model"))
            assert False
        except ValueError as e:
            assert "convert_v6.py" in str(e), e


def param_map_consts(u):
    return u["algorithms"]["circ_graph"]["param_map"]["consts"]


if __name__ == "__main__":
    test_v5_same_tree()
    test_v4()
    test_combine_and_errors()
    test_v6()
    print("ok")
