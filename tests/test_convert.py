"""tools/convert_legacy.py: JSON model files (collmodel/4 and /5) convert to collmodel/6 with the
same units, and colltree builds the same tuning file from the converted file as it did reading the
JSON file (before the tools read only collmodel/6); fit version 1 stays version 1 (refitted on load,
as from the JSON file). The tools refuse a JSON file, naming the converter."""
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
from csel_tuner.model import Model, ModelFile, default_tags  # noqa: E402
from test_gpu import colltree, gpu_model, host_model  # noqa: E402

cv = SourceFileLoader("convert_legacy", os.path.join(REPO, "tools", "convert_legacy.py")).load_module()


def convert(*argv):
    with redirect_stdout(io.StringIO()):
        cv.main(list(argv))


def legacy_load(path):
    """How the tools read a JSON model file before collmodel/6 became the only format
    (ModelFile.load of csel_tuner 3450ba8)."""
    d = json.load(open(path))
    if d["format"] == "collmodel/4":
        return ModelFile([Model.from_dict(d, path, cv.v4_tags(d))])
    assert d["format"] == "collmodel/5"
    return ModelFile([Model.from_dict(u, path) for u in d["units"]])


def tree_via_legacy(argv):
    load = ModelFile.__dict__["load"]
    ModelFile.load = classmethod(lambda cls, path, _stack=(): legacy_load(path))
    try:
        return colltree(argv)
    finally:
        ModelFile.load = load


def v5_units():
    """A host unit of fit version 1 (no penalty: refitted on load) and a gpu unit of version 2."""
    h, g = host_model().to_dict(), gpu_model().to_dict()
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
        assert text.count("\nfit_version 1\n") == 1 and text.count("\nfit_version 2\n") == 1
        assert "\npenalty " in text.split("@unit")[2] and "\npenalty " not in text.split("@unit")[1]
        out_new = colltree([new, "--out", t_new, "--node-aware"])
        assert open(t_old, "rb").read() == open(t_new, "rb").read()
        assert out_old.replace(t_old, "T").replace(old, "M") == out_new.replace(t_new, "T").replace(new, "M")
        # the units are the JSON file's, and predict the same
        for a, b in zip(legacy_load(old).units, ModelFile.load(new).units):
            assert a.to_dict() == b.to_dict()
            for alg in a.curves:
                assert np.array_equal(a.predict(alg, 3, 5), b.predict(alg, 3, 5))


def test_v4():
    """A collmodel/4 file is one unit: its op and mem, inplace and counts from its jobs, host from
    before the mem field existed; colltree's tree is the same."""
    with tempfile.TemporaryDirectory() as tmp:
        old, new, t_old, t_new = (os.path.join(tmp, x) for x in ("v4.json", "v4.model", "t1.json", "t2.json"))
        d = host_model().to_dict()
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
        d = unit("alltoallv", True, "linear").to_dict()
        del d["tags"]
        d.update(format="collmodel/4", op="alltoallv", mem="device")
        d["data"]["jobs"] = [{"start": 0, "inplace": True, "counts": "linear"}]
        json.dump(d, open(old, "w"))
        convert(old, "--out", new)
        assert Model.load(new).tags == default_tags("alltoallv", "device", True, "linear")
        d["data"]["jobs"] = [{"start": 0}]
        del d["mem"]
        json.dump(d, open(old, "w"))
        os.unlink(new)
        convert(old, "--out", new)
        assert Model.load(new).tags == default_tags("alltoallv")


def test_combine_and_errors():
    """Several inputs into one file (a collmodel/6 one too); a unit in two inputs must agree; the
    tools refuse JSON and name the converter."""
    with tempfile.TemporaryDirectory() as tmp:
        v5, m6, out, bad = (os.path.join(tmp, x) for x in ("a.json", "b.model", "out.model", "bad.json"))
        units = v5_units()
        json.dump({"format": "collmodel/5", "units": units[:1]}, open(v5, "w"))
        ModelFile([Model.from_dict(json.loads(json.dumps(units[1])))]).save(m6)
        convert(v5, m6, v5, "--out", out)          # the same unit twice: once
        assert [u.mem for u in ModelFile.load(out).units] == ["host", "gpu"]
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


if __name__ == "__main__":
    test_v5_same_tree()
    test_v4()
    test_combine_and_errors()
    print("ok")
