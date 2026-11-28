"""include in collmodel/6: paths relative to the including file, nested includes depth-first, a
cycle or a changed file (sha256) refused; later units override earlier ones by whole unit, each
override recorded and reported (with a warning where the MPICH libraries differ); save keeps the
include lines and writes only the local units; collmodel --model writes an include, --merge
flattens; colltree and algoparam report the overrides."""
import hashlib
import io
import os
import subprocess
import sys
import tempfile
from contextlib import redirect_stderr

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "tests"))
from csel_tuner import modelfile  # noqa: E402
from csel_tuner.model import ModelFile, default_tags, tag_key  # noqa: E402
from test_units import unit  # noqa: E402

COLLMODEL = os.path.join(REPO, "bin", "collmodel")


def lib_unit(coll, t, library=None):
    u = unit(coll, t=t)
    if library:
        u.jobs[0]["library"] = library
    return u


def t_of(f, coll):
    return f.get(default_tags(coll)).measurements[0]["t_us"][0]


def write(path, units, includes=()):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ModelFile(units, includes).save(path)


def inc(path, sha=None):
    return {"path": path, "sha256": sha}


def test_resolve_and_override():
    """top includes sub/mid (which includes deep/base, relative to sub/) and other; other's bcast
    overrides mid's, which overrides base's; top's own scan overrides base's."""
    with tempfile.TemporaryDirectory() as tmp:
        base, mid, other, top = (os.path.join(tmp, x) for x in
                                 ("sub/deep/base.model", "sub/mid.model", "other.model", "top.model"))
        write(base, [lib_unit("bcast", 1.0, "MPICH 4.3"), lib_unit("allreduce", 1.0), lib_unit("scan", 1.0)])
        write(mid, [lib_unit("bcast", 2.0, "MPICH 4.3")], [inc("deep/base.model")])
        write(other, [lib_unit("bcast", 3.0, "MPICH 5.0")])
        write(top, [lib_unit("scan", 4.0)], [inc("sub/mid.model"), inc("other.model")])
        cwd = os.getcwd()
        os.chdir("/")                   # paths are relative to the including file, not the cwd
        try:
            f = ModelFile.load(os.path.relpath(top, "/"))
        finally:
            os.chdir(cwd)
        assert [u.op for u in f.units] == ["bcast", "allreduce", "scan"]
        assert (t_of(f, "bcast"), t_of(f, "allreduce"), t_of(f, "scan")) == (3.0, 1.0, 4.0)
        assert [u.op for u in f.local] == ["scan"] and f.origin_of(default_tags("allreduce")).endswith(
            "sub/deep/base.model")
        got = [(o["tags"]["coll"], os.path.basename(o["file"]), os.path.basename(o["replaced"]), bool(o["library"]))
               for o in f.overrides]
        assert got == [("bcast", "mid.model", "base.model", False), ("bcast", "other.model", "mid.model", True),
                       ("scan", "top.model", "base.model", False)], got
        lines = f.report_lines()
        assert len(lines) == 4 and lines[0].startswith("override: bcast ") and "replaces the unit of" in lines[0]
        assert lines[2].startswith("warning: bcast") and "MPICH 4.3" in lines[2] and "MPICH 5.0" in lines[2]
        # a file included twice (a diamond) is no override
        write(os.path.join(tmp, "d.model"), [], [inc("sub/mid.model"), inc("sub/mid.model")])
        assert len(ModelFile.load(os.path.join(tmp, "d.model")).overrides) == 1      # mid's own one


def test_errors():
    with tempfile.TemporaryDirectory() as tmp:
        a, b, c = (os.path.join(tmp, x) for x in ("a.model", "b.model", "c.model"))
        write(a, [unit("bcast")], [inc("b.model")])
        write(b, [unit("scan")], [inc("a.model")])
        for path, msg in ((a, "include cycle"), (b, "include cycle")):
            try:
                ModelFile.load(path)
                assert False
            except ValueError as e:
                assert msg in str(e), e
        write(b, [unit("scan")])
        sha = hashlib.sha256(open(b, "rb").read()).hexdigest()
        write(c, [], [inc("b.model", sha)])
        assert [u.op for u in ModelFile.load(c).units] == ["scan"]
        write(b, [unit("scan", t=9.0)])          # b changed after c recorded its hash
        for path, includes, msg in ((c, [inc("b.model", sha)], "sha256"), (c, [inc("gone.model")], "gone.model")):
            write(path, [], includes)
            try:
                ModelFile.load(path)
                assert False
            except ValueError as e:
                assert msg in str(e), e
        text = open(b).read() + "include a.model\n"   # an include after a unit
        for bad, msg in ((text, "include after a @unit"), ("collmodel/6\ninclude x.model sha256=12\n", "64"),
                         ("collmodel/6\ninclude x.model y=1\n", "PATH [sha256=HEX]")):
            try:
                modelfile.loads(bad, "x.model", [])
                assert False
            except modelfile.ParseError as e:
                assert msg in str(e), e
        try:                            # read() without taking the includes refuses them
            modelfile.read(c)
            assert False
        except modelfile.ParseError as e:
            assert "with includes" in str(e), e
        write(a, [unit("bcast"), unit("bcast", t=2.0)])
        try:
            ModelFile.load(a)
            assert False
        except ValueError as e:
            assert "twice" in str(e), e


def test_save_keeps_includes():
    """Loaded and saved again, a file keeps its includes and writes its own units only; a path with
    blanks round-trips; flat() is self-contained."""
    with tempfile.TemporaryDirectory() as tmp:
        base, top = os.path.join(tmp, "my base.model"), os.path.join(tmp, "top.model")
        write(base, [unit("bcast"), unit("allreduce")])
        write(top, [unit("scan")], [inc("my base.model")])
        f = ModelFile.load(top)
        assert f.put(unit("bcast", t=5.0)) and not f.put(unit("ibcast"))
        f.save(top)
        text = open(top).read()
        assert '\ninclude "my base.model"\n' in text and text.count("@unit") == 3
        g = ModelFile.load(top)
        assert [tag_key(u.tags) for u in g.units] == [tag_key(u.tags) for u in f.units]
        assert [u.op for u in g.local] == ["scan", "bcast", "ibcast"] and t_of(g, "bcast") == 5.0
        moved = os.path.join(tmp, "sub", "moved.model")      # saved elsewhere: the include follows
        os.makedirs(os.path.dirname(moved))
        g.save(moved)
        assert '\ninclude "../my base.model"\n' in open(moved).read()
        assert [u.to_dict() for u in ModelFile.load(moved).units] == [u.to_dict() for u in g.units]
        flat = os.path.join(tmp, "flat.model")
        g.flat().save(flat)
        assert "include" not in open(flat).read()
        assert [u.to_dict() for u in ModelFile.load(flat).units] == [u.to_dict() for u in g.units]


def test_collmodel_model_and_merge():
    """--model X --out Y: Y includes X (relative path, sha256) and holds the run's unit; --merge
    flattens; collmodel reports the overrides of the files it reads."""
    from importlib.machinery import SourceFileLoader
    collmodel = SourceFileLoader("collmodel", COLLMODEL).load_module()
    with tempfile.TemporaryDirectory() as tmp:
        x, y, flat = os.path.join(tmp, "runs/x.model"), os.path.join(tmp, "y.model"), os.path.join(tmp, "flat.model")
        write(x, [unit("bcast"), unit("allreduce")])
        err = io.StringIO()
        with redirect_stderr(err):
            collmodel.save_unit(y, unit("bcast", t=3.0), x)
            collmodel.save_unit(y, unit("ibcast"), x)        # a second unit of the run (--colls)
        assert "includes" in err.getvalue()
        f = ModelFile.load(y)
        assert [i["path"] for i in f.includes] == ["runs/x.model"] and len(f.includes[0]["sha256"]) == 64
        assert [u.op for u in f.local] == ["bcast", "ibcast"] and t_of(f, "bcast") == 3.0
        assert open(y).read().count("@unit") == 2
        collmodel._out_files.clear()      # a later job (--resume) on Y: still one include, its local units
        with redirect_stderr(io.StringIO()) as err:
            collmodel.save_unit(y, unit("ibcast", t=4.0), x)
        assert "override: bcast" in err.getvalue() and "replacing its unit ibcast" in err.getvalue()
        f = ModelFile.load(y)
        assert len(f.includes) == 1 and [u.op for u in f.local] == ["bcast", "ibcast"] and t_of(f, "ibcast") == 4.0
        r = subprocess.run([sys.executable, COLLMODEL, "--merge", y, "--out", flat], capture_output=True, text=True)
        assert r.returncode == 0 and "override: bcast" in r.stderr, r.stderr
        g = ModelFile.load(flat)
        assert not g.includes and [u.op for u in g.local] == ["bcast", "allreduce", "ibcast"]
        assert [u.to_dict() for u in g.units] == [u.to_dict() for u in f.units]


def test_tools_report():
    """colltree and algoparam print one line per overridden unit."""
    from test_gpu import colltree, host_model
    with tempfile.TemporaryDirectory() as tmp:
        x, y, t = (os.path.join(tmp, n) for n in ("x.model", "y.model", "t.json"))
        old = host_model()
        old.jobs = [{"start": 0, "library": "MPICH A"}]
        ModelFile([old]).save(x)
        new = host_model()
        new.jobs = [{"start": 1, "library": "MPICH B"}]
        write(y, [new], [inc("x.model")])
        err = io.StringIO()
        with redirect_stderr(err):
            colltree([y, "--out", t])
        lines = [x for x in err.getvalue().splitlines() if x.startswith(("override:", "warning: bcast"))]
        assert len(lines) == 2 and "from %s replaces the unit of %s" % (y, x) in lines[0], err.getvalue()
        assert "MPICH A" in lines[1] and "MPICH B" in lines[1]
        r = subprocess.run([sys.executable, os.path.join(REPO, "bin", "algoparam"), "--refit", y, "--op", "bcast",
                            "--out", os.path.join(tmp, "p.model")], capture_output=True, text=True)
        assert "override: bcast" in r.stderr, r.stderr


if __name__ == "__main__":
    test_resolve_and_override()
    test_errors()
    test_save_keeps_includes()
    test_collmodel_model_and_merge()
    test_tools_report()
    print("ok")
