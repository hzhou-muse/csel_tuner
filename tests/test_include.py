"""include in collmodel/7: paths relative to the including file, nested includes depth-first, a
cycle or a changed file (sha256) refused; a later block of a variant merges onto the earlier one
(later measurements win at their key), each merge reported (with a warning where the MPICH
libraries differ); saving keeps the include lines and the file's own blocks; collmodel --model
writes an include, --merge flattens; colltree and algoparam report the merges."""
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
from csel_tuner import model_file  # noqa: E402
from csel_tuner.variant import default_tags, find, put  # noqa: E402
from test_units import unit  # noqa: E402

COLLMODEL = os.path.join(REPO, "bin", "collmodel")


def lib_unit(coll, t, library=None):
    u = unit(coll, t=t)
    u.jobs[0] = dict(u.jobs[0], start=t)
    if library:
        u.jobs[0]["library"] = library
    return u


def t_of(vs, coll):
    return find(vs, default_tags(coll)).current("ring").data.meas[-1]["t_us"][0]


def write(path, units, includes=()):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    model_file.save(path, units, includes)


def inc(path, sha=None):
    return {"path": path, "sha256": sha}


def test_resolve_and_merge():
    """top includes sub/mid (which includes deep/base, relative to sub/) and other; other's bcast
    merges onto mid's, which merges onto base's; top's own scan onto base's."""
    with tempfile.TemporaryDirectory() as tmp:
        base, mid, other, top = (os.path.join(tmp, x) for x in
                                 ("sub/deep/base.model", "sub/mid.model", "other.model", "top.model"))
        write(base, [lib_unit("bcast", 1.0, "MPICH 4.3"), lib_unit("allreduce", 1.0), lib_unit("scan", 1.0)])
        write(mid, [lib_unit("bcast", 2.0, "MPICH 4.3")], [inc("deep/base.model")])
        write(other, [lib_unit("bcast", 3.0, "MPICH 5.0")])
        write(top, [lib_unit("scan", 4.0)], [inc("sub/mid.model"), inc("other.model")])
        cwd = os.getcwd()
        os.chdir("/")                   # paths are relative to the including file, not the cwd
        report = []
        try:
            vs = model_file.load(os.path.relpath(top, "/"), report)
        finally:
            os.chdir(cwd)
        assert [u.op for u in vs] == ["bcast", "allreduce", "scan"]
        assert (t_of(vs, "bcast"), t_of(vs, "allreduce"), t_of(vs, "scan")) == (3.0, 1.0, 4.0)
        bcast = find(vs, default_tags("bcast"))
        assert len(bcast.jobs) == 3 and len(bcast.current("ring").data.meas) == 1       # one key: the latest
        assert find(vs, default_tags("allreduce")).origin.endswith("sub/deep/base.model")
        assert len(report) == 4 and report[0].startswith("merge: bcast ") and "onto the unit of" in report[0], report
        assert report[2].startswith("warning: bcast") and "MPICH 4.3" in report[2] and "MPICH 5.0" in report[2]
        # a file included twice (a diamond) merges onto itself, unreported
        write(os.path.join(tmp, "d.model"), [], [inc("sub/mid.model"), inc("sub/mid.model")])
        report = []
        model_file.load(os.path.join(tmp, "d.model"), report)
        assert len(report) == 1, report         # mid's own merge onto base


def test_errors():
    with tempfile.TemporaryDirectory() as tmp:
        a, b, c = (os.path.join(tmp, x) for x in ("a.model", "b.model", "c.model"))
        write(a, [unit("bcast")], [inc("b.model")])
        write(b, [unit("scan")], [inc("a.model")])
        for path, msg in ((a, "include cycle"), (b, "include cycle")):
            try:
                model_file.load(path)
                assert False
            except ValueError as e:
                assert msg in str(e), e
        write(b, [unit("scan")])
        sha = hashlib.sha256(open(b, "rb").read()).hexdigest()
        write(c, [], [inc("b.model", sha)])
        assert [u.op for u in model_file.load(c)] == ["scan"]
        write(b, [unit("scan", t=9.0)])          # b changed after c recorded its hash
        for path, includes, msg in ((c, [inc("b.model", sha)], "sha256"), (c, [inc("gone.model")], "gone.model")):
            write(path, [], includes)
            try:
                model_file.load(path)
                assert False
            except ValueError as e:
                assert msg in str(e), e
        text = open(b).read() + "include a.model\n"   # an include after a unit
        for bad, msg in ((text, "include after a @unit"), ("collmodel/7\ninclude x.model sha256=12\n", "64"),
                         ("collmodel/7\ninclude x.model y=1\n", "PATH [sha256=HEX]")):
            try:
                model_file.loads(bad, "x.model")
                assert False
            except model_file.ParseError as e:
                assert msg in str(e), e
        write(a, [unit("bcast"), unit("bcast", t=2.0)])      # two blocks in one file: merged
        assert [u.op for u in model_file.load(a)] == ["bcast"] and t_of(model_file.load(a), "bcast") == 2.0


def test_save_keeps_includes():
    """Read and saved again, a file keeps its includes and its own blocks; a path with blanks
    round-trips; saved elsewhere, its includes are rebased; a flattened file is self-contained."""
    with tempfile.TemporaryDirectory() as tmp:
        base, top = os.path.join(tmp, "my base.model"), os.path.join(tmp, "top.model")
        write(base, [unit("bcast"), unit("allreduce")])
        write(top, [unit("scan")], [inc("my base.model")])
        includes, blocks, _ = model_file.read(top)
        assert not put(blocks, unit("bcast", t=5.0)) and put(blocks, unit("bcast", t=5.0))
        model_file.save(top, blocks, includes)
        text = open(top).read()
        assert '\ninclude "my base.model"\n' in text and text.count("@unit") == 2
        g = model_file.load(top)
        assert [u.op for u in g] == ["bcast", "allreduce", "scan"] and t_of(g, "bcast") == 5.0
        moved = os.path.join(tmp, "sub", "moved.model")      # saved elsewhere: the include follows
        os.makedirs(os.path.dirname(moved))
        model_file.save(moved, blocks, model_file.rebase(includes, top, moved))
        assert '\ninclude "../my base.model"\n' in open(moved).read()
        assert model_file.dumps(model_file.load(moved), created="-") == model_file.dumps(g, created="-")
        flat = os.path.join(tmp, "flat.model")
        model_file.save(flat, g)
        assert "include" not in open(flat).read()
        assert model_file.dumps(model_file.load(flat), created="-") == model_file.dumps(g, created="-")


def test_collmodel_model_and_merge():
    """--model X --out Y: Y includes X (relative path, sha256) and the run's units are appended;
    --merge flattens; collmodel reports the merges of the files it reads."""
    from csel_tuner import run_unit
    with tempfile.TemporaryDirectory() as tmp:
        x, y, flat = os.path.join(tmp, "runs/x.model"), os.path.join(tmp, "y.model"), os.path.join(tmp, "flat.model")
        write(x, [unit("bcast"), unit("allreduce")])
        err = io.StringIO()
        with redirect_stderr(err):
            run_unit.write_unit(y, unit("bcast", t=3.0), x)
            run_unit.write_unit(y, unit("ibcast"), x)        # a second unit of the run (--colls)
        assert err.getvalue().count("includes") == 1
        includes, blocks, _ = model_file.read(y)
        assert [i["path"] for i in includes] == ["runs/x.model"] and len(includes[0]["sha256"]) == 64
        assert [u.op for u in blocks] == ["bcast", "ibcast"] and t_of(model_file.load(y), "bcast") == 3.0
        with redirect_stderr(io.StringIO()) as err:          # a later job (--resume) on Y: appended
            run_unit.write_unit(y, unit("ibcast", t=4.0), x)
        assert "includes" not in err.getvalue()
        includes, blocks, _ = model_file.read(y)
        f = model_file.load(y)
        assert len(includes) == 1 and [u.op for u in blocks] == ["bcast", "ibcast", "ibcast"] and t_of(f, "ibcast") == 4.0
        r = subprocess.run([sys.executable, COLLMODEL, "--merge", y, "--out", flat], capture_output=True, text=True)
        assert r.returncode == 0 and "merge: bcast" in r.stderr, r.stderr
        includes, blocks, _ = model_file.read(flat)
        assert not includes and [u.op for u in blocks] == ["bcast", "allreduce", "ibcast"]
        assert model_file.dumps(blocks, created="-") == model_file.dumps(f, created="-")


def test_tools_report():
    """colltree and algoparam print one line per merged block."""
    from test_gpu import colltree, host_model
    with tempfile.TemporaryDirectory() as tmp:
        x, y, t = (os.path.join(tmp, n) for n in ("x.model", "y.model", "t.json"))
        old = host_model()
        old.jobs = [{"start": 0, "library": "MPICH A"}]
        model_file.save(x, [old])
        new = host_model()
        new.jobs = [{"start": 1, "library": "MPICH B"}]
        write(y, [new], [inc("x.model")])
        err = io.StringIO()
        with redirect_stderr(err):
            colltree([y, "--out", t])
        lines = [x for x in err.getvalue().splitlines() if x.startswith(("merge:", "warning: bcast"))]
        assert len(lines) == 2 and "from %s onto the unit of %s" % (y, x) in lines[0], err.getvalue()
        assert "MPICH A" in lines[1] and "MPICH B" in lines[1]
        r = subprocess.run([sys.executable, os.path.join(REPO, "bin", "algoparam"), "--refit", y, "--op", "bcast",
                            "--out", os.path.join(tmp, "p.model")], capture_output=True, text=True)
        assert "merge: bcast" in r.stderr, r.stderr


if __name__ == "__main__":
    test_resolve_and_merge()
    test_errors()
    test_save_keeps_includes()
    test_collmodel_model_and_merge()
    test_tools_report()
    print("ok")
