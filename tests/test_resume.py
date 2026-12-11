import json
import os
import re
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COLLMODEL = os.path.join(REPO, "bin", "collmodel")
sys.path.insert(0, REPO)
from csel_tuner import run_unit as collmodel  # noqa: E402


def job(algs, exclude="", **kw):
    d = dict(mode="live", op="allreduce", seed=0, batches=3, sync=1, prune=0, nodes=2, ppn_max=4, max_m=65536,
             compositional=None, probe_m=4, base=None, inner=None, layouts=None, anchors=None, mem="host",
             algs=algs, exclude_algs=exclude)
    d.update(kw)
    return d


def test_resume_check():
    check = collmodel.resume_check
    assert check([job(["all"])], job(["all"])) == (None, set())
    assert check([job(["all"])], job(["all"], "a")) == (None, {"a"})
    # against every earlier job: a third job that changes nothing still has the dropped algorithm
    assert check([job(["all"]), job(["all"], "a")], job(["all"], "a")) == (None, {"a"})
    assert check([job(["all"], "a")], job(["all"], "a,b")) == (None, {"b"})
    assert check([job(["a", "b", "c"])], job(["a", "c"])) == (None, {"b"})
    assert "only exclude more" in check([job(["all"], "a")], job(["all"]))[0]
    assert "adds c" in check([job(["a", "b"])], job(["a", "c"]))[0]
    assert "'all'" in check([job(["all"])], job(["a"]))[0]
    assert "differs in seed" in check([job(["all"])], job(["all"], seed=1))[0]
    # excluding an algorithm an explicit list does not have drops nothing
    assert check([job(["a", "b"])], job(["a", "b"], "z")) == (None, set())
    # journals written before exclude_algs existed
    old = job(["all"])
    del old["exclude_algs"]
    assert check([old], job(["all"], "a")) == (None, {"a"})
    # a journal of a run with param maps (removed), and one that had none
    assert "no longer supported" in check([job(["all"], param_maps={"circ_graph": "0123"})], job(["all"]))[0]
    assert check([job(["all"], param_maps={})], job(["all"])) == (None, set())
    # another param tree for an algorithm
    assert "differs in param_trees" in check([job(["all"], param_trees={"tsp_tree": "a"})],
                                             job(["all"], param_trees={"tsp_tree": "b"}))[0]


def test_journal_salvage():
    op, cvar = "allreduce", "cvar." + collmodel.OPS["allreduce"]
    req = lambda alg, m: {"op": op, "m": m, "p": 8, "ppn": 4, cvar: alg}
    rep = lambda t: {"status": "ok", "t_us": [t], "wall_us": t}
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "j.log")
        with open(path, "w") as f:     # one job of 100 s, 4 replies: 25 s each
            f.write(json.dumps({"time": 0.0, "job": dict(job(["a", "b", "c"]), start=0.0)}) + "\n")
            for i, (alg, m) in enumerate([("a", 4), ("b", 4), ("c", 4), ("a", 8)]):
                f.write(json.dumps({"time": 25.0 * (i + 1), "req": req(alg, m), "rep": rep(i)}) + "\n")
        # in order: the first miss ends the replay of the journal
        j = collmodel.Journal(path, True)
        assert j.take(req("a", 4)) == rep(0) and j.take(req("a", 16)) is None
        assert j.take(req("c", 4)) is None and j.n_cached == 1
        # salvage: out of order, b left out; 3 of the 4 replies billed
        j = collmodel.Journal(path, True)
        j.salvage = True
        assert j.take(req("c", 4)) == rep(2) and j.take(req("a", 16)) is None
        assert j.take(req("a", 8)) == rep(3) and j.take(req("a", 4)) == rep(0)
        assert j.take(req("a", 4)) is None and j.n_cached == 3
        assert abs(j.reused - 75.0) < 1e-9 and j.earlier_seconds() == 100.0


def run(*args, check=True):
    from helpers import synthetic
    return synthetic(*args, check=check)


def model(path):
    from helpers import load
    from v6 import variant_to_v6
    d = variant_to_v6(load(path))
    strip = lambda rs: sorted(json.dumps({k: v for k, v in r.items() if k != "job"}, sort_keys=True) for r in rs)
    return d["fit"], strip(d["data"]["measurements"]), strip(d["data"]["prechecks"])


def test_cut_journal_resumes_to_the_same_model():
    algs = "binomial,tree"
    with tempfile.TemporaryDirectory() as d:
        full_log, full = os.path.join(d, "full.log"), os.path.join(d, "full.json")
        run("--algs", algs, "--log", full_log, "--out", full)
        lines = open(full_log).readlines()
        cut_log, cut = os.path.join(d, "cut.log"), os.path.join(d, "cut.json")
        with open(cut_log, "w") as f:     # half the journal, the last line cut mid-way as by a kill
            f.writelines(lines[:len(lines) // 2])
            f.write(lines[len(lines) // 2][:40])
        r = run("--algs", algs, "--log", cut_log, "--out", cut, "--resume")
        assert "from the journal" in r.stdout
        assert model(full) == model(cut)
        for line in open(cut_log):        # the cut line was dropped, the journal is whole again
            json.loads(line)
        r = run("--algs", algs, "--log", cut_log, "--out", cut, "--resume", "--seed", "1", check=False)
        assert r.returncode != 0 and "differs in seed" in r.stderr


def test_resume_with_fewer_algorithms():
    algs3, algs2 = "binomial,tree,circ_graph", "binomial,tree"
    with tempfile.TemporaryDirectory() as d:
        full_log = os.path.join(d, "full.log")
        run("--algs", algs3, "--log", full_log, "--out", os.path.join(d, "full.json"))
        lines = open(full_log).readlines()
        cut_log, cut = os.path.join(d, "cut.log"), os.path.join(d, "cut.json")
        with open(cut_log, "w") as f:
            f.writelines(lines[:len(lines) // 2])
        recs = [json.loads(x) for x in lines[:len(lines) // 2]]
        kept = sum(1 for x in recs if "req" in x and collmodel.req_alg(x["req"], "bcast") != "circ_graph")
        r = run("--algs", algs2, "--log", cut_log, "--out", cut, "--resume")
        assert "dropped: " + "circ_graph" in r.stderr
        reused = int(re.search(r"\((\d+) from the journal\)", r.stdout).group(1))
        assert 0 < reused <= kept
        assert {x.name for x, _ in collmodel.model_file.load(cut)[0].records()} <= {"binomial", "tree"}
        r = run("--algs", algs3, "--log", cut_log, "--out", cut, "--resume", check=False)
        assert r.returncode != 0 and "adds " + "circ_graph" in r.stderr


if __name__ == "__main__":
    test_resume_check()
    test_journal_salvage()
    test_cut_journal_resumes_to_the_same_model()
    test_resume_with_fewer_algorithms()
    print("ok")
