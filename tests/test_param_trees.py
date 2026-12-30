import json
import os
import subprocess
import sys
import tempfile

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from csel_tuner import model_file  # noqa: E402
from csel_tuner.algo_params import fits_in, param_tree, point  # noqa: E402
from csel_tuner.param_campaign import prune  # noqa: E402
from csel_tuner.param_candidates import candidates, cvar_name, cvars_of  # noqa: E402
from csel_tuner.synthetic import param_server  # noqa: E402

SMALL = ["--nodes", "4", "--ppn", "8", "--max-m", "65536"]
# igather with MPICH's buffer restrictions, so that a model of device buffers can be built
CATALOG = """
restrictions:
    0  - inplace:                  MPIR_Csel_sendbuf_inplace
    1  - pof2:                     MPIR_Csel_comm_size_is_pof2
    2  - gpu_local:                MPIR_Csel_is_gpu_local
    3  - gpu_coll:                 MPIR_Csel_is_gpu_coll

conditions:
    comm_size(thresh):      MPIR_Csel_comm_size
    msg_size(thresh):       MPIR_Csel_msg_size
    num_nodes(thresh):      MPIR_Csel_num_nodes
    ppn(thresh):            MPIR_Csel_ppn

general:
    MPIR_Coll_nb
        inner: i$coll-intra@comm
    MPIR_Coll_buffer_swap
        restrictions: gpu_local
        inner: $coll-intra@comm[gpu_local=0]

igather-intra:
    sched_binomial
    tsp_tree
        extra_params: k
        cvar_params: TREE_KVAL
"""


def tool(name, *args, check=True):
    r = subprocess.run([sys.executable, os.path.join(REPO, "bin", name), *args], stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE, universal_newlines=True)
    if check and r.returncode:
        raise AssertionError("%s %s: %s" % (name, " ".join(args), r.stderr[-2000:]))
    return r


def true_regret(path):
    # the tree's theta against the truth's best candidate, noise-free, at every cell the campaign measured
    srv = param_server("host", 0, 0.0)
    out = {}
    for u in model_file.load(path):
        for x in u.models.values():
            op, alg = u.coll, x.name
            cv = {k: cvar_name(op, c) for k, c in cvars_of(op, alg).items()}

            def t(n, q, m, th):
                req = dict({"op": op, "alg": alg, "m": m, "p": n * q, "ppn": q}, **{"cvar." + cv[k]: v
                                                                                   for k, v in th.items()})
                return srv.time(req, exact=True)
            r = []
            for n, q, m in sorted({(r["N"], r["ppn"], r["m"]) for r in x.data.meas}):
                best = min(t(n, q, m, c) for c in candidates(op, alg))
                r.append(t(n, q, m, x.fit.theta(point(n * q, m, n, q))) / best)
            out[(op, alg)] = (float(np.exp(np.mean(np.log(r)))), float(np.max(r)))
    return out


def test_recovers_truth():
    # Q11: the tree recovers a known truth table: regret ~1 on the full grid
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "p.model")
        r = tool("algoparam", "--synthetic", "--algs", "allreduce:recexch,bcast:circ_graph,igather:tsp_tree",
                 "--nodes", "4", "--ppn", "8", "--max-m", "1048576", "--out", out)
        assert "screen: " in r.stdout and "MPICH default" in r.stdout, r.stdout
        for key, (gm, mx) in true_regret(out).items():
            assert gm <= 1.01 and mx <= 1.1, (key, gm, mx)
        u = [v for v in model_file.load(out) if v.coll == "allreduce"][0]
        rep = u.models["recexch"].fit.report
        assert rep["screen"]["kept"] <= 13 and "k:2,single_phase_recv:0" in rep["survivors"]   # the default kept


def test_param_tree():
    tree = {"cond": "num_nodes", "le": 1, "then": {"theta": {"k": 4}},
            "else": {"cond": "msg_size", "le": 1024, "then": {"theta": {"k": 2}}, "else": {"theta": {"k": 8}}}}
    dom = {"N": [1, 4], "ppn": [1, 2, 4], "p": [2, 16], "m": [1, 65536], "launch": "host"}
    t = param_tree(["k"], tree, ["num_nodes", "msg_size"], dom)
    back = param_tree.from_dict(json.loads(json.dumps(t.to_dict())))
    assert back.hash == t.hash and back.key() == "tree@" + t.hash
    d = json.loads(json.dumps(t.to_dict()))
    d["tree"]["then"]["theta"]["k"] = 5
    try:
        param_tree.from_dict(d)
        assert False
    except ValueError as e:
        assert "does not match" in str(e)
    assert t.theta(point(8, 100, 2, 4)) == {"k": 2} and t.theta(point(4, 100, 1, 4)) == {"k": 4}
    assert t.theta(point(64, 1 << 30, 16, 4)) == {"k": 8}           # beyond the domain: the edge leaf
    assert t.outside(point(64, 1 << 30, 16, 4)) == ["N", "p", "m"] and not t.outside(point(8, 100, 2, 4))
    # the example scaling shape: past the edge a power of the axis, a power of two, clamped
    s = {"param": "k", "axis": "m", "shape": "pow", "b": 0.5, "edge": 65536, "lo": 2, "hi": 32}
    ts = param_tree(["k"], tree, ["num_nodes", "msg_size"], dom, [s])
    assert ts.hash != t.hash
    assert ts.theta(point(8, 65536, 2, 4)) == {"k": 8} and ts.theta(point(8, 4 * 65536, 2, 4)) == {"k": 16}
    assert ts.theta(point(8, 1 << 30, 2, 4)) == {"k": 32}
    for bad in ({"theta": {"q": 1}}, ):
        try:
            param_tree(["k"], bad, ["msg_size"], dom)
            assert False
        except ValueError as e:
            assert "parameters" in str(e)


def test_prune():
    # 4 cells x 5 candidates; candidate 4 is never near the best
    T = np.array([[1.0, 1.02, 2.0, 3.0, 9.0],
                  [2.0, 1.0, 2.0, 3.0, 9.0],
                  [3.0, 3.0, 1.0, 1.01, 9.0],
                  [3.0, 3.0, 2.0, 1.0, 9.0]])
    cands = [{"k": k} for k in range(5)]
    keep, rep = prune(T, cands, 0.05, 12)
    assert keep == [0, 1, 2, 3] and rep["dropped"] == ["k:4"] and rep["worst_kept_regret"] == 1.0
    keep, rep = prune(T, cands, 0.05, 2, always=[4])
    assert keep == [1, 3, 4] and rep["worst_kept_regret"] == 1.02      # greedy {2, 1}, a swap {3, 1}; 4 always


def test_resume_refit_again():
    with tempfile.TemporaryDirectory() as tmp:
        p = lambda x: os.path.join(tmp, x)
        tool("algoparam", "--synthetic", "--algs", "igather:tsp_tree", *SMALL, "--out", p("a.model"), "--log", p("a.log"))
        r = tool("algoparam", "--synthetic", "--algs", "igather:tsp_tree", *SMALL, "--out", p("b.model"),
                 "--log", p("a.log"), "--resume")
        assert " 0 requests sent" in r.stdout, r.stdout
        r = tool("algoparam", "--synthetic", "--algs", "iscatter:tsp_tree", *SMALL, "--out", p("x.model"),
                 "--log", p("a.log"), "--resume", check=False)
        assert r.returncode and "differs in algs" in r.stderr
        fit = lambda f: model_file.load(f)[0].models["tsp_tree"]
        assert fit(p("a.model")).fit.hash == fit(p("b.model")).fit.hash
        tool("algoparam", "--algs", "igather:tsp_tree", "--model", p("a.model"), "--refit", "--out", p("c.model"))
        assert fit(p("c.model")).fit.hash == fit(p("a.model")).fit.hash
        # another launch at the survivors: both launches' measurements, the least time per cell
        tool("algoparam", "--synthetic", "--seed", "1", "--algs", "igather:tsp_tree", *SMALL, "--model", p("a.model"),
             "--out", p("d.model"))
        (u,) = model_file.load(p("d.model"))
        x = u.models["tsp_tree"]
        assert len(u.jobs) == 2 and len(x.data.meas) == 2 * len(fit(p("a.model")).data.meas)
        assert {r["job"] for r in x.data.meas} == {0, 1}


def test_max_req_s():
    # requests predicted above --max-req-s are left out at a layout's larger sizes, journaled, kept on resume
    with tempfile.TemporaryDirectory() as tmp:
        p = lambda x: os.path.join(tmp, x)
        base = ["algoparam", "--synthetic", "--algs", "igather:tsp_tree", *SMALL]
        tool(*base, "--out", p("a.model"))
        r = tool(*base, "--max-req-s", "0.005", "--out", p("b.model"), "--log", p("b.log"))
        assert "guard: " in r.stdout, r.stdout
        reps = [json.loads(line)["rep"] for line in open(p("b.log")) if '"req"' in line]
        guarded = [x for x in reps if x["status"] == "guarded"]
        assert guarded and all(x["wall_us"] == 0.0 for x in guarded)
        r = tool(*base, "--max-req-s", "0.005", "--out", p("c.model"), "--log", p("b.log"), "--resume")
        assert " 0 requests sent" in r.stdout and "guard: %d " % len(guarded) in r.stdout, r.stdout
        meas = lambda f: len(model_file.load(f)[0].models["tsp_tree"].data.meas)
        assert meas(p("b.model")) == len(reps) - len(guarded) < meas(p("a.model"))


def test_twins():
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "p.model")
        tool("algoparam", "--synthetic", "--algs", "allreduce:recexch", *SMALL, "--cap", "16", "--out", out)
        units = model_file.load(out)
        got = fits_in(units, "iallreduce", "host")
        assert set(got) == {"tsp_recexch", "tsp_recexch_single_buffer", "tsp_recexch_multiple_buffer"}
        x = got["tsp_recexch"]
        assert x.source == ("allreduce", "recexch") and x.cvars == {"k": "MPIR_CVAR_IALLREDUCE_RECEXCH_KVAL"}
        assert set(x.req_cvars(point(8, 64, 2, 4))) == {"cvar.MPIR_CVAR_IALLREDUCE_RECEXCH_KVAL"}
        assert fits_in(units, "iallreduce", "gpu") == {}
        r = tool("algoparam", "--synthetic", "--algs", "iallreduce:tsp_recexch", *SMALL, "--out", out, check=False)
        assert r.returncode and "--own-twins" in r.stderr
        tool("algoparam", "--synthetic", "--algs", "iallreduce:tsp_recexch", "--own-twins", "iallreduce:tsp_recexch",
             *SMALL, "--out", out)
        units = model_file.load(out)
        assert fits_in(units, "iallreduce", "host")["tsp_recexch"].source == ("iallreduce", "tsp_recexch")
        assert {u.coll for u in units} == {"allreduce", "iallreduce"}


def holds(key, x):
    feature = {"comm_size": "p", "msg_size": "m", "num_nodes": "N", "ppn": "ppn"}
    if key == "any":
        return True
    if key in ("pof2", "!pof2"):
        return (x["pof2"] > 0.5) == (key == "pof2")
    name, t = key.rstrip(")").split("(")
    return x[feature[name]] <= int(t)


def leaf_of(obj, x):
    while True:
        for key, sub in obj.items():
            if key.startswith("algorithm="):
                return key[len("algorithm="):], sub
            if holds(key, x):
                obj = sub
                break


def param_leaf(obj, x):
    # a params- tree: cases ending with any; its leaf is the object of all the parameters
    while "any" in obj:
        obj = next(sub for key, sub in obj.items() if holds(key, x))
    return obj


def test_collmodel_and_colltree():
    with tempfile.TemporaryDirectory() as tmp:
        p = lambda x: os.path.join(tmp, x)
        tool("algoparam", "--synthetic", "--algs", "igather:tsp_tree", *SMALL, "--out", p("p.model"))
        pt = model_file.load(p("p.model"))[0].models["tsp_tree"].fit
        base = ["--synthetic", *SMALL, "--op", "igather", "--algs", "tsp_tree,binomial"]
        r = tool("collmodel", *base, "--param-map", p("p.model"), "--log", p("s.log"), "--out", p("s.model"))
        assert "igather tsp_tree: measured at " + pt.key() in r.stderr, r.stderr
        (u,) = model_file.load(p("s.model"))
        x = u.by_name("tsp_tree")[0]
        assert x.algo.pmap.hash == pt.hash and x.key() == "tsp_tree map=" + pt.key()
        n = 0
        for line in open(p("s.log")):
            rec = json.loads(line)
            req = rec.get("req")
            if req and req["alg"] == "tsp_tree":
                q = req["ppn"]
                assert req["cvar.MPIR_CVAR_IGATHER_TREE_KVAL"] == pt.theta(point(req["p"], req["m"], req["p"] // q, q))["k"]
                n += 1
        assert n > 0
        # a tuned algorithm without a tree: listed; --require-maps refuses
        r = tool("collmodel", "--synthetic", *SMALL, "--op", "iscatter", "--algs", "tsp_tree,binomial", "--param-map",
                 p("p.model"), "--out", p("x.model"))
        assert "iscatter tsp_tree: no param tree; measured at its CVAR defaults" in r.stderr
        r = tool("collmodel", "--synthetic", *SMALL, "--op", "iscatter", "--algs", "tsp_tree", "--param-map",
                 p("p.model"), "--require-maps", "--out", p("x.model"), check=False)
        assert r.returncode and "--require-maps" in r.stderr
        # importing the campaign's replies (no node time)
        r = tool("collmodel", *base, "--param-map", p("p.model"), "--import-params", "--out", p("i.model"))
        assert "replies imported from --param-map" in r.stdout, r.stdout
        # the model keeps its tree: another one for the same algorithm is refused
        tool("algoparam", "--synthetic", "--seed", "3", "--algs", "igather:tsp_tree", *SMALL, "--out", p("q.model"))
        r = tool("collmodel", "--synthetic", *SMALL, "--op", "igather", "--algs", "tsp_tree", "--model", p("s.model"),
                 "--layouts", "2x2", "--param-map", p("q.model"), "--out", p("t.model"), check=False)
        if model_file.load(p("q.model"))[0].models["tsp_tree"].fit.hash != pt.hash:
            assert r.returncode and "a new param tree needs a new model" in r.stderr, r.stderr
        # colltree: tsp_tree leaves are {}, and its params- tree gives the tree's theta at every grid point
        # they serve
        r = tool("colltree", p("s.model"), "--node-aware", "--out", p("t.json"))
        name = "params-MPIR_TSP_Igather_sched_intra_tree-0"
        assert name + ": " + pt.key() + " of igather tsp_tree" in r.stdout, r.stdout
        out = json.load(open(p("t.json")))
        assert [k for k in out if k.startswith("name=params-")] == ["name=" + name]
        seen = 0
        for n_, q in u.layouts:
            for m in u.sizes:
                x_ = point(n_ * q, m, n_, q)
                leaf, params = leaf_of(out["name=igather-intra-0"], x_)
                if leaf == "MPIR_TSP_Igather_sched_intra_tree":
                    assert params == {}, params
                    assert param_leaf(out["name=" + name], x_) == {"k": pt.theta(x_)["k"]}, (n_, q, m)
                    seen += 1
        assert seen > 0
        # --with: a file's params- tree of the same name does not replace this run's
        with open(p("w.json"), "w") as f:
            json.dump({"name=" + name: {"k": 99}}, f)
        tool("colltree", p("s.model"), "--node-aware", "--with", p("w.json"), "--out", p("w_out.json"))
        assert json.load(open(p("w_out.json")))["name=" + name] == out["name=" + name]


def test_device_only_default():
    # an algorithm tuned only on device buffers: MPICH needs params-<algo>-0 without a variant too
    with tempfile.TemporaryDirectory() as tmp:
        p = lambda x: os.path.join(tmp, x)
        with open(p("coll_algorithms.txt"), "w") as f:
            f.write(CATALOG)
        cat = ["--catalog", p("coll_algorithms.txt")]
        tool("algoparam", "--synthetic", "--launch", "gpu", "--algs", "igather:tsp_tree", *SMALL,
             "--out", p("p.model"))
        algs = ["--op", "igather", "--algs", "tsp_tree,sched_binomial"]
        tool("collmodel", "--synthetic", *SMALL, *cat, *algs, "--out", p("h.model"))
        tool("collmodel", "--synthetic", *SMALL, *cat, *algs, "--launch", "gpu", "--param-map", p("p.model"),
             "--out", p("g.model"))
        r = tool("colltree", p("h.model"), p("g.model"), "--node-aware", "--out", p("t.json"))
        name = "params-MPIR_TSP_Igather_sched_intra_tree-0"
        assert "%s: a copy of %s-gpu" % (name, name) in r.stdout, r.stdout
        out = json.load(open(p("t.json")))
        assert out["name=" + name] == out["name=" + name + "-gpu"]


def test_scaling_expansion():
    with tempfile.TemporaryDirectory() as tmp:
        p = lambda x: os.path.join(tmp, x)
        tool("algoparam", "--synthetic", "--algs", "igather:tsp_tree", *SMALL, "--scale", "k:m:0.5",
             "--out", p("p.model"))
        pt = model_file.load(p("p.model"))[0].models["tsp_tree"].fit
        assert pt.scaling and pt.scaling[0]["edge"] == pt.domain["m"][1]
        tool("collmodel", "--synthetic", *SMALL, "--op", "igather", "--algs", "tsp_tree", "--param-map",
             p("p.model"), "--out", p("s.model"))
        r = tool("colltree", p("s.model"), "--out", p("t.json"))
        assert "its scaling is not expanded" in r.stdout, r.stdout
        edge = pt.domain["m"][1]
        tool("colltree", p("s.model"), "--out", p("t2.json"), "--max-size", str(8 * edge))
        text = open(p("t2.json")).read()
        assert "msg_size(%d)" % (2 * edge) in text and "msg_size(%d)" % (8 * edge) in text


if __name__ == "__main__":
    test_param_tree()
    test_prune()
    test_recovers_truth()
    test_resume_refit_again()
    test_twins()
    test_collmodel_and_colltree()
    test_device_only_default()
    test_scaling_expansion()
    print("ok")


def test_tree_candidates():
    from csel_tuner.param_candidates import canon
    assert len(candidates("bcast", "tree")) == 42
    pt = candidates("bcast", "pipelined_tree")
    assert len(pt) == 144 and not any(c["tree_type"] != "kary" and c["k"] < 2 for c in pt)
    c = lambda alg, p, m, **th: dict(canon("bcast", alg, th, p, m))
    # flat trees: kary k >= p-1, knomial k >= p (knomial_1 and _2 alike); one tree at p == 2
    assert c("tree", 8, 64, tree_type="kary", k=16, is_non_blocking=1)["k"] == 7
    assert c("tree", 8, 64, tree_type="knomial_2", k=8, is_non_blocking=1) == \
        c("tree", 8, 64, tree_type="knomial_1", k=16, is_non_blocking=1)
    assert c("tree", 2, 64, tree_type="knomial_2", k=4, is_non_blocking=1) == \
        c("tree", 2, 64, tree_type="kary", k=2, is_non_blocking=1)
    # recv_pre_posted acts only past 3 chunks
    th = dict(tree_type="kary", k=2, is_non_blocking=1, chunk_size=8192, recv_pre_posted=1)
    assert c("pipelined_tree", 16, 3 * 8192, **th)["recv_pre_posted"] == 0
    assert c("pipelined_tree", 16, 4 * 8192, **th)["recv_pre_posted"] == 1


def test_tree_synthetic():
    # enum values (tree_type) through a synthetic campaign
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "t.model")
        tool("algoparam", "--synthetic", "--algs", "bcast:tree,bcast:pipelined_tree", *SMALL, "--out", out)
        (u,) = model_file.load(out)
        for alg in ("tree", "pipelined_tree"):
            th = u.models[alg].fit.theta(point(32, 4096, 4, 8))
            assert isinstance(th["tree_type"], str) and th["tree_type"] in ("kary", "knomial_1", "knomial_2")


def test_server_crash():
    # a crash is blamed on the request that caused it (restart, then one by one), and --max-crashes stops
    with tempfile.TemporaryDirectory() as tmp:
        p = lambda x: os.path.join(tmp, x)
        base = ["algoparam", "--synthetic", "--algs", "igather:tsp_tree", *SMALL,
                "--synthetic-crash", "cvar.MPIR_CVAR_IGATHER_TREE_KVAL=16,p=32"]
        tool(*base, "--out", p("a.model"), "--log", p("a.log"))
        rows = [json.loads(line) for line in open(p("a.log")) if '"req"' in line]
        bad = [r for r in rows if r["rep"]["status"] != "ok"]
        assert bad and all(r["req"]["cvar.MPIR_CVAR_IGATHER_TREE_KVAL"] == 16 and r["req"]["p"] == 32
                           and r["rep"]["msg"].startswith("server crashed") for r in bad)
        r = tool(*base, "--max-crashes", "0", "--out", p("b.model"), "--log", p("b.log"), check=False)
        assert r.returncode == 1 and "more than --max-crashes 0" in r.stderr and not os.path.exists(p("b.model"))


def test_skip():
    # --skip leaves a known crash out: no request is sent, the rows are journaled as skipped, no crash happens
    with tempfile.TemporaryDirectory() as tmp:
        p = lambda x: os.path.join(tmp, x)
        tool("algoparam", "--synthetic", "--algs", "igather:tsp_tree", *SMALL, "--max-crashes", "0",
             "--synthetic-crash", "cvar.MPIR_CVAR_IGATHER_TREE_KVAL=16,p=32", "--skip", "igather:tsp_tree:k>=16",
             "--out", p("a.model"), "--log", p("a.log"))
        rows = [json.loads(line) for line in open(p("a.log")) if '"req"' in line]
        bad = [r for r in rows if r["rep"]["status"] != "ok"]
        assert bad and all(r["rep"]["status"] == "skipped" and r["req"]["cvar.MPIR_CVAR_IGATHER_TREE_KVAL"] >= 16
                           for r in bad)
        assert not [r for r in rows
                    if r["rep"]["status"] == "ok" and r["req"]["cvar.MPIR_CVAR_IGATHER_TREE_KVAL"] >= 16]
        # a condition on the cell: only at p=32
        tool("algoparam", "--synthetic", "--algs", "igather:tsp_tree", *SMALL, "--max-crashes", "0",
             "--synthetic-crash", "cvar.MPIR_CVAR_IGATHER_TREE_KVAL=16,p=32", "--skip", "igather:tsp_tree:k=16&p=32",
             "--out", p("c.model"), "--log", p("c.log"))
        rows = [json.loads(line) for line in open(p("c.log")) if '"req"' in line]
        bad = [r for r in rows if r["rep"]["status"] != "ok"]
        assert bad and all(r["rep"]["status"] == "skipped" and r["req"]["p"] == 32 for r in bad)
        r = tool("algoparam", "--synthetic", "--algs", "igather:tsp_tree", *SMALL, "--skip", "igather:tsp_tree:k",
                 "--out", p("b.model"), check=False)
        assert r.returncode == 2 and "--skip" in r.stderr


def test_resume_larger_cap():
    # a rerun with a larger --cap from a journal of the same points takes every answered request, in any order
    with tempfile.TemporaryDirectory() as tmp:
        p = lambda x: os.path.join(tmp, x)
        base = ["algoparam", "--synthetic", "--algs", "bcast:pipelined_tree", *SMALL, "--keep-tol", "0.5"]
        tool(*base, "--out", p("a.model"), "--log", p("a.log"))
        head, *rows = open(p("a.log")).read().splitlines()
        h = json.loads(head)
        h["job"]["cap"] = 20
        with open(p("b.log"), "w") as f:
            f.write("\n".join([json.dumps(h)] + rows) + "\n")
        r = tool(*base, "--cap", "20", "--out", p("b.model"), "--log", p("b.log"), "--resume")
        tool(*base, "--cap", "20", "--out", p("c.model"))
        assert " 0 from the journal" not in r.stderr + r.stdout
        (b,), (c,) = model_file.load(p("b.model")), model_file.load(p("c.model"))
        assert b.models["pipelined_tree"].fit.hash == c.models["pipelined_tree"].fit.hash


def test_sibling_launches():
    # second launches of two algorithms of one collective, one at a time into one --out: each keeps its own
    with tempfile.TemporaryDirectory() as tmp:
        p = lambda x: os.path.join(tmp, x)
        both = "allgather:circ_graph,allgather:k_brucks"
        tool("algoparam", "--synthetic", "--algs", both, *SMALL, "--out", p("a.model"))
        for alg in both.split(","):
            again = ["algoparam", "--synthetic", "--seed", "1", "--algs", alg, *SMALL, "--model", p("a.model")]
            tool(*again, "--out", p("b.model"))
            tool(*again, "--out", p(alg + ".model"))
        (b,) = model_file.load(p("b.model"))
        for alg in both.split(","):
            k = alg.split(":")[1]
            (c,) = model_file.load(p(alg + ".model"))
            assert b.models[k].fit.hash == c.models[k].fit.hash, k
            assert len(b.models[k].data.meas) == len(c.models[k].data.meas), k
            assert len({r["job"] for r in b.models[k].data.meas}) == 2, k
