import io
import json
import os
import sys
import tempfile
import types
from contextlib import redirect_stderr, redirect_stdout
from importlib.machinery import SourceFileLoader

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from csel_tuner import model_file  # noqa: E402
from csel_tuner.algo_params import K, M, load_maps, param_map, rule, theta_of_req  # noqa: E402
from csel_tuner.coll_algo import catalog_entry, coll_algo  # noqa: E402
from csel_tuner.variant import default_tags, param_variant  # noqa: E402
from helpers import measurements, named, variant  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_param_circ_graph import synth_cells  # noqa: E402


def tool(name):
    return SourceFileLoader(name, os.path.join(REPO, "bin", name)).load_module()


def test_version_check():
    d = param_map.default("bcast", "circ_graph").to_dict()
    assert d["version"] == rule("circ_graph").VERSION
    for bad in (dict(d, version=rule("circ_graph").VERSION + 1), {k: v for k, v in d.items() if k != "version"}):
        try:
            param_map.from_dict("circ_graph", bad)
            assert False, "a map of another rule version must be refused"
        except ValueError as e:
            assert "rule version" in str(e) and "--refit" in str(e), e
    # collmodel and colltree refuse such a map in a model, before measuring or writing anything
    ct = tool("colltree")
    with tempfile.TemporaryDirectory() as tmp:
        f = os.path.join(tmp, "m.model")
        u = variant("bcast", LAYS, {"N": [1, 2], "ppn": [1, 4], "m": [1, 1]},
                    algorithms={"circ_graph": {"param_map": d}})
        text = model_file.dumps([u])
        open(f, "w").write(text.replace('"version":%d' % d["version"], '"version":%d' % (d["version"] + 1)))
        try:
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                ct.main([f, "--out", os.path.join(tmp, "t.json")])
            assert False, "colltree must refuse the map"
        except SystemExit as e:
            assert "rule version" in str(e), e
        from csel_tuner import run_unit as cm
        try:
            cm.load_model(f)
            assert False, "collmodel must refuse the map"
        except SystemExit as e:
            assert "rule version" in str(e), e


def test_identity():
    assert rule("circ_graph").PARAMS == ["chunk_size", "q_len"]
    for bad in ("no_such_rule", "../x", ""):
        try:
            rule(bad)
            assert False, "no rule %r" % bad
        except ValueError as e:
            assert "rule" in str(e), e
    a = param_map.default("bcast", "circ_graph")
    b = param_map.default("bcast", "circ_graph", A=8 * K)
    assert a.hash != b.hash
    assert param_map("circ_graph", "circ_graph", a.consts, {"note": "x"}).hash == a.hash    # fit is not identity
    d = a.to_dict()
    assert param_map.from_dict("circ_graph", d).consts == a.consts
    d["consts"] = dict(d["consts"], C=1 << 20)
    try:
        param_map.from_dict("circ_graph", d)
        assert False, "an edited map must be refused"
    except ValueError as e:
        assert "hash" in str(e)
    cv = a.req_cvars("ibcast", 64, 1 * M)
    assert cv == {"cvar.MPIR_CVAR_IBCAST_CIRC_GRAPH_CHUNK_SIZE": 128 * K, "cvar.MPIR_CVAR_IBCAST_CIRC_GRAPH_Q_LEN": 8}
    assert theta_of_req(dict(cv, op="ibcast"), "ibcast", a) == {"chunk_size": 128 * K, "q_len": 8}
    assert theta_of_req({"op": "ibcast"}, "ibcast", a) is None


LAYS = [(1, 4), (2, 1), (2, 4)]
def param_unit(op="bcast", pm=None, meas=True, launch="host", truth=None):
    pm = pm or param_map.default(op, "circ_graph")
    u = param_variant(default_tags(op, launch), LAYS, {"N": [1, 2], "ppn": [1, 4], "m": [1, 4 * M]})
    x = u.model(coll_algo(catalog_entry(op, "circ_graph", {})))
    x.fit = pm
    if meas:
        truth = truth or param_map.default(op, "circ_graph", F=8 * K, A=4 * K, Fb=32 * K, C=256 * K)
        u.jobs = [{"start": 0}]
        for c in synth_cells(truth):
            for ch, t in c["t"].items():
                x.data.add_meas(0, c["N"], c["ppn"], c["m"], [t, t], 10.0, params={"chunk_size": ch, "q_len": 8})
    return u


def test_algoparam_refit():
    ap = tool("algoparam")
    with tempfile.TemporaryDirectory() as tmp:
        f, g = os.path.join(tmp, "cal.model"), os.path.join(tmp, "maps.model")
        model_file.save(f, [param_unit()])
        with redirect_stdout(io.StringIO()) as out:
            ap.main(["--op", "bcast", "--also", "ibcast,allgather", "--refit", f, "--out", g])
        assert "regret on the rows: rule max 1.000" in out.getvalue(), out.getvalue()
        maps = {op: load_maps(g, op, "host")["circ_graph"] for op in ("bcast", "ibcast", "allgather")}
        assert len({pm.hash for pm in maps.values()}) == 1
        assert maps["ibcast"].fit == {"from": "bcast", "op": "ibcast"}
        assert load_maps(g, "bcast", "gpu") == {}           # host maps do not serve device buffers
        # --set keeps a constant; the refit replaces the units of the same tags, keeps others
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as err:
            ap.main(["--op", "bcast", "--refit", f, "--out", g, "--set", "A=64K"])
        assert "stays on ibcast, allgather" in err.getvalue(), err.getvalue()
        assert load_maps(g, "bcast", "host")["circ_graph"].consts["A"] == 64 * K
        assert load_maps(g, "ibcast", "host")["circ_graph"].consts["A"] != 64 * K
        assert len(model_file.load(g)) == 3
        assert load_maps(g, "bcast", "host")["circ_graph"].fit["set"] == {"A": 64 * K}
        try:
            with redirect_stderr(io.StringIO()):
                ap.main(["--op", "bcast", "--also", "reduce", "--refit", f, "--out", g])
            assert False, "another family must be refused"
        except SystemExit:
            pass
        # a refit of a refit keeps the constants fixed before; --set replaces one, --unset drops one
        h = os.path.join(tmp, "maps2.model")

        def refit(src, *extra):
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as err:
                ap.main(["--op", "bcast", "--refit", src, "--out", h] + list(extra))
            return load_maps(h, "bcast", "host")["circ_graph"], err.getvalue()
        pm, err = refit(g)
        assert pm.consts["A"] == 64 * K and pm.fit["set"] == {"A": 64 * K} and "fixed in" in err, err
        pm, _ = refit(g, "--set", "A=32K", "--set", "F=4K")
        assert (pm.consts["A"], pm.consts["F"]) == (32 * K, 4 * K) and pm.fit["set"] == {"A": 32 * K, "F": 4 * K}
        pm, _ = refit(g, "--unset", "A")
        assert pm.consts["A"] == 4 * K and pm.fit["set"] == {}        # fitted again: the rows' own A
        for bad in (["--refit", g, "--unset", "Z"], ["--unset", "A", "--launcher", "x"]):
            try:
                with redirect_stderr(io.StringIO()):
                    ap.main(["--op", "bcast", "--out", h] + bad)
                assert False, bad
            except SystemExit:
                pass


def test_algoparam_refit_launch():
    ap = tool("algoparam")
    gpu_truth = param_map.default("bcast", "circ_graph", F=16 * K, A=8 * K, Fb=64 * K, C=512 * K)

    def follower(op, launch):
        pm = param_map.default(op, "circ_graph")
        return param_unit(op, param_map("circ_graph", "circ_graph", pm.consts, {"from": "bcast", "op": op}),
                          meas=False, launch=launch)

    def run(*args):
        with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
            ap.main(["--op", "bcast"] + list(args))
        return out.getvalue(), err.getvalue()

    with tempfile.TemporaryDirectory() as tmp:
        f, g = os.path.join(tmp, "cg.model"), os.path.join(tmp, "x.model")
        units = [param_unit(), follower("ibcast", "host"), param_unit(launch="gpu", truth=gpu_truth),
                 follower("ibcast", "gpu"), param_unit("allreduce", meas=False)]
        model_file.save(f, units)
        before = {(u.op, u.mem): u.by_name("circ_graph")[0].fit.hash for u in model_file.load(f)}
        # without --launch: refused, naming the launch kinds
        try:
            run("--refit", f, "--out", g)
            assert False, "two launch kinds need --launch"
        except SystemExit as e:
            assert "launch gpu, host" in str(e) and "--launch" in str(e), e
        # --launch picks the unit; ibcast, which carries that map in the file, is refitted with it
        _, err = run("--refit", f, "--launch", "gpu", "--out", g)
        assert "also serves ibcast" in err, err
        assert sorted((u.op, u.mem) for u in model_file.load(g)) == [("bcast", "gpu"), ("ibcast", "gpu")]
        gpu = load_maps(g, "bcast", "gpu")["circ_graph"]
        assert (gpu.consts["F"], gpu.consts["A"]) == (16 * K, 8 * K), gpu.consts     # the gpu rows, not host
        assert load_maps(g, "ibcast", "gpu")["circ_graph"].hash == gpu.hash
        # device buffers without GPU_COLL: the gpu unit (same buffers), written as it was
        _, err = run("--refit", f, "--launch", "device", "--out", os.path.join(tmp, "d.model"))
        assert "no device unit" in err and "launch=gpu" in err, err
        assert load_maps(os.path.join(tmp, "d.model"), "bcast", "gpu")["circ_graph"].hash == gpu.hash
        # in place, host: the host bcast family is replaced, the gpu units and allreduce stay
        run("--refit", f, "--launch", "host", "--set", "A=64K", "--out", f)
        after = {(u.op, u.mem): u.by_name("circ_graph")[0].fit.hash for u in model_file.load(f)}
        assert sorted(after) == sorted(before)
        changed = {k for k in after if after[k] != before[k]}
        assert changed == {("bcast", "host"), ("ibcast", "host")}, changed
        assert load_maps(f, "ibcast", "host")["circ_graph"].consts["A"] == 64 * K
        assert measurements(model_file.load(f)[2]) == measurements(units[2])      # gpu data kept
        # an --also without ibcast leaves it on the earlier map, and says so
        _, err = run("--refit", f, "--launch", "host", "--also", "allgather", "--set", "A=32K", "--out", f)
        assert "stays on ibcast" in err, err
        assert load_maps(f, "ibcast", "host")["circ_graph"].consts["A"] == 64 * K
        # a launch kind the file lacks
        model_file.save(g, units[:2])
        try:
            run("--refit", g, "--launch", "gpu", "--out", os.path.join(tmp, "z.model"))
            assert False, "no gpu unit"
        except SystemExit as e:
            assert "--launch gpu" in str(e) and "host" in str(e), e


def test_collmodel_maps():
    from csel_tuner import run_unit as cm
    with tempfile.TemporaryDirectory() as tmp:
        g = os.path.join(tmp, "maps.model")
        pm = param_map.default("bcast", "circ_graph", A=4 * K)
        model_file.save(g, [param_unit(pm=pm, meas=False)])
        a = types.SimpleNamespace(param_map=g, op="bcast", launch="host")
        with redirect_stderr(io.StringIO()):
            assert cm.param_maps(a, None)["circ_graph"].hash == pm.hash
            # the model's map is used without --param-map
            base = variant("bcast", LAYS, {"N": [1, 2], "ppn": [1, 4], "m": [1, 1]},
                           algorithms={"circ_graph": {"param_map": pm.to_dict()}})
            assert cm.param_maps(types.SimpleNamespace(param_map=None, op="bcast", launch="host"), base) \
                ["circ_graph"].hash == pm.hash
            # another map for a model's algorithm, or a map for one measured at its defaults, is refused
            for algs, meas in (({"circ_graph": {"leaf": None,
                                                "param_map": param_map.default("bcast", "circ_graph").to_dict()}}, []),
                               ({"circ_graph": {"leaf": None}}, [("circ_graph", 2, 4, 1)])):
                base = variant("bcast", LAYS, {"N": [1, 2], "ppn": [1, 4], "m": [1, 1]}, algorithms=algs)
                for alg, n, q, m in meas:
                    named(base, alg).data.add_meas(0, n, q, m, [1.0], 1.0)
                try:
                    cm.param_maps(a, base)
                    assert False, "a conflicting map must be refused"
                except SystemExit:
                    pass



def test_collmodel_synthetic_map():
    from helpers import load, synthetic
    with tempfile.TemporaryDirectory() as tmp:
        g, m, log = (os.path.join(tmp, x) for x in ("maps.model", "m.model", "j.log"))
        pm = param_map.default("bcast", "circ_graph", A=4 * K)
        model_file.save(g, [param_unit(pm=pm, meas=False)])
        synthetic("--algs", "binomial,circ_graph", "--param-map", g, "--nodes", "4", "--ppn", "8",
                  "--budget-node-h", "0.02", "--log", log, "--out", m)
        assert named(load(m), "circ_graph").algo.theta.hash == pm.hash
        reqs = [json.loads(x)["req"] for x in open(log) if '"req"' in x]
        cg = [r for r in reqs if r["alg"] == "circ_graph" and not r.get("probe")]
        assert cg and all(theta_of_req(r, "bcast", pm) == pm.theta(r["p"], r["m"]) for r in cg)

SIZES = [2 ** k for k in range(0, 25, 2)]
TLAYS = [(1, 2), (1, 4), (2, 1), (2, 2), (2, 4), (4, 4)]


def walk(obj, x):
    while True:
        for key, sub in obj.items():
            if key.startswith("algorithm="):
                return key, sub
            if key == "any":
                ok = True
            elif key in ("pof2", "!pof2"):
                ok = (x["pof2"] > 0.5) == (key == "pof2")
            else:
                name, t = key.rstrip(")").split("(")
                ok = x[{"comm_size": "p", "msg_size": "m", "num_nodes": "N", "ppn": "ppn"}[name]] <= int(t)
            if ok:
                obj = sub
                break


def test_colltree_leaves():
    ct = tool("colltree")
    pm = param_map.default("bcast", "circ_graph")
    algs = {"binomial": {}, "circ_graph": {"param_map": pm.to_dict()}}
    m = variant("bcast", TLAYS, {"N": [1, 4], "ppn": [1, 4], "m": [1, SIZES[-1]]}, [], algorithms=algs)
    m.masks = {lay: 0 for lay in TLAYS}
    s = np.array(SIZES, float)
    for lay in TLAYS:
        p = lay[0] * lay[1]
        named(m, "binomial").set_curve(lay, np.log2(1 + np.log2(p) * (1 + s / 1e3)), SIZES)
        named(m, "circ_graph").set_curve(lay, np.log2(20 + s / 1e3 * 1.5), SIZES)      # wins at large m
    with tempfile.TemporaryDirectory() as tmp:
        f, t = os.path.join(tmp, "m.model"), os.path.join(tmp, "t.json")
        model_file.save(f, [m])
        with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()):
            ct.main([f, "--out", t])
        assert "leaf parameters from its param map" in out.getvalue(), out.getvalue()
        tree = json.load(open(t))["name=bcast-intra-0"]
    seen = set()
    for n, q in TLAYS:
        for size in SIZES:
            x = {"p": n * q, "m": size, "pof2": float(n * q & (n * q - 1) == 0)}
            key, params = walk(tree, x)
            if key.endswith("circ_graph"):
                assert params == pm.theta(n * q, size), (n, q, size, params)
                seen.add(params["chunk_size"])
    assert len(seen) >= 3, seen          # several theta regions, split inside circ_graph's leaves



def scoped_unit(op, alg, pm):
    u = param_variant(dict(default_tags(op, "host"), alg=alg), LAYS, {"N": [1, 2], "ppn": [1, 4], "m": [1, 4 * M]})
    x = u.model(coll_algo(catalog_entry(op, alg, {})))
    x.fit = pm
    return u


def test_collmodel_synthetic_scoped_map():
    # maps with a constant set per node scope: every request of a mapped algorithm carries the theta
    # of its layout's scope (and ppn); two mapped algorithms of one collective in one file
    from helpers import load, synthetic
    with tempfile.TemporaryDirectory() as tmp:
        g, m, log = (os.path.join(tmp, x) for x in ("maps.model", "m.model", "j.log"))
        maps = {alg: param_map.default("bcast", alg) for alg in ("tree", "pipelined_tree")}
        model_file.save(g, [scoped_unit("bcast", alg, pm) for alg, pm in maps.items()])
        assert {alg: pm.hash for alg, pm in load_maps(g, "bcast", "host").items()} == \
            {alg: pm.hash for alg, pm in maps.items()}
        synthetic("--algs", "binomial,tree,pipelined_tree", "--param-map", g, "--nodes", "4", "--ppn", "8",
                  "--budget-node-h", "0.02", "--log", log, "--out", m)
        for alg, pm in maps.items():
            assert named(load(m), alg).algo.theta.hash == pm.hash
        reqs = [json.loads(x)["req"] for x in open(log) if '"req"' in x]
        seen = set()
        for alg, pm in maps.items():
            mine = [r for r in reqs if r["alg"] == alg and not r.get("probe")]
            assert mine and all(theta_of_req(r, "bcast", pm) == pm.theta(r["p"], r["m"], r["ppn"]) for r in mine)
            seen |= {r["p"] == r["ppn"] for r in mine}
        assert seen == {True, False}            # both node scopes measured


def test_colltree_scoped_leaves():
    # a leaf of a scoped map splits on num_nodes where the scopes' theta differ
    ct = tool("colltree")
    pm = param_map.default("bcast", "pipelined_tree")
    algs = {"binomial": {}, "pipelined_tree": {"param_map": pm.to_dict()}}
    m = variant("bcast", TLAYS, {"N": [1, 4], "ppn": [1, 4], "m": [1, SIZES[-1]]}, [], algorithms=algs)
    m.masks = {lay: 0 for lay in TLAYS}
    s = np.array(SIZES, float)
    for lay in TLAYS:
        p = lay[0] * lay[1]
        named(m, "binomial").set_curve(lay, np.log2(1 + np.log2(p) * (1 + s / 1e3)), SIZES)
        named(m, "pipelined_tree").set_curve(lay, np.log2(20 + s / 1e3 * 1.5), SIZES)      # wins at large m
    with tempfile.TemporaryDirectory() as tmp:
        f, t = os.path.join(tmp, "m.model"), os.path.join(tmp, "t.json")
        model_file.save(f, [m])
        with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
            ct.main([f, "--out", t])
        assert "leaf parameters from its param map" in out.getvalue(), out.getvalue()
        assert "not separable" not in err.getvalue(), err.getvalue()
        tree = json.load(open(t))["name=bcast-intra-0"]
    seen = set()
    for n, q in TLAYS:
        for size in SIZES:
            x = {"p": n * q, "m": size, "N": n, "ppn": q, "pof2": float(n * q & (n * q - 1) == 0)}
            key, params = walk(tree, x)
            if key.endswith("pipelined_tree"):
                assert params == pm.theta(n * q, size, q), (n, q, size, params)
                seen.add((n == 1, params["tree_type"]))
    assert (True, "kary") in seen and (False, "knomial_1") in seen, seen        # the scopes' large-m trees


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("ok")
