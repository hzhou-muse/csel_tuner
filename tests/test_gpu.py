"""Device buffers: the restrictions the memory kind decides, and bin/colltree
merging a host and a gpu model into one tuning file: gpu_coll selects the gpu
model's subtrees, and gpu_local only chooses a swap, in the tree main reaches."""
import io
import json
import os
import sys
import tempfile
from contextlib import redirect_stdout

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from csel_tuner.coll_algo import coll_algo  # noqa: E402
from helpers import load, named, save, variant  # noqa: E402
from v6 import variant_from_v6, variant_to_v6  # noqa: E402
from csel_tuner.restrict import infer_mask, mem_known  # noqa: E402
from csel_tuner.tree import json_choice  # noqa: E402

BITS = ["hierarchical", "gpu_local", "gpu_coll"]
HIER, GPU, GPU_COLL = 1, 2, 4
LAYOUTS = [(1, 2), (1, 4), (1, 8), (2, 1), (2, 2), (2, 4), (4, 1), (4, 2), (4, 4)]
SIZES = [2 ** k for k in range(0, 21, 2)]


def alg(mask, leaf=None):
    """An algorithm's info: its restrictions the bits of mask (in BITS)."""
    return {"leaf": leaf, "restrictions": [b for k, b in enumerate(BITS) if mask >> k & 1], "inner": []}


def curve(lay, lat, bw):
    """log2 T: a latency growing with log2 p, plus m / bandwidth."""
    p = lay[0] * lay[1]
    return np.log2(lat * (1 + np.log2(p)) + np.array(SIZES, float) / bw)


def model(mem, algs, masks, curves, conditions=BITS):
    m = variant("bcast", LAYOUTS, {"N": [1, 4], "ppn": [1, 8], "m": [SIZES[0], SIZES[-1]]}, conditions,
                launch=mem, algorithms=algs)
    m.algs = algs
    m.masks = dict(masks)
    for name, (lat, bw, where) in curves.items():
        for lay in LAYOUTS:
            if where(lay):
                named(m, name).set_curve(lay, curve(lay, lat, bw), SIZES)
    return m


def host_model():
    return model("host", {"binomial": alg(0), "scatter": alg(0)}, {l: 0 for l in LAYOUTS},
                 {"binomial": (1.0, 1e3, lambda l: True), "scatter": (3.0, 1e4, lambda l: True)})


def device_model(conditions=BITS):
    """binomial/scatter as on host but slower; buffer_swap (gpu) fastest for
    large messages; ipc_read (gpu, gpu_coll) fastest on one node."""
    masks = {l: GPU | (GPU_COLL if l[0] == 1 else 0) for l in LAYOUTS}
    algs = {"binomial": alg(0), "scatter": alg(0), "buffer_swap": alg(GPU, "MPIR_Coll_buffer_swap"),
            "ipc_read": alg(GPU | GPU_COLL, "MPIDI_IPC_bcast_ipc_read")}
    return model("device", algs, masks, {
        "binomial": (10.0, 1e3, lambda l: True), "scatter": (30.0, 1e4, lambda l: True),
        "buffer_swap": (40.0, 1e6, lambda l: True), "ipc_read": (0.5, 1e7, lambda l: l[0] == 1)},
        conditions)


def gpu_model(conditions=BITS, without=()):
    """Launch kind gpu (MPIR_CVAR_ENABLE_GPU_COLL=1): gpu and gpu_coll hold at every layout."""
    m = device_model(conditions)
    curves = {"binomial": (10.0, 1e3, lambda l: True), "scatter": (30.0, 1e4, lambda l: True),
              "buffer_swap": (40.0, 1e6, lambda l: True), "ipc_read": (0.5, 1e7, lambda l: l[0] == 1)}
    return model("gpu", m.algs, {l: GPU | GPU_COLL for l in LAYOUTS},
                 {k: v for k, v in curves.items() if k not in without}, conditions)


def local_keys(obj):
    """The values of every gpu_local key in a tuning file object."""
    if not isinstance(obj, dict):
        return []
    out = [v for k, v in obj.items() if k.lstrip("!") == "gpu_local"]
    for v in obj.values():
        out += local_keys(v)
    return out


def leaves(obj):
    """The leaves of a tree object: call= strings and algorithm keys."""
    if isinstance(obj, str):
        return {obj}
    out = set()
    for k, v in obj.items():
        out |= {k} if k.startswith("algorithm=") else leaves(v)
    return out


def convert_legacy(argv):
    from importlib.machinery import SourceFileLoader
    cv = SourceFileLoader("convert_legacy", os.path.join(REPO, "tools", "convert_legacy.py")).load_module()
    with redirect_stdout(io.StringIO()):
        cv.main(argv)


def colltree(argv):
    from importlib.machinery import SourceFileLoader
    ct = SourceFileLoader("colltree", os.path.join(REPO, "bin", "colltree")).load_module()
    if "--format" not in argv:          # these tests check the legacy layout; test_reserved the new one
        argv = list(argv) + ["--format", "legacy"]
    with redirect_stdout(io.StringIO()) as buf:
        ct.main(argv)
    return buf.getvalue()


def test_mem_known():
    assert mem_known(BITS, "device") == (GPU, 0)
    assert mem_known(BITS, "host") == (0, GPU | GPU_COLL)
    assert mem_known(["hierarchical"], "device") == (0, 0)


def test_model_mem_roundtrip():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "d.json")
        save(path, device_model())
        assert load(path).mem == "device"


def test_merge():
    with tempfile.TemporaryDirectory() as tmp:
        h, g, t = (os.path.join(tmp, x) for x in ("h.json", "g.json", "t.json"))
        save(h, host_model())
        save(g, gpu_model())
        colltree([h, g, "--out", t, "--node-aware"])
        out = json.load(open(t))
        assert sorted(out) == ["name=bcast-intra-0", "name=bcast-intra-auto", "name=bcast-intra-gpu-0",
                               "name=bcast-intra-main", "name=main"], sorted(out)
        assert out["name=bcast-intra-auto"] == {"gpu_coll": "call=bcast-intra-gpu-0", "any": "call=bcast-intra-0"}
        assert out["name=main"] == {"collective=bcast-intra": "call=bcast-intra-main", "any": "call=auto"}
        # gpu_coll first: it implies gpu_local and has its own tree. gpu_local only in main's tree,
        # ending in buffer_swap or call=auto, with call=auto next
        entry = out["name=bcast-intra-main"]
        assert list(entry) == ["gpu_coll", "gpu_local", "any"], entry
        assert entry["gpu_coll"] == "call=auto" and entry["any"] == "call=auto"
        assert leaves(entry["gpu_local"]) == {"call=auto", "algorithm=MPIR_Coll_buffer_swap"}, entry
        assert len(local_keys(out)) == 1

        trees = {k[len("name="):]: v for k, v in out.items()}
        trees["auto"] = trees["bcast-intra-auto"]
        host_leaves = {"MPIR_Bcast_intra_binomial", "MPIR_Bcast_intra_scatter"}

        def choose(lay, m, gpu, gpu_coll):
            x = {"p": lay[0] * lay[1], "m": m, "N": lay[0], "ppn": lay[1],
                 "pof2": float(lay[0] * lay[1] & (lay[0] * lay[1] - 1) == 0),
                 "cond": {"hierarchical": False, "gpu_local": gpu, "gpu_coll": gpu_coll}}
            return json_choice(entry, x, trees, BITS)
        for lay in LAYOUTS:
            for m in SIZES:
                host = choose(lay, m, False, False)
                assert host in host_leaves
                # without gpu_coll, a device rank runs the host tree's algorithm or swaps, and the
                # swap continues in auto with the flags clear, reaching that same algorithm
                assert choose(lay, m, True, False) in (host, "MPIR_Coll_buffer_swap")
            assert choose(lay, SIZES[0], True, False) == "MPIR_Bcast_intra_binomial"    # direct: no copy cost
            assert choose(lay, SIZES[-1], True, False) == "MPIR_Coll_buffer_swap"       # swap: far faster
            if lay[0] == 1:
                assert choose(lay, 1, True, True) == "MPIDI_IPC_bcast_ipc_read"     # the gpu_coll subtree
        # above the sampled range there is no swap data
        colltree([h, g, "--out", t, "--node-aware", "--guard-above", "32"])
        entry = json.load(open(t))["name=bcast-intra-main"]["gpu_local"]
        assert list(entry) == ["comm_size(32)", "any"] and entry["any"] == "call=auto", entry
        # one model alone: today's output
        colltree([h, "--out", t])
        assert sorted(json.load(open(t))) == ["name=bcast-intra-0", "name=bcast-intra-auto"]


def test_no_swap():
    """With no point where the swap wins, or without its curve, main stays as it is."""
    with tempfile.TemporaryDirectory() as tmp:
        h, g, t = (os.path.join(tmp, x) for x in ("h.json", "g.json", "t.json"))
        save(h, host_model())
        save(g, gpu_model(without=("buffer_swap",)))
        colltree([h, g, "--out", t, "--node-aware"])
        out = json.load(open(t))
        assert "name=main" not in out and local_keys(out) == []
        slow = model("gpu", gpu_model().algs, {l: GPU | GPU_COLL for l in LAYOUTS}, {
            "binomial": (10.0, 1e3, lambda l: True), "scatter": (30.0, 1e4, lambda l: True),
            "buffer_swap": (1e6, 1e3, lambda l: True), "ipc_read": (0.5, 1e7, lambda l: l[0] == 1)})
        save(g, slow)
        text = colltree([h, g, "--out", t, "--node-aware"])
        assert "name=main" not in json.load(open(t)), text
        assert "swap at 0 of" in text, text


def test_swap_needs_curves():
    """A point whose host algorithm the gpu model lacks is reported."""
    with tempfile.TemporaryDirectory() as tmp:
        h, g, t = (os.path.join(tmp, x) for x in ("h.json", "g.json", "t.json"))
        save(h, host_model())
        save(g, gpu_model(without=("scatter",)))
        text = colltree([h, g, "--out", t, "--node-aware"])
        assert "scatter has no curve on device buffers" in text, text


def test_stale_either_tree():
    """An inner call of a device unit may select with or without gpu_coll, so a change in the host
    tree alone is reported for it."""
    with tempfile.TemporaryDirectory() as tmp:
        h, g, t = (os.path.join(tmp, x) for x in ("h.json", "g.json", "t.json"))
        save(h, host_model())
        base = gpu_model()
        algs = dict(base.algs, smp=dict(alg(HIER), inner=["bcast-intra@node_comm"]))
        masks = {l: GPU | GPU_COLL | (HIER if l[0] > 1 and l[1] > 1 else 0) for l in LAYOUTS}
        m = model("gpu", algs, masks, {
            "binomial": (10.0, 1e3, lambda l: True), "scatter": (30.0, 1e4, lambda l: True),
            "buffer_swap": (40.0, 1e6, lambda l: True), "ipc_read": (0.5, 1e7, lambda l: l[0] == 1),
            "smp": (0.1, 1e8, lambda l: l[0] > 1 and l[1] > 1)})
        save(g, m)
        colltree([h, g, "--out", t, "--node-aware"])
        old = json.load(open(t))
        # the gpu trees are the same; the host subtree was another algorithm
        old["name=bcast-intra-0"] = {"algorithm=MPIR_Bcast_intra_scatter": {}}
        smp = m.current("smp")              # measured under that tree
        del m.models[smp.key()]
        smp.algo = coll_algo(smp.algo.entry, inner=coll_algo.auto("bcast", json.dumps(old)))
        m.add(smp)
        save(g, m)
        text = colltree([h, g, "--out", t, "--node-aware"])
        assert "stale: bcast smp's inner bcast-intra@node_comm" in text, text


def test_no_gpu_coll_collective():
    """MPICH refuses gpu_coll under gatherv, scatterv and alltoallv: no key and no gpu subtrees."""
    with tempfile.TemporaryDirectory() as tmp:
        h, g, t = (os.path.join(tmp, x) for x in ("h.json", "g.json", "t.json"))
        fast = model("gpu", gpu_model().algs, {l: GPU | GPU_COLL for l in LAYOUTS}, {
            "binomial": (10.0, 1e3, lambda l: True), "scatter": (30.0, 1e4, lambda l: True),
            "buffer_swap": (0.1, 1e8, lambda l: True)})
        for path, m in ((h, host_model()), (g, fast)):
            d = variant_to_v6(m)
            d["tags"] = dict(d["tags"], coll="gatherv")
            save(path, variant_from_v6(d))
        text = colltree([h, g, "--out", t, "--node-aware"])
        assert "gatherv: no gpu_coll in MPICH" in text, text
        out = json.load(open(t))
        assert not [k for k in out if "-intra-gpu" in k], sorted(out)
        assert out["name=gatherv-intra-auto"] == "call=gatherv-intra-0", out["name=gatherv-intra-auto"]
        assert list(out["name=gatherv-intra-main"]) == ["gpu_local", "any"], out["name=gatherv-intra-main"]


def test_only_unique_trees():
    """No gpu_coll subtree where it would choose like the host tree with the swap choice; no
    restricted subtree where it chooses like its fallback."""
    with tempfile.TemporaryDirectory() as tmp:
        h, g, t = (os.path.join(tmp, x) for x in ("h.json", "g.json", "t.json"))
        save(h, host_model())
        same = model("gpu", {"binomial": alg(0), "scatter": alg(0), "buffer_swap": alg(GPU, "MPIR_Coll_buffer_swap")},
                     {l: GPU | GPU_COLL for l in LAYOUTS},
                     {"binomial": (1.0, 1e3, lambda l: True), "scatter": (3.0, 1e4, lambda l: True),
                      "buffer_swap": (1e6, 1e2, lambda l: True)})
        save(g, same)
        text = colltree([h, g, "--out", t, "--node-aware"])
        assert "gpu_coll selects the same as without it" in text, text
        out = json.load(open(t))
        assert sorted(out) == ["name=bcast-intra-0", "name=bcast-intra-auto"], sorted(out)
        assert out["name=bcast-intra-auto"] == "call=bcast-intra-0"
        # a restricted algorithm that never wins leaves its set's tree the same as set 0's
        slow = model("host", {"binomial": alg(0), "scatter": alg(0), "smp": dict(alg(HIER), inner=[])},
                     {l: HIER if l[0] > 1 and l[1] > 1 else 0 for l in LAYOUTS},
                     {"binomial": (1.0, 1e3, lambda l: True), "scatter": (3.0, 1e4, lambda l: True),
                      "smp": (1e6, 1e2, lambda l: l[0] > 1 and l[1] > 1)})
        save(h, slow)
        text = colltree([h, "--out", t, "--node-aware"])
        out = json.load(open(t))
        assert "name=bcast-intra-1" not in out and "not written" in text, (sorted(out), text)
        assert out["name=bcast-intra-auto"] == "call=bcast-intra-0"


def test_old_names():
    """A model recorded when the condition was named gpu still loads, as gpu_local (a JSON model of
that time, converted)."""
    with tempfile.TemporaryDirectory() as tmp:
        h, g, t = (os.path.join(tmp, x) for x in ("h.json", "g.json", "t.json"))
        save(h, host_model())
        d = {"format": "collmodel/5", "units": [variant_to_v6(gpu_model())]}      # a JSON model of that time
        for u in d["units"]:
            u["conditions"] = ["hierarchical", "gpu", "gpu_coll"]
            u["algorithms"]["buffer_swap"]["restrictions"] = ["gpu"]
        old = os.path.join(tmp, "old.json")
        json.dump(d, open(old, "w"))
        convert_legacy([old, "--out", g])
        assert load(g).conditions == BITS
        colltree([h, g, "--out", t, "--node-aware"])
        assert "name=bcast-intra-main" in json.load(open(t))


def test_merge_errors():
    with tempfile.TemporaryDirectory() as tmp:
        h, g, d, d2, d3, t = (os.path.join(tmp, x) for x in ("h.json", "g.json", "d.json", "d2.json", "d3.json", "t.json"))
        save(h, host_model())
        save(g, gpu_model())
        save(d, device_model())
        save(d2, gpu_model(["hierarchical", "other", "gpu_coll"]))
        save(d3, gpu_model(["hierarchical", "gpu_local", "other"]))
        for argv, msg in [([g, "--out", t], "no unit of host buffers"),
                          ([h, h, "--out", t], "a second bcast unit of host buffers"),
                          ([h, d2, "--out", t], "has no gpu_local restriction"),
                          ([h, d3, "--out", t], "has no gpu_coll restriction"),
                          ([h, d, "--out", t], "measure device buffers with --launch gpu")]:
            try:
                colltree(argv)
            except SystemExit as e:
                assert msg in str(e), (msg, e)
            else:
                raise AssertionError("no error: " + msg)


def test_precheck_known():
    """The memory kind decides gpu over what the precheck infers, and the
    precheck reports the contradiction."""
    from csel_tuner.restrict import precheck

    class A:
        def __init__(self, name, mask):
            self.name, self._m = name, mask

        def mask(self, bits):
            return self._m

        def allowed(self, bits, m):
            return self._m & ~m == 0
    algs = [A("binomial", 0), A("buffer_swap", GPU), A("ipc_read", GPU | GPU_COLL)]
    assert infer_mask({"binomial"}, algs, BITS) == (0, GPU_COLL)    # buffer_swap failed: gpu false
    probe = lambda n, q, name: (name == "binomial", "")
    _, masks, notes = precheck(probe, [(1, 2)], algs, BITS, mem_known(BITS, "device"))
    assert masks[(1, 2)] == GPU
    assert any("buffer_swap" in x and "failed although" in x for x in notes), notes
    assert not any("not decided" in x and "gpu," in x for x in notes), notes
    probe = lambda n, q, name: (name != "ipc_read", "")
    _, masks, notes = precheck(probe, [(1, 2)], algs, BITS, mem_known(BITS, "host"))
    assert masks[(1, 2)] == 0 and any("buffer_swap" in x and "ran although" in x for x in notes)
    assert not any("not decided" in x for x in notes), notes


def test_warmup_no_zero():
    """The warmup must not send count 0 (MPICH device allreduce crashes on it)."""
    from csel_tuner.server import warmup_sizes
    assert warmup_sizes(65536) == [1, 4, 16, 64, 256, 1024, 4096, 16384, 65536]
    assert min(warmup_sizes(1)) == 1


if __name__ == "__main__":
    test_mem_known()
    test_model_mem_roundtrip()
    test_merge()
    test_merge_errors()
    test_precheck_known()
    test_warmup_no_zero()
    test_no_swap()
    test_swap_needs_curves()
    test_stale_either_tree()
    test_no_gpu_coll_collective()
    test_only_unique_trees()
    test_old_names()
    print("ok")
