import os
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from csel_tuner import param_ring as ring  # noqa: E402
from csel_tuner.algo_params import K, M, load_maps, param_map  # noqa: E402
from rule_checks import algoparam, check_pinned, check_twins, synthetic_calibration  # noqa: E402


def test_rule():
    b = param_map.default("ibcast", "tsp_ring", **{"multi.A": 64 * K, "multi.F": 4 * K, "multi.C": 1 * M})
    assert b.scoped and b.needs_ppn
    assert b.theta(768, 32 * K, 96) == {"chunk_size": 4096}                 # sqrt(64K 32K / 767) -> 2K: floor F
    assert b.theta(8, 8 * M, 1) == {"chunk_size": 256 * K}                  # sqrt(64K 8M / 7)
    assert b.theta(8, 2 * K, 1) == {"chunk_size": 0}                        # F >= m: one block
    assert b.theta(96, 32 * K, 96) == {"chunk_size": 8 * K}                 # single: sqrt(1K 32K), no p term
    r = param_map.default("ireduce", "tsp_ring")
    assert r.theta(768, 8 * M, 96) == {"chunk_size": 16 * K, "buffer_per_child": 0}
    try:
        param_map.default("ibcast", "tsp_ring").theta(8, 8 * M)
        assert False, "a scoped map needs ppn"
    except ValueError as e:
        assert "ppn" in str(e)
    for bad in ({"F": 128 * K, "C": 64 * K}, {"P": 2}):
        try:
            param_map.default("ibcast", "tsp_ring", **bad)
            assert False, bad
        except ValueError:
            pass
    # the fit's equivalences: a chunk <= 0, >= m or below one element is one block
    assert ring.canon({"chunk_size": -1}, 8, 64) == ring.canon({"chunk_size": 64}, 8, 64) == (("chunk_size", 0),)


# The ring rule's output at its defaults, pinned for its version. A change to chunk() or theta()
# in param_ring.py that changes any of these values must bump param_ring.VERSION and update the table.
PINNED = {
    ('ibcast', 'tsp_ring'): ('f2a2a32bd0f92d93', {
        (1, 12): [0, 0, 0, 8192, 32768, 65536, 65536],
        (1, 96): [0, 0, 0, 8192, 32768, 65536, 65536],
        (2, 1): [0, 0, 0, 0, 262144, 1048576, 1048576],
        (8, 1): [0, 0, 0, 16384, 65536, 262144, 1048576],
        (8, 96): [0, 0, 0, 4096, 8192, 32768, 65536],
    }),
    ('ireduce', 'tsp_ring'): ('b9a86b69555ac22d', {
        (1, 12): [(0, 0), (0, 0), (0, 0), (4096, 0), (16384, 0), (65536, 0), (65536, 0)],
        (1, 96): [(0, 0), (0, 0), (0, 0), (4096, 0), (4096, 0), (16384, 0), (65536, 0)],
        (2, 1): [(0, 0), (0, 0), (0, 0), (0, 0), (65536, 0), (65536, 0), (65536, 0)],
        (8, 1): [(0, 0), (0, 0), (0, 0), (8192, 0), (32768, 0), (65536, 0), (65536, 0)],
        (8, 96): [(0, 0), (0, 0), (0, 0), (4096, 0), (4096, 0), (16384, 0), (32768, 0)],
    }),
}


def test_rule_pinned():
    check_pinned("ring", 1, PINNED)


def test_twins():
    check_twins("ring")


def test_algoparam_synthetic():
    synthetic_calibration("ibcast", "tsp_ring", refit_set="multi.A=16K")
    synthetic_calibration("ireduce", "tsp_ring", truth=["multi.A=4K", "multi.C=256K"], tol=1.0)


def test_repeats_and_score():
    # two noisy launches fitted together (--refit twice), then the map scored at held-out layouts
    # of another allocation (--score), its constants as they are
    with tempfile.TemporaryDirectory() as tmp:
        a, b, h, maps = (os.path.join(tmp, x) for x in ("a.model", "b.model", "h.model", "maps.model"))
        for out, seed in ((a, 1), (b, 2)):
            algoparam("--synthetic", "--noise", "0.03", "--seed", str(seed), "--op", "ibcast", "--alg", "tsp_ring",
                      "--nodes", "4", "--ppn", "8", "--out", out)
        algoparam("--synthetic", "--op", "ibcast", "--alg", "tsp_ring", "--nodes", "2", "--ppn", "16",
                  "--rows", "1x16:32K,512K,8M;2x16:32K,512K,8M;2x1:32K,512K,8M", "--out", h)
        text, err = algoparam("--op", "ibcast", "--alg", "tsp_ring", "--refit", a, "--refit", b, "--out", maps)
        pm = load_maps(maps, "ibcast", "host")["tsp_ring"]
        cells = load_maps(a, "ibcast", "host")["tsp_ring"].fit["multi"]["cells"]
        assert pm.fit["multi"]["cells"] == cells               # the repeats share the cells
        assert pm.fit["multi"]["regret"]["max"] <= 1.1, pm.fit["multi"]
        text, err = algoparam("--op", "ibcast", "--alg", "tsp_ring", "--refit", h, "--score", maps)
        assert "per-layout oracle" in text and "single: 3 cells" in text and "multi: 6 cells" in text, text


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("ok")
