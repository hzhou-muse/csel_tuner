import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from csel_tuner import param_tree as tree  # noqa: E402
from csel_tuner.algo_params import K, M, param_map  # noqa: E402
from rule_checks import check_pinned, check_twins, synthetic_calibration  # noqa: E402


def test_rule():
    b = param_map.default("bcast", "pipelined_tree")
    # multi: knomial_2 k=8 below m0 = 2K at the default chunk (one block there), knomial_1 k=4 with
    # the sqrt chunk from m0 on
    assert b.theta(768, 512, 96) == {"tree_type": "knomial_2", "k": 8, "is_non_blocking": 1, "chunk_size": 0,
                                     "recv_pre_posted": 0}
    assert b.theta(768, 1 * M, 96)["chunk_size"] == 128 * K                   # sqrt(16K 1M)
    assert b.theta(768, 64 * M, 96)["chunk_size"] == 256 * K                  # cap C
    assert b.theta(96, 32 * K, 96)["chunk_size"] == 8 * K                     # single, below m0: Cs
    # flat (k = 0) is written k = p
    t = param_map.default("bcast", "tree")
    assert t.theta(96, 1 * M, 96) == {"tree_type": "knomial_1", "k": 96, "is_non_blocking": 1}
    # the blocking allreduce tree does not pipeline, nor does its twin get a chunk
    for op, alg in (("allreduce", "tree"), ("iallreduce", "tsp_tree")):
        assert param_map.default(op, alg).theta(768, 8 * M, 96)["chunk_size"] == 0
    for bad in ({"multi.ks": 1, "multi.tts": "knomial_1"}, {"single.ttl": "topology_wave"}, {"A": 4 * K}):
        try:
            param_map.default("allreduce", "tree", **bad)
            assert False, bad
        except ValueError:
            pass
    # the fit's equivalences: flat kary (k >= p-1) and knomial (k >= p), knomial_1/_2 flat alike,
    # every tree at p <= 2, chunks >= m
    c = tree.canon
    assert c({"tree_type": "kary", "k": 7}, 8, 64) == c({"tree_type": "kary", "k": 100}, 8, 64)
    assert c({"tree_type": "knomial_1", "k": 8}, 8, 64) == c({"tree_type": "knomial_2", "k": 9}, 8, 64)
    assert c({"tree_type": "knomial_1", "k": 7}, 8, 64) != c({"tree_type": "knomial_2", "k": 7}, 8, 64)
    assert c({"tree_type": "knomial_1", "k": 4}, 2, 64) == c({"tree_type": "kary", "k": 1}, 2, 64)
    assert c({"tree_type": "kary", "k": 2, "chunk_size": 64}, 8, 64) == c({"tree_type": "kary", "k": 2,
                                                                          "chunk_size": 0}, 8, 64)
    # the calibration candidates: valid k only (kary k >= 1, knomial k >= 2), the default first
    cands = tree.candidates("bcast", "pipelined_tree", 16, 1 * M)
    assert cands[0] == {"tree_type": "kary", "k": 2, "is_non_blocking": 1, "chunk_size": 8 * K, "recv_pre_posted": 0}
    assert all(th["k"] >= (1 if th["tree_type"] == "kary" else 2) for th in cands)
    assert {th["chunk_size"] for th in cands} > {8 * K, 4 * K, 64 * K, 512 * K}


# The tree rule's output at its defaults, pinned for its version. A change to theta() in
# param_tree.py that changes any of these values must bump param_tree.VERSION and update the table.
PINNED = {
    ('allreduce', 'tree'): ('6c1c6ea5d5acf448', {
        (1, 12): [('knomial_1', 2, 0, 0), ('knomial_1', 2, 0, 0), ('kary', 3, 0, 0), ('kary', 3, 0, 0), ('kary', 3, 0, 0), ('kary', 3, 0, 0), ('kary', 3, 0, 0)],
        (1, 96): [('knomial_1', 2, 0, 0), ('knomial_1', 2, 0, 0), ('kary', 3, 0, 0), ('kary', 3, 0, 0), ('kary', 3, 0, 0), ('kary', 3, 0, 0), ('kary', 3, 0, 0)],
        (2, 1): [('knomial_2', 4, 0, 0), ('knomial_2', 4, 0, 0), ('knomial_2', 4, 0, 0), ('knomial_2', 4, 0, 0), ('knomial_1', 16, 0, 0), ('knomial_1', 16, 0, 0), ('knomial_1', 16, 0, 0)],
        (8, 1): [('knomial_2', 4, 0, 0), ('knomial_2', 4, 0, 0), ('knomial_2', 4, 0, 0), ('knomial_2', 4, 0, 0), ('knomial_1', 16, 0, 0), ('knomial_1', 16, 0, 0), ('knomial_1', 16, 0, 0)],
        (8, 96): [('knomial_2', 4, 0, 0), ('knomial_2', 4, 0, 0), ('knomial_2', 4, 0, 0), ('knomial_2', 4, 0, 0), ('knomial_1', 16, 0, 0), ('knomial_1', 16, 0, 0), ('knomial_1', 16, 0, 0)],
    }),
    ('bcast', 'pipelined_tree'): ('570519bffa7ea585', {
        (1, 12): [('knomial_2', 4, 0, 1, 0), ('knomial_2', 4, 0, 1, 0), ('knomial_2', 4, 0, 1, 0), ('knomial_2', 4, 8192, 1, 0), ('kary', 2, 65536, 1, 0), ('kary', 2, 262144, 1, 0), ('kary', 2, 262144, 1, 0)],
        (1, 96): [('knomial_2', 4, 0, 1, 0), ('knomial_2', 4, 0, 1, 0), ('knomial_2', 4, 0, 1, 0), ('knomial_2', 4, 8192, 1, 0), ('kary', 2, 65536, 1, 0), ('kary', 2, 262144, 1, 0), ('kary', 2, 262144, 1, 0)],
        (2, 1): [('knomial_2', 8, 0, 1, 0), ('knomial_2', 8, 0, 1, 0), ('knomial_1', 4, 0, 1, 0), ('knomial_1', 4, 0, 1, 0), ('knomial_1', 4, 131072, 1, 0), ('knomial_1', 4, 262144, 1, 0), ('knomial_1', 4, 262144, 1, 0)],
        (8, 1): [('knomial_2', 8, 0, 1, 0), ('knomial_2', 8, 0, 1, 0), ('knomial_1', 4, 0, 1, 0), ('knomial_1', 4, 0, 1, 0), ('knomial_1', 4, 131072, 1, 0), ('knomial_1', 4, 262144, 1, 0), ('knomial_1', 4, 262144, 1, 0)],
        (8, 96): [('knomial_2', 8, 0, 1, 0), ('knomial_2', 8, 0, 1, 0), ('knomial_1', 4, 0, 1, 0), ('knomial_1', 4, 0, 1, 0), ('knomial_1', 4, 131072, 1, 0), ('knomial_1', 4, 262144, 1, 0), ('knomial_1', 4, 262144, 1, 0)],
    }),
    ('bcast', 'tree'): ('4340fdf80782c368', {
        (1, 12): [('knomial_2', 4, 1), ('knomial_2', 4, 1), ('knomial_2', 4, 1), ('knomial_2', 4, 1), ('knomial_1', 12, 1), ('knomial_1', 12, 1), ('knomial_1', 12, 1)],
        (1, 96): [('knomial_2', 4, 1), ('knomial_2', 4, 1), ('knomial_2', 4, 1), ('knomial_2', 4, 1), ('knomial_1', 96, 1), ('knomial_1', 96, 1), ('knomial_1', 96, 1)],
        (2, 1): [('knomial_2', 16, 1), ('knomial_2', 16, 1), ('knomial_2', 16, 1), ('knomial_2', 16, 1), ('knomial_2', 16, 1), ('knomial_2', 16, 1), ('knomial_1', 4, 1)],
        (8, 1): [('knomial_2', 16, 1), ('knomial_2', 16, 1), ('knomial_2', 16, 1), ('knomial_2', 16, 1), ('knomial_2', 16, 1), ('knomial_2', 16, 1), ('knomial_1', 4, 1)],
        (8, 96): [('knomial_2', 16, 1), ('knomial_2', 16, 1), ('knomial_2', 16, 1), ('knomial_2', 16, 1), ('knomial_2', 16, 1), ('knomial_2', 16, 1), ('knomial_1', 4, 1)],
    }),
    ('ireduce', 'tsp_tree'): ('770a2585c0a9b6cd', {
        (1, 12): [('kary', 2, 0, 0), ('kary', 2, 0, 0), ('kary', 2, 0, 0), ('kary', 2, 16384, 0), ('kary', 2, 32768, 0), ('kary', 2, 65536, 0), ('kary', 2, 65536, 0)],
        (1, 96): [('kary', 2, 0, 0), ('kary', 2, 0, 0), ('kary', 2, 0, 0), ('kary', 2, 16384, 0), ('kary', 2, 32768, 0), ('kary', 2, 65536, 0), ('kary', 2, 65536, 0)],
        (2, 1): [('kary', 2, 0, 0), ('kary', 2, 0, 0), ('kary', 2, 0, 0), ('kary', 2, 0, 0), ('kary', 2, 131072, 0), ('kary', 2, 262144, 0), ('kary', 2, 262144, 0)],
        (8, 1): [('kary', 2, 0, 0), ('kary', 2, 0, 0), ('kary', 2, 0, 0), ('kary', 2, 0, 0), ('kary', 2, 131072, 0), ('kary', 2, 262144, 0), ('kary', 2, 262144, 0)],
        (8, 96): [('kary', 2, 0, 0), ('kary', 2, 0, 0), ('kary', 2, 0, 0), ('kary', 2, 0, 0), ('kary', 2, 131072, 0), ('kary', 2, 262144, 0), ('kary', 2, 262144, 0)],
    }),
}


def test_rule_pinned():
    check_pinned("tree", 1, PINNED)


def test_twins():
    check_twins("tree")


def test_algoparam_synthetic():
    synthetic_calibration("bcast", "tree", tol=1.0, refit_set="single.m0=32K")
    synthetic_calibration("bcast", "pipelined_tree", tol=1.1, twins=[("ibcast", "tsp_tree")])
    synthetic_calibration("allreduce", "tree", tol=1.11, twins=[("iallreduce", "tsp_tree")])
    synthetic_calibration("ireduce", "tsp_tree", truth=["multi.ttl=knomial_1", "multi.kl=4"], tol=1.0)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("ok")
