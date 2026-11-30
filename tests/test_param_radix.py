import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from csel_tuner import param_radix as radix, sched_model as sm  # noqa: E402
from csel_tuner.algo_params import K, param_map  # noqa: E402
from rule_checks import check_pinned, check_twins, synthetic_calibration  # noqa: E402


def test_schedules():
    # recexch neighbours (MPII_Recexchalgo_get_neighbors): p = 4, k = 2 is all step 2; at p = 5 rank 0
    # sends to rank 1 in step 1 and rank 1 (new rank 0) exchanges with ranks 2 and 3
    k, pk, rem, T, st, rf, nb = sm.recexch_nbrs(4, 2)
    assert (pk, rem, T) == (4, 0, 0) and nb[0] == [[1], [2]]
    k, pk, rem, T, st, rf, nb = sm.recexch_nbrs(5, 2)
    assert (pk, rem, T) == (4, 1, 2) and st[:2] == [1, -1] and rf[1] == [0] and nb[1] == [[2], [3]]
    # counts: (rounds, messages, volume, reduction) per rank in units of m
    assert sm.counts("recexch_allreduce", 8, 2) == (3, 3, 3, 3)
    assert sm.counts("recexch_allreduce", 6, 2) == (4, 4, 4, 3)          # step 1 and 3 around 2 phases
    assert sm.counts("brucks_alltoall", 8, 2) == (3, 3, 12.0, 48.0)        # copies 2 vol + 3p
    assert sm.counts("brucks_alltoall", 8, 8) == (1, 7, 7.0, 38.0)        # k = p: one phase
    assert sm.counts("tree_gather", 8, 2) == (3, 3, 15.0, 0.0)
    # the topology features: a 2-node, 4-ranks-per-node allreduce: phase 2 (distance 4) crosses
    ph, red = sm.features("recexch_allreduce", 8, 2, 4)
    assert [x[0] for x in ph] == [False, False, True] and red == 3
    assert sm.alloc_units("recexch_allreduce", 8, 4, 16 * K, 1) == 3 and sm.alloc_units("recexch_allreduce", 8, 4, 1024, 1) == 0


def test_rule():
    pm = param_map.default("allgather", "recexch_doubling")
    assert pm.theta(768, 512, 96) == {"k": 2, "single_phase_recv": 1}
    assert pm.theta(768, 32 * K, 96) == {"k": 768, "single_phase_recv": 1}       # Kl = 0: flat, k = p
    # allgather recexch k > 8 asserts in MPICH unless p is a power of k (R4): refused as a constant,
    # left out of the candidates
    try:
        param_map.default("allgather", "recexch_doubling", **{"multi.Kl": 16})
        assert False, "R4"
    except ValueError as e:
        assert "R4" in str(e)
    sp = radix.spec("allgather", "recexch_doubling")
    assert radix.kcands(sp, 96) == [2, 3, 4, 5, 6, 8, 96] and 16 in radix.kcands(sp, 256)
    assert radix.kcands(radix.spec("alltoall", "k_brucks"), 12) == [2, 3, 4, 5, 6, 8, 12]
    # the topology form needs ppn; another form picked by --set gets that form's constants
    assert param_map.default("allreduce", "recexch").needs_ppn
    c = radix.consts_for("alltoall", "k_brucks", "multi", form="const", K=4)
    assert c == {"form": "const", "K": 4}
    assert param_map.default("alltoall", "k_brucks", **{"multi.form": "const", "multi.K": 4}).theta(8, 1, 1) == {"k": 4}
    for bad in ({"multi.form": "nope"}, {"single.K": 1}, {"single.extra": 3}):
        try:
            param_map.default("allreduce", "recexch", **bad)
            assert False, bad
        except ValueError:
            pass
    # the twins carry their own parameters: ialltoall tsp_brucks also writes buffer_per_phase 0
    assert param_map.default("ialltoall", "tsp_brucks").theta(8, 1, 1) == {"k": 8, "buffer_per_phase": 0}
    assert radix.canon({"k": 100, "single_phase_recv": 1}, 8, 1) == (("k", "p"), ("single_phase_recv", 1))


# The radix rule's output at its defaults, pinned for its version. A change to theta() in
# param_radix.py or to the schedules in sched_model.py that changes any of these values must bump
# param_radix.VERSION and update the table.
PINNED = {
    ('allgather', 'k_brucks'): ('2251c2bc45f145c8', {
        (1, 12): [5, 5, 12, 12, 12, 12, 12],
        (1, 96): [5, 5, 96, 96, 96, 96, 96],
        (2, 1): [2, 2, 2, 2, 2, 2, 2],
        (8, 1): [3, 8, 8, 8, 8, 8, 8],
        (8, 96): [3, 16, 16, 16, 16, 16, 16],
    }),
    ('allgather', 'recexch_doubling'): ('ce7e7133dd03ddd2', {
        (1, 12): [(2, 1), (2, 1), (12, 1), (12, 1), (12, 1), (12, 1), (12, 1)],
        (1, 96): [(2, 1), (2, 1), (96, 1), (96, 1), (96, 1), (96, 1), (96, 1)],
        (2, 1): [(2, 1), (2, 1), (2, 1), (2, 1), (2, 1), (2, 1), (2, 1)],
        (8, 1): [(2, 1), (2, 1), (8, 1), (8, 1), (8, 1), (8, 1), (8, 1)],
        (8, 96): [(2, 1), (2, 1), (768, 1), (768, 1), (768, 1), (768, 1), (768, 1)],
    }),
    ('allreduce', 'recexch'): ('8aad966e7ecdfdf7', {
        (1, 12): [(2, 1), (2, 1), (2, 1), (2, 1), (2, 1), (2, 1), (2, 1)],
        (1, 96): [(2, 1), (2, 1), (2, 1), (2, 1), (2, 1), (2, 1), (2, 1)],
        (2, 1): [(2, 1), (2, 1), (2, 1), (2, 1), (2, 1), (2, 1), (2, 1)],
        (8, 1): [(8, 1), (8, 1), (8, 1), (8, 1), (2, 1), (2, 1), (2, 1)],
        (8, 96): [(4, 1), (4, 1), (4, 1), (4, 1), (2, 1), (2, 1), (2, 1)],
    }),
    ('alltoall', 'k_brucks'): ('6dbbac5e806c5dc2', {
        (1, 12): [4, 4, 12, 12, 12, 12, 12],
        (1, 96): [2, 16, 96, 96, 96, 96, 96],
        (2, 1): [2, 2, 2, 2, 2, 2, 2],
        (8, 1): [8, 8, 8, 8, 8, 8, 8],
        (8, 96): [6, 6, 32, 768, 768, 768, 768],
    }),
    ('igather', 'tsp_tree'): ('bdb431ebf281e5aa', {
        (1, 12): [12, 12, 12, 12, 12, 12, 12],
        (1, 96): [16, 16, 16, 16, 16, 16, 16],
        (2, 1): [2, 2, 2, 2, 2, 2, 2],
        (8, 1): [2, 8, 8, 8, 8, 8, 8],
        (8, 96): [6, 32, 32, 768, 768, 768, 768],
    }),
    ('iscatter', 'tsp_tree'): ('4aa7e76d4ab10683', {
        (1, 12): [12, 12, 12, 12, 12, 12, 12],
        (1, 96): [16, 16, 16, 16, 16, 16, 16],
        (2, 1): [2, 2, 2, 2, 2, 2, 2],
        (8, 1): [8, 8, 8, 8, 8, 8, 8],
        (8, 96): [16, 16, 32, 32, 32, 32, 32],
    }),
}


def test_rule_pinned():
    check_pinned("radix", 1, PINNED)


def test_twins():
    check_twins("radix")


def test_algoparam_synthetic():
    synthetic_calibration("allreduce", "recexch", tol=1.05, refit_set="multi.form=topo", twins=[
        ("iallreduce", "tsp_recexch"), ("iallreduce", "tsp_recexch_single_buffer"),
        ("iallreduce", "tsp_recexch_multiple_buffer")])
    synthetic_calibration("allgather", "recexch_doubling", tol=1.0, twins=[
        ("iallgather", "tsp_recexch_doubling"), ("iallgatherv", "tsp_recexch_doubling")])
    synthetic_calibration("alltoall", "k_brucks", tol=1.0, twins=[("ialltoall", "tsp_brucks")])
    synthetic_calibration("iscatter", "tsp_tree", truth=["multi.form=const", "multi.K=4"], tol=1.0)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("ok")
