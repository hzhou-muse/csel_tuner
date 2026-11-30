import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from csel_tuner import param_scatterv_allgatherv as sva  # noqa: E402
from csel_tuner.algo_params import M, param_map  # noqa: E402
from rule_checks import check_pinned, check_twins, synthetic_calibration  # noqa: E402


def test_rule():
    pm = param_map.default("ibcast", "tsp_scatterv_allgatherv")
    assert pm.theta(96, 1 * M, 96) == {"scatterv_k": 8, "allgatherv_k": 3}
    assert pm.theta(96, 8 * M, 96) == {"scatterv_k": 8, "allgatherv_k": 16}       # single: AKl from m0 = 2M
    assert pm.theta(768, 8 * M, 96) == {"scatterv_k": 8, "allgatherv_k": 3}       # multi: constant
    assert pm.theta(4, 1, 4) == {"scatterv_k": 4, "allgatherv_k": 3}             # k >= p: p
    # allgatherv_k <= 1 never ends building the schedule; scatterv_k < 2 asserts
    for bad in ({"multi.AKs": 1}, {"single.SK": 1}):
        try:
            param_map.default("ibcast", "tsp_scatterv_allgatherv", **bad)
            assert False, bad
        except ValueError:
            pass
    assert sva.canon({"scatterv_k": 9, "allgatherv_k": 2}, 8, 1) == (("scatterv_k", "p"), ("allgatherv_k", 2))


# The rule's output at its defaults, pinned for its version. A change to theta() in
# param_scatterv_allgatherv.py that changes any of these values must bump VERSION and update the table.
PINNED = {
    ('ibcast', 'tsp_scatterv_allgatherv'): ('7cf62ba228a92535', {
        (1, 12): [(8, 3), (8, 3), (8, 3), (8, 3), (8, 3), (8, 12), (8, 12)],
        (1, 96): [(8, 3), (8, 3), (8, 3), (8, 3), (8, 3), (8, 16), (8, 16)],
        (2, 1): [(2, 2), (2, 2), (2, 2), (2, 2), (2, 2), (2, 2), (2, 2)],
        (8, 1): [(8, 3), (8, 3), (8, 3), (8, 3), (8, 3), (8, 3), (8, 3)],
        (8, 96): [(8, 3), (8, 3), (8, 3), (8, 3), (8, 3), (8, 3), (8, 3)],
    }),
}


def test_rule_pinned():
    check_pinned("scatterv_allgatherv", 1, PINNED)


def test_twins():
    check_twins("scatterv_allgatherv")


def test_algoparam_synthetic():
    synthetic_calibration("ibcast", "tsp_scatterv_allgatherv", tol=1.0, refit_set="SK=4",
                          twins=[("ibcast", "tsp_scatterv_recexch_allgatherv")])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("ok")
