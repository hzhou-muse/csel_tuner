"""End to end on recorded data: bin/collmodel --replay (v2, a collmodel/7 model whose fit is refit(data)),
then bin/colltree.
Needs pandas and replay data (replay/README.md); skipped without data."""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from csel_tuner import model_file  # noqa: E402


def have_data():
    d = os.path.join(REPO, "replay", "data")
    return os.path.exists(os.path.join(d, "gt.csv.gz")) and os.path.exists(os.path.join(d, "sessions.csv.gz"))


def test_v2_then_tree():
    if not have_data():
        print("skipped: no replay data (replay/README.md)")
        return
    with tempfile.TemporaryDirectory() as d:
        model, tuning = os.path.join(d, "m.model"), os.path.join(d, "t.json")
        sys.path.insert(0, os.path.join(REPO, "replay"))
        from common import FIXED
        subprocess.run([sys.executable, os.path.join(REPO, "bin", "collmodel"), "--replay", "--out", model,
                        "--algs", ",".join(FIXED[:3]), "--budget-node-h", "0.3"],
                       check=True, stdout=subprocess.DEVNULL)
        vs = model_file.load(model)
        assert model_file.format_of(model) == "collmodel/7" and len(vs) == 1 and len(vs[0].fitted()) == 3 \
            and vs[0].records()
        from csel_tuner.algo_model import algo_fit
        for x in vs[0].models.values():                     # the file's fit is a function of its data
            again = algo_fit.refit(x.data, x.fit.sizes)
            assert sorted(again.curves) == x.fit.layouts()
            assert all(np.allclose(again.curves[l], x.fit.curves[l], atol=1e-5) for l in again.curves)
        subprocess.run([sys.executable, os.path.join(REPO, "bin", "colltree"), model, "--out", tuning],
                       check=True, stdout=subprocess.DEVNULL)
        t = json.load(open(tuning))
        assert list(t) == ["name=bcast-intra-0"]           # MPICH's call=auto reaches it


if __name__ == "__main__":
    test_v2_then_tree()
    print("ok")
