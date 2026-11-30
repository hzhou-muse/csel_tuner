import io
import os
import sys
import tempfile
from contextlib import redirect_stderr, redirect_stdout
from importlib.machinery import SourceFileLoader

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from csel_tuner import model_file  # noqa: E402
from csel_tuner.algo_params import SCOPES, load_maps, param_map, parse_const, rule  # noqa: E402

PIN_LAYS = [(1, 12), (1, 96), (2, 1), (8, 1), (8, 96)]
PIN_SIZES = [8, 512, 2048, 32768, 524288, 8 << 20, 64 << 20]


def check_pinned(name, version, pinned):
    mod = rule(name)
    assert mod.VERSION == version, "a new rule version: update the pinned table"
    for (op, alg), (h, table) in pinned.items():
        pm = param_map.default(op, alg)
        assert pm.rule == name and pm.hash == h, (op, alg, pm.hash)
        for (n, q), want in table.items():
            got = [tuple(pm.theta(n * q, m, q).values()) for m in PIN_SIZES]
            got = [x[0] if len(x) == 1 else x for x in got]
            assert got == want, (op, alg, n, q, got)


def check_twins(name):
    # a twin's theta is its source's theta on the parameters it has; the map is the same
    mod = rule(name)
    for (op, alg), spec in mod.ALGS.items():
        src = spec.get("twin")
        if not src:
            continue
        a, b = param_map.default(op, alg), param_map.default(*src)
        assert a.hash == b.hash and mod.family(op, alg) == mod.family(*src)
        for n, q in PIN_LAYS:
            for m in PIN_SIZES:
                ta, tb = a.theta(n * q, m, q), b.theta(n * q, m, q)
                assert all(ta[k] == tb[k] for k in ta if k in tb), (op, alg, n, q, m, ta, tb)


def algoparam(*args):
    ap = SourceFileLoader("algoparam", os.path.join(REPO, "bin", "algoparam")).load_module()
    with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
        ap.main(list(args))
    return out.getvalue(), err.getvalue()


def synthetic_calibration(op, alg, truth=(), tol=1.0, twins=(), refit_set=None):
    # a calibration against a synthetic truth map recovers it within tol (max regret per scope);
    # the twins get the map; a refit with --set keeps that constant
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "maps.model")
        extra = [x for t in truth for x in ("--truth", t)]
        text, _ = algoparam("--synthetic", "--op", op, "--alg", alg, "--nodes", "4", "--ppn", "8", "--out", out,
                            *extra)
        pm = load_maps(out, op, "host")[alg]
        for s in SCOPES:
            assert pm.fit[s]["regret"]["max"] <= tol, (op, alg, s, pm.fit[s]["regret"], text)
            assert pm.fit[s]["regret"]["max"] <= pm.fit[s]["default_regret"]["max"]
        for top, talg in twins:
            tw = load_maps(out, top, "host")[talg]
            assert tw.hash == pm.hash and tw.fit["from"] == op, tw.fit
        units = model_file.load(out)
        assert len(units) == 1 + len(twins)
        if refit_set:
            text, err = algoparam("--op", op, "--alg", alg, "--refit", out, "--out", out, "--set", refit_set)
            k, v = refit_set.split("=")
            sc, _, k = k.rpartition(".")
            pm2 = load_maps(out, op, "host")[alg]
            for s in ([sc] if sc else SCOPES):
                assert pm2.consts[s][k] == parse_const(v), (s, pm2.consts[s], refit_set)
            assert pm2.fit["set"] == {refit_set.split("=")[0]: pm2.consts[sc or "single"][k]}
            assert len(model_file.load(out)) == 1 + len(twins)
        return pm
