import gzip
import json
import os
import sys
import tempfile

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "tests"))
from csel_tuner import model_file  # noqa: E402
from csel_tuner.algo_params import param_tree  # noqa: E402
from csel_tuner.coll_algo import catalog_entry, coll_algo  # noqa: E402
from csel_tuner.variant import default_tags, param_variant  # noqa: E402
from helpers import model, named, variant  # noqa: E402

INNER = '{"name=main": {"any": {"algorithm=MPIR_Bcast_intra_binomial": {}}}}\n'
TREE = {"cond": "msg_size", "le": 4096, "then": {"theta": {"chunk_size": 0, "q_len": 8}},
        "else": {"theta": {"chunk_size": 65536, "q_len": 16}}}


def ptree():
    return param_tree(["chunk_size", "q_len"], TREE, ["comm_size", "msg_size"],
                      {"N": [1, 2], "ppn": [2, 4], "p": [2, 8], "m": [1, 4], "launch": "host"})
SIZES = [1, 2, 4]


def unit():
    tags = dict(default_tags("allgatherv", inplace=True, counts="linear"), site="1.5")    # a numeric string tag
    lays = [(1, 2), (1, 3), (1, 4), (2, 4)]
    m = variant("allgatherv", lays, {"N": [1, 2], "ppn": [2, 4], "m": [1, 4]}, ["inplace", "pof2"], tags=tags)
    ring = model(m, "ring")
    smp = model(m, "smp", {"restrictions": ["pof2"], "inner": ["allgather-intra@comm"]}, tree=INNER)
    cg = model(m, "circ_graph", {"params": {"chunk_size": 65536, "q_len": 8}})
    pm = m.model(coll_algo(catalog_entry("allgatherv", "circ_graph", {}), pmap=ptree()))
    nb = model(m, "nb")
    m.masks = {(1, 2): 2, (1, 3): 0, (1, 4): 2, (2, 4): 0}
    m.notes = ["N=2 ppn=4: conditions pof2 not decided, taken as false", ""]
    j0 = m.add_job({"start": 1.5, "mode": "live", "hosts": ["a b"]})
    j1 = m.add_job({"start": 2.5})
    nb.data.add_precheck(j0, 1, 2, False, "  Algorithm selected\nis not supported ")
    ring.data.add_precheck(j0, 1, 2, True)
    ring.data.add_meas(j0, 1, 2, 1, [1.25, 1.5, 270], 10.0)["t_us"][2] = 270     # an int (older JSON) stays one
    smp.data.add_meas(j0, 2, 4, 4, [3.0], 12.5)
    cg.data.add_meas(j0, 2, 4, 2, [2.0], 1.0)
    pm.data.add_meas(j1, 2, 4, 2, [2.5], 1.0)
    ring.data.add_meas(j1, 1, 3, 2, [2.0], 11.0, anchor=True, growth=True)
    ring.data.add_meas(j1, 2, 4, 4, [4.0], 11.0, growth=True)
    for n, p in lays:
        ring.set_curve((n, p), np.log2(np.array(SIZES) * p * (1 + 0.5 * (p == 3))), SIZES)
    smp.set_curve((2, 4), [1.0, 2.0, 3.0], SIZES)
    m.runs = [{"mode": "create", "stop": "budget", "node_h": 0.1}]
    return m


def roundtrip(text):
    includes, blocks, notes = model_file.loads(text)
    assert not includes and not notes and len(blocks) == 1
    return blocks[0]


def test_roundtrip():
    m = unit()
    text = model_file.dumps([m], created="T")
    back = roundtrip(text)
    assert model_file.dumps([back], created="T") == text
    assert back.tags == m.tags and back.tags["site"] == "1.5" and back.layouts == m.layouts
    assert [x.key() for x in back.models.values()] == [x.key() for x in m.models.values()]
    assert "  @algo circ_graph theta=chunk_size:65536,q_len:8\n" in text and "  @algo smp inner=" in text
    assert "\n---- tree " in text and text.count("---- tree ") == 1
    assert [p["msg"] for p in named(back, "nb").data.precheck] == ["Algorithm selected is not supported"]
    r = named(back, "ring").data.meas[0]
    assert r["t_us"] == [1.25, 1.5, 270] and isinstance(r["t_us"][2], int)
    assert back.current("smp").algo.inner.tree == INNER and back.left_out() == ["nb"]
    assert back.masks == m.masks and back.sizes == SIZES
    assert np.allclose(back.predict("ring", 2, 3), m.predict("ring", 2, 3))
    assert "  @algo circ_graph map=tree@%s\n" % ptree().hash in text
    pm = [x for x in back.by_name("circ_graph") if x.algo.pmap is not None][0]
    assert pm.algo.pmap.hash == ptree().hash and pm.algo.pmap.theta({"p": 8, "m": 8192}) == {"chunk_size": 65536,
                                                                                            "q_len": 16}


def test_hand_edited():
    text = model_file.dumps([unit()], created="T")
    edited = text.replace("\n  layouts ", "\n\n    # a comment\nlayouts\t ").replace("      meas 1 2 1 ", "meas  1   2  1\t")
    assert model_file.dumps([roundtrip(edited)], created="T") == text
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "m.model")
        with gzip.open(path, "wt") as f:
            f.write(text)
        assert model_file.format_of(path) == "collmodel/7"
        assert model_file.dumps(model_file.load(path), created="T") == text


def fails(text, what):
    try:
        model_file.loads(text, "x.model")
    except ValueError as e:
        assert what in str(e), (what, str(e))
        return
    assert False, "no error for " + what


def test_errors():
    text = model_file.dumps([unit()], created="T")
    fails(text.replace('"algorithm=MPIR_Bcast_intra_binomial": {}', '"algorithm=MPIR_Bcast_intra_smp": {}'), "hashes to")
    fails(text.replace("---- end\n", ""), "has no '---- end'")
    fails(text.replace("      meas 1 2 1 ", "      meas 1 2 1 x"), "meas")
    fails(text.replace("\n  conditions", "\n  condition"), "unknown unit line")
    fails(text.replace("mask 1x2 2", "mask 8x8 2"), "not one of its layouts")
    fails(text.replace(" theta=chunk_size:65536,q_len:8", " theta=q_len:8,chunk_size:65536"), "its key is")
    fails(text.replace("@end\n", "@end\n  note stray\n"), "outside a block")
    fails("bcast", "not a collmodel/7 or collparam/2 file")
    m = unit()
    model(m, "two words")
    try:
        model_file.dumps([m])
        assert False
    except ValueError as e:
        assert "no blanks" in str(e)


def algo_text(text, key):
    i = text.index("  @algo %s\n" % key)
    j = min(k for k in (text.find("\n  @algo ", i + 1), text.find("\n@end", i + 1)) if k > 0) + 1
    return text[:i], text[i:j], text[j:]


def section(algo, name):
    i = algo.index("    %s\n" % name)
    j = algo.find("\n    @", i + 1) + 1 or len(algo)
    return algo[:i] + algo[j:], algo[i:j]


def test_sections():
    text = model_file.dumps([unit()], created="T")
    head, ring, tail = algo_text(text, "ring")
    assert ring.index("    @fit\n") < ring.index("    @data\n")
    no_fit, fit = section(ring, "@fit")
    no_data, data = section(ring, "@data")
    # either order
    assert model_file.dumps([roundtrip(head + no_fit + fit + tail)], created="T") == text
    # no @fit: the measurements without curves (not refit); no @data: the curves alone
    x = roundtrip(head + no_fit + tail).current("ring")
    assert x.fit is None and len(x.data.meas) == 3
    x = roundtrip(head + no_data + tail).current("ring")
    assert x.has_fit and not x.data.meas and not x.data.precheck
    # each line in its own section, each section once
    fails(head + ring.replace("      precheck ", "      @fit\n      precheck ") + tail, "@fit twice")
    fails(head + no_fit.replace("    @data\n", "") + tail, "meas line in @algo (it belongs in @data)")
    fails(head + ring.replace("    @data\n", "") + tail, "meas line in @fit (it belongs in @data)")
    fails(head + no_fit + tail.replace("    @fit\n", "    @fit x\n", 1), "@fit takes nothing")


def test_param_maps_refused():
    text = model_file.dumps([unit()], created="T")
    head, ring, tail = algo_text(text, "ring")
    rule = '{"rule":"circ_graph","version":1,"consts":{}}'
    fails(head + ring.replace("    info ", "    map %s\n    info " % rule) + tail, "a map line: rule-based param maps")
    fails(head + ring.replace("      meas ", "      map %s\n      meas " % rule, 1) + tail,
          "a map line: rule-based param maps")
    fails(head + ring.replace("  @algo ring", "  @algo ring map=circ_graph@0123") + tail,
          "map=circ_graph@0123: rule-based param maps")
    fails("collparam/1 created=T\n", "a collparam/1 file: rule-based param maps")
    # the param trees: an edited tree, a map line without map= and the other way round
    head2, cg, tail2 = algo_text(text, "circ_graph map=tree@" + ptree().hash)
    fails(head2 + cg.replace('"le":4096', '"le":4097') + tail2, "does not match its content")
    fails(head2 + cg.replace(" map=tree@" + ptree().hash, "") + tail2, "a map line without map= in its key")
    fails(head2 + "\n".join(x for x in cg.split("\n") if not x.startswith("    map ")) + tail2,
          "without its map line")
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "maps.model")
        open(path, "w").write("collparam/1 created=T\n")
        for call in (lambda: model_file.load(path), lambda: model_file.append(path, unit())):
            try:
                call()
                assert False, "a collparam/1 file"
            except ValueError as e:
                assert "collparam/1" in str(e), str(e)


def test_truncated_and_merge():
    m = unit()
    later = variant("allgatherv", [(1, 2), (2, 8)], {"N": [1, 2], "ppn": [2, 8], "m": [1, 4]}, ["inplace", "pof2"],
                    tags=m.tags)
    j = later.add_job({"start": 9})
    later.model(m.current("ring").algo).data.add_meas(j, 1, 2, 1, [8.0], 1.0)
    later.model(m.current("ring").algo).data.add_meas(j, 2, 8, 1, [9.0], 1.0)
    text = model_file.dumps([m, later], created="T")
    _, blocks, notes = model_file.loads(text[:text.rindex("@end")])
    assert len(blocks) == 1 and notes and "no @end" in notes[0]
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "m.model")
        open(path, "w").write(text)
        report = []
        (v,) = model_file.load(path, report)
        assert not report               # blocks of one file merge unreported (appended runs)
        ring = v.current("ring")
        at = [r for r in ring.data.meas if (r["N"], r["ppn"], r["m"]) == (1, 2, 1)]
        assert [r["t_us"] for r in at] == [[8.0]] and at[0]["job"] == 2
        assert (2, 8) in v.layouts and len(v.jobs) == 3 and v.domain["ppn"] == [2, 8]
        assert set(ring.fit.curves) == {(1, 2), (2, 8)}      # refit from the plain records (not the anchors)
        assert abs(2 ** ring.fit.curves[(1, 2)][0] - 8.0) < 1e-9


def test_param_file():
    v = param_variant(dict(default_tags("bcast")), [(2, 4)], {"N": [1, 2], "ppn": [1, 4]})
    x = v.model(coll_algo(catalog_entry("bcast", "circ_graph", {})))
    x.fit = ptree()
    j = v.add_job({"start": 0})
    x.data.add_meas(j, 2, 4, 1024, [5.0], 1.0, theta={"q_len": 8, "chunk_size": 4096})
    x.data.add_meas(j, 2, 4, 1024, [6.0], 1.0, anchor=True, theta={"q_len": 4, "chunk_size": 0})
    x.data.add_precheck(j, 2, 4, False, "theta chunk_size:1,q_len:2: failed")
    text = model_file.dumps([v], header=model_file.PARAM, created="T")
    assert text.startswith("collparam/2 ") and "\n      meas 2 4 1024 1.0 0 - chunk_size:4096,q_len:8 5.0\n" in text
    assert "\n      meas 2 4 1024 1.0 0 a chunk_size:0,q_len:4 6.0\n" in text and "\n    @fit\n      fit {" in text
    back = roundtrip(text)
    assert isinstance(back, param_variant) and back.models["circ_graph"].fit.hash == x.fit.hash
    assert back.models["circ_graph"].data.meas == x.data.meas
    assert model_file.dumps([back], header=model_file.PARAM, created="T") == text
    fails(text.replace("  @algo circ_graph", "  @algo circ_graph theta=q_len:8"), "names an algorithm alone")
    fails(text.replace("      fit {", "      map {"), "map line in a parameter file")
    sel = model_file.dumps([unit()], created="T")
    fails(sel.replace("    @fit\n      penalty intra", "    @fit\n      fit {}\n      penalty intra", 1),
          "a fit line in a selection file")
    try:
        model_file.dumps([v, unit()], header=model_file._header([v, unit()]))
        assert False
    except ValueError as e:
        assert "one file" in str(e)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "p.model")
        model_file.save(path, [v])
        assert model_file.format_of(path) == "collparam/2"
        try:
            model_file.append(path, unit())
            assert False
        except ValueError as e:
            assert "collparam/2 file; a collmodel/7 block" in str(e), e


def test_append():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "m.model")
        model_file.append(path, unit())
        model_file.append(path, unit())
        assert open(path).read().count("---- tree ") == 1
        (u,) = model_file.load(path)
        assert len(u.jobs) == 2 and len(u.runs) == 1        # the same block twice: once
        json.dump({"format": "collmodel/5", "units": []}, open(path, "w"))
        try:
            model_file.load(path)
            assert False
        except ValueError as e:
            assert "collmodel/5" in str(e) and "convert_legacy" in str(e)


if __name__ == "__main__":
    test_roundtrip()
    test_hand_edited()
    test_errors()
    test_sections()
    test_param_maps_refused()
    test_param_file()
    test_truncated_and_merge()
    test_append()
    print("ok")
