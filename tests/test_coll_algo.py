"""coll_algo: the key of each kind (plain, theta point, param map, inner, auto with and without a
tree), restrictions and mask, and parse_tree_restrictions over a tuning file."""
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from csel_tuner.algo_params import param_map  # noqa: E402
from csel_tuner.coll_algo import catalog_entry, coll_algo, file_hash, parse_tree_restrictions  # noqa: E402

BITS = ["inplace", "pof2", "hierarchical"]


def entries():
    return [catalog_entry("bcast", "binomial", {}),
            catalog_entry("bcast", "scatter_ring", {"restrictions": "pof2"}),
            catalog_entry("bcast", "smp", {"restrictions": "hierarchical, pof2",
                                           "inner": "bcast-intra@node_comm, bcast-intra@node_roots_comm"}),
            catalog_entry("bcast", "circ_graph", {"extra_params": "chunk_size, q_len",
                                                  "cvar_params": "CIRC_GRAPH_CHUNK_SIZE, CIRC_GRAPH_Q_LEN"})]


def test_keys():
    binomial, ring, smp, cg = entries()
    assert coll_algo(binomial).key() == "binomial"
    assert coll_algo(cg, theta={"q_len": 8, "chunk_size": 65536}).key() == "circ_graph theta=chunk_size:65536,q_len:8"
    assert coll_algo(cg, theta={}).key() == "circ_graph"
    pm = param_map.default("bcast", "circ_graph")
    assert coll_algo(cg, theta=pm).key() == "circ_graph map=circ_graph@" + pm.hash
    tree = json.dumps({"name=bcast-intra-0": {"algorithm=MPIR_Bcast_intra_binomial": {}}})
    inner = coll_algo.auto("bcast", tree)
    assert inner.tree.endswith("\n")
    assert coll_algo(smp, inner=inner).key() == "smp inner=" + file_hash(tree + "\n")
    assert coll_algo.auto("bcast").key() == "auto"
    assert inner.key() == "auto tree=" + file_hash(tree + "\n")
    assert coll_algo(binomial) == coll_algo(binomial) and coll_algo(binomial) != coll_algo(ring)
    try:
        coll_algo(smp, inner=coll_algo(binomial))
        raise AssertionError("a catalog algorithm as inner")
    except ValueError:
        pass


def test_restrictions():
    binomial, ring, smp, _ = entries()
    assert coll_algo(smp).restrictions == ["hierarchical", "pof2"]
    assert coll_algo(smp).mask(BITS) == 0b110 and coll_algo(binomial).mask(BITS) == 0
    assert coll_algo(ring).allowed(BITS, 0b010) and not coll_algo(ring).allowed(BITS, 0b100)
    assert coll_algo(smp, restrictions=[]).mask(BITS) == 0
    assert coll_algo(smp).is_compositional and not coll_algo(binomial).is_compositional
    assert coll_algo.auto("bcast", restrictions=["pof2"]).mask(BITS) == 0b010


def test_tree_restrictions():
    """The AND of the reachable leaves' restrictions, following call=; other collectives' sections
    and unknown leaves (unrestricted) count as the docstring says."""
    t = {"name=bcast-intra-0": {"pof2": "call=bcast-intra-x", "any": {"algorithm=MPIR_Bcast_intra_smp": {}}},
         "name=bcast-intra-x": {"algorithm=MPIR_Bcast_intra_scatter_ring": {}},
         "name=allreduce-intra-0": {"algorithm=MPIR_Allreduce_intra_ring": {}}}
    assert parse_tree_restrictions(json.dumps(t), "bcast", entries()) == ["pof2"]
    t["name=bcast-intra-x"] = {"algorithm=MPIR_Bcast_intra_binomial": {}}
    assert parse_tree_restrictions(json.dumps(t), "bcast", entries()) == []
    t = {"name=bcast-intra-0": {"algorithm=MPIR_Bcast_intra_smp": {}}}
    assert parse_tree_restrictions(json.dumps(t), "bcast", entries()) == ["hierarchical", "pof2"]
    t = {"name=bcast-intra-0": {"algorithm=MPIR_Bcast_intra_unknown": {}}}
    assert parse_tree_restrictions(json.dumps(t), "bcast", entries()) == []
    assert parse_tree_restrictions(json.dumps({}), "bcast", entries()) == []


if __name__ == "__main__":
    test_keys()
    test_restrictions()
    test_tree_restrictions()
    print("ok")
