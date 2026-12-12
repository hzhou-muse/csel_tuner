K = 1 << 10
M = 1 << 20

# The parameters algoparam tunes, per (collective, algorithm): for each parameter its CVAR (the
# catalog's cvar_params, MPIR_CVAR_<COLL>_<cvar>), MPICH's default and the candidate values (the
# default among them). The candidates of an algorithm are every combination of its values.
# kind: how a value acts at a point (canon): "chunk" (<= 0 or >= m: one block, written 0), "radix"
# (k >= p acts as p), "value" (as it is; also enum names, as strings).
# Some parameters act together: JOINT canonicalizes a whole theta after the per-parameter canon
# (a tree's type and k), and VALID drops combinations MPICH refuses (knomial with k < 2).


class param:
    def __init__(self, name, cvar, default, values, kind="value"):
        self.name, self.cvar, self.default, self.kind = name, cvar, default, kind
        self.values = sorted(set(values) | {default})

    def canon(self, v, p, m):
        if self.kind == "chunk":
            return 0 if v <= 0 or v >= m else v
        if self.kind == "radix":
            return min(v, p)
        return v


CHUNKS = [0] + [1 << i for i in range(11, 22)]          # one block, 2K .. 2M
RADIX = [2, 3, 4, 6, 8, 16, 32, 64]


TREE_KS = [2, 3, 4, 8, 16, 32, 64]
CHUNKS_PIPE = [1 << i for i in range(13, 21)]           # 8K .. 1M


def bcast_tree():
    return [param("tree_type", "TREE_TYPE", "kary", ["kary", "knomial_1", "knomial_2"]),
            param("k", "TREE_KVAL", 2, TREE_KS),
            param("is_non_blocking", "IS_NON_BLOCKING", 1, [0, 1])]


def bcast_pipelined_tree():
    # kary k=1 is a chain, the classic large-message pipeline
    return [param("tree_type", "TREE_TYPE", "kary", ["kary", "knomial_1"]),
            param("k", "TREE_KVAL", 2, [1, 2, 3, 4, 8]),
            param("is_non_blocking", "IS_NON_BLOCKING", 1, [1]),
            param("chunk_size", "TREE_PIPELINE_CHUNK_SIZE", 8 * K, CHUNKS_PIPE, "chunk"),
            param("recv_pre_posted", "RECV_PRE_POST", 0, [0, 1])]


def tree_canon(th, p, m):
    # MPICH's bcast trees (treeutil.c, bcast_intra_tree.c): kary k >= p-1 and knomial k >= p are flat; flat
    # knomial_1 and _2 differ in child order only; at p <= 2 there is one tree
    tt, k = th["tree_type"], th["k"]
    if p <= 2:
        tt, k = "kary", 1
    elif tt == "kary":
        k = min(k, p - 1)
    elif k >= p:
        tt, k = "knomial_1", p
    return dict(th, tree_type=tt, k=k)


def pipelined_canon(th, p, m):
    # recv_pre_posted acts only with is_non_blocking and more than 3 chunks (bcast_intra_pipelined_tree.c)
    th = tree_canon(th, p, m)
    c = th["chunk_size"]
    if not th["is_non_blocking"] or c <= 0 or (m + c - 1) // c <= 3:
        th = dict(th, recv_pre_posted=0)
    return th


def tree_valid(th):
    return th["tree_type"] == "kary" and th["k"] >= 1 or th["k"] >= 2


def circ_graph():
    return [param("chunk_size", "CIRC_GRAPH_CHUNK_SIZE", 128 * K, CHUNKS, "chunk"),
            param("q_len", "CIRC_GRAPH_Q_LEN", 8, [2, 4, 8, 16])]


def recexch():
    return [param("k", "RECEXCH_KVAL", 2, RADIX, "radix"),
            param("single_phase_recv", "RECEXCH_SINGLE_PHASE_RECV", 0, [0, 1])]


TABLE = {
    ("bcast", "circ_graph"): circ_graph(),
    ("allgather", "circ_graph"): circ_graph(),
    ("reduce", "circ_graph"): circ_graph(),
    ("allreduce", "circ_graph"): circ_graph(),
    ("allreduce", "recexch"): recexch(),
    ("allgather", "recexch_doubling"): recexch(),
    ("allgather", "k_brucks"): [param("k", "BRUCKS_KVAL", 2, RADIX, "radix")],
    ("alltoall", "k_brucks"): [param("k", "BRUCKS_KVAL", 2, RADIX, "radix")],
    ("igather", "tsp_tree"): [param("k", "TREE_KVAL", 2, [2, 4, 8, 16, 32, 64], "radix")],
    ("iscatter", "tsp_tree"): [param("k", "TREE_KVAL", 2, [2, 4, 8, 16, 32, 64], "radix")],
    ("bcast", "tree"): bcast_tree(),
    ("bcast", "pipelined_tree"): bcast_pipelined_tree(),
}
JOINT = {("bcast", "tree"): tree_canon, ("bcast", "pipelined_tree"): pipelined_canon}
VALID = {("bcast", "tree"): tree_valid, ("bcast", "pipelined_tree"): tree_valid}

# A nonblocking algorithm that runs its blocking twin's schedule: its parameters (with its own CVARs)
# come from the twin's fit unless algoparam measured it on its own (--own-twins)
TWINS = {
    ("ibcast", "circ_graph"): (("bcast", "circ_graph"), {"chunk_size": "CIRC_GRAPH_CHUNK_SIZE",
                                                          "q_len": "CIRC_GRAPH_Q_LEN"}),
    ("iallreduce", "tsp_recexch"): (("allreduce", "recexch"), {"k": "RECEXCH_KVAL"}),
    ("iallreduce", "tsp_recexch_single_buffer"): (("allreduce", "recexch"), {"k": "RECEXCH_KVAL"}),
    ("iallreduce", "tsp_recexch_multiple_buffer"): (("allreduce", "recexch"), {"k": "RECEXCH_KVAL"}),
    ("iallgather", "tsp_recexch_doubling"): (("allgather", "recexch_doubling"), {"k": "RECEXCH_KVAL"}),
    ("iallgatherv", "tsp_recexch_doubling"): (("allgather", "recexch_doubling"), {"k": "RECEXCH_KVAL"}),
    ("iallgather", "tsp_brucks"): (("allgather", "k_brucks"), {"k": "BRUCKS_KVAL"}),
    ("iallgatherv", "tsp_brucks"): (("allgather", "k_brucks"), {"k": "BRUCKS_KVAL"}),
    ("ialltoall", "tsp_brucks"): (("alltoall", "k_brucks"), {"k": "BRUCKS_KVAL"}),
}


def params_of(op, alg):
    return TABLE.get((op, alg))


def cvars_of(op, alg):
    # {parameter: CVAR suffix} of an algorithm algoparam tunes or of a twin
    if (op, alg) in TABLE:
        return {x.name: x.cvar for x in TABLE[(op, alg)]}
    if (op, alg) in TWINS:
        return dict(TWINS[(op, alg)][1])
    return None


def twin_of(op, alg):
    return TWINS[(op, alg)][0] if (op, alg) in TWINS else None


def cvar_name(op, cvar):
    # as MPICH's maint/gen_coll.py names an algorithm parameter's CVAR
    return "MPIR_CVAR_ALLTOALL_THROTTLE" if cvar == "THROTTLE" else "MPIR_CVAR_%s_%s" % (op.upper(), cvar)


def combos(src, ps):
    # every valid combination of the parameters ps of the algorithm src = (op, alg)
    out = [{}]
    for x in ps:
        out = [dict(c, **{x.name: v}) for c in out for v in x.values]
    ok = VALID.get(src)
    return [c for c in out if ok is None or ok(c)]


def candidates(op, alg):
    return combos((op, alg), TABLE[(op, alg)])


def default(op, alg):
    return {x.name: x.default for x in TABLE[(op, alg)]}


def canon_theta(src, ps, theta, p, m):
    # theta as it acts at the point (p, m): per parameter, then JOINT of the algorithm src = (op, alg)
    by = {x.name: x for x in ps}
    th = {k: by[k].canon(v, p, m) if k in by else v for k, v in theta.items()}
    j = JOINT.get(src)
    return j(th, p, m) if j is not None and all(x.name in th for x in TABLE[src]) else th


def canon(op, alg, theta, p, m):
    return tuple(sorted(canon_theta((op, alg), TABLE[(op, alg)], theta, p, m).items()))
