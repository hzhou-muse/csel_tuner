K = 1 << 10
M = 1 << 20

# The parameters algoparam tunes, per (collective, algorithm): for each parameter its CVAR (the
# catalog's cvar_params, MPIR_CVAR_<COLL>_<cvar>), MPICH's default and the candidate values (the
# default among them). The candidates of an algorithm are every combination of its values.
# kind: how a value acts at a point (canon): "chunk" (<= 0 or >= m: one block, written 0), "radix"
# (k >= p acts as p), "value" (as it is).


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
}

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


def candidates(op, alg):
    ps = TABLE[(op, alg)]
    out = [{}]
    for x in ps:
        out = [dict(c, **{x.name: v}) for c in out for v in x.values]
    return out


def default(op, alg):
    return {x.name: x.default for x in TABLE[(op, alg)]}


def canon(op, alg, theta, p, m):
    by = {x.name: x for x in TABLE[(op, alg)]}
    return tuple(sorted((k, by[k].canon(v, p, m) if k in by else v) for k, v in theta.items()))
