REDUCTIONS = ["reduce", "allreduce", "reduce_scatter", "reduce_scatter_block", "scan", "exscan"]
# the v-operations: their blocks follow mpisrv's counts= pattern (a tag of their models)
VCOUNTS = ["allgatherv", "alltoallv", "gatherv", "scatterv", "reduce_scatter"]
# rooted collectives: MPI_IN_PLACE is given at the root only, so "in place" differs between the ranks
# of one call and cannot be a selection condition (restriction rule 2 in coll_algorithms.txt: the same
# on every rank); they get no in-place variant, and their one tree serves both cases (every algorithm
# handles MPI_IN_PLACE at the root; no catalog restriction separates the two)
ROOTED = ["gather", "gatherv", "scatter", "scatterv", "reduce"]
# the collectives whose in-place variant is a variant of its own: every rank passes MPI_IN_PLACE or none
INPLACE = ["allgather", "allgatherv", "alltoall", "alltoallv", "alltoallw"] + [c for c in REDUCTIONS
                                                                               if c not in ROOTED]


def is_rooted(coll):
    return coll in ROOTED or (coll.startswith("i") and coll[1:] in ROOTED)


def _with_nb(colls):
    return colls + ["i" + c for c in colls]


# input condition -> (the collectives it applies to, {value: request settings, or None: not measured})
RECIPES = {
    "inplace": (_with_nb(INPLACE), {0: {}, 1: {"inplace": 1}}),
    # user ops are not measured: their calls reach subtree 0, whose unrestricted algorithms take any op
    "commutative": (_with_nb(REDUCTIONS), {0: None, 1: {}}),
    "builtin_op": (_with_nb(REDUCTIONS), {0: None, 1: {"op": "sum"}}),
}
# (if, then): an assignment with the first true and the second false is impossible
IMPLIES = [("builtin_op", "commutative"), ("gpu_coll", "gpu_local")]
# launch kind (the model's memory kind) -> the conditions it decides
# gpu: device buffers with MPIR_CVAR_ENABLE_GPU_COLL=1 (Q4); device: device buffers without it (the
# launch of --mem device, before launch kinds)
LAUNCH = {"host": {"gpu_local": 0, "gpu_coll": 0}, "gpu": {"gpu_local": 1, "gpu_coll": 1}, "device": {"gpu_local": 1}}
LAUNCH_CONDITIONS = ["gpu_local", "gpu_coll"]
# the set conditions of the current catalog, so that a new restriction is noticed
KNOWN_SET = ["pof2", "hierarchical", "node_consecutive", "node_regular", "displs_ordered", "block_regular",
             "MPIDI_CH4_release_gather"]


def classify(bits):
    kinds, notes = {}, []
    for r in bits:
        if r in RECIPES:
            kinds[r] = "input"
        elif r in LAUNCH_CONDITIONS:
            kinds[r] = "launch"
        else:
            kinds[r] = "set"
            if r not in KNOWN_SET:
                notes.append("restriction %s has no kind; treated as a set condition (an input condition "
                             "needs a recipe in csel_tuner/kinds.py)" % r)
    return kinds, notes


def consistent(v):
    return all(not (v.get(a) == 1 and v.get(b) == 0) for a, b in IMPLIES)


def variants(coll, bits):
    names = [r for r in bits if r in RECIPES and coll in RECIPES[r][0]]
    out = [{}]
    for r in names:
        out = [dict(v, **{r: x}) for v in out for x in (0, 1)]
    return [v for v in out if consistent(v)]


def measured(v):
    return all(RECIPES[r][1][x] is not None for r, x in v.items())


def request(v):
    out = {}
    for r, x in v.items():
        out.update(RECIPES[r][1][x])
    return out


def launch_known(bits, mem):
    t = f = 0
    for r, x in LAUNCH[mem].items():
        if r in bits:
            if x:
                t |= 1 << bits.index(r)
            else:
                f |= 1 << bits.index(r)
    return t, f


def run_variant(coll, inplace=False):
    return {r: int(inplace) if r == "inplace" else 1 for r, (colls, _) in RECIPES.items() if coll in colls}


# the collectives with a message size the same on every rank (MPICH's msg_size condition,
# MPIR_Csel_has_msg_size): the others (the v/w collectives whose ranks know only their own counts,
# barrier) cannot split on size, and MPICH refuses a tuning file in which they reach msg_size
SIZED = _with_nb(["bcast", "reduce", "allreduce", "scan", "exscan", "allgather", "allgatherv", "alltoall",
                  "gather", "scatter", "reduce_scatter", "reduce_scatter_block"])


def has_msg_size(coll):
    return coll in SIZED


def is_v(coll):
    return coll in _with_nb(VCOUNTS)


def datatype(coll):
    return "int" if coll in _with_nb(REDUCTIONS) else "byte"


def is_device(launch):
    return LAUNCH.get(launch, {}).get("gpu_local") == 1


def has_gpu_coll(coll):
    return coll not in _with_nb(["gatherv", "scatterv", "alltoallv"])


def canon_condition(name):
    return "gpu_local" if name == "gpu" else name
