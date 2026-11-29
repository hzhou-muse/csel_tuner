from .kinds import launch_known

GPU_LOCAL, GPU_COLL = "gpu_local", "gpu_coll"   # MPICH's restrictions for device buffers (gpu_coll implies gpu_local)


def mem_known(bits, mem):
    return launch_known(bits, mem)


def infer_mask(ok, algs, bits):
    used = true = false = 0
    for a in algs:
        used |= a.mask(bits)
        if a.name in ok:
            true |= a.mask(bits)
    for a in algs:
        rest = a.mask(bits) & ~true
        if a.name not in ok and bin(rest).count("1") == 1:
            false |= rest           # it failed, and every other condition it needs holds
    return true, used & ~(true | false)


def precheck(probe, layouts, algs, bits, known=(0, 0)):
    feas, notes = {}, []
    for lay in layouts:
        ok = set()
        for a in algs:
            good, msg = probe(lay[0], lay[1], a.name)
            if good:
                ok.add(a.name)
            elif a.mask(bits) == 0:
                notes.append("%s fails at N=%d ppn=%d without restrictions: %s" % (a.name, lay[0], lay[1], msg))
        feas[lay] = ok
    masks = {}
    for lay, ok in feas.items():
        m, undecided = infer_mask(ok, algs, bits)
        m = (m | known[0]) & ~known[1]
        undecided &= ~(known[0] | known[1])
        masks[lay] = m
        if undecided:
            notes.append("N=%d ppn=%d: conditions %s not decided by the algorithms, taken as false" % (
                lay[0], lay[1], ",".join(bits[k] for k in range(len(bits)) if undecided >> k & 1)))
        for a in algs:
            if a.mask(bits) and (a.name in ok) != a.allowed(bits, m):
                notes.append("%s at N=%d ppn=%d: %s although its restrictions %s" % (
                    a.name, lay[0], lay[1], "ran" if a.name in ok else "failed",
                    "hold" if a.allowed(bits, m) else "do not hold"))
    return feas, masks, notes


def plan_sets(algs, bits, masks):
    base = [a.name for a in algs if a.mask(bits) == 0]
    out = [(0, sorted(masks), base)]
    for s in sorted(set(masks.values()) - {0}):
        lays = sorted(l for l, m in masks.items() if m == s)
        extra = [a.name for a in algs if a.mask(bits) and a.allowed(bits, s)]
        if lays and extra:
            out.append((s, lays, extra + base))
    return out


# "reserved": MPICH's reserved set names, <op>-intra-<mask>[-gpu], reached by MPICH's dispatch;
# "legacy": <op>-intra[-gpu]-<mask>, reached by the dispatch in <op>-intra-auto (an MPICH before them)
NAMES = "reserved"


def set_prefix(op, mem="host"):
    return "%s-intra%s" % (op, "-gpu" if NAMES == "legacy" and mem in ("device", "gpu") else "")


def set_name(op, mask, mem="host"):
    gpu = mem in ("device", "gpu")
    if NAMES == "legacy":
        return "%s-%x" % (set_prefix(op, mem), mask)
    return "%s-%x%s" % (set_prefix(op, mem), mask, "-gpu" if gpu else "")


def role_layout(lay, comm):
    n, ppn = lay
    # "self": the caller's comm in models written before "comm"
    return {"node_comm": (1, ppn), "node_roots_comm": (n, 1), "comm": (n, ppn), "self": (n, ppn)}[comm]


def fixed_point(algs2, feas2, op):
    # the algorithms whose curves depend on this op's tree: an inner call into it, other than on host
    # buffers (buffer_swap's call has host buffers, where buffer_swap itself is restricted away; nb's
    # goes to the nonblocking op's tree)
    names = {a.name for a in algs2 if any(x.section == op + "-intra" and x.cond.get(GPU_LOCAL) != 0 for x in a.inner)}
    problems, notes = [], []
    for a in algs2:
        for x in a.inner:
            if x.section != op + "-intra":
                notes.append("%s: inner %s is another op; not checked here" % (a.name, x))
                continue
            if x.cond.get(GPU_LOCAL) == 0:      # buffer_swap: its inner call has host buffers, so `gpu_local` fails there
                continue
            for lay, ok in sorted(feas2.items()):
                if a.name not in ok:
                    continue
                role = role_layout(lay, x.comm)
                hit = sorted(names & feas2.get(role, set()))
                if hit:
                    problems.append("%s at N=%d ppn=%d: its %s call (N=%d ppn=%d) can run %s" % (
                        a.name, lay[0], lay[1], x.comm, role[0], role[1], ",".join(hit)))
    return problems, notes
