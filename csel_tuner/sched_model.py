from functools import lru_cache

# Schedule replay of the radix-k algorithms (MPICH main f274aff246: recexchalgo.c, the brucks and
# knomial tree schedules), for the radix rule's count and topology models (docs/param_maps.md).
# Units: m (the message size, msg_size); p ranks in node blocks of ppn.
#
# counts(): rounds, messages per rank, bytes per rank and local copy or reduction bytes, in units of m.
# features(): per phase whether it crosses nodes, the busiest node's cross-node bytes, the busiest
# node's and rank's sent bytes and the most messages a rank sends; plus the reduction volume.

SCHED = {"recexch_allreduce", "recexch_allgather", "brucks_allgather", "brucks_alltoall", "tree_gather",
         "tree_scatter"}


def ilog(k, p):
    L, q = 0, 1
    while q * k <= p:
        q *= k
        L += 1
    return L, q


def ceil_log(k, p):
    D, q = 0, 1
    while q < p:
        q *= k
        D += 1
    return D


def counts(sched, p, k):
    k = min(k, p) if p > 2 else 2
    L, pk = ilog(k, p)
    r = 1 if pk < p else 0
    D = ceil_log(k, p)
    if sched == "recexch_allreduce":
        return L + 2 * r, L * (k - 1) + 2 * r * (k - 1), L * (k - 1) + 2 * r, L * (k - 1) + r * (k - 1)
    if sched == "recexch_allgather":
        return L + 2 * r, L * (k - 1) + 2 * r * (k - 1), (p - 1) + r * (k - 1) * p, 0.0
    if sched == "brucks_allgather":
        return D, D * (k - 1), float(p - 1), float(p)
    if sched == "brucks_alltoall":
        v = D * (k - 1) / k * p
        return D, D * (k - 1), v, 2 * v + 3 * p
    if sched in ("tree_gather", "tree_scatter"):
        # knomial_1: the root sends or receives (k-1) D messages, (p-1) m in all; the store and
        # forward adds about one subtree per level
        return D, (k - 1) * D, (p - 1) + (D - 1) * p / k, 0.0
    raise ValueError(sched)


@lru_cache(maxsize=None)
def recexch_nbrs(p, k):
    # MPII_Recexchalgo_get_neighbors for every rank: k, p_of_k, rem, T, step1 sendto, step1
    # recvfrom, step2 neighbours per phase
    if p < k:
        k = p if p > 2 else 2
    p_of_k, L = 1, 0
    while p_of_k <= p:
        p_of_k *= k
        L += 1
    p_of_k //= k
    L -= 1
    rem = p - p_of_k
    T = (rem * k) // (k - 1)
    sendto, recvfrom, nbrs = [], [], []
    for rank in range(p):
        st, rf = -1, []
        if rank < T:
            if rank % k != k - 1:
                st = min(rank + (k - 1 - rank % k), T)
                newrank = -1
            else:
                rf = [rank - i - 1 for i in range(k - 1)]
                newrank = rank // k
        else:
            newrank = rank - rem
            if rank == T and (T - 1) % k != k - 1 and T >= 1:
                ns = (T - 1) % k + 1
                rf = [T - ns + j for j in range(ns - 1, -1, -1)]
        nb = []
        if st == -1:
            digit = [0] * L
            t, i = newrank, 0
            while t:
                digit[i] = t % k
                t //= k
                i += 1
            for ph in range(L):
                cbit, row = digit[ph], []
                for i in range(k):
                    if i != cbit:
                        digit[ph] = i
                        nbr, power = 0, 1
                        for j in range(L):
                            nbr += digit[j] * power
                            power *= k
                        row.append(nbr * k + (k - 1) if nbr < rem // (k - 1) else nbr + rem)
                digit[ph] = cbit
                nb.append(row)
        sendto.append(st)
        recvfrom.append(rf)
        nbrs.append(nb)
    return k, p_of_k, rem, T, sendto, recvfrom, nbrs


def sched_recexch_allreduce(p, k):
    k, pk, rem, T, st, rf, nb = recexch_nbrs(p, k)
    ph = []
    s1 = [(r, st[r], 1.0) for r in range(p) if st[r] >= 0]
    if s1:
        ph.append(s1)
    L = max((len(n) for n in nb), default=0)
    for j in range(L):
        ph.append([(r, x, 1.0) for r in range(p) if len(nb[r]) > j for x in nb[r][j]])
    if s1:
        ph.append([(d, s, 1.0) for (s, d, _) in s1])
    return ph, max((len(x) for x in rf), default=0) + L * (k - 1)


def sched_recexch_allgather(p, k):
    k, pk, rem, T, st, rf, nb = recexch_nbrs(p, k)
    ph = []
    s1 = [(r, st[r], 1.0) for r in range(p) if st[r] >= 0]
    if s1:
        ph.append(s1)
    L = max((len(n) for n in nb), default=0)
    blk = p / pk
    for j in range(L):
        ph.append([(r, x, blk * (k ** j)) for r in range(p) if len(nb[r]) > j for x in nb[r][j]])
    if s1:
        ph.append([(d, s, float(p)) for (s, d, _) in s1])
    return ph, 0.0


def sched_brucks_allgather(p, k):
    k = min(k, p)
    ph, dist = [], 1
    while dist < p:
        ph.append([(r, (r - j * dist) % p, float(min(dist, p - j * dist))) for r in range(p)
                   for j in range(1, k) if j * dist < p])
        dist *= k
    return ph, float(p)


def sched_brucks_alltoall(p, k):
    k = min(k, p)
    ph, dist = [], 1
    while dist < p:
        msgs = []
        for j in range(1, k):
            if j * dist >= p:
                break
            nblk = sum(1 for b in range(p) if (b // dist) % k == j)
            msgs += [(r, (r + j * dist) % p, float(nblk)) for r in range(p)]
        ph.append(msgs)
        dist *= k
    return ph, 2.0 * sum(max((x[2] for x in msgs), default=0) for msgs in ph) + 3 * p


def knomial_children(p, k):
    kids = {r: [] for r in range(p)}
    stack = [(0, p)]
    while stack:
        r0, size = stack.pop()
        dist = 1
        while dist * k < size:
            dist *= k
        while dist >= 1:
            for j in range(1, k):
                c = r0 + j * dist
                if c < r0 + size:
                    sub = min(dist, r0 + size - c)
                    kids[r0].append((c, sub))
                    stack.append((c, sub))
            dist //= k
    return kids


def sched_tree(p, k, scatter):
    kids = knomial_children(p, min(k, p))
    depth, order = {0: 0}, [0]
    for r in order:
        for c, _ in kids[r]:
            depth[c] = depth[r] + 1
            order.append(c)
    D = max(depth.values())
    parent = {c: r for r in kids for c, _ in kids[r]}
    sub = {c: s for r in kids for c, s in kids[r]}
    ph = []
    for lev in (range(1, D + 1) if scatter else range(D, 0, -1)):
        ph.append([(parent[c], c, float(sub[c])) if scatter else (c, parent[c], float(sub[c]))
                   for c in depth if depth[c] == lev])
    return ph, 0.0


def schedule(sched, p, k):
    if sched == "recexch_allreduce":
        return sched_recexch_allreduce(p, k)
    if sched == "recexch_allgather":
        return sched_recexch_allgather(p, k)
    if sched == "brucks_allgather":
        return sched_brucks_allgather(p, k)
    if sched == "brucks_alltoall":
        return sched_brucks_alltoall(p, k)
    if sched in ("tree_gather", "tree_scatter"):
        return sched_tree(p, k, sched == "tree_scatter")
    raise ValueError(sched)


@lru_cache(maxsize=None)
def features(sched, p, k, ppn):
    ph, red = schedule(sched, p, k)
    nn = (p + ppn - 1) // ppn
    out = []
    for msgs in ph:
        if not msgs:
            continue
        cross, mem, rank, nmsg, crosses = [0.0] * nn, [0.0] * nn, {}, {}, False
        for s, d, b in msgs:
            mem[s // ppn] += b
            rank[s] = rank.get(s, 0.0) + b
            nmsg[s] = nmsg.get(s, 0) + 1
            if s // ppn != d // ppn:
                crosses = True
                cross[s // ppn] += b
        out.append((crosses, max(cross), max(mem), max(rank.values()), max(nmsg.values())))
    return tuple(out), red


def alloc_units(sched, p, k, m, spr):
    # the bytes (units of m) one call mallocs and frees per rank: page faults above glibc's mmap
    # threshold (allreduce recexch above 8K, R3)
    k = min(k, p) if p > 2 else 2
    _, q = ilog(k, p)
    if sched == "recexch_allreduce":
        return ((k - 1) * (1 if spr else 2)) * ((m > 8192) | (k > 8))
    if sched == "brucks_alltoall":
        return (2.0 * (k - 1) * q / k + p) + 0 * m
    return 0 * m
