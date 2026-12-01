import heapq

import numpy as np

CSEL_NAME = {"p": "comm_size", "m": "msg_size", "N": "num_nodes", "ppn": "ppn", "pof2": "pof2"}


class Node:
    def __init__(self, idx, R):
        self.idx = idx
        s = R[idx].sum(axis=0)
        self.alg = int(np.argmin(s))
        self.cost = float(s[self.alg])
        self.split = None       # (feature, threshold, left, right, gain)

    def leaves(self):
        if self.split is None:
            return [self]
        return self.split[2].leaves() + self.split[3].leaves()

    def subtree_cost(self):
        return sum(l.cost for l in self.leaves())


def best_split(node, X, R, names, min_leaf=1):
    idx = node.idx
    Ri = R[idx]
    tot, tot2 = Ri.sum(axis=0), (Ri ** 2).sum(axis=0)
    n = len(idx)
    sse0 = float((tot2 - tot ** 2 / n).sum())
    best = None
    for f in names:
        x = X[f][idx]
        o = np.argsort(x, kind="stable")
        xs = x[o]
        last = np.nonzero(xs[1:] != xs[:-1])[0]         # last position of each value but the largest
        last = last[(last + 1 >= min_leaf) & (n - last - 1 >= min_leaf)]
        if not len(last):
            continue
        c1 = np.cumsum(Ri[o], axis=0)[last]
        c2 = np.cumsum(Ri[o] ** 2, axis=0)[last]
        nl = (last + 1)[:, None]
        nr = n - nl
        sse = ((c2 - c1 ** 2 / nl) + ((tot2 - c2) - (tot - c1) ** 2 / nr)).sum(axis=1)
        k = int(np.argmin(sse))
        gain = sse0 - float(sse[k])
        if best is None or gain > best[0]:
            best = (gain, f, xs[last[k]], idx[o[:last[k] + 1]], idx[o[last[k] + 1:]])
    return best


def fit_tree(X, L, names, min_gain=1e-6, max_leaves=1024, max_depth=None, min_leaf=1):
    R = L - L.min(axis=1, keepdims=True)
    n = len(R)
    root = Node(np.arange(n), R)
    root.lev = 0
    heap = []

    def push(node):
        if max_depth is not None and node.lev >= max_depth:
            return
        s = best_split(node, X, R, names, min_leaf)
        if s and s[0] > min_gain * n:
            heapq.heappush(heap, (-s[0], id(node), node, s))
    push(root)
    nleaves = 1
    while heap and nleaves < max_leaves:
        _, _, node, (gain, f, t, li, ri) = heapq.heappop(heap)
        node.split = [f, t, Node(li, R), Node(ri, R), gain]
        node.split[2].lev, node.split[3].lev = node.lev + 1, node.lev
        nleaves += 1
        push(node.split[2])
        push(node.split[3])
    root.n = n
    root.R = R
    return root


def internal(node):
    if node.split is None:
        return []
    return [node] + internal(node.split[2]) + internal(node.split[3])


def prune_to(root, tol=0.005, max_regret=1.5, leaf_cost=None):
    n, R = root.n, root.R
    gm = lambda: 2 ** (root.subtree_cost() / n)
    full = gm()
    path = [(len(root.leaves()), full)]
    cap = np.log2(max_regret)

    def worst(node):
        now = max(float(R[l.idx, l.alg].max()) for l in node.leaves())
        return now, float(R[node.idx, node.alg].max())
    while root.split is not None:
        cand = []
        for node in internal(root):
            now, merged = worst(node)
            if merged > cap and merged > now + 1e-12:
                continue
            nl = len(node.leaves())
            cand.append(((node.cost - node.subtree_cost()) / (nl - 1), id(node), node))
        if not cand:
            break
        price, _, weakest = min(cand)
        if leaf_cost is not None and price / n > leaf_cost:
            break
        keep = weakest.split
        weakest.split = None
        if leaf_cost is None and gm() > full * (1 + tol):
            weakest.split = keep           # one step too far: undo and stop
            break
        path.append((len(root.leaves()), gm()))
    return root, path


def tree_args(ap):
    # the options of growing and pruning a regret tree and its conditions (colltree, algoparam)
    ap.add_argument("--tol", type=float, default=0.005)
    ap.add_argument("--node-aware", action="store_true")
    ap.add_argument("--max-regret", type=float, default=1.5)
    ap.add_argument("--max-leaves", type=int, default=1024)
    ap.add_argument("--max-depth", type=int)
    ap.add_argument("--depth-p90", type=float, default=1.10)
    ap.add_argument("--depth-slack", type=float, default=0.02)
    ap.add_argument("--leaf-cost", type=float)
    ap.add_argument("--msg-grid", type=int, metavar="B")
    ap.add_argument("--comm-grid", type=int, metavar="B")
    ap.add_argument("--features", metavar="COND,...")
    ap.add_argument("--size-condition", default="msg_size", choices=["msg_size", "avg_msg_size"])


def parse_features(text, node_aware=False):
    feats = ["N", "ppn", "p", "m", "pof2"] if node_aware else ["p", "m", "pof2"]
    if text:
        key = {v: k for k, v in CSEL_NAME.items()}
        bad = [f for f in text.split(",") if f not in key]
        if bad:
            raise ValueError(f"unknown {', '.join(bad)} (comm_size, msg_size, pof2, num_nodes, ppn)")
        feats = [key[f] for f in text.split(",")]
    return feats


def on_grid(v, base):
    powers = np.array([float(base ** k) for k in range(64) if base ** k < 2 ** 62])
    return powers[np.searchsorted(powers, np.maximum(v, 1))]


def fit(X, L, feats, a):
    X = dict(X)
    if a.msg_grid:
        X["m"] = on_grid(X["m"], a.msg_grid)
    if a.comm_grid:
        X["p"] = on_grid(X["p"], a.comm_grid)
    if a.max_depth is None:
        t, path = prune_to(fit_tree(X, L, feats, max_leaves=a.max_leaves, min_leaf=getattr(a, "min_leaf", 1)),
                           a.tol, a.max_regret, a.leaf_cost)
        t.depths = None
        return t, path
    fits = {d: prune_to(fit_tree(X, L, feats, max_leaves=a.max_leaves, max_depth=d, min_leaf=getattr(a, "min_leaf", 1)),
                        a.tol, a.max_regret, a.leaf_cost) for d in range(1, a.max_depth + 1)}
    table = [(d, *regret_stats(t), len(t.leaves())) for d, (t, _) in fits.items()]
    deepest = table[-1][2]
    if a.leaf_cost is not None:         # the depth that is worth its leaves at the same price
        pick = min(table, key=lambda r: np.log2(r[1]) + a.leaf_cost * r[4])[0]
    else:
        pick = next((d for d, gm, p90, mx, nl in table if p90 <= a.depth_p90 and p90 <= deepest + a.depth_slack),
                    a.max_depth)
    t, path = fits[pick]
    t.depths = (pick, table)
    return t, path


def cond_depth(node):
    if node.split is None:
        return 0
    left, right = node.split[2], node.split[3]
    return max(1 + cond_depth(left), cond_depth(right) if right.split is not None else 1)


def regret_stats(root):
    r = np.concatenate([root.R[l.idx, l.alg] for l in root.leaves()])
    return float(2 ** r.mean()), float(2 ** np.quantile(r, 0.9)), float(2 ** r.max())


def select(root, x):
    node = root
    while node.split is not None:
        f, t, left, right, _ = node.split
        node = left if x[f] <= t else right
    return node.alg


def json_tree(root, alg_names, leaf, names=CSEL_NAME):
    def obj(node):
        out = {}
        cur = node
        while cur.split is not None:
            f, t, left, right, _ = cur.split
            if f == "pof2":
                cond = "!pof2"          # pof2 is 0/1, so the split's left side (<= 0) is "not pof2"
            else:
                cond = "%s(%d)" % (names[f], int(t))
            if cond in out:             # cannot be reached again on this chain
                cur = right
                continue
            val = obj(left)
            # the previous sibling, a lower threshold of the same feature with the same value, is
            # redundant: whatever matches it matches this one too
            if out and f != "pof2":
                last = next(reversed(out))
                if last.startswith(names[f] + "(") and out[last] == val:
                    del out[last]
            out[cond] = val
            cur = right
        lf = leaf(alg_names[cur.alg])
        val = lf if isinstance(lf, str) else {lf[0]: lf[1]}
        if not out:
            return val
        out["any"] = val
        return out
    return obj(root)


def set_masks(trees, coll):
    out = {}
    pre = coll + "-"
    for name in trees:
        if not name.startswith(pre):
            continue
        rest = name[len(pre):]
        gpu = rest.endswith("-gpu")
        h = rest[:-len("-gpu")] if gpu else rest
        if h and all(c in "0123456789abcdef" for c in h) and (h == "0" or h[0] != "0"):
            out[(int(h, 16), gpu)] = name
    return out


def auto_lookup(trees, coll, m, v, bits):
    local = sum(1 << k for k, b in enumerate(bits) if b.endswith("_local"))
    gpu_bit = 1 << bits.index("gpu_coll") if "gpu_coll" in bits else 0
    sets = set_masks(trees, coll)

    def order(c):
        mask, gpu = c
        vm = gpu_bit if gpu else 0
        return (-bin(vm).count("1"), -bin(mask).count("1"), -vm, -mask)
    stages = [[c for c in sets if not c[1] and c[0] & local and c[0] & ~m == 0],
              [c for c in sets if not c[0] & local and c[0] & ~m == 0 and (gpu_bit if c[1] else 0) & ~v == 0]]
    for cands in stages:
        if cands:
            return sets[min(cands, key=order)]
    raise ValueError("%s: no set matches" % coll)


def file_choice(trees, coll, x, bits):
    if coll + "-auto" in trees:
        return json_choice(trees[coll + "-auto"], x, trees, bits)
    return json_choice("dispatch", x, trees, bits, coll=coll)


def json_choice(obj, x, trees=None, bits=None, coll=None):
    m = None
    feature = {"comm_size": "p", "msg_size": "m", "avg_msg_size": "m", "num_nodes": "N", "ppn": "ppn"}
    while True:
        if isinstance(obj, str) and obj.startswith("dispatch="):
            prefix, mask = obj[len("dispatch="):].rstrip(")").split("(")
            mask = int(mask, 0)
            m = sum(1 << k for k, b in enumerate(bits) if mask >> k & 1 and x["cond"].get(b, False))
            subs = [s for s in range(m + 1) if s & ~m == 0 and "%s-%x" % (prefix, s) in trees]
            obj = trees["%s-%x" % (prefix, max(subs, key=lambda s: (bin(s).count("1"), -s)))]
            continue
        if isinstance(obj, str) and coll is not None and (obj == "dispatch" or obj.startswith("dispatch(")):
            coll_bits = sum(1 << k for k, b in enumerate(bits) if b.endswith("_coll"))
            if m is None:
                # MPICH tests only the restrictions in the masks of the collective's sets
                aggregate = 0
                for mask, gpu in set_masks(trees, coll):
                    aggregate |= mask
                m = sum(1 << k for k, b in enumerate(bits) if x["cond"].get(b, False)) & aggregate
                if m & coll_bits:       # a _coll and a _local restriction exclude each other
                    m &= ~sum(1 << k for k, b in enumerate(bits) if b.endswith("_local"))
                v = 0
            if obj != "dispatch":
                drop = int(obj[len("dispatch("):-1], 16)
                v |= m & drop & coll_bits
                m &= ~drop
            obj = trees[auto_lookup(trees, coll, m, v, bits)]
            continue
        if isinstance(obj, str):
            if not obj.startswith("call="):
                raise ValueError("leaf %r" % obj)
            obj = trees[obj[len("call="):]]
            continue
        for key, sub in obj.items():
            if key.startswith("algorithm="):
                return key[len("algorithm="):]
            if key == "any":
                ok = True
            elif key in ("pof2", "!pof2"):
                ok = (x["pof2"] > 0.5) == (key == "pof2")
            elif "(" not in key:
                # a restrictive condition; an old-style "!c" restriction is a condition of its own
                ok = x["cond"][key] if key in x["cond"] else x["cond"][key.lstrip("!")] != key.startswith("!")
            else:
                name, t = key.rstrip(")").split("(")
                ok = x[feature[name]] <= int(t)
            if ok:
                obj = sub
                break
        else:
            raise ValueError("no sibling matched (an object must end with \"any\")")
