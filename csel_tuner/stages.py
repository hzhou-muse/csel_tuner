from .kinds import LAUNCH, is_device


class Stages:
    def __init__(self, catalog, exclude=()):
        self.cat, self.exclude = catalog, set(exclude)
        self.memo = {}

    def algorithms(self, coll, launch):
        try:
            algs = self.cat.algorithms(coll)
        except KeyError:
            return []
        off = {c for c, v in LAUNCH.get(launch, {}).items() if v == 0}
        return [x for x in algs if x.name not in self.exclude and not off & set(x.restrictions)]

    @staticmethod
    def deps(alg, launch):
        out = []
        for i in alg.inner:
            coll = i.section.rsplit("-", 1)[0]
            kinds = ["host"] if i.cond.get("gpu_local") == 0 else [launch]
            if is_device(launch) and "host" not in kinds:
                kinds.append("host")
            for d in [(coll, k) for k in kinds]:
                if d not in out:
                    out.append(d)
        return out

    def alg_stage(self, coll, launch, alg, stack=frozenset()):
        if not alg.inner:
            return 1
        inner = stack | {(coll, launch)}
        return 1 + max(self.tree_stage(c, l, inner) for c, l in self.deps(alg, launch))

    def tree_stage(self, coll, launch, stack=frozenset()):
        key = (coll, launch, stack)
        if key not in self.memo:
            best = 0
            for x in self.algorithms(coll, launch):
                if any(d in stack for d in self.deps(x, launch)):
                    continue
                best = max(best, self.alg_stage(coll, launch, x, stack))
            self.memo[key] = best
        return self.memo[key]

    def unit_stages(self, coll, launch):
        return [(self.alg_stage(coll, launch, x), x, self.deps(x, launch))
                for x in self.algorithms(coll, launch)]
