"""A collmodel invocation over several units: one after another, one server per launch kind.

    coll_campaign(a).run()          # a: collmodel's parsed arguments (a.units)
    plan(a)                         # --plan: the units' algorithms by stage, no run

coll_campaign: the units (launch kind, collective, in place, counts), launch kinds outermost; a
journal per unit (unit_slug) in the --log directory; a unit whose journal is done is skipped on
--resume; the job clock (--deadline, SIGTERM) stops the campaign in a unit, which --resume continues.
"""
import copy
import os
import signal
import sys
import time

from .coll_algo import catalog
from .kinds import RECIPES, is_device, is_rooted, is_v
from .layouts import axis_values, size_grid
from .run_unit import Terminated, coll_unit, growth_layouts, growth_sizes
from .stages import Stages
from .variant import default_tags, tag_str


class coll_campaign:
    """One collmodel invocation: its units one after another (a coll_unit each), one server per
    launch kind, the job clock and SIGTERM over all of them."""

    def __init__(self, a):
        self.a = a
        self.left = list(a.units)       # the units not finished
        self.shared, self.kind = None, None

    def run(self):
        a = self.a
        t_job = time.time()
        signal.signal(signal.SIGTERM, on_sigterm)
        many = len(a.units) > 1
        if many and a.log:
            os.makedirs(a.log, exist_ok=True)
        try:
            for unit in a.units:
                if self.run_one(unit, many, t_job) in ("terminated", "deadline"):
                    break                   # the unit is unfinished: --resume continues it
        except Terminated:
            print("SIGTERM between units", file=sys.stderr)
        finally:
            if self.shared and self.shared.get("srv"):
                # after SIGTERM there is little time, but a clean quit still lets MPI remove its shared memory
                self.shared["srv"].close(wait=5 if self.left else 30)
        if self.left and many:
            print("units left for --resume (the first one unfinished if this job stopped in it): "
                  + "; ".join(tag_str(default_tags(op, launch, inplace, counts))
                              for launch, op, inplace, counts in self.left), file=sys.stderr)

    def run_one(self, unit, many, t_job):
        """One unit: its settings (a copy of the campaign's), its journal, the launch kind's server;
        the unit's stop reason (None: done in an earlier job)."""
        a = self.a
        launch, op, inplace, counts = unit
        tags = default_tags(op, launch, inplace, counts)
        ua = copy.copy(a)
        ua.op, ua.inplace, ua.counts, ua.launch = op, inplace, counts, launch
        if many:
            ua.log = os.path.join(a.log, unit_slug(tags) + ".log") if a.log else None
            if a.resume and ua.log and journal_done(ua.log):
                print(f"unit {tag_str(tags)}: done in an earlier job ({ua.log})", file=sys.stderr)
                self.left.remove(unit)
                return None
            ua.resume = bool(a.resume and ua.log and os.path.exists(ua.log))
            print(f"unit {tag_str(tags)}", file=sys.stderr)
        if launch != self.kind and not a.replay:
            # one server per launch kind: the launch's environment for --site (launch/config.sh)
            if self.shared and self.shared.get("srv"):
                self.shared["srv"].close(wait=30)
            self.kind, self.shared = launch, {}
            os.environ["LAUNCH"] = launch
            os.environ["MEM"] = "device" if is_device(launch) else "host"
        stop = coll_unit(ua, tags, t_job, self.shared).run()
        if stop not in ("terminated", "deadline"):
            self.left.remove(unit)
        return stop


def on_sigterm(signum, frame):
    # a batch system may signal every process of the job, and some send it
    # more than once: only the first one counts, so the model can be written
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    raise Terminated()


def plan(a):
    """--plan: the units, their algorithms by stage and what each depends on."""
    st = Stages(catalog.load(a.catalog), [x for x in a.exclude_algs.split(",") if x])
    top = 0
    for launch, op, inplace, counts in a.units:
        rows = st.unit_stages(op, launch)
        if not rows:
            print(f"unit {tag_str(default_tags(op, launch, inplace, counts))}: no algorithms in {a.catalog}")
            continue
        print(f"unit {tag_str(default_tags(op, launch, inplace, counts))}: tree complete at stage "
              f"{st.tree_stage(op, launch)}")
        for k in sorted({s for s, _, _ in rows}):
            names = []
            for s, x, deps in rows:
                if s != k:
                    continue
                need = ", ".join(f"{c} {l} (stage {st.tree_stage(c, l, frozenset({(op, launch)}))})"
                                 for c, l in deps)
                names.append(x.name + (f" [needs {need}]" if need else ""))
            print(f"  stage {k}: " + ", ".join(names))
            top = max(top, k)
    print(f"stages 1..{top}: a stage-k algorithm is measured with --max-stage k and an --inner-selection "
          "file of the trees it needs, built (colltree) from the units' stages below k")
    if a.growth_anchors:
        if a.nodes and a.ppn:
            allowed = [(n, q) for n in axis_values(a.nodes) for q in axis_values(a.ppn) if n * q > 1]
            lays, ns, qs = growth_layouts(a, allowed)
            sizes = growth_sizes(a, size_grid(a.max_m))
            print(f"growth anchors per unit: {len(lays)} layouts (N {','.join(map(str, ns))} x ppn "
                  f"{','.join(map(str, qs))}) x sizes {','.join(map(str, sizes))} (for operations with p blocks "
                  "per buffer the grid, and so the bandwidth band, is smaller), each algorithm where it may run")
        else:
            print("growth anchors: give --nodes and --ppn to list their points")


def parse_colls(text, counts="uniform"):
    """--colls -> [(coll, inplace, counts)]."""
    inplace_colls = RECIPES["inplace"][0]
    out = []
    for item in filter(None, text.split(",")):
        coll, _, spec = item.partition(":")
        if spec == "all":
            out += [(coll, ip, counts) for ip in ((False, True) if coll in inplace_colls else (False,))]
            continue
        ip, cnt = False, counts
        for kv in filter(None, spec.split("+")):
            k, eq, v = kv.partition("=")
            if k == "inplace" and v in ("0", "1"):
                ip = v == "1"
                if ip and is_rooted(coll):
                    raise ValueError(f"{item}: {coll} is rooted (MPI_IN_PLACE at the root only): no in-place "
                                     "variant")
                if ip and coll not in inplace_colls:
                    raise ValueError(f"{item}: {coll} takes no MPI_IN_PLACE")
            elif k == "counts" and v in ("uniform", "linear", "onebig"):
                if not is_v(coll):
                    raise ValueError(f"{item}: counts= is for the v-operations")
                cnt = v
            else:
                raise ValueError(f"{item}: {kv} is not inplace=0|1 or counts=uniform|linear|onebig")
        out.append((coll, ip, cnt))
    if len(set(out)) < len(out):
        raise ValueError("a unit given twice")
    return out


def unit_slug(tags):
    return tag_str(tags).replace(" ", "_")


def journal_done(path):
    """Whether a unit's journal ends with its "done" record (the unit's model was written)."""
    if not os.path.exists(path):
        return False
    with open(path) as f:
        for line in f:
            if line.startswith('{"time"') and '"done": true' in line:
                return True
    return False
