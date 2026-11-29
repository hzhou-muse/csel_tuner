"""One run unit: one operation (create, extend, growth anchors) on one collective under one variant,
over one or more jobs, from a journal, to the model file.

    u = coll_unit(a, tags, t_job, shared)       # a: collmodel's settings; shared: the launch kind's server
    stop = u.run()                              # measure, then append the unit's block to --out

coll_unit: the run of one unit (docs/design.md, section 12)
    - journal: every request and reply, one record per job; --resume replays it
    - transport: the server (live) or the recorded data (replay); measure() and probe() answer from
      the journal first
    - algorithms: each name bound to the coll_algo this run measures (bind_algos)
    - strategy: create (precheck, restriction sets, a builder per set), extend (Extender: algorithms
      or layouts added to a model, drift anchors) and growth anchors (GrowthGuard)
    - record: a unit_record into the variant's runs; the variant appended to --out when it ends
unit_record: what a finished run records: settings, mode, stop, complete, cost, jobs, details
"""
import json
import math
import os
import shlex
import sys
import time
from collections import deque

import numpy as np

from . import model_file
from .algo_params import load_maps, model_maps
from .coll_algo import GENERAL, catalog, catalog_entry, coll_algo, file_hash
from .coll_algo import tree_text as inner_text_of
from .kinds import classify, is_device, is_rooted
from .layouts import axis_values, size_grid
from .multi import Builder2, MultiSampler, known_sampler
from .restrict import fixed_point, mem_known, plan_sets, precheck, set_name
from .server import ServerError
from .single import Builder, initial_layouts
from .stages import Stages
from .variant import find, select_variant, tag_str

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

VERSION = "collmodel 0.5"


class _AlgCvars(dict):
    """op -> its algorithm CVAR, MPIR_CVAR_<OP>_INTRA_ALGORITHM, for any op."""
    def __missing__(self, op):
        return "MPIR_CVAR_%s_INTRA_ALGORITHM" % op.upper()


OPS = _AlgCvars()
# the server's operations and their properties come from its info record ("colls"); a server
# without it knows these, with their element sizes (MPI_INT for the reductions)


OLD_OPS = {"bcast": 1, "allreduce": 4, "reduce": 4, "ireduce": 4, "iallreduce": 4}
# settings that change which requests the builder makes: a resumed job must keep them


SAME_ON_RESUME = ["mode", "op", "algs", "seed", "batches", "sync", "prune", "nodes", "ppn_max", "max_m", "counts", "inplace",
                  "compositional", "probe_m", "base", "inner", "layouts", "anchors", "mem", "exclude_algs",
                  "growth", "grid_nodes", "max_stage", "param_maps"]


RESUME_DEFAULTS = {"mem": "host", "exclude_algs": "", "counts": "uniform", "inplace": False, "grid_nodes": None,
                   "max_stage": None, "param_maps": {}}       # for journals written before the setting existed


class Terminated(Exception):
    pass


class coll_unit:
    """The run of one unit: one operation on one variant, over one or more jobs (this one and the
    journal's earlier ones)."""

    def __init__(self, a, tags, t_job, shared=None):
        """a: collmodel's settings for this unit (op, launch, inplace, counts set); t_job: when the
        job started (--deadline); shared: {"srv": the launch kind's server} (live; None in replay)."""
        self.a, self.tags, self.t_job, self.shared = a, tags, t_job, shared
        self.t_start = time.time()
        self.base = self.model = self.srv = None
        self.built, self.sets, self.growth = [], [], None   # create: [(mask, layouts, names, builder)]
        self.stop = "terminated"
        self.state = {"layout": self.t_start, "slowest": 0.0}

    def run(self):
        """Measure the unit, then append the variant to --out; the stop reason."""
        try:
            self.open()
            rec = self.extend() if self.base is not None else self.create()
        except Terminated:
            sys.exit("terminated before the builder started; the journal keeps what was measured")
        finally:
            if self.srv and self.shared is None:     # replay; a live server belongs to its launch kind
                self.srv.close(wait=30 if self.stop != "terminated" else 5)
        return self.finish(rec)

    # ---- the job ---------------------------------------------------------------

    def open(self):
        """The base model (--model), the journal (--resume: checked against this job's settings), the
        transport, this job in the journal and the variant, and measure/probe through the journal."""
        a = self.a
        if a.model:
            mf = load_model(a.model)
            self.base = find(mf, self.tags)
            if self.base is None:
                sys.exit(f"--model {a.model}: no unit {tag_str(self.tags)} (its units: "
                         + "; ".join(tag_str(u.tags) for u in mf) + ")")
        a.maps = param_maps(a, self.base)
        a.inner_text = open(a.inner_selection).read() if a.inner_selection else None
        self.inner_hash = file_hash(inner_text_of(a.inner_text)) if a.inner_text else None
        self.journal = journal = Journal(a.log, a.resume)
        t = replay(a) if a.replay else live(a, self.shared)
        send, self.make_req, probe, self.layouts, sizes, self.nodes, ppn_max, max_m, meta, self.srv = t
        for pm in a.maps.values():
            w = pm.check(a.cvar_values, is_device(a.launch))
            if w:
                print("warning: " + w, file=sys.stderr)
        # the unit's budget in node-hours (--budget-h is wall hours; none: until the builder stops)
        a.budget = a.budget_node_h if a.budget_node_h is not None else \
            a.budget_h * self.nodes if a.budget_h is not None else math.inf
        self.job = job = self.settings(ppn_max, max_m, meta)
        if journal.jobs:
            first = journal.jobs[0]
            err, dropped = resume_check(journal.jobs, job)
            if err:
                sys.exit("--resume: " + err)
            # an earlier job measured more algorithms: the requests come in another order
            if dropped:
                journal.salvage = job["salvage"] = True
                n_out = sum(len(q) for k, q in journal.cache.items() if req_alg(json.loads(k), a.op) in dropped)
                print(f"--resume: fewer algorithms than an earlier job (dropped: {','.join(sorted(dropped))}); "
                      f"every request the journal answers is taken from it, in any order; {n_out} replies of "
                      "dropped algorithms are left out", file=sys.stderr)
            if first.get("hosts") != job.get("hosts"):
                print("note: this job runs on other nodes than the first one", file=sys.stderr)
        journal.write({"job": job})
        journal.flush()
        self.model = m = self.base if self.base is not None else \
            select_variant(self.tags, self.layouts, {"N": [1, self.nodes], "ppn": [1, ppn_max],
                                                     "m": [int(sizes[0]), int(sizes[-1])]}, catalog_algs(a)[1])
        a.grid = m.sizes or [int(x) for x in sizes]
        if self.base is not None:
            if a.grid != [int(x) for x in sizes][:len(a.grid)]:
                sys.exit(f"--model {a.model}: its size grid is not this allocation's (a collective with p "
                         "blocks per buffer has a grid per allocation: give every job of the model the same "
                         "--grid-nodes)")
            if ppn_max != max(q for _, q in m.layouts) or not set(m.layouts) <= set(self.layouts):
                sys.exit(f"--model {a.model}: its layouts are not all in this allocation's (add to a model "
                         "on an allocation with its ranks per node and at least its nodes)")
        self.model_of = bind_algos(a, m)
        # this run's jobs in the variant (their facts; the settings go into the run's record): the
        # journal's earlier ones, then this one
        a._jobs_before = len(m.jobs)
        for j in journal.jobs:
            m.add_job(job_facts(dict(j, inner_selection=self.inner_hash)))
        self.this_job = m.add_job(job_facts(dict(job, end=None, inner_selection=self.inner_hash, **{
            k: meta.get(k) for k in ("library", "launch", "topology_warnings", "replay") if k in meta})))
        self.measure = make_measure(journal, send, self.make_req, self.on_reply)
        self.probe = make_probe(journal, probe, self.make_req, a.probe_m, self.on_reply)

    def settings(self, ppn_max, max_m, meta):
        """This job's record in the journal: its start and hosts, and the settings a resume keeps."""
        a = self.a
        return {"start": round(self.t_start, 3), "mode": "replay" if a.replay else "live", "op": a.op,
                "algs": a.algs, "seed": a.seed, "batches": a.batches, "sync": a.sync, "prune": a.prune,
                "nodes": self.nodes, "ppn_max": ppn_max, "max_m": max_m, "hosts": meta.get("hosts"),
                "tool": VERSION, "compositional": a.compositional, "exclude_algs": a.exclude_algs,
                "probe_m": a.probe_m,
                "base": model_file.sha256_of(a.model)[:16] if a.model else None, "inner": self.inner_hash,
                "layouts": a.layouts, "anchors": a.anchors if a.model else None, "mem": a.launch,
                "counts": a.counts, "inplace": a.inplace, "tags": self.tags, "growth": growth_spec(a),
                "grid_nodes": a.grid_nodes, "max_stage": a.max_stage,
                "param_maps": {alg: pm.hash for alg, pm in sorted(a.maps.items())}}

    def on_reply(self, req, rep, j):
        """A reply (from the journal: j its job there, else this job's) into the model of its algorithm."""
        jid = self.this_job if j is None else self.a._jobs_before + j
        alg = req_alg(req, self.a.op)
        n, q = req["p"] // req["ppn"], req["ppn"]
        if req.get("probe"):
            self.model_of(alg).data.add_precheck(jid, n, q, rep["status"] == "ok", rep.get("msg", ""))
        elif rep.get("status") == "ok":
            self.model_of(alg).data.add_meas(jid, n, q, req["m"], rep["t_us"], rep["wall_us"],
                                             anchor=req.get("tag") == "anchor", growth=req.get("tag") == "growth")

    def clock(self):
        """Run seconds for the budget: live, the real elapsed time of all jobs (journal.clock); replay,
        the recorded wall time of every measurement."""
        return self.measure.wall_us * 1e-6 if self.a.replay else self.journal.clock(self.t_start)

    def cost(self):
        """Node-hours billed."""
        if self.a.replay:
            return self.measure.wall_us * 1e-6 * self.nodes / 3600
        return self.journal.billed(self.t_start) * self.nodes / 3600

    def on_layout(self, *_):
        now = time.time()
        self.state["slowest"] = max(self.state["slowest"], now - self.state["layout"])
        self.state["layout"] = now

    def stop_check(self):
        """"deadline" when the slowest layout so far might not finish before --deadline, else None."""
        if self.a.deadline and self.t_job + self.a.deadline - time.time() < 1.5 * self.state["slowest"] + 10:
            return "deadline"
        return None

    # ---- strategies ----------------------------------------------------------------

    def extend(self):
        """Add to the base model (extend()), then the growth anchors; the record."""
        a, m = self.a, self.model
        run = extend(a, m, self.measure, self.probe, self.inner_hash, self.clock, self.nodes, self.layouts,
                     self.on_layout, self.stop_check, self.cost)
        details = {k: v for k, v in run.items() if k not in ("mode", "stop", "node_h", "n_measurements")}
        rec = unit_record("add", run["stop"], True, run["node_h"], run["n_measurements"], details)
        if a.growth_anchors:
            if rec.stop in ("terminated", "deadline"):
                growth = {"stop": "not started: " + rec.stop}
            else:
                growth = growth_anchors(a, m, self.measure, self.inner_hash, self.stop_check, self.on_layout,
                                        self.cost, allocation=self.layouts, probe=self.probe)
                if growth["stop"] != "done":
                    rec.stop = growth["stop"]
            rec.details["growth_anchors"] = growth
            rec.complete = growth["stop"] == "done"
            rec.n_measurements += growth.get("measured", 0)
        self.stop = rec.stop
        return rec

    def create(self):
        """Precheck and restriction sets (--catalog), a builder per set (v2 for several algorithms, v1
        for one), each later set keeping its share of the budget; then the growth anchors; the record."""
        a, m = self.a, self.model
        if a.catalog:
            sets = restriction_sets(a, m, catalog_algs(a)[0], self.probe)
        else:
            sets = [(0, self.layouts, a.algs)]
            for x in a.algs:
                self.model_of(x)
        # a set where no algorithm can run (e.g. only in-place ones, which the requests never are)
        for mask, lays, names in sets:
            if not names:
                print(f"set {set_name(a.op, mask)}: no algorithm runs there; skipped", file=sys.stderr)
        sets = [x for x in sets if x[2]]
        share = [len(x[1]) / sum(len(y[1]) for y in sets) * a.budget if math.isfinite(a.budget) else 0.0
                 for x in sets]
        built = self.built
        for i, (mask, lays, names) in enumerate(sets):
            kw = dict(n_max=max(n for n, _ in lays), ppn_max=max(q for _, q in lays), seed=a.seed, clock=self.clock)
            meas = self.measure if i == 0 else reusing(self.measure, self.make_req)
            if len(names) > 1:
                b = Builder2(meas, names, lays, a.grid, tau_gm=a.tau_gm, tau_p95=a.tau_p95,
                             prune=a.prune or None, **kw)
            else:
                b = Builder(lambda n, ppn, ms, alg=names[0]: meas(n, ppn, alg, ms), lays, a.grid,
                            tau_med=a.tau_med, tau_p90=a.tau_p90, **kw)
            built.append((mask, lays, names, b))
            b.on_layout, b.stop_check = self.on_layout, self.stop_check
            self.stop = "running"
            try:
                b.run(budget_node_h=a.budget - sum(share[i + 1:]), nodes_billed=self.nodes)
            except Terminated:
                b.stop = "terminated"
                drop_unfinished(b)
                print("SIGTERM: writing the model from the finished layouts", file=sys.stderr)
                break
            if b.stop == "deadline" and i < len(sets) - 1:
                print(f"stop: {b.stop} in set {set_name(a.op, mask)}; later sets not built", file=sys.stderr)
                break
        growth = None
        last = built[-1][3].stop if built else "terminated"
        if a.growth_anchors:
            if len(built) < len(sets) or last in ("terminated", "deadline"):
                growth = {"stop": "not started: " + last}
            else:
                growth = growth_anchors(a, m, self.measure, None, self.stop_check, self.on_layout, self.cost)
        self.stop = last
        if not built or not built[0][3].samplers:
            sys.exit(f"stop: {last} before the first layout was measured; no model written")
        store_curves(m, built, self.model_of, a.grid)
        complete = len(built) == len(sets) and all(x[3].stop not in ("terminated", "deadline") for x in built) \
            and (growth is None or growth["stop"] == "done")
        details = {"algs": sorted({x for _, _, names, _ in built for x in names}),
                   "sets": [{"mask": mask, "name": set_name(a.op, mask), "algs": names, "stop": b.stop,
                             "n_layouts": len(b.samplers), "n_measurements": b.n_meas,
                             **builder_meta(a, names, b)} for mask, _, names, b in built]}
        rec = unit_record("create", last, complete, round(self.cost(), 4), sum(x[3].n_meas for x in built), details)
        for mask, _, _, x in built:
            print(f"  set {set_name(a.op, mask)}: {len(x.samplers)} layouts, {x.n_meas} measurements, "
                  f"stop: {x.stop}")
        if growth is not None:
            rec.details["growth_anchors"] = growth
            rec.n_measurements += growth.get("measured", 0)
            if growth["stop"] in ("terminated", "deadline"):
                rec.stop = growth["stop"]
        self.stop = rec.stop
        return rec

    # ---- the end -------------------------------------------------------------------

    def finish(self, rec):
        """The record into the variant's runs, the variant appended to --out, the journal's done
        marker if the run is complete; the stop reason."""
        a, m, journal = self.a, self.model, self.journal
        if journal.salvage and not a.replay:
            print(f"salvage: the earlier jobs took {journal.earlier_seconds() * self.nodes / 3600:.3f} node-h, "
                  f"{journal.reused * self.nodes / 3600:.3f} of it billed for the {journal.n_cached} replies reused",
                  file=sys.stderr)
        m.jobs[-1]["end"] = round(time.time(), 3)
        rec.settings = {k: v for k, v in self.job.items() if k not in JOB_FACTS}
        rec.jobs = list(range(a._jobs_before, len(m.jobs)))
        m.runs.append(rec.to_dict())
        m.refit()           # the builders' curves steered the sampling; the file's are refit(data)
        try:
            write_unit(a.out, m, a.model)
        except Exception as e:
            sys.exit(f"no model written ({type(e).__name__}: {e}); the journal {a.log} keeps the measurements for "
                     "--resume")
        print(f"{a.out}: {len(m.measured_layouts())} layouts, {rec.n_measurements} measurements in this run "
              f"({journal.n_cached} from the journal), {self.cost():.3f} node-h, stop: {rec.stop}"
              + ("" if rec.complete else " (incomplete)"))
        if rec.complete:
            journal.write({"done": True})
            journal.flush()
        return rec.stop


class unit_record:
    """What a finished run of a unit records (an entry of the variant's runs): its mode (create,
    add), the settings it ran with, why it stopped, whether it is complete, its cost, the variant's
    jobs it ran in, and the details of its mode (sets, anchors, layouts, growth anchors)."""

    def __init__(self, mode, stop, complete=True, node_h=None, n_measurements=0, details=None):
        self.mode, self.stop, self.complete = mode, stop, complete
        self.node_h, self.n_measurements = node_h, n_measurements
        self.details = dict(details or {})
        self.settings, self.jobs = {}, []

    def to_dict(self):
        return dict({"mode": self.mode}, **self.details, complete=self.complete, stop=self.stop, node_h=self.node_h,
                    n_measurements=self.n_measurements, jobs=self.jobs, settings=self.settings)


# what a job record keeps in the variant (the facts of the execution); its other fields are the
# run's settings (unit_record.settings), kept whole in the journal
JOB_FACTS = ("start", "end", "hosts", "library", "launch", "topology_warnings", "replay", "tool", "mode",
             "inner_selection", "salvage", "imported_from")


def job_facts(job):
    return {k: v for k, v in job.items() if k in JOB_FACTS}




# ---- journal ---------------------------------------------------------------------

def req_key(req):
    return json.dumps({k: v for k, v in req.items() if k != "tag"}, sort_keys=True)


def req_alg(req, op):
    """The algorithm a request forces: replay names it, live sets the algorithm CVAR."""
    alg = req.get("alg") or req.get("cvar." + OPS[op], "auto")
    # buffer_swap has no CVAR value: its requests set the CVAR to auto and the launch's tuning file
    # (--inner-selection) selects it on device buffers
    return "buffer_swap" if alg == "auto" and "cvar." + OPS[op] in req else alg


class Journal:
    """The run's measurement log, for --resume. JSON lines:
        {"time": t, "job": {...}}                  one per job: start, settings, allocation
        {"time": t, "req": {...}, "rep": {...}}    one per measurement reply
    Replies are flushed after each batch. Reading back stops at a line cut by
    a kill, and the file is truncated there before new records are added.

    A resumed job replays in order: the first request the journal does not
    answer starts live measuring for good. With salvage set (this job measures
    fewer algorithms than an earlier one, so its requests come in another
    order), every request the journal answers is taken from it, in any order,
    and a reply costs its job's seconds per reply."""

    def __init__(self, path, resume):
        self.path, self.cache, self.jobs, self.n_cached = path, {}, [], 0
        self.replayed = 0.0     # run seconds (all jobs) at the latest reply taken from the journal
        self.live = False       # a request missed the journal: measuring live from here on
        self.last_job = None    # index into self.jobs of the reply take() returned last
        self.salvage = False
        self.reused = 0.0       # salvage: seconds billed for the replies taken from the journal
        self.n_replies = []     # replies journaled by each job
        if resume:
            if not path or not os.path.exists(path):
                sys.exit(f"--resume: no journal {path} (give the --log of the earlier job)")
            good = 0
            with open(path, "rb") as f:
                for line in f:
                    try:
                        r = json.loads(line)
                    except ValueError:
                        break
                    good += len(line)
                    if "job" in r:
                        self.jobs.append(dict(r["job"], end=r["time"]))
                        self.n_replies.append(0)
                    elif "req" in r and self.jobs:
                        j = self.jobs[-1]
                        j["end"] = r["time"]
                        self.n_replies[-1] += 1
                        # run seconds when this reply came: earlier jobs whole, this one so far
                        at = sum(x["end"] - x["start"] for x in self.jobs[:-1]) + r["time"] - j["start"]
                        self.cache.setdefault(req_key(r["req"]), deque()).append((at, r["rep"], len(self.jobs) - 1))
            with open(path, "rb+") as f:
                f.truncate(good)
            if not self.jobs:
                sys.exit(f"--resume: {path} has no job record")
        self.f = open(path, "a" if resume else "w") if path else None

    def take(self, req):
        q = None if self.live and not self.salvage else self.cache.get(req_key(req))
        if q:
            self.n_cached += 1
            at, rep, self.last_job = q.popleft()
            self.replayed = max(self.replayed, at)
            j = self.jobs[self.last_job]
            self.reused += (j["end"] - j["start"]) / self.n_replies[self.last_job]
            return rep
        self.live = True
        return None

    def write(self, rec):
        if self.f:
            self.f.write(json.dumps(dict(time=round(time.time(), 3), **rec)) + "\n")

    def flush(self):
        if self.f:
            self.f.flush()

    def earlier_seconds(self):
        return sum(j["end"] - j["start"] for j in self.jobs)

    def clock(self, t_start):
        """Run seconds for the budget: while replaying the journal, the time at
        which the original run had reached the same point (so a resumed run
        stops where an uninterrupted one would); once live, every earlier job
        plus this one so far. Salvage: the replies taken plus this job so far."""
        if self.salvage:
            return self.reused + time.time() - t_start
        if not self.live:
            return self.replayed
        return self.earlier_seconds() + time.time() - t_start

    def billed(self, t_start):
        """Run seconds the model is charged for: every job, or with salvage the
        replies taken from earlier jobs plus this job."""
        return (self.reused if self.salvage else self.earlier_seconds()) + time.time() - t_start


def resume_check(jobs, job):
    """(error or None, algorithms dropped): a resumed job keeps the first job's
    SAME_ON_RESUME settings, except that it may measure fewer algorithms than
    every earlier job (a shorter explicit --algs list, a longer --exclude-algs)."""
    first = jobs[0]
    diff = [k for k in SAME_ON_RESUME if k not in ("algs", "exclude_algs")
            and first.get(k, RESUME_DEFAULTS.get(k)) != job.get(k, RESUME_DEFAULTS.get(k))]
    if diff:
        return "the journal's run differs in " + ", ".join(f"{k} ({first.get(k)} -> {job.get(k)})" for k in diff), set()
    algs, skip = job["algs"], {x for x in job["exclude_algs"].split(",") if x}
    dropped = set()
    for e in jobs:
        e_skip = {x for x in e.get("exclude_algs", "").split(",") if x}
        if e["algs"] != algs:
            if "all" in e["algs"] or "all" in algs:
                return f"--algs differs ({','.join(e['algs'])} -> {','.join(algs)}); from or to 'all' it cannot be " \
                       "resumed (to leave algorithms out of 'all', add them to --exclude-algs)", set()
            if not set(algs) <= set(e["algs"]):
                return f"--algs adds {','.join(sorted(set(algs) - set(e['algs'])))}: a resume may only leave " \
                       "algorithms out", set()
            dropped |= set(e["algs"]) - set(algs)
        if not e_skip <= skip:
            return f"--exclude-algs no longer excludes {','.join(sorted(e_skip - skip))}: a resume may only " \
                   "exclude more", set()
        dropped |= {x for x in skip - e_skip if "all" in algs or x in algs}
    return None, dropped


# ---- transport -------------------------------------------------------------------

def live(a, shared=None):
    """(send, make_req, probe, layouts, sizes, nodes, ppn_max, max_m, meta, server). shared: {"srv": the
    server of this launch kind, started by the launch kind's first unit, reused by the others}."""
    from csel_tuner.server import Server, Timeout
    # a forced algorithm whose restriction fails must fail, not run the default
    env = {"MPIR_CVAR_COLLECTIVE_FALLBACK": "error"}
    if a.inner_selection:
        env["MPIR_CVAR_COLL_SELECTION_JSON_FILE"] = os.path.abspath(a.inner_selection)
    env.update(kv.split("=", 1) for kv in a.env)
    several = len(a.algs) > 1 or bool(a.catalog) or bool(a.model)
    if a.switch != "request" and not several:
        env[OPS[a.op]] = a.algs[0]  # the launch's algorithm
    mem = "device" if is_device(a.launch) else "host"
    srv = (shared or {}).get("srv")
    if srv is None:
        srv = Server(launcher=shlex.split(a.launcher), env=env, max_m=a.max_m, timeout=a.timeout,
                     warmup=(), server=a.server, args=["--mem", mem] if mem != "host" else [])
        if shared is not None:
            shared["srv"] = srv
    info = srv.world
    a.cvar_values = info.get("cvar_values")     # the algorithms' leaf parameters (alg_info)
    if info.get("mem", "host") != mem:
        srv.close()
        sys.exit(f"launch {a.launch}: the server reports {info.get('mem', 'host')} buffers, not {mem}")
    by_request = a.switch == "request" or several or (a.switch == "auto" and info.get("cvar_switch") == 1)
    if by_request and info.get("cvar_switch") != 1:
        srv.close()
        sys.exit("per-request algorithms (--switch request or --algs): the server reports no runtime CVAR "
                 "switch (MPISRV_CVAR_SWITCH)")
    sel = lambda alg: {"cvar." + OPS[a.op]: "auto" if alg == "buffer_swap" else alg} if by_request else {}
    nodes, ppn_max = info["nodes"], info["min_ppn"]
    colls = info.get("colls") or {op: {"layout": "comm", "elem": e} for op, e in OLD_OPS.items()}
    coll = colls.get(a.op)
    if coll is None or coll.get("layout") != "comm":
        srv.close()
        sys.exit(f"--op {a.op}: not a collective of this server ({', '.join(sorted(colls))})")
    if a.counts != "uniform" and not coll.get("vcounts"):
        srv.close()
        sys.exit(f"--counts {a.counts}: {a.op} is not a v-operation")
    layouts = [(n, p) for n in axis_values(nodes) for p in axis_values(ppn_max) if n * p > 1]
    elem = coll["elem"]
    # m is the per-member block; with p blocks per buffer the largest layout must fit max_m
    # (one grid for all layouts for now: smaller layouts could go further)
    blocks = coll.get("sbuf_p") or coll.get("rbuf_p")
    if a.grid_nodes and a.grid_nodes < nodes and not a.model:
        srv.close()
        sys.exit(f"--grid-nodes {a.grid_nodes}: smaller than the allocation ({nodes} nodes) when creating a model")
    # --grid-nodes: the grid of that allocation, so that models grown over job sizes keep one grid
    cap = info["max_m"] // ((a.grid_nodes or nodes) * ppn_max) if blocks else info["max_m"]
    sizes = [0] if coll.get("no_data") else size_grid(cap, unit=elem)
    own_cap = info["max_m"] // (nodes * ppn_max) if blocks else info["max_m"]
    rewarm_m = 0 if coll.get("no_data") else min(1 << 20, own_cap) // elem * elem
    # whether a request is beyond the server's buffers (coll_buf_bytes in the server)
    a.over_limit = (lambda p, m: m // elem * elem * p > info["max_m"]) if blocks else None
    if a.inplace and not coll.get("inplace_ok"):
        srv.close()
        sys.exit(f"--inplace: {a.op} takes no MPI_IN_PLACE")
    if a.inplace and is_rooted(a.op):
        srv.close()
        sys.exit(f"--inplace: {a.op} is rooted (MPI_IN_PLACE at the root only, not the same on every rank), so "
                 "it has no in-place variant; its one model serves both cases")
    # this unit's op, swept once now and again after a server restart
    srv.warmup_ops = (a.op,)
    srv.warmup(a.op)
    counts = {"counts": a.counts} if coll.get("vcounts") else {}
    if a.inplace:
        counts["inplace"] = 1

    # An algorithm restricted by count_ge_pof2 (count >= the largest power of two <= p) fails on smaller
    # messages, which no layout-wide precheck can tell. Below its minimum its time is taken as the time at the
    # minimum (a grid point): MPICH never selects it there, because the restriction fails and the dispatch falls
    # back to a set without it.
    algs, _ = catalog_algs(a)
    min_count = {x.name for x in algs or [] if "count_ge_pof2" in x.restrictions}

    def make_req(n, ppn, alg, m):
        if coll.get("no_data"):     # barrier: every request (also the precheck's probe) has m=0
            m = 0
        if alg in min_count:
            m = max(m, elem * (1 << ((n * ppn).bit_length() - 1)))
        theta = a.maps[alg].req_cvars(a.op, n * ppn, m) if alg in a.maps else {}
        return dict(op=a.op, m=m, p=n * ppn, ppn=ppn, batches=a.batches, sync=a.sync, **counts, **sel(alg), **theta)

    def retrying(call):
        """call(), again on a fresh server if a call never returned (--timeout), up to 3 tries."""
        for attempt in range(3):
            try:
                return call()
            except ServerError as e:
                if attempt == 2 or "no reply" not in str(e):
                    raise
                print(f"warning: {e}\n  restarting the server (attempt {attempt + 2} of 3)", file=sys.stderr)
                srv.restart()

    def rewarm(reqs, m):
        # After a driver pause, mid-size messages measure slow for a while
        # (a pause of a few hundred ms is enough): re-warm first.
        if time.time() - srv.last > a.rewarm_gap:
            srv.measure(**dict(reqs[0], m=m, batches=1, target_us=20000, tag="rewarm"))

    def ok(rep):
        return {"status": "ok", "t_us": rep["t_us"], "wall_us": rep["wall_us"]}

    def send(reqs, occurrences, timeout_ok=False):
        """The replies to reqs, in order. A batch that gets no reply in --timeout is sent again on a
        fresh server, up to 3 tries. timeout_ok (growth anchors): a request without a reply gets
        {"status": "timeout"} as its reply and is not sent again; the server is restarted for the
        requests after it. The re-warm then uses at most the first request's size, so that a
        timed-out re-warm stands for that request, and a cheap point is not preceded by a costly one."""
        if not timeout_ok:
            rewarm(reqs, rewarm_m)
            return [ok(rep) for rep in retrying(lambda: srv.measure_many(reqs))]
        out, todo = [], list(reqs)
        while todo:
            try:
                rewarm(todo, min(rewarm_m, todo[0]["m"]))
                reps = srv.measure_many(todo)
            except Timeout as e:
                for rep in e.replies:
                    if rep["status"] != "ok":
                        raise ServerError(rep.get("msg", "error"))
                out += [ok(rep) for rep in e.replies]
                out.append({"status": "timeout", "msg": str(e), "wall_us": a.timeout * 1e6})
                todo = todo[len(e.replies) + 1:]
                print(f"warning: {e}\n  recorded as a timeout, not sent again; restarting the server",
                      file=sys.stderr)
                srv.restart()
                continue
            out += [ok(rep) for rep in reps]
            break
        return out

    def probe(req):
        rep = retrying(lambda: srv.request(**req))
        return {"status": rep["status"], "msg": rep.get("msg", ""), "wall_us": rep.get("wall_us", 0.0)}
    meta = {"launch": {"cmd": srv.cmd, "env": env}, "algorithm_by": "request" if by_request else "launch",
            "library": info.get("library"), "hosts": info.get("hosts"),
            "topology_warnings": info.get("topology_warnings")}
    return send, make_req, probe, layouts, sizes, nodes, ppn_max, info["max_m"], meta, srv


def replay(a):
    """The same as live(), answered from the recorded data in replay/data."""
    sys.path.insert(0, os.path.join(REPO, "replay"))
    from common import FIXED, NODES, NoData, load_gt, load_sessions
    from replay_v2 import Replay2
    try:
        gt = load_gt()
    except NoData as e:
        sys.exit(str(e))
    layouts = sorted({(n, p) for n, p in zip(gt.N, gt.ppn)})
    nodes = NODES
    if a.replay_nodes:          # an allocation of this many nodes, as if the others were not there
        nodes = a.replay_nodes
        layouts = [(n, p) for n, p in layouts if n <= nodes]
    sizes = sorted(int(m) for m in gt.m.unique())
    rep = Replay2(load_sessions(), a.seed)
    # --replay-alias NAME=REC@single|multi|hier: NAME replays REC's data and runs only on such
    # layouts (hier: several nodes and several ranks per node)
    alias = {}
    for x in a.replay_alias:
        name, rest = x.split("=", 1)
        rec, where = rest.split("@", 1)
        if rec not in FIXED + ["auto"] or where not in ("single", "multi", "hier"):
            sys.exit(f"--replay-alias {x}: need NAME=REC@single|multi|hier with REC a recorded algorithm")
        alias[name] = (rec, where)

    def make_req(n, ppn, alg, m):
        return dict(op=a.op, alg=alg, m=m, p=n * ppn, ppn=ppn)

    def send(reqs, occurrences, timeout_ok=False):
        out = []
        for r, k in zip(reqs, occurrences):
            t, wall = rep.one(alias.get(r["alg"], (r["alg"],))[0], r["p"] // r["ppn"], r["ppn"], r["m"], k)
            out.append({"status": "ok", "t_us": [float(t)], "wall_us": float(wall)})
        return out

    def probe(req):     # the recorded algorithms run everywhere, aliases where they say, others nowhere
        n, ppn = req["p"] // req["ppn"], req["ppn"]
        if req["alg"] in alias:
            where = alias[req["alg"]][1]
            ok = n == 1 if where == "single" else n > 1 and (where == "multi" or ppn > 1)
        else:
            ok = req["alg"] in FIXED + ["auto"]
        return {"status": "ok" if ok else "error", "msg": "" if ok else "not in the recorded data", "wall_us": 0.0}
    meta = {"replay": {"data": "replay/data", "seed": a.seed}}
    return send, make_req, probe, layouts, sizes, nodes, max(p for _, p in layouts), max(sizes), meta, None


def make_measure(journal, send, make_req, on_reply=None):
    """measure(n, ppn, alg, [m, ...], tag=None, timeout_ok=False) -> [(t_us, wall_us), ...]:
    answers from the journal where it has them, the rest measured as one batch
    and journaled. send() also gets each request's occurrence count (how often
    it was asked before), for an order-independent replay. on_reply(req, rep,
    journal job index or None for this job) sees every answer, in order.
    timeout_ok: a request without a reply in --timeout is answered (and journaled)
    as a timeout, t_us None, instead of being retried (send())."""
    counts = {}

    def measure(n, ppn, alg, ms, tag=None, timeout_ok=False):
        reqs = [dict(make_req(n, ppn, alg, m), **({"tag": tag} if tag else {})) for m in ms]
        out, todo, job = [None] * len(reqs), [], [None] * len(reqs)
        for i, r in enumerate(reqs):
            k = req_key(r)
            occ = counts.get(k, 0)
            counts[k] = occ + 1
            rep = journal.take(r)
            if rep is None:
                todo.append((i, occ))
            else:
                out[i], job[i] = rep, journal.last_job
        if todo:
            kw = {"timeout_ok": True} if timeout_ok else {}
            reps = send([reqs[i] for i, _ in todo], [o for _, o in todo], **kw)
            for (i, _), rep in zip(todo, reps):
                out[i] = rep
                journal.write({"req": reqs[i], "rep": rep})
            journal.flush()
        for r, rep, j in zip(reqs, out, job):
            if rep.get("status") == "timeout" and not timeout_ok:
                raise ServerError(rep.get("msg", "timeout"))
            measure.answered[req_key(r)] = rep
            measure.wall_us += float(rep["wall_us"])
            if on_reply:
                on_reply(r, rep, j)
        return [(None if r.get("status") == "timeout" else float(np.median(r["t_us"])), float(r["wall_us"]))
                for r in out]
    measure.answered = {}
    measure.wall_us = 0.0       # recorded wall time of every answer (replay bills this)
    return measure


def reusing(measure, make_req):
    """measure() that answers requests made before this call from their earlier replies (wall time 0)."""
    old = dict(measure.answered)

    def f(n, ppn, alg, ms):
        out = [None] * len(ms)
        for i, m in enumerate(ms):
            rep = old.get(req_key(make_req(n, ppn, alg, m)))
            if rep is not None:
                out[i] = (float(np.median(rep["t_us"])), 0.0)
        todo = [i for i in range(len(ms)) if out[i] is None]
        if todo:
            for i, v in zip(todo, measure(n, ppn, alg, [ms[i] for i in todo])):
                out[i] = v
        return out
    return f


def make_probe(journal, probe, make_req, probe_m, on_reply=None):
    """probe(n, ppn, alg) -> (ok, msg): one call of the algorithm on the layout,
    journaled like a measurement."""
    def f(n, ppn, alg):
        req = dict(make_req(n, ppn, alg, probe_m), batches=1, probe=1)
        rep = journal.take(req)
        j = journal.last_job if rep is not None else None
        if rep is None:
            rep = probe(req)
            journal.write({"req": req, "rep": rep})
            journal.flush()
        if on_reply:
            on_reply(req, rep, j)
        return rep["status"] == "ok", rep.get("msg", "")
    return f


# ---- algorithms ------------------------------------------------------------------

def catalog_algs(a):
    """(catalog_entry objects of the op, restriction bit names) from --catalog, or (None, [])."""
    if not a.catalog:
        return None, []
    cat = catalog.load(a.catalog)
    cat.check(a.op)
    for n in classify(cat.restriction_bits())[1]:
        print("catalog: " + n, file=sys.stderr)
    skip = [x for x in a.exclude_algs.split(",") if x]
    return [x for x in cat.algorithms(a.op) if x.name not in skip], cat.restriction_bits()


def run_algo(a, model, name, entry=None):
    """The coll_algo this run measures `name` as: its catalog entry (entry, else a bare one), at its
    param map (a.maps) or else at the leaf parameters of the server's CVAR values (none in replay;
    a theta point the model has already is kept), compositional with this run's inner selection."""
    entry = entry or catalog_entry(a.op, name, {})
    theta = a.maps.get(name)
    if theta is None:
        params, missing = entry.params(a.cvar_values) if a.cvar_values is not None else (None, [])
        if missing:
            print(f"{name}: the server reports no {', '.join(missing)}; its leaf parameters are not recorded",
                  file=sys.stderr)
            params = None
        old = next((x.algo.theta for x in model.by_name(name) if isinstance(x.algo.theta, dict)), None)
        if old is not None:
            if params is not None and params != old:
                print(f"{name}: measured with parameters {old}, the server now has {params}; keeping the model's",
                      file=sys.stderr)
            params = old
        theta = params
    text = getattr(a, "inner_text", None)
    inner = coll_algo.auto(a.op, text) if entry.inner and text else None
    return coll_algo(entry, theta, inner)


def bind_algos(a, model):
    """Set a.algo_of(name), the coll_algo this run measures an algorithm as (run_algo), and
    a.model_of(name), its model in the variant (added if new; with this run's view of its catalog
    entry). Returns model_of."""
    by_name = {x.name: x for x in catalog.load(a.catalog).algorithms(a.op)} if a.catalog else {}
    algos = {}

    def algo_of(name):
        if name not in algos:
            algos[name] = run_algo(a, model, name, by_name.get(name))
        return algos[name]

    def model_of(name):
        x = model.model(algo_of(name))
        x.algo = algo_of(name)
        return x
    a.algo_of, a.model_of = algo_of, model_of
    return model_of


def param_maps(a, base):
    """{alg: param_map} the unit's algorithms are measured at: the model's (--model) and
    --param-map's, which must agree; exits on a conflict."""
    try:
        have = model_maps(base) if base is not None else {}
    except ValueError as e:
        sys.exit(f"--model {a.model}: {e}")
    given = {}
    if a.param_map:
        try:
            given = load_maps(a.param_map, a.op, a.launch)
        except (OSError, ValueError) as e:
            sys.exit(f"--param-map {a.param_map}: {e}")
        if not given:
            print(f"--param-map {a.param_map}: no map for {a.op} on {a.launch} buffers; its algorithms run at "
                  "their CVAR defaults", file=sys.stderr)
    for alg, pm in given.items():
        if alg in have and have[alg].hash != pm.hash:
            sys.exit(f"--param-map: {a.op} {alg}: the model measured it at map {have[alg].hash} "
                     f"({have[alg].describe()}), the file has {pm.hash} ({pm.describe()}); a new map needs a new "
                     "model")
        if alg not in have and base is not None and any(x.data.meas for x in base.by_name(alg)):
            sys.exit(f"--param-map: {a.op} {alg}: the model measured it at its CVAR defaults; a map needs a new "
                     "model")
    out = dict(have, **given)
    for alg, pm in sorted(out.items()):
        print(f"{a.op} {alg}: measured at param map {pm.hash}: {pm.describe()}", file=sys.stderr)
    return out


def missing_inner(x, text):
    """The sections of a compositional algorithm's inner calls that the tuning file (its text) has
    no tree for (name=<section>-0, its base set, or the legacy name=<section>-auto), e.g.
    ibcast-intra for nb."""
    names = set(json.loads(text)) if text else set()
    return sorted({i.section for i in x.inner
                   if "name=%s-auto" % i.section not in names and "name=%s-0" % i.section not in names})


def compositional_names(a, algs):
    """The algorithms left for later: --compositional, default those with an inner key
    (for catalogs without the key: those restricted to hierarchical; nb and buffer_swap have it always)."""
    if a.compositional is not None:
        return [x for x in a.compositional.split(",") if x]
    has_inner = catalog.load(a.catalog).has_inner()
    return [x.name for x in algs if (x.inner if has_inner or x.name in GENERAL
                                     else "hierarchical" in x.restrictions)]


def unit_stage_map(a):
    """{algorithm: stage} of this run's unit (a.op on a.launch), from --catalog."""
    st = Stages(catalog.load(a.catalog), [x for x in a.exclude_algs.split(",") if x])
    return {x.name: s for s, x, _ in st.unit_stages(a.op, a.launch)}


# ---- strategy: create ------------------------------------------------------------

def restriction_sets(a, model, algs, probe):
    """Create: precheck and restriction sets from the catalog: [(mask, layouts, names)]."""
    if a.algs != ["all"]:
        known = {x.name for x in algs}
        bad = [x for x in a.algs if x not in known]
        if bad:
            sys.exit(f"--algs: not {a.op} algorithms in {a.catalog}: {', '.join(bad)}")
        algs = [x for x in algs if x.name in a.algs]
    comp = compositional_names(a, algs)
    algs1 = [x for x in algs if x.name not in comp]
    if comp:
        print(f"compositional (add them later with --model ... --inner-selection): {', '.join(comp)}",
              file=sys.stderr)
    bits = model.conditions
    feas, masks, notes = precheck(probe, model.layouts, algs1, bits, mem_known(bits, model.mem))
    for n in notes:
        print("precheck: " + n, file=sys.stderr)
    # an algorithm that fails where its restrictions hold is left out everywhere
    broken = {x.name for x in algs1 if any(x.name not in feas[l] and x.allowed(bits, masks[l]) for l in feas)}
    if broken:
        print(f"precheck: left out (fails where its restrictions hold): {', '.join(sorted(broken))}",
              file=sys.stderr)
    algs1 = [x for x in algs1 if x.name not in broken]
    sets = plan_sets(algs1, bits, masks)
    for mask, lays, names in sets:
        print(f"set {set_name(a.op, mask)}: {len(lays)} layouts, algorithms {', '.join(names)}", file=sys.stderr)
    for x in algs1:
        a.model_of(x.name)
    model.masks = dict(masks)
    model.notes += ["precheck: " + n for n in notes]
    return sets


def rnd(x, nd=4):
    """round, with NaN (no value) as JSON null"""
    return None if x != x else round(x, nd)


def builder_meta(a, names, b):
    """The builder's settings, stop and estimate."""
    if len(names) > 1:
        return {"tau_gm": a.tau_gm, "tau_p95": a.tau_p95, "prune": a.prune,
                "measurements_per_alg": b.n_meas_alg,
                "estimate": dict(zip(["regret_geomean", "regret_p95"], b.estimate() or [None, None])),
                "checks": [{"N": l[0], "ppn": l[1], "kind": k, "regret_geomean": rnd(gm),
                            "regret_p95": rnd(p9)} for l, k, gm, p9, _, _ in b.checks]}
    return {"tau_med": a.tau_med, "tau_p90": a.tau_p90,
            "estimate": dict(zip(["med", "p90"], b.estimate() or [None, None])),
            "checks": [{"N": l[0], "ppn": l[1], "kind": k, "med": rnd(md), "p90": rnd(p9)}
                       for l, k, md, p9, _, _ in b.checks]}


def builder_curves(b, names):
    """{alg: {layout: curve}} of a set's builder (v1 for one algorithm, v2 for several)."""
    if len(names) == 1:
        return {names[0]: dict(b.curves)}
    return {alg: dict(cs) for alg, cs in b.curves.items()}


def store_curves(model, built, model_of, sizes):
    """The builders' curves into the model, one per (algorithm, layout): from the
    builder of the layout's own restriction set (it sampled there against
    every algorithm that runs there), else from set 0's."""
    pick = {}
    for mask, _, names, b in built:
        for alg, cs in builder_curves(b, names).items():
            for lay, c in cs.items():
                rank = 0 if model.masks.get(lay, 0) == mask else 1 if mask == 0 else 2
                if (alg, lay) not in pick or rank < pick[(alg, lay)][0]:
                    pick[(alg, lay)] = (rank, c)
    for (alg, lay), (_, c) in pick.items():
        model_of(alg).set_curve(lay, c, sizes)


def drop_unfinished(b):
    """After SIGTERM: keep only layouts whose recording finished (the history
    entry is written last), in case the signal landed in the middle of one."""
    done = {h[0] for h in b.history}
    b.samplers = {l: s for l, s in b.samplers.items() if l in done}
    if isinstance(b.curves, dict) and b.curves and isinstance(next(iter(b.curves.values())), dict):
        b.curves = {alg: {l: c for l, c in cs.items() if l in done} for alg, cs in b.curves.items()}
    else:
        b.curves = {l: c for l, c in b.curves.items() if l in done}


# ---- strategy: extend (adding to a model) -----------------------------------------

def parse_layouts(text, allowed):
    out = []
    for x in text.split(","):
        n, q = (int(v) for v in x.lower().split("x"))
        if (n, q) not in allowed:
            sys.exit(f"--layouts: {x} is not an allowed layout of this allocation")
        out.append((n, q))
    return out


def curves_of(x):
    """{layout: curve} of a model's fit ({} without one)."""
    return x.fit.curves if x is not None and x.fit is not None else {}


def layout_order(lays):
    """Layouts to visit: the initial layouts of the layout loop first (where a
    new algorithm gets its full coarse pass), then the rest."""
    lays = sorted(lays)
    if not lays:
        return []
    first = initial_layouts(lays, max(n for n, _ in lays), max(q for _, q in lays))
    return first + [l for l in lays if l not in first]


class Extender:
    """Sample algorithms into a model, one layout at a time (docs/design.md, section 12)."""

    def __init__(self, a, model, measure):
        self.a, self.model, self.measure = a, model, measure
        self.wall_us, self.n_meas, self.layouts = 0.0, 0, []

    def prior(self, alg, lay):
        """The model's prediction of alg at lay, from at least 3 of its curves of the
        same kind (single-node or not), or None (then its coarse pass is full)."""
        x = self.model.fitted().get(alg)
        cs = [l for l in curves_of(x) if (l[0] == 1) == (lay[0] == 1)]
        return x.predict(*lay) if len(cs) >= 3 else None

    def run_layout(self, lay, sample, feas):
        """Sample the algorithms in `sample` that may run at lay, against every
        algorithm the model has there. Returns the number of measurements."""
        m, grid = self.model, self.a.grid
        mask, left_out = m.masks.get(lay, 0), m.left_out()
        algs = [x for x in m.names() if x not in left_out and m.mask_of(x) & ~mask == 0 and x in feas.get(lay, ())
                and (x in sample or m.owner(x, lay))]
        todo = [x for x in algs if x in sample]
        if not todo:
            return 0
        n, ppn = lay
        before = self.n_meas

        def m1(alg, ms):
            out = self.measure(n, ppn, alg, ms)
            self.wall_us += sum(w for _, w in out)
            self.n_meas += len(ms)
            return [t for t, _ in out]
        known = {x: known_sampler(lambda ms, x=x: m1(x, ms), grid, m.owner(x, lay).data.values(lay, grid),
                                  m.owner(x, lay).fit.curves[lay]) for x in algs if x not in sample}
        prior = {x: self.prior(x, lay) for x in todo}
        s = MultiSampler(m1, algs, grid, prior=prior, prune=self.a.prune or 1e9, known=known).run()
        for x in algs:
            if s.g[x].vals:
                (self.a.model_of(x) if x in sample else m.owner(x, lay)).set_curve(lay, s.curve(x), grid)
        self.layouts.append(lay)
        return self.n_meas - before


def anchors(a, model, measure, jobs_before):
    """Remeasure a few points of the model's best algorithms at layouts earlier jobs
    measured: (points, ratio geomean, ratio max) of new / earlier values."""
    m, grid = model, a.grid
    fitted = m.fitted()
    earlier = [(x.name, r) for x, r in m.records() if r["job"] < jobs_before and not r.get("anchor")
               and not r.get("growth") and x.has_fit]
    if not earlier or not a.anchors:
        return None
    have = {(r["N"], r["ppn"]) for _, r in earlier}
    lays = layout_order(have)[:max(a.anchors, 0)]
    idx = {s: i for i, s in enumerate(grid)}
    ratios = []
    for lay in lays:
        algs = [x for x, y in fitted.items() if not y.algo.is_compositional and lay in y.fit.curves]
        if not algs:
            continue
        old = {x: {} for x in algs}
        for name, r in earlier:
            if (r["N"], r["ppn"]) == lay and name in old and r["m"] in idx:
                old[name].setdefault(idx[r["m"]], []).append(float(np.median(r["t_us"])))
        best = np.argmin([fitted[x].fit.curves[lay] for x in algs], axis=0)
        pts = sorted({i for i in range(len(grid)) if i in old[algs[best[i]]]})
        if not pts:
            continue
        pick = [pts[int(round(k * (len(pts) - 1) / 3))] for k in range(4)] if len(pts) > 4 else pts
        for i in sorted(set(pick)):
            x = algs[best[i]]
            t, _ = measure(lay[0], lay[1], x, [grid[i]], tag="anchor")[0]
            ratios.append(t / float(np.median(old[x][i])))
    if not ratios:
        return None
    lr = np.log(ratios)
    return {"points": len(ratios), "ratio_geomean": round(float(np.exp(lr.mean())), 4),
            "ratio_max": round(float(np.exp(lr[np.argmax(np.abs(lr))])), 4)}


def layout_algs(a, m, sample, by_name, stage, inner_text):
    """The algorithms to measure at --layouts: those of --algs the model has, else all it has (then
    --algs names only new ones); up to --max-stage, none that --exclude-algs leaves out of the catalog,
    and a compositional one only with an --inner-selection that holds its inner trees. The ones in
    sample always."""
    names, left_out = m.names(), m.left_out()
    named = [x for x in a.algs if x in names and x not in sample] if a.algs != ["all"] else []
    out = set(sample)
    for x in named or [y for y in names if y not in sample]:
        if x in left_out or (by_name and x not in by_name):
            continue
        if a.max_stage is not None and stage.get(x, 1) > a.max_stage:
            continue
        if m.current(x).algo.is_compositional:
            if not inner_text:
                print(f"{x}: compositional, not measured at --layouts without --inner-selection", file=sys.stderr)
                continue
            miss = missing_inner(by_name[x], inner_text) if x in by_name and not a.replay else []
            if miss:
                print(f"{x}: not measured at --layouts, --inner-selection has no tree for {', '.join(miss)}",
                      file=sys.stderr)
                continue
        out.add(x)
    return out


def extend(a, model, measure, probe, inner_hash, clock, nodes, allocation, on_layout, stop_check, cost):
    """Add algorithms (a.algs) or layouts (a.layouts) to the model. Returns the run record."""
    m = model
    algs, bits = catalog_algs(a)
    if algs is not None:
        if bits[:len(m.conditions)] != m.conditions:
            sys.exit(f"--catalog: its restrictions {bits} do not extend the model's {m.conditions}")
        m.conditions = bits
        by_name = {x.name: x for x in algs}
        for x in m.models.values():         # the entries of the current catalog
            if x.name in by_name:
                x.algo.entry, x.algo.restrictions = by_name[x.name], list(by_name[x.name].restrictions)
    elif m.conditions and (a.algs or a.layouts):
        sys.exit("the model has restriction sets: give --catalog to add to it")
    else:
        by_name = {}
    inner_text = open(a.inner_selection).read() if a.inner_selection else None
    stage = unit_stage_map(a) if a.catalog else {}
    if a.max_stage is not None and a.algs != ["all"]:
        high = [x for x in a.algs if stage.get(x, 1) > a.max_stage]
        if high:
            sys.exit(f"--algs: above --max-stage {a.max_stage}: "
                     + ", ".join(f"{x} (stage {stage[x]})" for x in high))
    if a.algs == ["all"]:       # the catalog's algorithms the model lacks (compositional ones need their file)
        want = [x.name for x in algs if x.name not in m.names()
                and (not x.inner or a.inner_selection or a.replay)
                and (a.max_stage is None or stage.get(x.name, 1) <= a.max_stage)]
        if not a.replay:
            for name in [x for x in want if by_name[x].inner and missing_inner(by_name[x], inner_text)]:
                print(f"{name}: not added, --inner-selection has no tree for "
                      f"{', '.join(missing_inner(by_name[name], inner_text))}", file=sys.stderr)
                want.remove(name)
    else:
        want = list(a.algs)
    for name in want:
        if algs is not None and name not in by_name:
            sys.exit(f"--algs: {name} is not a {a.op} algorithm in {a.catalog}")
    comp = [x for x in want if by_name.get(x) is not None and by_name[x].inner]
    if comp and not a.inner_selection and not a.replay:
        sys.exit(f"--algs: {', '.join(comp)} compositional: give --inner-selection (the tuning file of its "
                 "inner calls)")
    miss = {x: missing_inner(by_name[x], inner_text) for x in comp if not a.replay}
    for name in [x for x in comp if miss.get(x)]:
        sys.exit(f"--algs: {name}: --inner-selection has no tree for its inner calls into "
                 f"{', '.join(miss[name])} (name=<section>-auto); tune those first")
    sample = set()
    for name in want:
        cur = m.current(name)
        if cur is None or not (cur.has_fit or cur.data.meas):
            a.model_of(name)
            sample.add(name)
        elif a.layouts:
            pass        # in the model: measured at --layouts only (layout_algs)
        elif cur.algo.is_compositional and cur.has_fit and cur.key() != a.algo_of(name).key():
            print(f"{name}: measured under another inner selection; its curves are replaced", file=sys.stderr)
            for x in m.by_name(name):
                x.fit = None
            a.model_of(name)
            sample.add(name)
        else:
            print(f"{name}: in the model already (give --layouts to measure it at more layouts)", file=sys.stderr)
    # precheck what has none: the new algorithms everywhere, every algorithm at new layouts
    new_lays = parse_layouts(a.layouts, set(allocation)) if a.layouts else []
    lay_what = layout_algs(a, m, sample, by_name, stage, inner_text) if new_lays else set()
    if new_lays and getattr(a, "over_limit", None):
        over = [f"{n}x{q}" for n, q in new_lays if a.over_limit(n * q, a.grid[-1])]
        if over:
            sys.exit(f"--layouts: {', '.join(over)}: the model's largest size does not fit the server's buffers "
                     "there (--max-m, or a larger --grid-nodes when the model is created)")
    if new_lays:
        m.extend_layouts(new_lays)
    if by_name:
        left_out = m.left_out()
        for lay in m.layouts:
            for name in m.names():
                if name in left_out or m.prechecked(name, lay) or name not in by_name:
                    continue
                if name in sample or (lay in new_lays and name in lay_what):
                    probe(lay[0], lay[1], name)
        cat_algs = [by_name[x] for x in m.names() if x in by_name]
        for n in m.update_masks(cat_algs):
            print("precheck: " + n, file=sys.stderr)
        feas = m.feasible()
        broken = sorted(sample & set(m.left_out()))
        if broken:
            print(f"precheck: left out (fails where its restrictions hold): {', '.join(broken)}", file=sys.stderr)
            sample -= set(broken)
        left_out = m.left_out()
        comp_algs = [by_name[x] for x in m.names() if x in by_name and by_name[x].inner and x not in left_out]
        problems, notes = fixed_point(comp_algs, feas, a.op)
        for n in notes:
            print("two-stage check: " + n, file=sys.stderr)
        if problems:
            sys.exit("two-stage check failed: an inner call can run a compositional algorithm:\n  "
                     + "\n  ".join(problems))
    else:
        feas = {l: set(m.names()) for l in m.layouts}
    left_out = m.left_out()
    for mask, lays in sorted(m.sets().items()):
        names = [x for x in m.names() if x not in left_out and m.mask_of(x) & ~mask == 0]
        print(f"set {set_name(a.op, mask)}: {len(lays)} layouts, algorithms {', '.join(names)}", file=sys.stderr)
    run = {"mode": "add", "algs": sorted(sample), "layouts": [list(l) for l in new_lays]}
    run["anchors"] = anchors(a, m, measure, a._jobs_before)
    if run["anchors"]:
        x = run["anchors"]
        print(f"anchors: {x['points']} points, new / earlier ratio geomean {x['ratio_geomean']:.3f}, "
              f"worst {x['ratio_max']:.3f}", file=sys.stderr)
        if abs(np.log(x["ratio_max"])) > np.log(a.drift_tol):
            print(f"warning: an anchor moved more than {a.drift_tol}x since the earlier jobs; consider "
                  "remeasuring rather than mixing", file=sys.stderr)
    ext = Extender(a, m, measure)
    ext.clock_spent = lambda: clock() * nodes / 3600
    run["stop"] = "done"
    plan = [(lay, sample) for lay in layout_order(m.measured_layouts())] + \
        [(lay, lay_what) for lay in new_lays]
    try:
        for lay, what in plan:
            why = stop_check()
            if why:
                run["stop"] = why
                break
            if ext.clock_spent() >= a.budget:
                run["stop"] = "budget"
                break
            if lay in new_lays:
                what = {x for x in what if not m.owner(x, lay)}
            if ext.run_layout(lay, what, feas):
                on_layout()
    except Terminated:
        run["stop"] = "terminated"
        print("SIGTERM: writing the model from the finished layouts", file=sys.stderr)
    if new_lays:
        m.trim_layouts(new_lays)
    run.update(n_measurements=ext.n_meas, n_layouts=len(ext.layouts), node_h=round(cost(), 4))
    return run


# ---- growth anchors ----------------------------------------------------------------

GROWTH_LAT = (1024, 4096, 16384)       # latency band (bytes)


GROWTH_BW = (16, 4)                    # bandwidth band: the largest size divided by these


def parse_ints(text, what):
    """'1024,4k,16M' -> [1024, 4096, 16777216]."""
    out = []
    for x in filter(None, text.split(",")):
        k = x.strip().lower()
        mult = {"k": 1 << 10, "m": 1 << 20, "g": 1 << 30}.get(k[-1:], 1)
        try:
            out.append(int(k[:-1] if mult > 1 else k) * mult)
        except ValueError:
            sys.exit(f"{what}: {x} is not a number")
    return out


def growth_layouts(a, allowed):
    """The growth anchors' layouts in visiting order (ppn class, then N), their N ladder
    and ppn classes."""
    allowed = set(allowed)
    nodes, ppn_max = max(n for n, _ in allowed), max(q for _, q in allowed)
    if a.growth_n:
        ns = sorted(set(parse_ints(a.growth_n, "--growth-n")))
    else:
        ns = [1 << k for k in range(1, nodes.bit_length()) if 1 << k <= nodes]
    if a.growth_ppn:
        qs = sorted(set(parse_ints(a.growth_ppn, "--growth-ppn")))
    else:
        qs = sorted({1, 1 << ((math.isqrt(ppn_max)).bit_length() - 1), ppn_max})
    lays = [(n, q) for q in qs for n in [1] + [n for n in ns if n != 1] if n * q > 1]
    bad = [f"{n}x{q}" for n, q in lays if (n, q) not in allowed]
    if bad and (a.growth_n or a.growth_ppn):
        sys.exit(f"--growth-n/--growth-ppn: not allowed layouts of this allocation: {', '.join(bad)}")
    return [l for l in lays if l in allowed], ns, qs


def growth_sizes(a, sizes):
    """The growth anchors' sizes, each snapped to the nearest size of the grid (in log)."""
    if list(sizes) == [0]:      # barrier
        return [0]
    want = parse_ints(a.growth_sizes, "--growth-sizes") if a.growth_sizes else \
        list(GROWTH_LAT) + [sizes[-1] // d for d in GROWTH_BW]
    grid = np.log2(np.asarray(sizes, float))
    return sorted({int(sizes[int(np.argmin(np.abs(grid - np.log2(max(m, 1)))))]) for m in want})


def growth_spec(a):
    """The anchors' settings as the job record keeps them (None without --growth-anchors)."""
    if not a.growth_anchors:
        return None
    spec = {"n": a.growth_n, "ppn": a.growth_ppn, "sizes": a.growth_sizes}
    if getattr(a, "growth_max_s", None) is not None:     # only when given: journals of earlier versions resume
        spec["max_s"] = a.growth_max_s
    return spec


def growth_anchors(a, model, measure, inner_hash, stop_check, on_layout, cost, allocation=None, probe=None):
    """Measure the growth anchors: every modeled algorithm at every anchor layout and size where
    it may run, points with a growth record in the model left out. The layouts come from the job's
    allocation; one outside the model gets its precheck here and stays out of the model's layouts.
    Points beyond the server's buffers are left out and counted. Returns the run record's
    "growth_anchors" entry."""
    m = model
    lays, ns, qs = growth_layouts(a, allocation or m.layouts)
    sizes = growth_sizes(a, a.grid)
    outside = [l for l in lays if l not in m.layouts]
    left_out = m.left_out()
    if outside and probe and a.catalog:
        cat = [x for x in catalog_algs(a)[0] if x.name in m.names()]
        for lay in outside:
            for x in cat:
                if x.name not in left_out and not m.prechecked(x.name, lay) and (not x.inner or inner_hash):
                    probe(lay[0], lay[1], x.name)
            m.anchor_mask(lay, cat)
    feas = m.feasible() if m.records("precheck") else None
    over_limit = getattr(a, "over_limit", None)
    n_over = 0
    have = {(y.name, r["N"], r["ppn"], r["m"]) for y, r in m.records() if r.get("growth")}
    skipped, plan = [], []
    for lay in lays:
        mask = m.masks.get(lay, 0)
        for x in m.names():
            cur = m.current(x)
            why = "left out" if x in left_out else \
                "restriction" if m.mask_of(x) & ~mask else \
                "precheck" if feas is not None and x not in feas.get(lay, ()) else \
                "inner selection" if cur.algo.is_compositional and (
                    not inner_hash or (m.owner(x, lay) and m.owner(x, lay).key() != a.algo_of(x).key())) else None
            if why:
                skipped.append({"alg": x, "N": lay[0], "ppn": lay[1], "why": why})
                continue
            ms = [s for s in sizes if (x, lay[0], lay[1], s) not in have]
            if over_limit:
                fits = [s for s in ms if not over_limit(lay[0] * lay[1], s)]
                n_over += len(ms) - len(fits)
                ms = fits
            if ms:
                plan.append((lay, x, ms))
    rec = {"N": ns, "ppn": qs, "sizes": sizes, "layouts": [list(l) for l in lays],
           "points": sum(len(ms) for _, _, ms in plan), "skipped": skipped, "measured": 0, "stop": "done",
           "over_limit": n_over}
    print(f"growth anchors: {len(lays)} layouts (N {','.join(map(str, ns))} x ppn {','.join(map(str, qs))}), "
          f"sizes {','.join(map(str, sizes))}: {rec['points']} points to measure, "
          f"{len(skipped)} (algorithm, layout) pairs left out, "
          f"{n_over} points beyond the server's buffers left out", file=sys.stderr)
    max_s = getattr(a, "growth_max_s", None)
    guard = GrowthGuard(m, max_s if max_s is not None else a.timeout / 2, a.timeout, a.batches, a.grid)
    rec.update(max_s=guard.max_s, guarded=[], timeouts=[])
    c0 = cost()
    try:
        last = None
        for lay, x, ms in plan:
            if lay != last:
                if last is not None:
                    on_layout()
                why = stop_check()
                if why:
                    rec["stop"] = why
                    break
                last = lay
            for s in ms:            # one request per size, smallest first: a timeout stops the larger ones
                pt = {"alg": x, "N": lay[0], "ppn": lay[1], "m": s}
                why = guard.check(x, lay[0], lay[1], s)
                if why:
                    guard.block(x, lay[0], lay[1], s)
                    rec["guarded"].append(dict(pt, **why))
                    continue
                t, _ = measure(lay[0], lay[1], x, [s], tag="growth", timeout_ok=True)[0]
                if t is None:
                    guard.block(x, lay[0], lay[1], s)
                    rec["timeouts"].append(dict(pt, after_s=a.timeout))
                else:
                    rec["measured"] += 1
        else:
            if last is not None:
                on_layout()
    except Terminated:
        rec["stop"] = "terminated"
        print("SIGTERM: writing the model with the growth anchors measured so far", file=sys.stderr)
    rec["node_h"] = round(cost() - c0, 4)
    print(f"growth anchors: {rec['measured']} of {rec['points']} points, {len(rec['guarded'])} left out by the "
          f"guard (request predicted above {guard.max_s:g} s, or beyond a point left out or timed out), "
          f"{len(rec['timeouts'])} timed out, {rec['node_h']:.3f} node-h, stop: {rec['stop']}", file=sys.stderr)
    for g in rec["guarded"] + rec["timeouts"]:
        why = g.get("why", "timeout after %g s" % g.get("after_s", 0)) + \
            (f" ({g['predicted_s']} s from the {g['source']})" if "predicted_s" in g else "")
        print(f"  {g['alg']} {g['N']}x{g['ppn']} m={g['m']}: {why}", file=sys.stderr)
    return rec


GROWTH_CALLS = 3    # calls of a request besides its batches: the untimed first call, calibration (k = 1 for
                    # a call above target_us/2) and the warmup batch (server/macros/measure.def)


class GrowthGuard:
    """Which growth anchors not to measure. A point is left out when
    - an earlier run of the model timed out on it after at least this run's --timeout;
    - it is at least as large as a point timed out or left out before: the same algorithm, at
      least the nodes, ranks per node and size (the anchors come by ppn class, then N, then size,
      so the smaller points come first);
    - its predicted request time, GROWTH_CALLS + batches calls of the predicted call time, is above
      max_s. The call time is, in this order: measured at the point (any record of the model); a
      power law in N through the two largest smaller N (N > 1) at the same algorithm, ppn and size
      (from one: linear in N); the model's curve of the algorithm at the layout."""

    def __init__(self, model, max_s, timeout, batches, sizes):
        self.m, self.max_s, self.calls, self.sizes = model, max_s, GROWTH_CALLS + batches, list(sizes)
        self.by, self.pos = {}, {}      # (alg, ppn, m) -> {N: [median t_us of each record]}; key -> records seen
        self.blocked = []               # (alg, N, ppn, m)
        self.earlier = {}
        for run in model.runs:
            for x in (run.get("growth_anchors") or {}).get("timeouts", []):
                if x["after_s"] >= timeout:
                    self.earlier[(x["alg"], x["N"], x["ppn"], x["m"])] = x["after_s"]

    def refresh(self):
        for k, x in self.m.models.items():
            ms = x.data.meas
            for r in ms[self.pos.get(k, 0):]:
                self.by.setdefault((x.name, r["ppn"], r["m"]), {}).setdefault(r["N"], []).append(
                    float(np.median(r["t_us"])))
            self.pos[k] = len(ms)

    def predict_us(self, alg, n, q, s):
        """(the call time in µs, its source), or (None, None)."""
        self.refresh()
        at = {k: float(np.median(v)) for k, v in self.by.get((alg, q, s), {}).items()}
        if n in at:
            return at[n], "measurement"
        pts = sorted((k, t) for k, t in at.items() if 1 < k < n)
        if pts:
            n2, t2 = pts[-1]
            e = 1.0
            if len(pts) > 1:
                n1, t1 = pts[-2]
                e = min(max(math.log(t2 / t1) / math.log(n2 / n1), 0.0), 3.0)
            return t2 * (n / n2) ** e, f"growth from N={n2} (exponent {e:.2f})"
        try:
            return float(2 ** self.m.predict(alg, n, q)[self.sizes.index(s)]), "model"
        except Exception:       # no curves of the algorithm to predict from
            return None, None

    def check(self, alg, n, q, s):
        """None to measure the point, else why it is left out (a dict for the run record)."""
        if (alg, n, q, s) in self.earlier:
            return {"why": "timeout after %g s in an earlier run" % self.earlier[(alg, n, q, s)]}
        for b in self.blocked:
            if b[0] == alg and b[1] <= n and b[2] <= q and b[3] <= s:
                return {"why": "beyond %dx%d m=%d" % b[1:]}
        t, src = self.predict_us(alg, n, q, s)
        if t is not None and self.calls * t * 1e-6 > self.max_s:
            return {"why": "predicted over the limit", "predicted_s": round(self.calls * t * 1e-6, 1), "source": src}
        return None

    def block(self, alg, n, q, s):
        self.blocked.append((alg, n, q, s))


# ---- the output file ---------------------------------------------------------------

def load_model(path, what="--model"):
    """The variants of the model file at path (exits on an error), its merges printed once per file."""
    report = []
    try:
        vs = model_file.load(path, report)
    except (OSError, ValueError) as e:
        sys.exit(f"{what} {path}: {e}")
    if path not in _reported:
        _reported.add(path)
        for line in report:
            print(line, file=sys.stderr)
    return vs


_reported = set()


def write_unit(path, unit, base=None):
    """Append the unit's block to the model file at path (a new collmodel/7 file if there is none;
    another model file there is refused, any other file replaced); with base (--model), the file
    includes base, so its blocks hold only the units of the runs written to it. A block of a unit the
    file has already merges onto it when the file is read (model_file.load)."""
    try:
        fmt = model_file.format_of(path)
    except OSError:
        fmt = None
    if fmt is not None and fmt != model_file.SELECT:
        sys.exit(f"--out {path}: a {fmt} file; convert it (tools/convert_v6.py, tools/convert_legacy.py) or "
                 "choose another --out")
    if fmt is None and os.path.exists(path) and os.path.getsize(path):
        print(f"warning: {path}: not a model file; replacing it", file=sys.stderr)
        os.unlink(path)
    includes, blocks = ([], []) if fmt is None else model_file.read(path)[:2]
    if base and os.path.abspath(base) != os.path.abspath(path) and not any(
            os.path.realpath(os.path.join(os.path.dirname(path), i["path"])) == os.path.realpath(base)
            for i in includes):
        model_file.save(path, blocks, includes + model_file.includes_for([base], path))
        print(f"{path}: includes {base}", file=sys.stderr)
        try:
            model_file.load(path)
        except ValueError as e:
            sys.exit(f"--out {path}: {e}")
    model_file.append(path, unit)
