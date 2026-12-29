# csel_tuner: usage

How to build the benchmark server, describe a site, measure a cluster,
and load the resulting tuning file into MPICH. For how it works, see
[design.md](design.md); for a whole campaign, from a new system to a
released tuning file, see [csel_campaign.md](csel_campaign.md).

## 1. Requirements

- **MPICH** with the ch4 device, built with an `mpicc`. To measure several
  algorithms in one run (builder v2, the normal case) it must apply
  algorithm CVAR writes at run time: MPICH main since commit `de0b8e6921`
  (for enum names through MPI_T also `f95b6ec93d`). To load the tuning file
  it must have the JSON collective selection (CSEL) of current main.
- **Python ≥ 3.6 with numpy** where the driver runs, i.e. on the node that
  calls `mpiexec` (for a batch job, its first compute node). Nothing else.

## 2. Repository layout

| Path | Contents |
|---|---|
| `bin/collmodel` | builds models: one algorithm (v1) or several (v2) |
| `bin/colltree` | turns a v2 model into an MPICH tuning file (v3) |
| `bin/algoparam` | tunes parameterized algorithms into param trees (§6.8, docs/param_trees.md) |
| `bin/check_server_launch`, `bin/check_catalog_algorithms` | check a site's launch and that each catalog algorithm runs (§5) |
| `bin/generate_plan_sets`, `bin/run_plan_set`, `bin/check_plan_results`, `bin/score_plan_results` | plan sets: fixed lists of requests run without a driver, to check a system and validate a tuning file (§9) |
| `csel_tuner/` | the Python package (interpolation, server driver, builders) |
| `server/` | the benchmark server (`mpisrv.def`, `macros/*.def`, `colls/*.def` with one file per measured operation, `gpu.c`) and its Makefile |
| `launch/` | `config.sh` (launch function) and `sites/<site>.sh` (node topology, MPICH path) |
| `tests/` | quick checks |

## 3. Build the server

```sh
cd server
make MPICC=/path/to/mpich/bin/mpicc
```

This builds `server/mpisrv`, the default `--server` of `bin/collmodel`.
The server is written in MyDef: `make` first generates `mpisrv.c` from
`mpisrv.def`, `macros/*.def` and `colls/*.def` with `mydef_page`, so the build machine needs
[MyDef](https://github.com/hzhou/MyDef) and its C module
([output_c](https://github.com/hzhou/output_c)). `gpu.c` is plain C.

To measure on GPU buffers (`collmodel --mem device`, §6.6), build with a
device backend, `GPU=`:

| `GPU=` | For | Needs |
|---|---|---|
| `none` (default) | host buffers only | — |
| `ze` | Intel GPUs (Level Zero) | `level_zero/ze_api.h`, `libze_loader`; `ZE_PREFIX=` if not in the system paths |
| `cuda` | NVIDIA GPUs | `cuda_runtime.h`, `libcudart`; `CUDA_HOME=` (default `/usr/local/cuda`) |
| `fake` | functional runs without a GPU | — (host memory standing in for a device) |

```sh
make -B -C server MPICC=$MPICH_PREFIX/bin/mpicc GPU=ze
```

`-B` rebuilds when only `GPU` changed. The MPICH under test needs the same
GPU support (e.g. `--with-ze`); a `GPU=ze` server still measures host
buffers without `--mem device`. All device code is in `server/gpu.c`.

## 4. Describe the site

A site file, `launch/sites/<site>.sh`, holds everything specific to a
system; `launch/config.sh` sources it (`SITE=<site>`, default `aurora`).

| Variable | Meaning |
|---|---|
| `NODE_CORES` | cores a launch binds ranks to, socket 0 first, e.g. `1-48,53-100` |
| `SOCKETS` | sockets per node |
| `NICS_PER_SOCKET` | NICs close to each socket (MPICH gives local rank i the NIC `i mod` this) |
| `MPICH_PREFIX` | the MPICH install |
| `MAX_M` | largest message size to measure, bytes |
| `MPISRV_CVAR_SWITCH` | `1` only if this MPICH applies algorithm CVAR writes at run time (§1) |
| `launch()` | optional: how to start `NODES x PPN` ranks; the default uses `mpiexec -n --ppn --cpu-bind list:` |
| `GPU_RUNTIME` | `ze`, `cuda` or `fake`: how `launch/gpu_bind.sh` binds a rank to its GPU |
| `GPU_DEVICES` | GPU devices (tiles, under Level Zero's FLAT hierarchy) per node: at most one rank each |
| `GPU_TILES_PER_GPU` | for `ZE_FLAT_DEVICE_HIERARCHY=COMPOSITE`: `ZE_AFFINITY_MASK=GPU.TILE` |

With `MEM=device` (set by `collmodel --mem device --site ...`),
`config.sh` exports `MPIR_CVAR_ENABLE_GPU=1` and runs mpisrv under
`launch/gpu_bind.sh`, which makes only the local rank's GPU visible
(`ZE_AFFINITY_MASK`, `CUDA_VISIBLE_DEVICES`); core binding stays with
`launch()`. The site file can set other values for `MEM=device` (Aurora:
`NICS_PER_SOCKET=2` for 12 ranks per node). A site file that defines its
own `launch()` puts `$GPU_WRAPPER` in front of the command.

`launch/sites/aurora.sh` is a complete example (ALCF Aurora, PALS
`mpiexec`). `launch/sites/local.sh` runs on one machine with MPICH's fake
nodes: each launch of `--nodes N --ppn Q` sets `MPIR_CVAR_NUM_CLIQUES=N`,
over loopback tcp, one rank per core of `NODE_CORES` (keep N × Q at or
below the cores). Its timings describe that machine, not a real network.
`launch/sites/local-cuda.sh` adds one CUDA GPU that every rank shares
(`GPU_WRAPPER=env` keeps `gpu_bind.sh` out; mpisrv uses device 0). `launch/sites/jenkins-gpu.sh` is two
GPU nodes launched with Hydra over ssh (`JGPU_HOSTS`): one rank per
physical core, and `GPU_BIND=socket`, under which `gpu_bind.sh` gives each
rank the GPU of its socket, so several ranks share a GPU.

The server checks `SOCKETS` and `NICS_PER_SOCKET` at startup against the
ranks' binding and against what MPICH reports, and lists mismatches as
`topology_warnings` in its info record and the model file. Fix the site
file rather than ignoring them.

## 5. Check the setup

`bin/check_server_launch` starts the server in interactive mode, sends
requests through `mpiexec`'s stdin, and reports the startup time, the
driver overhead per request, and whether the launcher forwards stdin:

```sh
SITE=aurora python3 bin/check_server_launch /tmp/drive --nodes 2 --ppn 96
```

It must end with `DRIVE CHECK PASSED`.

`bin/check_catalog_algorithms` then checks that each algorithm of the catalog runs
(bcast and allreduce, the ones it has a CVAR for), forced one at a time at one
message size on a few layouts, before a long run meets a broken one:

```sh
bin/check_catalog_algorithms --op bcast,allreduce --catalog $MPICH_SRC/src/mpi/coll/coll_algorithms.txt \
    --site aurora --nodes 2 --ppn 96 --out sweep.json
```

Each algorithm and layout comes out `ok`, `error` (MPICH's message, e.g. a
restriction that does not hold), `crash` or `hang` (no reply in
`--timeout`, 60 s). `sweep.json` lists per op the algorithms that crashed
or hung (`exclude`, for `--exclude-algs`) and those that failed on every
layout (`unavailable`: not built in, or restricted away). `--m` is the size (16 KiB), `--layouts NxPPN,...` the
layouts (default 1x2, 1xPPN, 2x1, 2x2, 2xPPN and the whole allocation),
`--algs` limits the algorithms, `--mem device` uses device buffers, and
`--server` another mpisrv.

## 6. Build models (`bin/collmodel`)

### 6.1 All algorithms of a collective (v2)

One collective here; for many collectives, variants and launch kinds in
stages, see §6.7.

```sh
bin/collmodel --op bcast \
    --algs binomial,scatter_recursive_doubling_allgather,scatter_ring_allgather,circ_graph,tree,pipelined_tree \
    --site aurora --nodes 8 --ppn 96 \
    --budget-h 0.25 --out bcast.model --log bcast.jsonl
```

- `--site/--nodes/--ppn` launch the server through `launch/config.sh`;
  `--launcher "CMD"` gives any other command prefix instead (the server and
  its max-m argument are appended).
- The allocation (nodes, ranks per node) and the largest size come from the
  server. The tool measures layouts N in {1, 2, 3, 4, 6, 8, 12, ...} up to
  the allocation and ppn likewise up to its ranks per node, at sizes 4 per
  octave from 1 B.
- It stops when its regret estimate meets the target (`--tau-gm 1.02`,
  `--tau-p95 1.10`), when the estimate stops improving, when every layout is
  measured, or, with `--budget-h`, when that many wall-clock hours of the
  unit (all jobs) are spent. Without a budget the job's walltime bounds it:
  `--deadline`, a SIGTERM, or Ctrl-C locally, and `--resume` continues (§6.5).
- Needs the per-request algorithm switch; the server must report
  `cvar_switch=1` (`MPISRV_CVAR_SWITCH=1` in the site file).
- `--log` keeps a journal of every measurement, which lets a later job
  continue the run (§6.5). Always give one on a cluster.

**Every algorithm, restricted ones included** (docs/design.md §10):

```sh
bin/collmodel --op bcast --algs all \
    --catalog $MPICH_SRC/src/mpi/coll/coll_algorithms.txt \
    --site aurora --nodes 8 --ppn 96 --budget-h 0.25 --out bcast.model --log bcast.jsonl
```

- `--catalog` is the `coll_algorithms.txt` of the MPICH build under
  test. `--algs all` takes every algorithm of the op from it (plus the
  general `nb` and `buffer_swap`); `--algs a,b,...` with `--catalog` takes
  those. The compositional ones (`smp`, `nb`, `buffer_swap`) are left for
  later. Restrictions csel_tuner has no kind for are reported as
  `catalog:` lines (design.md §10).
- The run starts with a precheck: one probe call (`--probe-m`, 1 KB) of each
  algorithm at each allowed layout. The server runs with
  `MPIR_CVAR_COLLECTIVE_FALLBACK=error`, so an algorithm whose restriction
  fails returns an error. An unrestricted algorithm that fails anywhere is
  left out.
- Then one builder per restriction set: `r0` (unrestricted algorithms) on
  every layout, then each other set on the layouts where exactly its
  conditions hold (e.g. `200`, `release_gather` on single-node layouts). Each
  later set keeps a share of the budget in proportion to its layouts, and
  reuses the measurements made before it.
- Compositional algorithms (`--compositional`, default those with an
  `inner` key in `coll_algorithms.txt`, e.g. `smp`; for files without the
  key, those restricted to `hierarchical`) are left out: they are added to
  the model afterwards with a tuning file for their inner calls (§6.2).
- Needs an MPICH whose `release_gather` condition has no side effects
  (pmodels/mpich#8048); with an older one the precheck of `release_gather`
  depends on how often it was evaluated.
- The model file is collmodel/7 text, `*.model` (model_file.md; design.md §11, §13): variants
  (units), each one collective under one variant and named by its tags
  (`coll`, the input conditions such as `inplace`, `datatype`, `counts`,
  `launch`), with the catalog's conditions and each layout's mask, and per
  algorithm its measurements and prechecks and its curve at each layout it
  was sampled at. A unit is appended to `--out` when its run ends (a block
  of a unit the file has merges onto it when the file is read); with
  `--model X`, `--out` includes X (§6.2); `collmodel --merge A.model --merge
  B.model --out C.model` combines files into one self-contained file;
  `colltree --unit coll=allreduce,inplace=0` picks units from a file with
  several. The tools read only collmodel/7: older model files convert once
  (§6.2).

A PBS job on Aurora that stops cleanly before its walltime and continues a
run an earlier job did not finish:

```sh
#!/bin/bash
#PBS -l select=8
#PBS -l walltime=01:00:00
#PBS -l filesystems=home
#PBS -q debug-scaling
#PBS -A <project>
cd "$PBS_O_WORKDIR"
resume=""; [ -s bcast.log ] && resume=--resume
bin/collmodel --algs binomial,scatter_recursive_doubling_allgather,scatter_ring_allgather,circ_graph,tree,pipelined_tree \
    --site aurora --nodes 8 --ppn 96 --budget-h 0.75 \
    --log bcast.log $resume --deadline 3300 --out bcast.model
```

The budget counts every job of the run; the deadline is this job's
(walltime minus a margin for writing the model).

### 6.2 Add to a model

`--model` adds algorithms, or layouts, to a model, measuring only what is
new (design.md §11). The allocation must have the model's ranks per node and
at least its nodes; write to a new file (`--out` must not be the `--model`
file, so that `--resume` finds the model the run started from). The new
file includes the `--model` file (`include bcast.model sha256=...`) and
holds only the units this run measured, each the whole grown unit, which
merges onto the included one when the file is read (model_file.md,
"Loading"); colltree, collmodel and algoparam print a line for each merge.
Keep the included file where it is (the path is relative) and unchanged
(its sha256 is checked).

```sh
CAT=$MPICH_SRC/src/mpi/coll/coll_algorithms.txt
# an algorithm the model lacks (all: every one of the catalog's it lacks)
bin/collmodel --model bcast.model --algs pipelined_tree --catalog $CAT \
    --site aurora --nodes 8 --ppn 96 --budget-h 0.125 --out bcast2.model --log add.jsonl
# more layouts for the algorithms it has
bin/collmodel --model bcast.model --layouts 4x24,16x8 --catalog $CAT ... --out bcast2.model
```

- A new algorithm is prechecked at every layout; a new restriction moves
  the layouts where it runs to a new set. Then it is sampled at the
  layouts the model has measured where it may run: its coarse pass skips
  the sizes where it is predicted (from its first layouts) more than
  `--prune` slower than the model's best, it is refined where it comes near
  the best, and at its crossovers with the model's algorithms both are
  measured. The model's earlier measurements are kept as they are.
- A new layout gets every algorithm allowed there, or those of `--algs` the
  model already has (an `--algs` naming only new algorithms still means every
  algorithm), up to `--max-stage`, without those of `--exclude-algs`. A
  compositional algorithm needs an `--inner-selection` with its inner trees,
  else it is left out and a line says so. Algorithms the model has keep their
  curves at the other layouts.
- Each run first remeasures a few points of the model's best algorithms at
  `--anchors` layouts (3) and prints the ratio to the earlier values, the
  drift between jobs; above `--drift-tol` (1.10) it warns. Anchors are kept
  in the data, flagged, and not used for the fit.

**Growing a model over job sizes.** Small layouts cost less on a small
allocation, because every point bills the whole allocation. So measure N <= 8
on 8 nodes, then add only the larger N on larger allocations:

```sh
G="--grid-nodes 32 --catalog $CAT --site aurora --ppn 96"
bin/collmodel --colls bcast --algs all --max-stage 1 $G --nodes 8 --out a.model ...
L16=12x1,12x2,...,16x96
bin/collmodel --model a.model --layouts $L16 --max-stage 1 $G --nodes 16 --out b.model ...
bin/colltree b.model --out tb.json
bin/collmodel --model b.model --layouts $L16 --algs all --max-stage 2 --inner-selection tb.json $G --nodes 16 --out c.model ...
```

- Give every job of the model the same `--grid-nodes`, the largest allocation
  that will sample it. A collective with p blocks per buffer has a size grid
  that stops at max_m / (N x ppn), and without the option each job size would
  have its own; a job refuses a model whose grid differs.
- A stage at the new layouts is a run of its own, like the stages of a create
  (§6.7). A compositional algorithm runs under that run's inner selection, and
  the model records it per layout, so the same algorithm can have run under an
  earlier tree at smaller layouts; colltree's stale check compares each layout
  with the tree it ran under.
- A new layout where a run measured nothing (budget, deadline) stays out of
  the model.
- The drift anchors of §6.2 compare each job with the earlier ones, also
  across job sizes.
- Growth anchors (below) take their default ladder from the job's allocation,
  so a larger job adds the new N and skips the points the model has.

**Growth anchors** (`--growth-anchors`, design.md §11.1): a fixed set of
points for fits of how each algorithm's time grows with N and ppn, measured
after the sampling of a create or add run, or alone to top up a model:

```sh
bin/collmodel --algs all --catalog $CAT --growth-anchors --site aurora --nodes 32 --ppn 96 --out bcast.model ...
bin/collmodel --model bcast.model --growth-anchors --site aurora --nodes 32 --ppn 96 --out bcast2.model
```

- The points are known before the run and do not depend on any
  measurement: N in powers of two from 2 up to the allocation (N = 1 too, for
  the ppn direction) × the ppn classes 1, the largest power of two ≤
  √ppn_max and ppn_max × a latency band (1, 4, 16 KB) and a bandwidth band
  (the largest size / 16 and / 4), each size snapped to the grid.
  `--growth-n`, `--growth-ppn` and `--growth-sizes` (k/M suffixes) replace
  the defaults.
- Every modeled algorithm is measured at every point, contender or not,
  where its restrictions hold, its precheck passed and (compositional) the
  run's inner selection is the one its curves ran under. The run record
  (`runs[-1].growth_anchors`) lists the points, what was measured and the
  (algorithm, layout) pairs left out with the reason.
- A guard keeps an anchor from costing more than it is worth: each point is
  one request, smallest size first, and a point is left out (`guarded`, with
  the reason) when its request is predicted to take longer than
  `--growth-max-s` (default: half of `--timeout`), or when it is at least as
  large (N, ppn and m) as a point left out or timed out before. The request
  time is taken as (3 + `--batches`) calls (the server's first call,
  calibration and warmup besides the batches) of the call time: measured at
  the point if the model has it, else a power law in N through the two
  largest smaller N of the same algorithm, ppn and size, else the model's
  curve. A request without a reply in `--timeout` is not retried: it goes
  into `timeouts` and the journal, so a `--resume` does not send it again,
  and later runs on the model skip it unless their `--timeout` is longer.
  (The sampler still sends a batch that timed out again, up to 3 tries.)
- N beyond the model's layouts (up to the job's allocation) are allowed, for
  scaling data without new curves: such a layout gets its precheck and stays
  out of the model's layouts. Points beyond the server's buffers (m x p above
  `--max-m`, for a collective with p blocks per buffer) are left out and
  counted in `over_limit`.
- The records carry `growth: true`; the fit and the drift anchors skip
  them, so the sampling, the curves and the tree are the same with or
  without anchors. A top-up does not remeasure points the model has.
- They run after the sampling, also when it stopped at its budget; a
  deadline, SIGTERM or `--resume` treat them like the rest of the run, and a
  resumed job must keep the anchor options.
- The bandwidth band dominates their cost (every point bills the whole
  allocation). Fixed ppn keeps pof2 constant along each N ladder; an
  allocation of 16–32 nodes gives a ladder long enough to compare its lower
  and upper halves.

**Compositional algorithms** (e.g. smp; design.md §10) are added with the
tuning file of their inner calls loaded in the launch:

```sh
bin/colltree bcast.model --out bcast_tuning.json
bin/collmodel --model bcast.model --algs smp --inner-selection bcast_tuning.json --catalog $CAT \
    --site aurora --nodes 8 --ppn 96 --budget-h 0.125 --out bcast2.model --log add.jsonl
bin/colltree bcast2.model --out bcast_tuning2.json
```

- The file must have a tree (`name=<section>-0`, the base set, or the legacy
  `name=<section>-auto`) for the section of every inner call: `nb` needs the
  nonblocking op's (`ibcast-intra-0` for bcast), `buffer_swap` the op's own, allreduce smp those of reduce,
  allreduce and bcast. Otherwise collmodel refuses the algorithm and names
  the missing sections; with `--algs all` it leaves such algorithms out.
- It stops before measuring if an inner call could itself run a
  compositional algorithm (the two-stage check); needs pmodels/mpich#8048.
- The model keeps the file (by hash, with its content) as part of smp's
  identity (`@algo smp inner=<hash>`): smp under another file is another
  algorithm. Adding smp again with another file replaces its curves; smp
  measured at new `--layouts` under a later file is a model of its own
  there, and colltree takes the two together.
- `colltree` reports where its output selects smp's inner calls
  differently from that file (§7); then add smp again with the output.

**Rerun a subset.** To remeasure a few collectives or algorithms of a
large model without rewriting it, run them with `--model` and use the new
file, which includes the old one:

```sh
# the e2e model stays as it is; rerun.model holds only the remeasured units
bin/collmodel --model e2e.model --colls allreduce:all --algs all --catalog $CAT ... --out rerun.model
bin/colltree rerun.model --out tuning.json      # every unit of e2e.model, allreduce's from rerun.model
# merge: allreduce ... from rerun.model onto the unit of e2e.model
bin/collmodel --merge rerun.model --out e2e2.model      # optional: one self-contained file
```

A later block's measurements replace the earlier ones at each point it
measured, and the curves are refit where the two blocks' measurements
differ (design.md §11.5). To measure a unit from scratch rather than grow
it, measure it without `--model` into its own file.

**Convert older model files.** The tools read only collmodel/7 (and
collparam/2, algoparam's). Older model files convert once (model_file.md, "Converting older files"):

```sh
tools/convert_v6.py old.model --out new.model                    # collmodel/6
tools/convert_legacy.py old.json --out old.model                 # collmodel/5, or /4 (one unit)
tools/convert_legacy.py bcast.json:bcast.jsonl bcast2.json:bcast2.jsonl \
    --inner-selection bcast_tuning.json --out bcast4.model        # collmodel/3 with the journal of each run;
                                                                 # a stage-2 file needs the stage-1 tuning file
```

### 6.3 One algorithm (v1)

```sh
bin/collmodel --algs binomial --site aurora --nodes 8 --ppn 96 --out bcast_binomial.model
```

The algorithm is selected per request when the server supports it, else
for the whole launch (`--switch auto|request|launch`). It stops when the
estimated median error ≤ `--tau-med` (5%) and p90 ≤ `--tau-p90` (20%), at a
plateau, or at the budget. The output is a model file with one algorithm
(`--alg` is a synonym of `--algs`).

### 6.4 Options

Also `--log`, `--resume`, `--deadline` (§6.5) and
`--seed` (random checks; a resumed run must keep it).


| Option | Default | Meaning |
|---|---|---|
| `--op` | `bcast` | the collective: any operation of the server (its info record lists them in `colls`: the blocking and nonblocking collectives, including the v-operations and barrier); for operations with p blocks per buffer (allgather, alltoall, gather, scatter, reduce_scatter(_block) and the v-operations) the size grid stops at max-m / (nodes × ppn) |
| `--counts` | `uniform` | v-operations: the per-member blocks, `uniform`, `linear` or `onebig`, with `m` the mean block (mpisrv `counts=`) |
| `--inplace` | off | measure with `MPI_IN_PLACE` (mpisrv `inplace=1`), for the operations that allow it |
| `--colls` | | several units in one run, one after another: `COLL`, `COLL:all` (every in-place setting the collective takes), or `COLL:K=V+K=V` with `inplace=0\|1`, `counts=uniform\|linear\|onebig`; e.g. `allreduce:all,alltoallv:counts=linear,barrier`. Needs `--algs all`; `--log` is then a directory with one journal per unit (alias `--coll`) |
| `--launch` | `--mem` | launch kinds, one server launch each, its units one after another: `host`, `gpu` (device buffers, one GPU per rank, `MPIR_CVAR_ENABLE_GPU_COLL=1`), `device` (device buffers without `GPU_COLL`, the older `--mem device`, which colltree does not take: use `gpu`); with `--site` it sets `LAUNCH` for `launch/config.sh`. The unit's `launch` tag |
| `--plan` | | print each unit's algorithms by stage (from the catalog's `inner` keys: a compositional algorithm is 1 + the stage at which the trees it selects from are complete) and the trees each one needs, then exit; needs `--catalog` |
| `--max-stage` | none | add only algorithms up to this stage (`--plan`); an explicit `--algs` above it is refused. A stage-k algorithm needs an `--inner-selection` file built (colltree) from the units' stages below k |
| `--grid-nodes N` | the allocation | the size grid of a collective with p blocks per buffer as on N nodes; the same in every job of a model grown over job sizes (§6.2) |
| `--growth-anchors` | off | after the sampling, measure every modeled algorithm at a fixed point set for scaling fits (§6.2); with `--model` alone, top up a model's anchors |
| `--growth-n`, `--growth-ppn`, `--growth-sizes` | powers of two; 1, 2^⌊log2 √ppn_max⌋, ppn_max; 1k,4k,16k, max/16, max/4 | the anchors' node counts, ranks per node and sizes |
| `--growth-max-s` | `--timeout` / 2 | leave out an anchor whose request is predicted to take longer, and the larger points after one left out or timed out (§6.2) |
| `--budget-h` | none | per unit: stop after this many wall-clock hours, all jobs |
| `--budget-node-h` | none | per unit, in node-hours (deprecated: `--budget-h`; synthetic runs use it) |
| `--prune` | 2.0 | v2: skip sizes predicted this much slower than the best; 0 = off |
| `--batches` | 5 | timed batches per request |
| `--sync` | `call` | `call`: a barrier before each call; `batch`: back to back |
| `--max-m` | 64 MB | largest size; the server allocates buffers of this size per rank, and refuses a request whose buffers exceed it (p·m for operations with p blocks, e.g. reduce_scatter_block) |
| `--timeout` | 300 | seconds to wait for a reply before killing the job |
| `--rewarm-gap` | 0.05 | seconds of driver idle time after which a batch starts with a warm-up request |
| `--env KEY=VALUE` | | extra environment for the launch |
| `--param-map FILE` | | measure each algorithm with a param tree in this collparam/2 file at the tree's theta (§6.8) |
| `--require-maps` | off | refuse a tuned algorithm (in the candidate table) without a param tree |
| `--import-params` | off | with `--param-map`: a mapped algorithm's replies from the param campaign's measurements where it has the point |

### 6.5 Long runs, deadlines and interruptions

A run can span several jobs and survive a kill:

- **Journal (`--log FILE`).** Every measurement reply is appended and
  flushed after each batch, plus one record per job (start, allocation,
  settings). A kill loses at most the batch in flight.
- **Resume (`--resume`, same `--log`).** The builder makes the same
  decisions from the same values, so requests the journal already answers
  are taken from it and measuring continues where the earlier job stopped.
  Earlier jobs' time counts against the budget. With several units
  (`--colls`, `--launch`), a unit whose journal ends with its `done` record
  is skipped, the unfinished one continues from its journal, and the rest
  start; a job that stops lists the units left. A resume is refused
  if the algorithms, seed, batches, sync, pruning, the allocation's shape
  (nodes, ranks per node, largest size), the input model, the inner
  selection file or the added layouts differ; other nodes of the same shape
  are allowed and noted.
- **Resume with fewer algorithms.** The one change to the algorithms a
  resume allows is leaving some out: add them to `--exclude-algs`, or drop
  them from an explicit `--algs` list (not from `all`; exclude those
  instead). Their replies in the journal are ignored, every other request
  the journal answers is taken from it in any order, and an earlier job
  counts against the budget only for the replies taken (the job's time per
  reply). The job's stderr names the dropped algorithms and how many
  replies are left out, and at the end the earlier jobs' node-hours and the
  part billed. Put an algorithm back by starting a new journal.

  ```sh
  bin/collmodel ... --exclude-algs A --log a.log --out a.model
  # algorithm B turns out to be broken: resume without it, keeping the rest
  bin/collmodel ... --exclude-algs A,B --log a.log --resume --out a.model
  ```
- **Writing.** A unit is appended to the model file when its run ends
  (also at a deadline or SIGTERM, from the finished layouts); the run's
  record in the unit's `runs` has the stop reason. A job killed before that
  leaves nothing in the file: `--resume` rebuilds the unit from the journal.
- **Deadline (`--deadline SEC`).** A layout is not started if it might not
  finish SEC seconds after the job's start (judged by the slowest layout so
  far); the model is written and the job ends.
- **SIGTERM** (what a batch system sends at the walltime): measuring stops,
  the model is written from the finished layouts, and the server is killed.

To chain jobs under PBS, submit the job above again with a dependency, e.g.
`qsub -W depend=afterany:<jobid> job.pbs`; a job that finds the run already
finished replays the whole journal and writes the same model.

### 6.6 GPU buffers

A model is of one memory kind. Device buffers get a model of their own,
measured on a launch with one GPU per rank:

```sh
make -B -C server MPICC=$MPICH_PREFIX/bin/mpicc GPU=ze        # §3
bin/collmodel --mem device --algs all --catalog $MPICH_SRC/src/mpi/coll/coll_algorithms.txt \
    --out bcast_gpu.model --site aurora --nodes 8 --ppn 12 --log bcast_gpu.log
```

- mpisrv runs with `--mem device`. It allocates its buffers on the rank's
  GPU once, so caches keyed by buffer (IPC handles, NIC registrations) are
  warm after the first call. This matches applications that reuse their
  buffers.
- Each rank must see exactly one GPU, and no two ranks of a node may
  share one. `--ppn` is at most the site's `GPU_DEVICES`. mpisrv stops on
  every rank if the binding failed, and lists shared GPUs in
  `topology_warnings`.
- The memory kind decides the `gpu_local` and `gpu_coll` restrictions, if the
  catalog has them (a catalog or model from before pmodels/mpich#8089 says `gpu`,
  read as `gpu_local`). `gpu_local` holds on device buffers, and neither holds on
  host buffers. The precheck reports algorithms that ran or failed against
  that.
- The `gpu_coll` restriction also needs `MPIR_CVAR_ENABLE_GPU_COLL=1` in
  the launch (`--env`).
- Not with device buffers: `--cold` and `check=1`. Mixed host and device
  buffers aren't measured.

Then build one tuning file from both models (§7).

### 6.7 A whole collection, in stages

Many units in one run: a unit is a collective in one variant (in place or
not; for the reductions the builtin op `MPI_SUM`) and launch kind, named by
its tags (§6.1). The compositional algorithms come in later stages, each
measured with the trees of the earlier ones loaded (design.md §10).

```sh
CAT=$MPICH_SRC/src/mpi/coll/coll_algorithms.txt
# 1. the units and their algorithms by stage, and the trees each needs
bin/collmodel --plan --colls bcast,ibcast,reduce:all,ireduce:all,allreduce:all,iallreduce:all --launch host,gpu --catalog $CAT
# 2. stage 1: every plain algorithm of every unit (one file; split into jobs as the queue allows)
bin/collmodel --colls bcast,ibcast,reduce:all,ireduce:all,allreduce:all,iallreduce:all --launch host,gpu --algs all --max-stage 1 \
    --catalog $CAT --site aurora --nodes 8 --ppn 96 --out s1.model --log s1.log
# 3. the trees so far, as the inner selection of stage 2
bin/colltree s1.model --out inner1.json
# 4. stage 2 (e.g. bcast nb, on ibcast's tree); s2.model includes s1.model and holds bcast's grown unit
bin/collmodel --model s1.model --colls bcast --launch host --algs all --max-stage 2 \
    --inner-selection inner1.json --catalog $CAT --site aurora --nodes 8 --ppn 96 --out s2.model --log s2.log
# ... colltree s2.model, stage 3 (bcast smp, on the bcast tree with nb), and so on to the last stage
# 5. the tuning file of the whole collection
bin/colltree s3.model --out tuning.json      # s3 includes s2, which includes s1
```

- `--colls COLL:all` measures every variant the collective takes (in place
  and not); `--launch host,gpu` runs the units of each launch kind on a
  server of its own (`gpu`: device buffers with `MPIR_CVAR_ENABLE_GPU_COLL=1`).
  Each unit has its own journal in the `--log` directory, its own budget
  (`--budget-h`) and a `done` record, so `--resume` continues where a job
  stopped (§6.5).
- `--plan` needs only `--catalog`. A stage-k algorithm is 1 + the stage at
  which the trees its inner calls select from are complete: with MPICH's
  catalog host bcast `nb` 2, `smp` 3; on gpu `buffer_swap` 4, `smp` 5; host
  allreduce `smp` 4. `--max-stage k` adds only the algorithms up to k (with
  `--algs all`; an explicit `--algs` above k is refused), and collmodel
  refuses one whose inner trees are not in `--inner-selection`.
- Split jobs any way: by collective, variant, launch kind or stage. Files
  from parallel jobs combine with `collmodel --merge A.model --merge B.model
  --out C.model` (or a file that includes each). Only the stage order is
  fixed.
- colltree writes every collective's and variant's subtrees into one file,
  reports the variants without a unit (user ops are not measured by design;
  their calls reach subtree 0, correct for any op), and reports stale
  compositional algorithms with the collmodel command that remeasures them.

### 6.8 Tuned algorithm parameters (`bin/algoparam`)

A parameterized algorithm can be measured at tuned parameters instead of
its CVAR defaults: a param tree per algorithm gives its parameters per
layout and size (design.md §12; the campaign, the candidate table and the
reports: docs/param_trees.md). Tune once per launch kind, on the allocation
the selection run uses, then measure with the trees:

```sh
CAT=$MPICH_SRC/src/mpi/coll/coll_algorithms.txt
A="--catalog $CAT --site mysite --nodes 8 --ppn 64"
bin/algoparam --plan --algs all --nodes 8 --ppn 64 --req-s 0.05 --max-node-h 4 --out x.model   # the launches
bin/algoparam --algs bcast:circ_graph,allreduce:recexch $A --out params_host.model --log p1.journal
bin/algoparam --algs bcast:circ_graph,allreduce:recexch $A --model params_host.model --out params2.model  # again
bin/collmodel --colls bcast,ibcast,allreduce:all --algs all --max-stage 1 --param-map params2.model \
    --catalog $CAT --site mysite --nodes 8 --ppn 64 --out s1.model --log s1
bin/colltree s1.model --node-aware --out tuning.json    # mapped leaves {} plus their params- subtrees
```

| Option | Default | Meaning |
|---|---|---|
| `--algs OP:ALG,...` | | the algorithms to tune, from the candidate table (`csel_tuner/param_candidates.py`); `all`: the whole table. A twin (e.g. `iallreduce:tsp_recexch`) takes its blocking twin's tree |
| `--own-twins OP:ALG,...` | | measure these twins on their own (their twin's candidates, their own CVARs) |
| `--launch` | `host` | the launch kind: `host`, `gpu`, `device`; one per run, a unit per collective and launch kind in the output |
| `--out FILE` | | the collparam/2 file; an existing file keeps its other units and algorithms (they win over `--model`'s copies, so second launches of sibling algorithms can share one `--out`) |
| `--model FILE` | | measure the file's survivors again in another launch (no screen) and fit both launches (the least time per cell); `--out` must be another file |
| `--refit` | off | with `--model`: refit from its measurements, measuring nothing (e.g. with other tree options) |
| `--catalog PATH` | | check the table's parameters and CVARs against the catalog; an algorithm the catalog lacks is skipped |
| `--cap` | 12 | at most this many survivors (plus the default); an algorithm with no more candidates skips the screen |
| `--keep-tol` | 0.05 | the screen keeps every candidate within this of a cell's best somewhere |
| `--screen-nodes`, `--screen-ppn` | 3, 4 | the screen's layouts: this many node counts and ppn values spread over the allocation's |
| `--sizes-per-octave` | 1 | the sizes: collmodel's grid thinned to this many per octave; the screen takes every other one |
| `--tie` | 0.05 | regrets within this of a cell's best count as none (noise) |
| `--min-leaf` | 1 | the fewest cells per leaf |
| `--scale PARAM:AXIS:B` | | store the example scaling rule for PARAM past the domain's edge along `p`, `N` or `m` (design.md §12) |
| tree options | colltree's | `--features` (default and at most `comm_size,msg_size,num_nodes,ppn`: the conditions MPICH allows in a parameter tree), `--tol`, `--max-regret` (default 1.1), `--max-leaves`, `--max-depth`, `--leaf-cost`, `--msg-grid`, `--comm-grid` (§7) |
| `--plan` | | print each algorithm's requests and node-hours (`--req-s`: seconds per request on the system; needs `--nodes`, `--ppn`) and, with `--max-node-h`, the algorithms packed into launches; measures nothing |
| `--log`, `--resume`, `--deadline` | | one journal for the run (§6.5); a resumed run must keep its settings |
| `--max-req-s SEC` | off | leave out a candidate at a layout's larger sizes once its next request is predicted (its last request's wall time scaled by the size ratio) above SEC; such points are journaled as `guarded` (a resume keeps them) and count as failed in the screen and the fit |
| `--skip OP:ALG:COND[&COND...]` | | leave out a known crash: a candidate whose theta at a cell (after the canon) meets every COND (`PARAM>=VALUE`, also `<=`, `>`, `<`, `=`; PARAM a parameter or the cell's `m`, `p`, `N`, `ppn`) is not sent there; journaled as `skipped`, counted as failed; repeatable (e.g. `reduce:circ_graph:chunk_size>=262144`) |
| `--max-crashes` | 20 | after a batch fails, its requests go one at a time, and a dead server is restarted before each, so a crash is journaled (`server crashed: ...`) against the request that caused it; past this many crashes the run stops like at a deadline (`--resume` continues) |
| `--synthetic` | off | answer from the parameters' ground truth (design.md §14; `--seed`, `--noise`, `--nodes` 4, `--ppn` 8; `--synthetic-crash KEY=VALUE,...` makes a matching request kill the server, for tests) |
| `--site`, `--nodes`, `--ppn`, `--launcher`, `--env`, `--server`, `--max-m`, `--batches`, `--timeout` | | as collmodel's |

- It prints per algorithm the screen (candidates near a best, kept, the
  worst regret of the kept set), the full grid, and the tree: its leaves and
  depth, its regret against the best survivor per cell and the MPICH
  default's, its domain.
- collmodel `--param-map FILE` measures each algorithm with a tree for the
  unit's collective and launch kind (a twin: its twin's) at the tree's
  theta per request (`cvar.*`, at most 8 per request); it prints each one
  and each tuned algorithm left at its CVAR defaults (`--require-maps`:
  an error). `--import-params` takes a mapped algorithm's replies from the
  campaign's measurements where it has the point (the same MPICH library;
  the campaign's allocation). A model keeps measuring at its trees
  (`--model`); another tree for an algorithm needs a new model.
- colltree writes a mapped algorithm's selection leaves as `{}` and its tree
  as a `params-<leaf function>-<mask>[-gpu]` subtree (an MPICH with
  parameter trees loads them), and reports per subtree its leaves, distinct
  theta and the grid points past the tree's domain; `--max-size` and
  `--max-nodes` expand a scaling rule there (§7).
- The parameter CVARs reach only the measured algorithm, which mpisrv forces
  by its algorithm CVAR; inner calls take their parameters from the inner
  selection (design.md §12).
- Device buffers: `--launch gpu` with its own allocation (`--ppn` one rank
  per GPU) into the same file; `--param-map` picks units by launch kind.

## 7. Make and load the tuning file (`bin/colltree`)

```sh
bin/colltree bcast.model --out bcast_tuning.json
bin/colltree bcast.model bcast_gpu.model --out bcast_tuning.json   # host and device buffers (§6.6)
bin/colltree run.model --colls bcast,ibcast --out tuning.json      # several collectives, one file
```

Every collective among the selected units (`--colls`, `--unit`) gets its
subtrees in the one output: per collective a unit of host buffers and
optionally one of device buffers. `--with FILE` copies in FILE's subtrees
of the collectives this run does not build. It prints the tree size, the
predicted regret and the algorithms used.

| Option | Default | Meaning |
|---|---|---|
| `--colls` | all | the collectives to build, e.g. `bcast,ibcast` |
| `--size-condition` | `msg_size` | the CSEL condition of size splits; `avg_msg_size` for an MPICH without `msg_size` (before pmodels/mpich#8083) |
| `--tol` | 0.005 | allowed predicted geomean regret over the full tree; larger = smaller tree |
| `--max-regret` | 1.5 | pruning never lets a point's predicted regret exceed this |
| `--max-leaves` | 1024 | the size of the full tree before pruning |
| `--node-aware` | off | also split on `num_nodes` and `ppn` (MPICH with pmodels/mpich#8048) |
| `--features` | `comm_size,msg_size,pof2` | the conditions splits may use, any of `comm_size`, `msg_size`, `pof2`, `num_nodes`, `ppn` (e.g. a default file without node conditions) |
| `--also MODEL` | | fit jointly with this model of another network, repeatable: every tree minimizes the regret over the points of both, each point's regret against the best algorithm of its own model. The units pair up by their tags. The positional model decides the guard's growth classes and the staleness report, and its layouts must include the other's for the swap choice, so give the one with the most layouts first |
| `--leaf-cost` | none | prune by price instead of `--tol`: stop when the cheapest split left is worth more than this much of the subtree's mean log2 regret per leaf removed (0.016 is about 1.1%). One price across the subtrees keeps leaves only where they are worth it. With `--max-depth`, each subtree's depth is the one with the lowest log2 geomean regret + price x leaves. `--max-regret` still holds. The price is relative to the subtree's own points, not to a whole file's regret |
| `--msg-grid B`, `--comm-grid B` | none | thresholds of `msg_size`, `comm_size` only at powers of B. The fit runs on this grid, so its regret already includes them |
| `--max-depth` | none | at most this many nested condition levels per subtree, applied while the tree grows; the depth is the smallest up to this whose predicted p90 regret is at most `--depth-p90` (1.10) and within `--depth-slack` (0.02) of the deepest's, else `--max-depth`. The report lists each depth's geomean, p90, max and leaves |
| `--guard-above P\|auto` | none | above comm size P (the largest sampled; `auto`: each unit's own largest measured comm size, since it differs by launch kind and by how far a unit got): each subtree gets a `comm_size(P)` branch with the measured tree, and above it a copy (branches only smaller communicators reach dropped) whose leaves of linear-growth algorithms are replaced by the candidate with the least regret at the leaf's largest sampled comm size, among those not linear whose exponent is below `--linear-above`; leaves of unclear class are kept and reported. The classes come from the models' growth anchors (`python3 -m csel_tuner.growth MODEL.json` prints them); an algorithm without anchors stays. A subtree it does not change stays as it is |
| `--linear-above` | 0.7 | with `--guard-above`: the growth exponent that separates linear from logarithmic |
| `--into FILE` | | write `--out` as FILE (MPICH's `src/mpi/coll/coll_selection.json`) with this run's subtrees in place of its own: the built collectives' intra subtrees replaced (old ones the run lacks removed), new ones after their collective's, every other entry byte for byte |
| `--min-fallback-algs` | 3 | a set may call a subset's subtree that uses at least this many algorithms; a smaller one's algorithms are candidates directly |
| `--stale-tol` | 1.05 | report a compositional algorithm's changed inner choice when the two are predicted more than this apart |
| `--format` | `reserved` | `reserved`: MPICH's reserved set names, reached by its built-in dispatch; `legacy`: the `<op>-intra-auto` dispatches, `<op>-intra-main` swap choices and `name=main`, for an MPICH without the reserved names |
| `--nested-dispatch` | off | with `--format legacy`: dispatch on restrictions with nested conditions instead of `dispatch=` (MPICH without pmodels/mpich#8048) |
| `--buffer-swap` | off | host models only, and the file is to measure `buffer_swap`: every device-buffer call swaps to host buffers and takes the host tree (the local set `<op>-intra-<gpu_local bit>` is `buffer_swap`; legacy: `<op>-intra-main` is `{gpu_local: buffer_swap, any: call=auto}`). With a model of device buffers, colltree chooses the swap itself (below) |
| `--param ALG.KEY=VALUE` | | override an algorithm leaf's parameter, e.g. `tree.k=4`; by default the leaves get the parameters the model recorded (the CVAR values of the measurements, model_file.md), and a mapped algorithm's leaves are `{}` with its params- subtree (all of its parameters) |
| `--max-size M`, `--max-nodes N` | none | expand a param tree's scaling rule past its domain into splits of its `params-` subtree up to this message size and node count; without them the edge theta is held |

A compact file for MPICH's built-in default (subtrees of a few levels, no
node conditions), spliced into the source tree:

```sh
bin/colltree run.model --features comm_size,msg_size,pof2 --max-depth 4 \
    --into $MPICH_SRC/src/mpi/coll/coll_selection.json --out $MPICH_SRC/src/mpi/coll/coll_selection.json
```

A smaller, more readable default from the runs of two networks (one tree serves both; leaves
pruned at one price, round thresholds, one line per leaf):

```sh
bin/colltree a.model --also b.model --features comm_size,msg_size,pof2 --max-depth 3 \
    --leaf-cost 0.016 --msg-grid 4 --min-fallback-algs 1 --guard-above 64 \
    --into $MPICH_SRC/src/mpi/coll/coll_selection.json --out $MPICH_SRC/src/mpi/coll/coll_selection.json
```

Use it with MPICH:

```sh
export MPIR_CVAR_COLL_SELECTION_JSON_FILE=$PWD/bcast_tuning.json
# leave MPIR_CVAR_BCAST_INTRA_ALGORITHM unset (auto)
mpiexec ... ./app
```

The file defines the collective's restriction sets, which replace MPICH's
built-in sets of those names; everything else keeps its defaults. A malformed
file stops `MPI_Init` with the line and column of the error.

The output has a subtree per restriction set, named by MPICH's reserved set
names (the suffix is the mask of true conditions, bit k = the restriction with
index k in `coll_algorithms.txt`): `name=bcast-intra-0`,
`name=bcast-intra-200`, .... MPICH's built-in dispatch continues in the
set with the most restrictions that hold: `bcast-intra-200`
(`MPIDI_CH4_release_gather`, bit 9) on a single-node communicator,
`bcast-intra-10` (`hierarchical`, bit 4) on a hierarchical one, else
`bcast-intra-0`. A restricted set's leaves are the algorithms allowed there
or a subset's subtree that uses at least `--min-fallback-algs` algorithms,
each scored at the set's own layouts; the file reaches the subset with
`dispatch(<mask>)`, leaving out the restrictions the subset lacks (MPICH
allows `call=` only to free names). Of two sets of the same size that could
both match a call, MPICH takes the larger mask, so where two such sets exist
colltree adds their union as a one-line `dispatch(<mask>)` to the one the
legacy dispatch used (the more restrictions, then the lower mask) and reports it. To see
which algorithms ran, set `MPIR_CVAR_DUMP_COLL_ALGO_COUNTERS=0` (rank 0
prints its counts at finalize). An MPICH without the reserved names needs
`--format legacy`: an `<op>-intra-auto` dispatch, `"dispatch=bcast-intra(0x210)"`
(or nested conditions with `--nested-dispatch`, for an MPICH without
pmodels/mpich#8048), and `call=` between the sets.

With a model of device buffers (`--launch gpu`) too, the file also has that
model's sets, the `-gpu` variant: `bcast-intra-<mask>-gpu`. In them `gpu_local`
and `gpu_coll` are left out of the mask, because they hold everywhere in that
model. MPICH takes a variant only after a `dispatch(<mask>)` that leaves its
`_coll` restriction out, so the file also has the set of `gpu_coll` alone,
`"name=bcast-intra-800": "dispatch(800)"`: a `gpu_coll` call goes there and on
to the `-gpu` sets, falling back within the variant and, if none matches, to the
host sets. A host set with more restrictions that hold comes first, though, so
for a host set `S` where that changes the choice at some point of the gpu
models, colltree also writes `<S | 800>` the same way (e.g.
`"name=allreduce-intra-a0c": "dispatch(800)"` for `allreduce-intra-20c`), and
reports the ones it leaves out. The model's catalog must have both restrictions.

`gpu_local` can differ between the ranks of a call, so MPICH takes it through a
local set, `bcast-intra-<gpu_local bit>` (e.g. `bcast-intra-400`), first: its
leaves are `buffer_swap` (pmodels/mpich#8089) or `dispatch(400)`, which leaves
`gpu_local` out and goes where the host ranks go. A device-buffer call without
`gpu_coll` therefore runs the host sets' algorithm, directly or after a swap,
and a `gpu_coll` call never takes the local set. colltree makes that choice from
the same model: where `buffer_swap` is predicted faster than the host sets'
choice, the file has the local set, by size and layout. No extra collection is
needed. It reports how many points swap, and the algorithms with no curve on
device buffers, whose points it leaves out. Above `--guard-above` there is no
swap data, so the choice there is `dispatch(400)`. Inner calls select from the
dispatch with the flags they inherit, so on device buffers they reach the local
set too, unless their algorithm cleared `gpu_local`. gatherv, scatterv and
alltoallv have no `gpu_coll` in MPICH, so they get no device sets, only the local
set. A more restricted tree is written only if it is unique: colltree reports a
set that chooses like its fallback, and `-gpu` sets that choose like the host sets
with the swap choice, and leaves them out. (`--format legacy` writes the swap
choice as `name=bcast-intra-main`, `{"gpu_coll": "call=auto", "gpu_local": <the
choice>, "any": "call=auto"}`, with a `name=main` that sends the collective there,
and the device subtrees as `bcast-intra-gpu-<mask>` with a dispatch of their own.)

Several variant units of one collective (in-place and not, §6.4 `--colls
COLL:all`) go into the same file. Each unit's input conditions (`inplace`,
and `builtin_op` and `commutative` for the reductions) are set in all its
masks, so its subtrees have names of their own (alltoall: `-0` not in place,
`-1` in place; allreduce: `-c` and `-d`), and the dispatch tests those
bits too. A variant's base set is built from its own measurements even
where no algorithm is restricted to it, and a set may `call=` another
variant's subset subtree (`dispatch(<mask>)`), scored with this variant's curves of that
subtree's algorithms (only where it has them all). Where no variant is
free of input conditions (the reductions measure builtin commutative ops
only), the variant with the fewest builds subtree 0 from its unrestricted
algorithms: the run-time fallback for user ops, correct for any op though
scored on builtin-op timings (design §11). Two units with the same
input conditions (differing only in `counts`, say) are refused; pick one
with `--unit`. colltree lists the variants without a unit, grouped: those
not measured by design (no recipe: user ops) and those missing (e.g. the
in-place variant not measured yet), each with the subtree its calls reach,
the largest built subset of its input conditions.

With a compositional algorithm in the model, `colltree` compares its
output's choices for that algorithm's inner calls with those of the file
it was measured under, and prints `stale:` lines where they differ by more
than `--stale-tol`, followed by the `collmodel` command that remeasures it
with the output loaded. Inner calls into another collective (`nb` into
`ibcast`, allreduce `smp` into reduce and bcast) are checked when that
collective's tree is in the same output.

## 8. Synthetic runs (testing)

`--synthetic` answers every request from made-up cost curves instead of
a server, so the tool's logic (sampling, restriction sets, compositional
algorithms, adding to a model, growth, resume, budgets) runs without a
cluster or MPICH. The numbers say nothing about MPICH; design.md §14 has
the cost models.

```sh
bin/collmodel --synthetic --algs binomial,tree,circ_graph --budget-node-h 0.3 --out m.model
bin/collmodel --synthetic --nodes 32 --ppn 96 --algs all --catalog coll_algorithms.txt --out m.model
bin/collmodel --synthetic --model m.model --layouts 16x8 --nodes 16 --ppn 96 --out m16.model
```

| Option | Default | Meaning |
|---|---|---|
| `--synthetic` | off | answer from synthetic data; no `--site` or `--launcher` |
| `--nodes`, `--ppn` | 8, 32 | the allocation: its layouts as in a live run |
| `--max-m` | 64 MB | the largest size of the grid |
| `--seed` | 0 | every algorithm's cost model, constants and noise, and every reply's noise |
| `--synthetic-cost ALG=MODEL` | drawn | give ALG this cost model (repeatable): `binomial`, `scatter_doubling`, `scatter_ring`, `pipelined` |

Any `--op`, `--launch`/`--mem` and `--param-map` work. With `--catalog`,
an algorithm restricted by `pof2`, `hierarchical` or
`MPIDI_CH4_release_gather` fails the precheck where the restriction does
not hold; other restrictions hold everywhere. Compositional algorithms
need no `--inner-selection`.

## 9. Plan sets: checks and validation (batch mode)

Plan sets are fixed lists of requests run without a driver, to check a
system and to validate a tuning file. `generate_plan_sets` writes a
set, `run_plan_set` runs it within a budget in seconds (resumable), and
`check_plan_results` checks a result directory (completeness, errors, data checks,
placement):

```sh
SITE=aurora bin/run_plan_set plans/validate/truth results/validate/truth 1800
python3 bin/check_plan_results plans/validate/truth results/validate/truth     # ends with ALL CHECKS PASSED
```

Each launch line in `launches.txt` names its algorithm and idle mode
(`MODE[:IDLE_NS[:SPINUP_US]]`). Two sets check a live build and a tuning
file, scored by `bin/score_plan_results`:

```sh
# the per-request algorithm switch: per request vs. per launch, every algorithm
python3 bin/generate_plan_sets --set switch --out plans/switch --nodes 8 --ppn 96
bin/run_plan_set plans/switch results/switch 900
python3 bin/score_plan_results switch results/switch            # ends with SWITCH CHECK PASSED

# a tuning file at random points the builder did not choose
python3 bin/generate_plan_sets --set validate --out plans/validate --nodes 8 --ppn 96 \
    [--v-algs binomial,...,nb --v-single-node-algs release_gather --v-hier-algs smp]
bin/run_plan_set plans/validate/truth results/validate/truth 1800      # every algorithm, per request
bin/run_plan_set plans/validate/default results/validate/default 600   # MPICH's own selection
MPIR_CVAR_COLL_SELECTION_JSON_FILE=$PWD/bcast_tuning.json \
    bin/run_plan_set plans/validate/tuned results/validate/tuned 600   # with the tuning file
python3 bin/score_plan_results validate --truth results/validate/truth --default results/validate/default \
    --tuned results/validate/tuned --model bcast.model --tuning bcast_tuning.json
```

`validate` takes any collective with `--op` (and `--inplace`, `--counts`;
`--v-algs` is then required); score_plan_results takes the collective from the
model. Two more sets for any collective:

```sh
# forced sweeps: chosen algorithms per request around a threshold, sync call and batch
python3 bin/generate_plan_sets --set forced --op allreduce --f-algs recursive_multiplying,reduce_scatter_allgather \
    --f-min-m 8192 --f-max-m 262144 --per-octave 8 --nodes 2 --ppn 32 --out plans/forced
# MPICH's own selection for many collectives, run with the built-in file and with a new one
python3 bin/generate_plan_sets --set live --l-ops bcast,ibcast,allreduce,allreduce:inplace --nodes 2 --ppn 32 \
    --max-m 16777216 --v-layouts 99 --v-per-octave 1 --min-m 4 --out plans/live
bin/run_plan_set plans/live results/live-base 3600
MPIR_CVAR_COLL_SELECTION_JSON_FILE=$PWD/new.json bin/run_plan_set plans/live results/live-new 3600
python3 bin/score_plan_results compare --base results/live-base --new results/live-new [--noise results/live-base2]
```

`compare` reports T(new) / T(base) per collective and size band (≤ 1 KB,
2–64 KB, ≥ 128 KB), p10/p90 and the points slower than 1.2x; `--noise`, a
second run of the base, gives the noise floor. With `LAUNCH=gpu` (device
buffers) `run_plan_set` starts mpisrv with `--mem device` under the site's GPU
binding.

The validation reports the regret of MPICH's default, of MPICH with the
tuning file, of the tree's and the model's own choices, whether MPICH
applied the file, and whether the default beats every candidate algorithm
somewhere (then the candidates miss one, e.g. `release_gather`). Regret is
against the fastest of every algorithm measured and MPICH's default, split
into single-node and multi-node layouts. `--model` takes a model file of one unit
and `--tuning` a file with one or several subtrees. With a
compositional algorithm in the model, run `truth/` with
`MPIR_CVAR_COLL_SELECTION_JSON_FILE` set to the tuning file too, so that
smp's inner calls follow it.

## 10. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `no reply in ...s to: op=info` | the launcher does not forward stdin to rank 0; check with `check_server_launch` |
| `cvar.* needs an MPICH that applies CVAR writes at run time` | set `MPISRV_CVAR_SWITCH=1`, only for a build with the fix (§1) |
| `topology_warnings` in the info record | `SOCKETS` / `NICS_PER_SOCKET` / `NODE_CORES` do not match the binding or MPICH |
| launches fail right after a killed one | stale `/dev/shm/mpich_shm_*` files filling shared memory; remove your own |
| `tree nests N levels` | MPICH's parser allows 64; use a larger `--tol` |
| `unknown condition` at `MPI_Init` | a `--node-aware` file on an MPICH without `num_nodes`/`ppn` conditions (before pmodels/mpich#8048) |
| `precheck: X fails at ... without restrictions` | an unrestricted algorithm errors on a layout; it is left out; the message is MPICH's |
| `precheck: left out (fails where its restrictions hold)` | an algorithm failed at a layout whose mask allows it (unrestricted: any failure); it is never selected and its fit, if any, is dropped |
| `Algorithm selected is not supported` in an error reply | a forced algorithm whose restriction fails, with `MPIR_CVAR_COLLECTIVE_FALLBACK=error` |

## 11. Tests

```sh
python3 tests/test_interp.py     # numpy only
python3 tests/test_tree.py       # numpy only
python3 tests/test_synthetic.py  # a synthetic run end to end: model file, refit, colltree
python3 tests/test_resume.py     # a cut journal resumes to the same model; another param tree or a rule map refused
python3 tests/test_restrict.py   # catalog, precheck, sets, dispatch, builds with sets
python3 tests/test_extend.py     # adding an algorithm and layouts to a model, resume
python3 tests/test_growth_anchors.py  # growth anchors (point set, fit unchanged, top-up, resume), growth classes, guard
python3 tests/test_growth_guard.py    # growth anchors: points predicted too costly left out, timeouts recorded, not retried
python3 tests/test_grow.py           # a model grown over job sizes (layouts beyond the model, stages, anchors beyond it, guard auto)
python3 tests/test_gpu.py        # memory-kind restrictions; colltree merging host and gpu models, swap choices
python3 tests/test_reserved.py   # colltree's reserved set names: dispatch(<mask>) fallbacks, tie aliases, local and -gpu sets, same choices as legacy
python3 tests/test_kinds.py      # restriction kinds, variants; inner trees in --inner-selection
python3 tests/test_stages.py     # algorithm stages from inner calls; disabled algorithms, leaf names and parameters
python3 tests/test_coll_algo.py  # coll_algo keys (theta, param tree, inner, auto), restrictions, a tree's default restrictions
python3 tests/test_algo_model.py  # algo_model: data and fit apart, refit from measurements, merge of a later block, left_out
python3 tests/test_collection.py  # colltree over several collectives and variants, --colls, --with, staleness
python3 tests/test_include.py    # include: relative paths, nesting, cycles, sha256, merges and their report, save, --model, --merge
python3 tests/test_convert.py    # tools/convert_legacy.py (JSON) and convert_v6.py (collmodel/6) to collmodel/7, the same colltree output; param maps refused
python3 tests/test_model_file.py # collmodel/7 and collparam/2: round trip, hand edits, errors, param trees in keys, rule maps refused, a block cut short, merge on load, append
python3 tests/test_param_trees.py  # algoparam recovers a synthetic truth; param_tree; pruning; resume, refit, a second launch; twins; collmodel --param-map, --require-maps, --import-params; colltree's params- subtrees and scaling
```

They also run under pytest.
