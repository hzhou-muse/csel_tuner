# csel_tuner

Tune MPICH's collective algorithm selection for a cluster from a small
measurement budget.

csel_tuner runs one long-lived MPI job as a benchmark server, measures the
collective algorithms adaptively over communicator layouts (nodes x ranks
per node) and message sizes, models where each algorithm wins, and writes a
decision tree in MPICH's collective-selection JSON format (CSEL).

```
bin/algoparam --op bcast --also ibcast,allgather ...  tuned parameters (optional)  ->  cg.model
bin/collmodel --plan --colls ... --catalog CAT      the units and their stages
bin/collmodel --colls bcast,allreduce:all --algs all --max-stage 1 [--param-map cg.model] ...  measure  ->  m1.model
bin/collmodel --model m1.model --max-stage 2 --inner-selection t1.json ...  add  ->  m2.model
bin/colltree m2.model                               decision trees, one file  ->  tuning.json
MPIR_CVAR_COLL_SELECTION_JSON_FILE=tuning.json mpiexec ... ./app
```

The model file keeps every measurement with its provenance, so a model
grows over several runs: an algorithm added later costs only its own
measurements (docs/design.md, section 11).

Status: every intra-communicator collective (blocking and nonblocking, in
place where MPI allows, host and device buffers) is measured into one model
file of units and written as one tuning file. Tested on synthetic runs
(made-up cost curves) and in local functional runs; validated live on a large system
for MPI_Bcast and MPI_Allreduce.

## Quick start

```sh
# 1. build the server against the MPICH to tune
make -C server MPICC=/path/to/mpich/bin/mpicc

# 2. describe the site: copy and edit launch/sites/aurora.sh (cores, sockets,
#    NICs per socket, MPICH path; MPISRV_CVAR_SWITCH=1 for MPICH main >= de0b8e6921)

# 3. measure and model (inside an allocation): every plain bcast algorithm
bin/collmodel --colls bcast --algs all --max-stage 1 --catalog $MPICH_SRC/src/mpi/coll/coll_algorithms.txt \
    --site aurora --nodes 8 --ppn 96 --out bcast.model --log bcast.log

# 4. make the tuning file and use it
bin/colltree bcast.model --out bcast_tuning.json
export MPIR_CVAR_COLL_SELECTION_JSON_FILE=$PWD/bcast_tuning.json
```

To try it without a cluster, run on fake nodes on one machine
(`launch/sites/local.sh`; the timings mean nothing), or with
`collmodel --synthetic` (made-up cost curves, no MPI; docs/usage.md §8).

Requirements: MPICH (ch4; main for per-request algorithm switching, the
JSON selection and `msg_size`), Python ≥ 3.6 with numpy. docs/usage.md §6.7 walks through a whole collection in
stages.

## Documentation

- [docs/csel_campaign.md](docs/csel_campaign.md): a tuning campaign end to
  end: how its files are organized on a system, which program makes and
  which uses each artifact, and a worked example from a new system to a
  released tuning file.
- [docs/usage.md](docs/usage.md): building, site configuration, running,
  options, loading the tuning file, synthetic runs, troubleshooting.
- [skills/csel-tuner-batch](skills/csel-tuner-batch/SKILL.md): batch
  strategies, a guide written as a Claude Code skill: which algorithms,
  layouts and collectives to measure in which jobs, and how to package that
  as a handoff kit (job script and operator plan templates). Copy or link
  the directory into `~/.claude/skills/` to use it as a skill.
- [docs/design.md](docs/design.md): the workflow, the architecture, a map
  of the code, and the designs of its parts: the server and its
  measurement method, the samplers and the tree, restriction sets and
  stages, models over several runs, param maps, synthetic runs.
- [docs/model_file.md](docs/model_file.md): the model file format
  (collmodel/7 text and collparam/1; converters for the older formats).
- [docs/param_maps.md](docs/param_maps.md): the param map rules for the
  parameterized algorithms (rings, trees, radix k), how to calibrate them
  on a new system and how to validate them.

## Layout

```
bin/          collmodel, colltree, algoparam; check_server_launch, check_catalog_algorithms;
              generate_plan_sets, run_plan_set, check_plan_results, score_plan_results
csel_tuner/   Python package, top down: campaign (a collmodel invocation), run_unit (one unit's run:
              journal, transport, strategies), variant (one collective under one variant), algo_model
              (one algorithm's data and fit: algo_model, algo_param_model), coll_algo (algorithm identity, catalog), algo_params
              (param maps; the rules param_*, sched_model), model_file (the file); builders single (v1), multi (v2), tree (v3),
              server driver, synthetic (a stand-in server for tests), interp, restriction kinds and
              input variants (kinds), restrict, stages
tools/        converters of older model files (convert_v6, convert_legacy)
server/       mpisrv.def, macros/*.def, colls/*.def (benchmark server, MyDef; generates mpisrv.c), gpu.c, Makefile
launch/       config.sh, sites/*.sh
docs/         csel_campaign.md, design.md, usage.md, model_file.md, param_maps.md
skills/       csel-tuner-batch: batch strategies and kit templates, as a Claude Code skill
tests/        quick checks
```
