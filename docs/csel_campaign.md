# A CSEL tuning campaign: from a new system to a released tuning file

A campaign takes a system from nothing to a tuning file MPICH loads
(`MPIR_CVAR_COLL_SELECTION_JSON_FILE`), and keeps every step reproducible:
which measurements a tuning file came from, with which csel_tuner and MPICH,
and how it was checked. This document has three parts: how the files are
organized on a system (§1), which program makes and which one uses each
artifact (§2), and a worked example from start to release (§3), followed by
what to do after the first release (§4). The programs' options are in
[usage.md](usage.md); why they work as they do is in [design.md](design.md).

## 1. Files on a system

Everything a campaign produces lives under one directory, `$TUNING` (e.g.
`~/work/tuning`), outside the csel_tuner and MPICH checkouts:

```
$TUNING/
  README.md                    this layout, and anything particular to the system
  runs/<YYYYMMDD>-<tag>/       one measurement run: commands, journals, model files, job outputs
  params/<YYYYMMDD>/           one release of param trees: the collparam/2 file(s), MANIFEST, the reports
  params/current -> <YYYYMMDD>
  models/index.tsv             per collective group and launch kind: the model file that is current
  trees/tNNN/                  one colltree output, with the exact command and its inputs
  trees/LOG.tsv                one line per tree
  releases/<YYYYMMDD>/         one released tuning file: selection.json, MANIFEST, validation.md
  releases/current -> <YYYYMMDD>
```

Each directory has one kind of artifact and one rule:

- **`runs/` are immutable once done.** A run is one campaign step (or
  several stages of one campaign) on one allocation shape. A rerun,
  expansion or repair of some collectives is a new run whose model includes
  the old one (`collmodel --model`), never an edit, splice or remeasure
  inside an old run directory. A run directory holds:

  ```
  runs/20261201-e2e/
    run.sh                     the commands, in order (what was actually run)
    ledger.tsv                 one line per batch job: job id, step, command, start, end, exit, note
    host-s1.model gpu-s1.model ...      the model files per launch kind and stage
                                        (each includes the stage before)
    host-s1.journal/ ...                the journals (--log; one per unit), for --resume
    inner1.json ...                     the inner selections the later stages ran with
    e2e.model                           the last stages merged: one self-contained file
    jobs/                      job scripts and their stdout and stderr
  ```

- **`params/` holds param tree releases** (collparam/2 files from
  `bin/algoparam`, docs/param_trees.md), each with a `MANIFEST` (the
  csel_tuner and MPICH commits, the allocation, the launches and their
  journals, the trees' domains) and algoparam's reports. A refit or a new
  campaign is a new date, never an edit: a model measured at a tree names
  it by hash, and `models/index.tsv` names the param release each model
  was measured with.
- **`models/index.tsv` is where data is chosen.** One row per collective
  group and launch kind: the model file that is current, its sha256, the run
  it came from, the csel_tuner and MPICH commits, and caveats. Deciding that
  a run replaces an earlier one happens here and nowhere else; a retired row
  stays, commented out.

  ```
  # group                launch  model                                   sha256   run            csel_tuner  mpich       caveats
  bcast,ibcast,allgather host    runs/20261201-e2e/e2e.model             <sha>    20261201-e2e   <commit>    <commit>
  bcast,ibcast,allgather gpu     runs/20261201-e2e/e2e.model             <sha>    20261201-e2e   <commit>    <commit>
  # reduce,allreduce     host    runs/20261201-e2e/e2e.model             <sha>    20261201-e2e   ...         retired: rerun 20261204
  reduce,allreduce       host    runs/20261204-allreduce/rerun.model     <sha>    20261204-...   <commit>    <commit>
  ```

- **`trees/` are disposable.** A tree can be rebuilt any time from its
  inputs, so keep only what rebuilds it: `recipe.sh` (the exact colltree
  command), `inputs.lst` (the sha256 of each input file), the output and
  colltree's report. Add one line per tree to `trees/LOG.tsv` (number,
  date, purpose, inputs).
- **`releases/` are date stamps**, not version numbers. A release holds one
  combined host and GPU `selection.json` copied from a tree, a `MANIFEST`
  and a `validation.md`; `releases/current` points to the one in use.
  `MANIFEST` records: the csel_tuner and MPICH commits, the MPICH pull
  requests the file needs (e.g. `msg_size` conditions, the reserved set
  names), the environment it assumes (CVARs such as
  `MPIR_CVAR_ENABLE_GPU_COLL`), the tree it was copied from and the sha256
  of its inputs, and the previous release with what changed.

Decisions and their reasons (why a run was retired, why a collective is
left at MPICH's default) go in your own notes or the README, not in the
csel_tuner repository: the repository documents the method only.

## 2. Programs and artifacts

| Step | Program | Reads | Writes | Kept in |
|---|---|---|---|---|
| build the server | `make -C server` (usage.md §3) | the MPICH under test (`MPICC`) | `server/mpisrv` | the csel_tuner checkout; rebuild per MPICH |
| check the launch | `bin/check_server_launch` (§5) | site file | `DRIVE CHECK PASSED` | the run's notes |
| check the algorithms | `bin/check_catalog_algorithms` (§5) | catalog, site file | `ok` / `error` / `crash` / `hang` per algorithm and layout; `exclude` and `unavailable` lists | the run's notes; `exclude` goes to `--exclude-algs` |
| check the switch | `bin/generate_plan_sets --set switch`, `run_plan_set`, `score_plan_results switch` (§9) | site file | `SWITCH CHECK PASSED` | the run's notes |
| plan | `bin/collmodel --plan` (§6.7) | the catalog (`coll_algorithms.txt`) | the units, their algorithms by stage, the trees each stage needs (stdout) | `runs/.../run.sh` as a comment |
| tune parameters | `bin/algoparam` (§6.8) | catalog, allocation | collparam/2 file (param trees), journal | `params/<date>/` |
| measure | `bin/collmodel` (§6.1, §6.7) | catalog, param trees, inner selection, earlier model | collmodel/7 model file, journal | `runs/<date>-<tag>/` |
| inner selection | `bin/colltree` | the model so far | tuning JSON for the next stage's launches | `runs/<date>-<tag>/innerK.json` |
| combine | `bin/collmodel --merge` (§6.7) | model files of split jobs or a chain of includes | one self-contained model file | `runs/<date>-<tag>/` |
| tree | `bin/colltree` (§7) | the current models (`models/index.tsv`) | `selection.json`, report (regret, algorithms, stale and variant lines) | `trees/tNNN/` |
| validate | `bin/generate_plan_sets --set validate`, `run_plan_set`, `check_plan_results`, `score_plan_results validate` (§9) | the tuning file, a model | result directories, a report | `releases/<date>/validation.md` (report), the results beside it |
| release | copy, write `MANIFEST` | a tree, its validation | `releases/<date>/` | `releases/` |
| use | MPICH | `selection.json` | — | `MPIR_CVAR_COLL_SELECTION_JSON_FILE`, or spliced into MPICH's `coll_selection.json` (`colltree --into`) |

Three of these artifacts feed back into measuring, and the model records
each by hash so a later step can tell what it was measured under:

- a **param tree** (`--param-map`): the algorithm is measured at the tree's
  parameters and the tree is part of its identity (`@algo recexch
  map=tree@<hash>`); a new tree is a new algorithm;
- an **inner selection** (`--inner-selection`): a compositional algorithm
  (`smp`, `nb`, `buffer_swap`) is measured with that tuning file loaded for
  its inner calls, and the file is part of its identity (`@algo smp
  inner=<hash>`);
- an **earlier model** (`--model`): the new file includes it by relative
  path and sha256, so the chain must stay together and unchanged.

## 3. An end-to-end campaign, by example

The example system, `mysite`, has 8 nodes of 64 cores and 4 GPUs per node.
The goal is one tuning file for bcast, ibcast, allgather, reduce and
allreduce, on host and device buffers, for communicators up to the whole
machine. Commands run from the csel_tuner checkout; `$T` is `$TUNING`.

### 3.1 Prepare the system

1. **MPICH.** Build the MPICH the file is for (ch4, and `--with-ze` or
   `--with-cuda` for device buffers), and note its commit. The tuning file
   is for this build: its catalog decides the algorithms and restriction
   sets, and its features decide what the file may use (usage.md §1).
2. **Site file.** Write `launch/sites/mysite.sh` (usage.md §4): cores per
   node, sockets, NICs per socket, `MPICH_PREFIX`, the GPU runtime and
   devices, `MPISRV_CVAR_SWITCH=1`, and a `launch()` if the launcher is not
   `mpiexec`.
3. **Server.** Build `mpisrv` against that MPICH, with the GPU backend
   (a GPU build measures host buffers too):

   ```sh
   make -B -C server MPICC=$MPICH_PREFIX/bin/mpicc GPU=ze
   ```
4. **Check the launch.** On two nodes of an allocation:

   ```sh
   SITE=mysite python3 bin/check_server_launch /tmp/drive --nodes 2 --ppn 64
   ```

   It must end with `DRIVE CHECK PASSED`; also read the server's
   `topology_warnings` and fix the site file rather than ignore them.

### 3.2 Plan

```sh
CAT=$MPICH_SRC/src/mpi/coll/coll_algorithms.txt
COLLS=bcast,ibcast,allgather,reduce:all,allreduce:all
bin/collmodel --plan --colls $COLLS --launch host,gpu --catalog $CAT
```

The plan lists the units (each collective in each variant and launch kind:
`reduce:all` and `allreduce:all` give every in-place setting), each
unit's algorithms by stage, and which trees each stage needs. Stage 1 is
every plain algorithm and is independent per unit; a compositional
algorithm comes at the stage after the trees its inner calls select from
are complete (with MPICH's catalog, e.g. host bcast `nb` at 2 and `smp`
at 3, host allreduce `smp` at 4, gpu `buffer_swap` at 4 and `smp` at 5).
The largest stage listed is the number of measuring steps. Decide how to
split stage 1 into batch jobs (by collective or launch kind; any split
merges later) and copy the plan into the run's `run.sh` as a comment.

### 3.3 Tune parameterized algorithms

circ_graph's `chunk_size` and `q_len` and the radix algorithms' k depend on
the message size and the layout; `algoparam` tunes them into a param tree
per algorithm, per launch kind, on the allocation the selection run uses
(usage.md §6.8; the campaign and its reports: param_trees.md). Plan the
launches, measure, then repeat on the survivors in a second launch:

```sh
P=$T/params/20261201; mkdir -p $P
bin/algoparam --plan --algs all --nodes 8 --ppn 64 --req-s 0.05 --max-node-h 4 --out x.model
bin/algoparam --algs all --catalog $CAT --site mysite --nodes 8 --ppn 64 \
    --out $P/host1.model --log $P/host1.journal > $P/host1.report
bin/algoparam --algs all --catalog $CAT --site mysite --nodes 8 --ppn 64 --model $P/host1.model \
    --out $P/host.model --log $P/host2.journal > $P/host2.report
bin/algoparam --algs all --launch gpu --catalog $CAT --site mysite --nodes 8 --ppn 4 \
    --out $P/gpu1.model --log $P/gpu1.journal > $P/gpu1.report
# ... and its second launch into $P/gpu.model; then MANIFEST, and params/current -> 20261201
```

Read each report (param_trees.md §3–4): the worst regret of the kept set
after the screen, and the tree's regret against the default. The nonblocking
twins take their blocking twin's tree. Skipping this step leaves every
algorithm at its CVAR defaults.

### 3.4 Stage 1: every plain algorithm

Host buffers run one rank per core, device buffers one rank per GPU, so
each launch kind is a launch of its own with its own `--ppn`, and a chain
of files of its own until the end. Make the run directory and measure
stage 1 of every unit, one launch kind per batch job:

```sh
R=$T/runs/20261201-e2e; mkdir -p $R/jobs
PM=$T/params/current
bin/collmodel --colls $COLLS --launch host --algs all --max-stage 1 --catalog $CAT --param-map $PM/host.model \
    --site mysite --nodes 8 --ppn 64 --log $R/host-s1.journal --out $R/host-s1.model
bin/collmodel --colls $COLLS --launch gpu --algs all --max-stage 1 --catalog $CAT --param-map $PM/gpu.model \
    --site mysite --nodes 8 --ppn 4 --log $R/gpu-s1.journal --out $R/gpu-s1.model
```

- Each unit gets its own journal in `host-s1.journal/`, its own budget
  (`--budget-h`, optional) and a `done` record. In a batch job, add
  `--deadline` (the walltime minus a few minutes) and `--resume` when the
  journal exists, and submit the job again until every unit is done
  (usage.md §6.5); each resubmission is a line in `ledger.tsv`.
- `--param-map` takes each mapped algorithm's tree for the unit's
  collective and launch kind (a twin: its twin's) and lists the tuned
  algorithms left at their defaults. `--import-params` reuses the param
  campaign's measurements of the mapped algorithms instead of measuring
  them again (same MPICH, same allocation).
- A launch kind split further (by collective, say) writes separate files
  and journals; combine them with `bin/collmodel --merge A.model --merge
  B.model --out $R/host-s1.model`.
- Check the stderr of each unit: the precheck lines (left-out algorithms,
  undecided conditions), the restriction sets with their algorithms, and
  how each set stopped.

### 3.5 Later stages: compositional algorithms

Each stage k measures its algorithms with a tree of the stages below k
loaded for their inner calls. The tree is built from both launch kinds,
because a device-buffer call can continue in the host sets (after
`buffer_swap`, or where a `-gpu` set falls back):

```sh
bin/colltree $R/host-s1.model $R/gpu-s1.model --out $R/inner1.json
bin/collmodel --model $R/host-s1.model --colls $COLLS --launch host --algs all --max-stage 2 \
    --inner-selection $R/inner1.json --catalog $CAT \
    --site mysite --nodes 8 --ppn 64 --log $R/host-s2.journal --out $R/host-s2.model
bin/collmodel --model $R/gpu-s1.model --colls $COLLS --launch gpu --algs all --max-stage 2 \
    --inner-selection $R/inner1.json --catalog $CAT \
    --site mysite --nodes 8 --ppn 4 --log $R/gpu-s2.journal --out $R/gpu-s2.model
bin/colltree $R/host-s2.model $R/gpu-s2.model --out $R/inner2.json
# ... stage 3 with inner2.json, and so on to each launch kind's largest stage of the plan
bin/collmodel --merge $R/host-s4.model --merge $R/gpu-s5.model --out $R/e2e.model   # self-contained
```

- No `--param-map` after stage 1: a model measured at a tree measures at
  it in every later run (`--model`).
- `host-s2.model` includes `host-s1.model` and holds only the units that
  grew. A stage with nothing to add for a unit leaves it as it was.
- collmodel refuses an algorithm whose inner trees the file lacks, and
  stops if an inner call could itself reach a compositional algorithm (the
  two-stage check).
- `colltree` prints `stale:` lines where its new choices for a
  compositional algorithm's inner calls differ from the tree it was
  measured under, each with the collmodel command that measures it again.
  Run those before the final tree, or record why not in the index's
  caveats.
- The merged `e2e.model` is what the index points to; the stage files stay
  in the run directory as its record.

### 3.6 Register the models

Add the rows for the run to `models/index.tsv` (§1): each collective
group and launch kind, `runs/20261201-e2e/e2e.model`, its `sha256sum`, the
run, the csel_tuner and MPICH commits. The index, not the newest file in
`runs/`, decides what the next tree uses.

### 3.7 Build the tuning file

```sh
N=$T/trees/t001; mkdir -p $N
cat > $N/recipe.sh <<EOF
bin/colltree $T/runs/20261201-e2e/e2e.model --out $N/selection.json
EOF
sha256sum $T/runs/20261201-e2e/e2e.model > $N/inputs.lst
bash $N/recipe.sh 2>&1 | tee $N/report.txt       # recipe.sh holds the expanded paths
```

colltree builds every collective and variant of the selected units into
one file, host sets and `-gpu` sets together (usage.md §7). Its report
gives per collective the tree size, the predicted regret, the algorithms
used, the variants without a unit (user ops are not measured by design;
their calls reach set 0), and `stale:` lines. With models from several
runs, give every current file of the index; a unit in two files merges,
and colltree reports each merge. Options that shape the file (`--node-aware`,
`--max-depth`, `--guard-above`, `--size-condition`, `--format`) go in the
recipe; choose them for the MPICH the file is for.

### 3.8 Validate

A model is built from forced measurements, and the same algorithm can run
at different speeds when MPICH selects it through a file, so every release
is checked live with the file loaded (usage.md §9):

```sh
V=$T/releases/20261205/validate
# MPICH's own selection and the new file, at points across collectives and sizes
python3 bin/generate_plan_sets --set live --l-ops bcast,ibcast,allgather,reduce,allreduce,allreduce:inplace \
    --nodes 8 --ppn 64 --out $V/plans/live
SITE=mysite bin/run_plan_set $V/plans/live $V/results/live-base 3600
SITE=mysite MPIR_CVAR_COLL_SELECTION_JSON_FILE=$T/trees/t001/selection.json \
    bin/run_plan_set $V/plans/live $V/results/live-new 3600
python3 bin/score_plan_results compare --base $V/results/live-base --new $V/results/live-new
```

`compare` reports T(new) / T(base) per collective and size band and the
points slower than 1.2x; a second base run (`--noise`) gives the noise
floor. Run it with `LAUNCH=gpu` too for device buffers. For a collective
measured in a run of its own (a model file of one unit), the `validate`
set also scores the file against the fastest of every algorithm at random
points the builder did not choose (`generate_plan_sets --set validate`, three
`run_plan_set` runs, `score_plan_results validate`). Write the summary, and any
collective where the file loses, into `validation.md`.

### 3.9 Release

```sh
D=$T/releases/20261205
cp $T/trees/t001/selection.json $D/
$EDITOR $D/MANIFEST $D/validation.md
ln -sfn 20261205 $T/releases/current
```

A collective that validation shows losing is rebuilt without it (colltree
`--colls`), so MPICH keeps its own selection there; say so in `MANIFEST`.

### 3.10 Use the file

```sh
export MPIR_CVAR_COLL_SELECTION_JSON_FILE=$T/releases/current/selection.json
export MPIR_CVAR_ENABLE_GPU_COLL=1        # if MANIFEST says the file assumes it
mpiexec ... ./app                          # leave the collectives' algorithm CVARs at auto
```

`MPIR_CVAR_DUMP_COLL_ALGO_COUNTERS=0` makes rank 0 print which algorithms
ran. The file replaces MPICH's sets of the collectives it has and leaves
the rest at their defaults. To make it MPICH's built-in default instead,
build a compact tree spliced into the source (`colltree --into
$MPICH_SRC/src/mpi/coll/coll_selection.json`, usage.md §7).

## 4. After the first release

| Event | What to do |
|---|---|
| A new MPICH algorithm, or a new restriction | a new run that adds it: `collmodel --model <current model> --algs <new> --colls ...`; re-add compositional algorithms that colltree reports stale; update the index, tree, validate, release |
| Validation shows a weak layout region | a new run with `--model` and `--layouts` for that region |
| Some collectives need remeasuring (a fix in MPICH, a bad job) | a new run of those collectives with `--model`: its file includes the old one, its blocks replace the old measurements where they measured (usage.md §6.2, "Rerun a subset"); retire the old index rows for those groups |
| A new param release (a refit, a new campaign) | a new `params/<date>/`; the mapped algorithms under the new trees are new algorithms, so measure the units that use them again in a new run and name the release in `models/index.tsv` |
| A new MPICH build of the same code on the same system | build `mpisrv` against it and validate the current release on it; measure again only if validation loses |
| A larger allocation, or another system | a new campaign: a model is of one allocation shape and one system (the tree extrapolates beyond the largest communicator only crudely, `colltree --guard-above`) |
| Anchor drift warnings when adding to a model | the nodes or the system changed between jobs; compare with a validation, and if layouts moved, measure from scratch rather than mix |

Every one of these ends the same way: a new tree from the index, a live
validation, and a new dated release that names the one before it.
