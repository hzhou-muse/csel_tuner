# csel_tuner: the model file

The model file holds every measurement of a run with its provenance, and the
fits derived from them; collmodel writes it and adds to it, colltree reads
it. This document is its format reference; why the file is shaped this way
(data as the source of truth, variants, incremental models) is in
[design.md](design.md), sections 11 and 13. The reader and writer are
`csel_tuner/model_file.py`, the only code that reads or writes it.

## Two headers, one syntax

| Header | Holds | In memory |
|---|---|---|
| `collmodel/7` | a selection model file: per variant, the performance model of each algorithm (collmodel's output, colltree's input) | `select_variant` |
| `collparam/2` | a parameter file: per variant, the measurements of each tuned algorithm per candidate theta and the param tree fitted to them (bin/algoparam's output, `collmodel --param-map`'s input; design.md §12) | `param_variant` |

Files of earlier formats convert once (below); a tool given one stops with a
message naming the converter. A `collparam/1` file (the rule-based param
maps, removed) is refused.

A file is a list of blocks, each one variant of a collective (design.md
§15): the collective and every condition that defines a performance model,
its **tags**:

| Tag | Meaning |
|---|---|
| `coll` | the collective (`--op`, `--colls`) |
| `inplace`, `builtin_op`, `commutative` | the input conditions the requests had (`kinds.run_variant`): `inplace` where MPI allows `MPI_IN_PLACE`; `builtin_op`/`commutative` for the reductions (always 1: mpisrv sums with `MPI_SUM`) |
| `datatype` | mpisrv's element type: `int` for the reductions, `byte` otherwise |
| `counts` | v-operations only: the blocks' pattern (`--counts`) |
| `launch` | the launch kind (`--launch`): `host` (host buffers), `gpu` (device buffers with GPU_COLL) or `device` (device buffers without it) |

```
collmodel/7 created=2026-11-28T10:00:00Z
include base.model sha256=5e8f...          # another model file's variants (below)
---- tree 3fa2c1d09b7e4a55 ----            # a tuning file, verbatim, named by its hash
{...}
---- end
@unit coll=allreduce inplace=0 builtin_op=1 commutative=1 datatype=int launch=host
  layouts 1x2 1x3 ... 8x12
  domain {"N":[1,8],"ppn":[1,12],"m":[1,67108864]}
  conditions inplace pof2 hierarchical ...
  grid 1 2 3 4 ...
  mask 1x2 6144                            # nonzero layout masks
  job 0 {"start":...,"end":...,"hosts":[...],"library":"..."}
  run {"mode":"create","settings":{...},...}
  @algo binomial                           # the identity (coll_algo), then
    info {"leaf":null,"restrictions":[],"inner":[]}
    @fit                                   # the fit (algo_fit), and
      penalty intra 0.0 0.1 ...
      penalty inter -
      curve 2x4 2.181421 2.190931 ...
    @data                                  # the data (algo_data)
      meas 2 4 1 4406.8 0 - 269.7395 269.521 272.277
      precheck 1 2 1 0
  @algo circ_graph theta=chunk_size:65536,q_len:8
    info {...}
    @fit ...
    @data ...
  @algo recexch theta=single_phase_recv:0 map=tree@9c1e0b7d4a2f6e13
    info {...}
    map {"kind":"tree","params":["k"],...,"hash":"9c1e0b7d4a2f6e13"}
    @fit ...
    @data ...
  @algo smp inner=3fa2c1d09b7e4a55
    ...
@end
```

### General syntax

- One record per line; fields are separated by runs of blanks. The first
  word of a line is its kind. Indentation is for reading only: the reader
  strips it.
- A blank line, or a line whose first non-blank character is `#`, is
  ignored. A `#` anywhere else is ordinary text: data lines have no
  trailing comments (the `# ...` in the example above are annotations).
- Names (algorithms, conditions, hashes, parameters) never contain blanks;
  the writer refuses one that does.
- Small structured values are one-line JSON. A tag value is a bare word
  where it reads back as the same string, else JSON.
- Numbers are written as JSON writes them: an integer, or a decimal with a
  point or an exponent (`nan` and `inf` are refused).
- A layout is `NxPPN`: nodes x ranks per node, e.g. `2x4`.
- A file is a header, its `include` lines, then trees and blocks; a block
  is an `@unit` line, its unit lines, its `@algo` sections, then `@end`. An
  `@algo` section is its identity lines, then its `@fit` and `@data`
  sections. A gzipped file reads as it is.

### Header, includes, trees

| Line | Syntax | Meaning |
|---|---|---|
| header | `collmodel/7 created=<time>` (or `collparam/2 ...`) | the first non-comment line: the format and the UTC time the file was written (ISO 8601); the writer adds comment lines naming the columns of `meas` and `precheck` |
| `include` | `include PATH [sha256=HEX]` | the variants of another file of the same header; only before the first block |
| tree | `---- tree HASH ----` ... `---- end` | a tuning file, byte for byte: the inner selection of compositional algorithms, or the tree of an auto algorithm. HASH is the first 16 hex digits of its sha256; the reader checks it, so a hand edit cannot detach the algorithms that name it. Between blocks, once per file |

`PATH` is relative to the including file (or absolute), a bare word, or a
JSON string for a path with blanks. `sha256` is the 64 hex digits of the
included file's bytes; when given, a file that no longer matches is an
error (it changed after the include was written).

### Loading: includes and merging

**Includes** are read depth-first in their order (an included file's own
includes first), before the file's own blocks; a cycle is an error, and so
is a missing file.

**Blocks of one variant merge** (tag key: all the tags), in the order read:
a later block onto the earlier one (`coll_variant.merge`). So a variant's
measurements can be split over several runs and files, and a run appends
its block to a file without rewriting it:

- jobs and runs: appended (one equal to an earlier one is kept once, and
  the later block's job indices are mapped to it);
- each algorithm (coll_algo key): its measurements by (N, ppn, m, kind:
  plain, drift anchor, growth anchor): where the later block has any at a
  key, they replace all earlier ones there (repeats within a block stay);
  its prechecks by layout, the later's;
- curves never merge: the later block's fit is kept when its measurements
  cover every key of the earlier's (it was fitted on all of them, e.g. the
  whole variant written again), otherwise the curves are refit from the
  merged measurements (PCHIP through each layout's medians);
- layouts and domain: the union; masks: from the merged prechecks.

**No silent merges across files.** The loader reports each block merged
onto one from another file, and a warning when their jobs ran other MPICH
libraries (`library`, MPI_Get_library_version); colltree and collmodel
print them on stderr:

```
merge: bcast datatype=byte launch=host from rerun.model onto the unit of e2e.model
```

A file included twice (a diamond) merges onto itself, unreported. A last
block without `@end` (a write cut short) is left out, with a warning.

**Writing.** `model_file.save` writes a whole file; `append` adds one block
(and the trees the file lacks); `read` gives one file's include lines and
own blocks, nothing resolved. `collmodel --model X --out Y` writes Y as
`include X sha256=...` and appends each finished unit (the variant as the
run left it: X's data and the new measurements, which merges onto X's
when Y is read). `collmodel --merge Y --out Z` flattens: Z is
self-contained, one block per variant.

### Unit lines

| Line | Syntax | Meaning |
|---|---|---|
| `@unit` | `@unit KEY=VALUE ...` | starts a block: the variant's tags (table above) |
| `layouts` | `layouts NxPPN ...` | every allowed layout of the allocation, measured or not (the points colltree fits over) |
| `domain` | `domain {"N":[lo,hi],"ppn":[lo,hi],"m":[lo,hi]}` | the range the model covers: nodes, ranks per node, message size |
| `conditions` | `conditions NAME ...` | the restrictive conditions of the catalog (e.g. `inplace`, `pof2`): bit k of every mask is the k-th name |
| `grid` | `grid m ...` | the size grid of the fits, ascending (4 per octave up to the largest size; one rank's block for the collectives with a block per rank); `curve` and `penalty` values are per grid size. An algorithm whose fit has another grid has a `grid` line of its own |
| `mask` | `mask NxPPN BITS` | the conditions true at that layout, from the precheck, as a decimal bit mask over `conditions`; written only where nonzero |
| `note` | `note TEXT` | free text to the end of the line, one per note (e.g. a precheck finding) |
| `job` | `job K {json}` | the variant's job K, numbered from 0 in order: one launch of collmodel that measured into it (below) |
| `run` | `run {json}` | one collmodel run on the variant, in order: its settings, what it did and how it stopped (below) |

An algorithm is **left out** when its latest precheck failed at a layout
whose mask allows it: a failure its restrictions do not explain (for an
unrestricted algorithm, any failure). It is derived from the prechecks and
masks, never selected, and has no fit; the file does not list it.

### Algorithm lines

An `@algo` line starts an algorithm's section; the lines up to the next
`@algo` or `@end` belong to it. It has three parts, the parts of an
algorithm's model (design.md §13): the identity lines (`info`, a selection
file's `map`) right after `@algo`, then an `@fit` line and the fit's lines
(`grid`, `penalty`, `curve`; a parameter file's `fit`), and an `@data` line
and the measurements (`meas`, `precheck`). `@fit` and `@data` come in either
order, each at most once, and either may be missing: an algorithm with
curves but without data selects as one with both, but cannot be refit,
extended or merged with new measurements; one with data but no fit has no
curves (loading does not derive one; an algorithm left out or measured under
an earlier inner selection keeps its data without a fit on purpose). A line
outside its part is an error. collmodel writes every `@fit` as the refit of
its `@data` (`algo_fit.refit`, design.md §11.6), so `@fit` is a cache: a
file converted from an older format keeps its earlier curves until a run
writes the unit again.

| Line | Syntax | Meaning |
|---|---|---|
| `@algo` | `@algo KEY` | the algorithm's identity, its coll_algo key (design.md §13): its catalog name (e.g. `binomial`, `nb`, `buffer_swap`, or `auto`: MPICH's selection), then `theta=p:v,...` (the leaf parameters it ran at, values in JSON), `map=tree@HASH` (measured at a param tree; its `map` line), `inner=HASH` (a compositional algorithm: the tree of its inner calls; `inner=auto`: MPICH's built-in selection), `tree=HASH` (auto with a tuning file). An algorithm under another theta, param tree or inner selection is another algorithm. In a parameter file: the name only. A `map=RULE@HASH` (a rule-based param map, removed) is refused |
| `@fit`, `@data` | `@fit`, `@data` | start the fit's and the data's lines |
| `info` | `info {json}` | its catalog entry: `leaf` (the CSEL leaf function, or null for `MPIR_<Coll>_intra_<name>`), `restrictions` (condition names), `inner` (the inner calls of a compositional algorithm, `section@comm[k=v]`) |
| `map` | `map {json}` | a selection file: the param tree the algorithm was measured at (`map=tree@HASH` in its key), as `fit` below. A rule-based param map's line (`"rule"`) is refused |
| `fit` | `fit {json}` | a parameter file, under `@fit`: the param tree (design.md §12): `kind` (`tree`), `params`, `features` (of comm_size, num_nodes, ppn, msg_size), `domain` (`N` and `p` ranges, `ppn` values, `m` range, `launch`), `tree` (a leaf `{"theta": {...}}`, a split `{"cond": NAME, "le": T, "then": ..., "else": ...}`), `scaling` (rules past the domain's edge), `hash` (of all these), `report` (survivors, screen, regret; not hashed) |
| `grid` | `grid m ...` | its fit's grid, where it differs from the unit's |
| `penalty` | `penalty intra\|inter A ...` or `penalty intra\|inter -` | the non-power-of-two penalty a(m) of its layout model, one value per grid size, for single-node (`intra`) or multi-node (`inter`) layouts; `-`: nothing fitted for that class (below) |
| `curve` | `curve NxPPN V ...` | log2 of the time in µs at every grid size, at one layout where it was measured: the cross-layout prediction of the other fully measured layouts corrected by the residuals at its measured sizes (design.md §11.6), so measured sizes exactly and the others in the shape the other layouts show |
| `meas` | `meas N PPN M WALL JOB FLAGS [THETA] T ...` | one measurement (columns below) |
| `precheck` | `precheck N PPN OK JOB [MSG]` | one precheck: whether the forced algorithm ran at the layout (`OK` 1 or 0), the job, and MPICH's error message (the rest of the line) when it did not |

The reader checks that an `@algo` key is the one its lines give (an edited
`theta=` out of its canonical order, for one, no longer matches).

The columns of `meas`:

| Column | Meaning |
|---|---|
| `N`, `PPN` | the layout: nodes, ranks per node |
| `M` | the message size in bytes (one rank's block for the collectives with a block per rank) |
| `WALL` | the request's full server-side cost in µs: untimed first call, calibration, warm-up and every timed batch (a synthetic run bills it; a live run bills elapsed time) |
| `JOB` | the index of the `job` line that measured it |
| `FLAGS` | `-`, or in this order: `a` a drift anchor (an earlier point measured again), `g` a growth anchor (a fixed point for growth fits). The fit skips `a` and `g` points |
| `THETA` | a parameter file: the theta measured, `p:v,...` as in a key (values in JSON), in the form it acts at the point (a chunk that is one block is 0, a radix of at least p is p) |
| `T ...` | one value per timed batch: the batch's synchronized latency per call in µs (with `sync=call`, the slowest rank's mean call time; design.md §5.2). The fit takes their median |

### The JSON of `job` and `run`

A `job` holds the facts of one execution: `start`, `end` (Unix seconds),
`mode` (`live` or `synthetic`; `replay` in older files), `tool`, `hosts`, `library`
(MPI_Get_library_version), `launch` (`cmd`, `env`), `topology_warnings`,
`inner_selection` (hash of the tuning file loaded for inner calls),
`salvage`, `synthetic` (its seed and `--synthetic-cost` models; `replay` in older
files).

A `run` is one collmodel run on the variant (`unit_record`): `mode`
(`create`, `add`, `import`), `settings` (what shaped its requests: `op`,
`tags`, `algs`, `exclude_algs`, `mem`, `inplace`, `counts`, `nodes`,
`ppn_max`, `max_m`, `grid_nodes`, `batches`, `sync`, `seed`, `prune`,
`probe_m`, `compositional`, `max_stage`, `layouts`, `anchors`, `growth`,
`base` (hash of the `--model` file), `inner`, `param_trees`), `stop`,
`complete`, `node_h`, `n_measurements`, `jobs` (the indices of its jobs),
and by mode: `create` has `algs` and `sets` (per restriction set its
algorithms, stop, layouts, measurements, the builder's settings, estimate
and checks), `add` has `algs`, `layouts`, `anchors` (the drift check),
either may have `growth_anchors`. The journal (`--log`) keeps every job's
facts and settings together; `collmodel --resume` refuses a job whose
request-shaping settings differ from the journal's first job (except fewer
algorithms) and a journal whose jobs measured at rule-based param maps
(removed). algoparam's runs are `mode` `algoparam` with its settings, the
algorithms fitted and the requests sent.

## Leaf parameters, inner selections, the fit

An algorithm with `extra_params` in the catalog is measured at the leaf
parameters of the values the server ran with: mpisrv's info record lists
every global int and enum CVAR (`cvar_values`, enums by item name), and
each non-constant parameter takes `MPIR_CVAR_<COLL>_<cvar_param>`, as
MPICH's `maint/gen_coll.py` maps them. They are its `theta`; colltree
writes them into the leaves, so a tuning file runs an algorithm the way it
was measured, also under `--env` overrides. A boolean comes out as 0 or 1
(MPI_T reports it as an int). An algorithm without a theta (a synthetic run) gets
colltree's frozen table of the 2026-10 defaults. One measured at a param
tree records the parameters the tree does not set; colltree writes the
tree's theta in each leaf's region (design.md §12).

**The penalty.** An algorithm's model across layouts is a LayoutModel
(design.md §7) over all its curves:

```
T(N, ppn, m) = S(log2 N, log2 ppn, m) x (1 + a(m) s(p)),   p = N ppn
s(p) = 2 - p / 2^floor(log2 p) if p is not a power of two, else 0
```

S interpolates the curves in (log2 N, log2 ppn), single-node layouts only
among themselves. s(p) is 0 at a power of two, close to 1 just above one
and falls back to 0 at the next (s(5) = 0.75, s(6) = 0.5), so a(m) is how
much the algorithm loses just above a power of two at size m (0.5: up to
1.5x; it may be negative). It is fitted per class, `intra` (N = 1) and
`inter` (N > 1), by leave-one-out: for each a in a fixed grid (-0.3 to 3),
each measured layout inside the others' hull is predicted from the others,
the a with the least error is taken per size, then smoothed by a running
median over 3 sizes and clipped to [-0.5, 10]. A class has no penalty (`-`)
when no such inner layout has p off a power of two. This search is the only
costly part of the fit, so the file stores a(m) and a load builds the
LayoutModel from it; an algorithm without `penalty` lines has it fitted on
first use.

## Converting older files

The tools read only collmodel/7 and collparam/2. Convert older files once:

```sh
tools/convert_v6.py old.model --out new.model                              # collmodel/6
tools/convert_legacy.py old.json --out new.model                           # JSON collmodel/5 or /4
tools/convert_legacy.py bcast_s1.json:s1.log bcast_s2.json:s2.log \
    --inner-selection bcast_tuning_s1.json --out bcast.model               # collmodel/3 with journals
```

**collmodel/6** (the text format before this one: flat `@algo NAME`
sections, a nested `variant={...}` tag, per-measurement inner hashes and
`params` lines; the reader is `tools/v6.py`). The converter flattens its
includes (collmodel/6's rule: a later unit replaces an earlier one with the
same tags as a whole), flattens the tags, turns an algorithm's leaf
parameters into its key, and splits an algorithm measured under several
inner selections into one algorithm per selection (each curve goes to the
selection of the latest measurement at its layout). Curves stay as they
were. It refuses param-map units (tags `kind=param_map`) and algorithms
measured at a param map (removed; design.md §12).

**collmodel/5, /4, /3** (JSON). The units of all inputs go into one file (a
unit in two inputs must be the same). A collmodel/4 file is one unit; its
tags come from its `op`, its `mem`, and `inplace` and `counts` from its last
job that records them. A collmodel/3 file (stage 1, then stage 2;
consecutive files build one unit) needs the journal of its run, and a
stage-2 file the stage-1 tuning file it ran with. colltree builds the same
tuning file from the converted file as from the old one
(tests/test_convert.py).

**collmodel/1** (one algorithm, the output of `collmodel --alg` before
version 0.5) is no longer written or read: `--alg` is now `--algs` with one
algorithm, a variant with one model.
