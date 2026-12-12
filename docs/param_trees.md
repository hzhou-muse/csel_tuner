# csel_tuner: param trees

How to tune the parameters of MPICH's parameterized algorithms (a pipeline
chunk, a radix, a queue length) on a system, and how to read the results.
Why it works this way is in [design.md](design.md) §12; the options are in
[usage.md](usage.md) §6.8; the file is in [model_file.md](model_file.md).

## 1. What gets tuned

`csel_tuner/param_candidates.py` lists, per (collective, algorithm), each
parameter with its CVAR (the catalog's `cvar_params`), MPICH's default and
the values to try. An algorithm's candidates are every combination of its
values, so two parameters give tens of candidates. The table also says how
a value acts at a point (`chunk`: 0 or at least m is one block; `radix`: at
least p acts as p; `JOINT` for parameters that act together, such as a
tree's type and k: kary k >= p-1 and knomial k >= p are flat), so a cell
measures each distinct form once; `VALID` drops combinations MPICH refuses
(knomial with k < 2). Enum values (`tree_type`) are names. It also lists
the **twins**: nonblocking algorithms that run a blocking algorithm's
schedule and take its tree under their own CVAR names.

To add an algorithm: a `TABLE` entry with its parameters (names and CVARs as
in `coll_algorithms.txt`; `algoparam --catalog` checks them), and a `TWINS`
entry for each nonblocking twin. Keep the values few: each one multiplies the
candidates. A value that MPICH refuses at some layouts is fine (it is
recorded as a failure and never chosen there), but one that hangs is not.

## 2. A campaign

1. **Plan.** `algoparam --plan --algs all --nodes N --ppn P --req-s SEC
   --max-node-h H` prints each algorithm's requests (screen and full grid,
   at most), its node-hours at SEC seconds per request (measure SEC once on
   the system: a short run's requests over its wall time), and the
   algorithms packed into launches of at most H node-hours. A launch that
   does not fit a job's walltime continues with `--log`, `--deadline` and
   `--resume`.
2. **Measure** each launch: `algoparam --algs ... --catalog CAT --site S
   --nodes N --ppn P --out params.model --log launch1.journal`, on the
   allocation the selection run will use (its layouts and size grid are the
   trees' domain). Algorithms with more candidates than `--cap` are
   screened first (§3).
3. **Repeat** on the survivors in a second launch (another job, ideally
   other nodes): `algoparam --algs ... --model params.model --out
   params2.model`. The fit takes each cell's least time over the launches,
   so a slow node in one launch does not decide a leaf.
4. **Device buffers**: the same with `--launch gpu` and one rank per GPU,
   into the same file or another; `--param-map` picks units by launch kind.
5. **Use**: `collmodel --param-map params2.model ...` for the selection
   run (usage.md §6.8), then colltree as usual.

Refit without measuring (`--algs ... --model params2.model --refit --out
params3.model`) to try other tree options (`--tie`, `--max-regret`,
`--features`). A tree is part of the identity of every algorithm measured
at it, so a refit that changes a tree means measuring the units that use it
again.

## 3. The screen and the survivors

The screen measures every candidate at a spread of layouts (by default 3
node counts x 4 ppn values of the allocation's) and every other size. A
candidate survives if it is within `--keep-tol` of the best at some screen
cell; if more than `--cap` do, a set cover on the total log regret picks
`--cap` of them. The MPICH default always survives, as the baseline of the
report. The line

```
  screen: C cells x K candidates; A within 5% of a cell's best somewhere, B kept (the default among them); worst regret of the kept set at the screen cells W
```

says how much the cap cost: W is the largest regret any screen cell has
with the kept set. W well above 1 means the cap drops candidates that win
somewhere: raise `--cap`, or check whether the screen layouts miss a
regime. The dropped candidates are in the fit's report (`screen.dropped`).

## 4. Reading the tree

```
  full: C cells (L layouts x S sizes) x K survivors
  tree: n leaves, depth d (unpruned u); regret against the best survivor per cell: geomean G p90 P max X; MPICH default: geomean ...
  tree@HASH: n leaves, t distinct theta, features ...; domain N [..], ppn [..], m [..]
```

- The tree's regret is against the best *survivor* at each cell, measured,
  so it includes noise; ties within `--tie` cost nothing. A max well above
  `--max-regret` means a failed or noisy cell; look at it in the data.
- The default's regret says what tuning gains. A geomean close to 1 there
  means the default is already good for this algorithm.
- Few distinct theta over many leaves: the tree separates regions that
  agree on most parameters; that is expected with several parameters.
- A param tree splits only on comm_size, num_nodes, ppn and msg_size, the
  conditions MPICH allows in a parameter tree; `--features` can narrow them.

## 5. In the tuning file

colltree writes each selection leaf of a mapped algorithm as `{}` and the
algorithm's tree as its own subtree, which MPICH combines with the
selection per communicator (an MPICH with parameter trees loads them):

```
params-<leaf function>-<mask>[-gpu]: tree@HASH of OP ALG (unit): L leaves, T distinct theta; P of the model's grid points lie past its domain ... and take its edge theta
```

The mask is the unit's input conditions, as in the set names (`-gpu` for a
gpu launch's unit); a `params-` leaf gives all of the algorithm's
parameters. P counts the selection model's grid points past the param
campaign's domain (a selection model of a larger allocation than the
campaign's). Past the domain the edge leaf's theta holds; a scaling rule
(`algoparam --scale`, an example shape for now) extends a numeric parameter
instead when colltree gets `--max-size` / `--max-nodes`.

Measuring launches set parameters by CVAR, which MPICH applies only to an
algorithm forced by its algorithm CVAR, as mpisrv forces the measured one;
inner calls take their parameters from the inner selection (design.md §12).

## 6. Checks before use

- The ground truth (`algoparam --synthetic`, tests/test_param_trees.py)
  checks the tool, not the system.
- On the system, compare the tuning file with the trees against one without
  them (plan sets, usage.md §9) at layouts the campaign did not measure.
- Keep the campaign's files and journals with the tuning artifacts
  (csel_campaign.md §1): a model measured at a tree names it by hash.
