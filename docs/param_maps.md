# Param maps: the rules, their calibration and validation

A param map gives a parameterized algorithm its parameters per call,
theta\*(p, m[, ppn]), from a rule and a few site constants (design.md §12
for the mechanism, usage.md §6.8 for `bin/algoparam`). This guide lists the
rules, what their constants mean, how to calibrate them on a new system and
how to validate the result. It is method only: the constant sets in the
rule modules (`DEFAULTS`) are one site's calibration, a starting point and
the synthetic tests' truth, not values to trust elsewhere.

## 1. Common to the rules

- **Node scopes.** Every rule below except circ_graph keeps two constant
  sets, `single` (one-node layouts, 1 x ppn) and `multi` (several nodes).
  The set is picked by the layout's node count, and colltree splits a
  mapped leaf on `num_nodes(1)` where the two give different theta. The
  sets are fitted separately and never merged: a set fitted on one scope
  generalizes badly to the other.
- **Memory kinds.** Host and device buffers are separate calibrations
  (`--launch`), as for circ_graph.
- **Twins.** A nonblocking algorithm with the schedule of a blocking one
  takes the blocking twin's map (the same constants; each writes its own
  parameters through its own CVARs). Only the blocking twin is calibrated;
  algoparam writes the twins' units too (`--no-twins` skips them). The
  assumption is checked only live (§4).
- **Equivalent values.** A rule writes one value per class of equivalent
  ones, and the fit treats the class as one theta: a chunk <= 0, >= m or
  below one element is one block (written 0); k >= p acts as k = p (flat,
  written p); kary k >= p - 1 and knomial k >= p are flat trees, and flat
  knomial_1 and knomial_2 differ in child order only; at p <= 2 every tree
  is the same.
- **Forms.** Some rules have several forms (a constant, two regimes by
  message size, a model). The fit fits each and keeps the simplest whose
  p98 regret is within 5% of the best: run-to-run noise is a few percent at
  the median and more at the tail, and a more complex form that wins by less
  than that is fitting noise. `--set form=...` (radix) or a fixed constant
  forces a choice.
- **Fit.** The regret of a theta at a cell (layout, size) is its time over
  the best measured theta's time at that cell; the fit minimizes the p98
  regret over the calibration cells, then the mean log regret. Equivalent
  theta measured in one launch count as one (the least time); repeats in
  separate launches as their geometric mean. A rule's chunk between measured
  ones takes the nearest in log2; a constant set whose theta was not
  measured at more than 5% of the cells is skipped.

## 2. The rules

### ring (F3): ibcast and ireduce `tsp_ring`

A chain 0 -> 1 -> ... -> p-1 of n blocks takes p - 2 + n rounds, so the one
block MPICH defaults to costs about p - 1 times the whole message, and the
best block shrinks as the chain gets longer.

```
chunk_size = clamp(pow2(sqrt(A m / (p-1)^P)), F, C); one block (0) when >= m
```

| constant | meaning |
|---|---|
| A | bytes per round traded against blocks: larger A, larger blocks |
| F, C | the floor and the cap of the chunk |
| P | 1: the chain's depth term (form `sqrtp`); 0: circ_graph's shape (`sqrt`) |

Parameters: `chunk_size` (`RING_CHUNK_SIZE`); ireduce also writes
`buffer_per_child` 0 (`TREE_BUFFER_PER_CHILD`, no effect on a chain).

### tree (F2): trees by message size

```
m <  m0: tree_type = tts, k = ks, chunk_size = Cs
m >= m0: tree_type = ttl, k = kl, chunk_size = clamp(pow2(sqrt(A m)), F, C)   (A = 0: Cs)
```

| constant | meaning |
|---|---|
| m0 | the size from which the large-message tree applies (0: always; 2^40: never) |
| tts, ks / ttl, kl | tree type (`kary`, `knomial_1`, `knomial_2`) and radix of each regime; k = 0 is flat, kary k = 1 a chain |
| A, F, C | the chunk of the pipelined algorithms from m0 on (form `tree2_chunk`; `tree2`: A = 0) |
| Cs | the chunk below m0: the algorithm's MPICH default, not fitted |
| nb | `is_non_blocking` (bcast) |

| algorithm | parameters written | twins |
|---|---|---|
| bcast tree | tree_type, k, is_non_blocking | |
| bcast pipelined_tree | tree_type, k, is_non_blocking, chunk_size, recv_pre_posted = 0 | ibcast tsp_tree |
| allreduce tree | tree_type, k, chunk_size = 0, buffer_per_child = 0 | iallreduce tsp_tree |
| ireduce tsp_tree | tree_type, k, chunk_size, buffer_per_child = 0 | |

- The large-message tree is fitted, not assumed: a chain wins on sparse
  layouts (one rank per node), a 4-nomial or binary tree with chunks on
  dense ones, so the calibration needs both (§3).
- The blocking allreduce tree does not pipeline (each chunk goes up and
  down before the next), so it has no chunk, and its twin iallreduce
  tsp_tree, which does pipeline, gets chunk_size 0 (MPICH's default) from
  it. Whether iallreduce tsp_tree wants a chunk of its own is open (§4).
- The topology tree types are left out: they need a coordinates file
  (`MPIR_CVAR_COORDINATES_FILE`), without which they are a chain or crash
  (R1), and their cached tree ignores k.
- recv_pre_posted and buffer_per_child are written 0: neither changed the
  best theta where it acts.

### radix (F1): the radix k

| form | constants | k |
|---|---|---|
| const | K | K |
| two | Ks, Kl, m0 | Ks below m0, Kl from m0 on |
| count | a, B, g | argmin over the candidates of R + a msgs + (m / B)(vol + g red) |
| topo | a_loc, Bnet, r, g, w, h, mm | argmin of the topology model (below) |

K = 0 is flat (k = p). The candidates of the argmin forms are 2, 3, 4, 5,
6, 8, 16, 32 below p, and p. The recexch algorithms also have
`spr` (`single_phase_recv`, 0 or 1), a constant of each scope.

- **count model:** R, msgs, vol, red are the rounds, messages, bytes and
  local copy or reduction bytes per rank of the algorithm's schedule at
  (p, k), in units of m (`csel_tuner/sched_model.py`, `counts`). a weighs a
  message against a round, B is the bytes worth one round, g weighs copies
  against sent bytes.
- **topology model:** the schedule replayed with ranks in node blocks of
  ppn (`features`): per phase a latency of 1 if a message crosses nodes,
  else a_loc; mm per message of the busiest rank; the busiest node's
  cross-node bytes over Bnet; the bytes sent, by the busiest node (w = 1)
  or rank (w = 0), over Bloc = r Bnet; plus g per reduced byte and h per
  byte the call mallocs (allreduce recexch above 8K before
  pmodels/mpich#8203, R3), both scaled by
  the ranks sharing a node when w = 1. Units: one network latency. It needs
  ppn, so colltree also splits such a leaf on `ppn`.

| algorithm | schedule | parameters | twins |
|---|---|---|---|
| allreduce recexch | recursive exchange | k, single_phase_recv | iallreduce tsp_recexch, tsp_recexch_single_buffer, tsp_recexch_multiple_buffer |
| allgather recexch_doubling | recursive exchange, doubling | k, single_phase_recv | iallgather, iallgatherv tsp_recexch_doubling |
| allgather k_brucks | brucks | k | iallgather, iallgatherv tsp_brucks |
| alltoall k_brucks | brucks | k | ialltoall tsp_brucks (also buffer_per_phase = 0) |
| igather tsp_tree | knomial_1 gather | k | |
| iscatter tsp_tree | knomial_1 scatter | k | |

- allgather recexch k > 8 needs an MPICH with pmodels/mpich#8205; before
  it, such k fail an assertion unless p is a power of k (R4). Calibrate it
  on such an MPICH, or fix its k <= 8 with `--set`.
- allreduce recexch's best k was shaped by its per-call allocation (R3,
  fixed by pmodels/mpich#8203): calibrate it on an MPICH with the fix, where
  the topology model's h should fit to 0.

### scatterv_allgatherv (F4): ibcast `tsp_scatterv_allgatherv`

```
scatterv_k = SK;  allgatherv_k = AKs below m0, AKl from m0 on   (const form: AKs = AKl)
```

0 is flat (k = p). `tsp_scatterv_recexch_allgatherv` is the same function
with the same CVARs and takes the map as a twin. scatterv_k < 2 and
allgatherv_k <= 1 are refused (an assertion; a schedule that never
finishes building). Composing allgatherv_k from the radix rule's allgather
map at m/p did not beat constants and is not offered.

### circ_graph

design.md §12; one constant set for both node scopes.

### Left at MPICH's defaults (no rule)

- **ialltoall tsp_scattered** (F5): the in-flight window (`bblock`,
  `batch_size`) pays at single cells but not as a rule on held-out layouts;
  the default is safe. The same holds for ialltoallv/ialltoallw
  tsp_scattered and tsp_blocked.
- barrier k_dissemination and recexch, allgather recexch_halving, allreduce
  k_reduce_scatter_allgather and recursive_multiplying, ireduce_scatter(_block)
  tsp_recexch, ibcast tsp_scatterv_ring_allgatherv: tuning gained too little
  over the defaults.
- The flags recv_pre_posted, buffer_per_child and buffer_per_phase, and the
  hidden topology CVARs.

## 3. Calibrating on a new system

One algoparam run per blocking twin (or orphan) and memory kind, at the
node count the tuning file serves (usage.md §6.8). What to measure:

- **Layouts.** Single node: the full node (1 x ppn). Several nodes: one
  dense **and** one sparse layout at the target node count, N x ppn and
  N x 1 (the default rows `1xP`, `NxP`, `Nx1`). Two dense layouts
  generalize badly to sparse ones: the large-message tree, the ring chunk's
  p term and the topology model's constants all differ between them.
- **Sizes.** 8 B to 64 MiB in steps of 16 (`--sizes`; the default rows);
  reductions stop at 8 MiB, where the largest sizes cost the most and add
  little. Per-rank-block collectives stop where m p exceeds the server's
  buffers (`--max-m`).
- **Points per cell** (each rule's `candidates`): the MPICH default, then
  - ring: one block and chunks m/2 .. m/16 and 4K .. 4M below m;
  - tree: every tree type with k in 1 (kary), 2, 3, 4, 8, 16 and flat, at
    the default chunk; bcast also the default tree with blocking sends up to
    128K; the pipelined algorithms the chunks above with kary 1, kary 2,
    knomial_1 2 and knomial_1 4;
  - radix: every candidate k (and both single_phase_recv for recexch);
  - scatterv_allgatherv: scatterv_k in 2, 3, 4, 8, p times allgatherv_k in
    the radix candidates.
- **Repeats.** Two calibrations in separate launches, fitted together:
  `--refit a.model --refit b.model` (each launch's equivalent theta count as
  one, the launches as a geometric mean). Expect a few percent run-to-run
  noise at the median and 10-20% at p90; the 5% form tolerance rests on
  that.
- **Reading the report.** algoparam prints per scope the rule's regret and
  the MPICH default's on the cells, each form's p98, and per cell the best
  theta, the rule's and their regrets. A rule within noise of the default
  everywhere gains nothing; a cell where the rule is far off is often a
  missing candidate (a tree measured without chunks, say).
- A scope the allocation cannot reach (multi on one node) keeps the rule's
  defaults; the report says so.

## 4. Validating

Calibration cells fit the constants; validation scores them elsewhere:

- **Held-out layouts**, never used in the fit: dense and sparse, on one
  node and on several, including node counts between the calibration's and
  the target. Measure every candidate theta there (a calibration with
  `--rows` naming those layouts, into a file of its own), then score the
  calibrated map at them, its constants as they are:
  `algoparam --op OP --alg ALG --refit heldout.model --score maps.model`.
- **Regret** = time / best time over theta at the same cell. Judge by the
  p98 and the max over the held-out cells (with a few sizes per layout the
  p98 is close to the max), and compare with the MPICH default and with the
  per-layout oracle (the best constant theta per layout), which the score
  prints beside the map's: the rule should be near the oracle and well
  below the default.
- **Live check of the twins.** The twins take their blocking twin's map
  untested: measure ibcast tsp_tree and iallreduce tsp_tree at the map and
  at their defaults (collmodel `--param-map`, or run_plan_set with a tuned
  file against the default) before trusting their leaves.
- **allreduce recexch** maps fitted on an MPICH before pmodels/mpich#8203
  (R3) do not carry over to one with it: its best k changes with the
  allocation cost. Calibrate on the MPICH the tuning file is for.
- The selection's validation (design.md §11, usage.md §9) then scores the
  tuning file with the maps in it.

## 5. MPICH issues that affect calibration

Named by the studies' reproducer ids; the reproducers are with the
studies, not in this repo.

| id | issue | effect here |
|---|---|---|
| R1 | bcast tree / pipelined_tree, allreduce tree, ireduce tsp_tree with `tree_type=topology_wave` and no coordinates file: SIGSEGV | the topology tree types are not measured |
| R3 | allreduce recexch mallocs (k - 1) or 2 (k - 1) buffers of m per call above 8K (fixed by pmodels/mpich#8203) | before the fix the best k encodes that cost (the topology model's h) |
| R4 | allgather recexch k > 8 asserts (assertion builds) unless p is a power of k (fixed by pmodels/mpich#8205) | without the fix, a calibration aborts at such k: use an MPICH with it |
| R5 | bcast pipelined_tree, flat knomial_1 with small chunks at 64 MiB on one node: intermittent request-counter assertion | a calibration launch may abort there: rerun it, or leave 64M out of `--sizes` for that rule |
