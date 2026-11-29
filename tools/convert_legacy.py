#!/usr/bin/env python3
"""Convert model files of earlier formats into one collmodel/6 file (the only format the library
and the tools read).

    tools/convert_legacy.py OLD... --out NEW.model [--inner-selection F1.json]

OLD is one of:
    a collmodel/5 JSON file             its units
    a collmodel/4 JSON file             one unit; its tags from its op and mem, and inplace and
                                        counts from its last job that records them
    MODEL3[:JOURNAL]                    a collmodel/3 file (stage 1, then stage 2) with the journal
                                        of its run; a stage-2 file needs --inner-selection (the
                                        stage-1 tuning file it ran with); consecutive /3 files
                                        build one unit
    a collmodel/6 file                  its units (includes flattened), e.g. to combine them

The units of all inputs go into NEW; a unit in two inputs must be the same in both. A unit of fit
version 1 (no penalty a(m) stored) stays version 1, so the tools refit it on load exactly as they
did reading the JSON file; any later save stores the penalty. docs/model_file.md, "Converting
older files".
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

from csel_tuner.layouts import axis_values  # noqa: E402
from csel_tuner.coll_algo import catalog_entry, coll_algo, file_hash  # noqa: E402
from csel_tuner import model_file  # noqa: E402
from csel_tuner.variant import default_tags, select_variant, tag_str  # noqa: E402
from v6 import variant_from_v6  # noqa: E402

FORMAT_V5 = "collmodel/5"       # JSON: {"format", "units": [unit]}
FORMAT_V4 = "collmodel/4"       # JSON: one unit, its tags from op and mem
FORMAT_V3 = "collmodel/3"       # JSON: stage files of collmodel 0.2, with their journals


def v4_tags(d):
    """A collmodel/4 file's tags: its op and mem, and inplace/counts from its last job that has them
    (collmodel --inplace and --counts came shortly before collmodel/5)."""
    job = next((j for j in reversed(d["data"]["jobs"]) if "inplace" in j or "counts" in j), {})
    return default_tags(d["op"], d.get("mem", "host"), bool(job.get("inplace")), job.get("counts") or "uniform")


# ---- collmodel/3 ---------------------------------------------------------------

def alg_cvar(op):
    return "MPIR_CVAR_%s_INTRA_ALGORITHM" % op.upper()


def req_alg(req, op):
    """The algorithm a journaled request forces (bin/collmodel's req_alg)."""
    alg = req.get("alg") or req.get("cvar." + alg_cvar(op), "auto")
    return "buffer_swap" if alg == "auto" and "cvar." + alg_cvar(op) in req else alg


def import_v3(model, path, d, log, inner_selection):
    """Add a collmodel/3 stage file and its journal to model (None: a stage-1 file starts one);
    returns the model."""
    op = d["what"].split("-")[0]
    stage2 = d.get("stage") == 2
    if model is None:
        if stage2:
            sys.exit(f"{path}: a stage-2 file comes after its stage-1 file")
        n_hi, p_hi = d["domain"]["N"][1], d["domain"]["ppn"][1]
        layouts = [(n, q) for n, q, _ in d["layout_masks"]] or \
            [(n, q) for n in axis_values(n_hi) for q in axis_values(p_hi) if n * q > 1]
        model = select_variant(default_tags(op), layouts, d["domain"], d["conditions"])
        model.notes += ["precheck: " + n for n in d.get("precheck_notes", [])]
    elif d["conditions"] != model.conditions:
        sys.exit(f"{path}: other restrictions than the stage-1 file")
    inner = None
    if stage2:
        if not inner_selection:
            sys.exit(f"{path}: a stage-2 file needs --inner-selection (the stage-1 tuning file)")
        inner = coll_algo.auto(op, open(inner_selection).read())
    algos = {}
    for name, x in d["algorithms"].items():
        if name == "auto":
            continue
        keys = {k: ",".join(x[k]) for k in ("restrictions", "inner") if x.get(k)}
        if x.get("leaf"):
            keys["func_name"] = x["leaf"]
        entry = catalog_entry(op, name, keys)
        algos[name] = coll_algo(entry, inner=inner if entry.inner else None)

    def algo(name):
        if name not in algos:
            algos[name] = coll_algo(catalog_entry(op, name, {}))
        return model.model(algos[name])
    for name in algos:
        algo(name)
    model.masks = {(n, q): mk for n, q, mk in d["layout_masks"]}
    # journal: jobs, measurements, prechecks
    base = len(model.jobs)
    job_of_inner = {"inner_selection": file_hash(inner.tree) if inner else None}
    if log:
        jobs = -1
        for line in open(log):
            try:
                r = json.loads(line)
            except ValueError:
                break
            if "job" in r:
                model.add_job(dict(r["job"], end=r["time"], imported_from=log, **job_of_inner))
                jobs += 1
                continue
            if "req" not in r or jobs < 0:
                continue
            req, rep, job = r["req"], r["rep"], base + jobs
            model.jobs[job]["end"] = r["time"]
            alg = req_alg(req, op)
            n, q = req["p"] // req["ppn"], req["ppn"]
            if req.get("probe"):
                algo(alg).data.add_precheck(job, n, q, rep["status"] == "ok", rep.get("msg", ""))
            elif rep.get("status") == "ok" and alg != "auto":
                algo(alg).data.add_meas(job, n, q, req["m"], rep["t_us"], rep["wall_us"],
                                        anchor=req.get("tag") == "anchor", growth=req.get("tag") == "growth")
    else:
        print(f"{path}: no journal; the model has its curves but no measurements", file=sys.stderr)
        model.add_job(dict({"imported_from": path}, **job_of_inner))
    if not any(p["job"] >= base for _, p in model.records("precheck")):
        for n, q, ok in d.get("feasible", []):
            for name in d["algorithms"]:
                if name != "auto":
                    algo(name).data.add_precheck(base, n, q, name in ok, "")
    # curves: each (algorithm, layout) from the set of the layout's own mask, else set 0 (as
    # collmodel's store_curves); a stage-2 set's "auto" (the stage-1 file's choice) is not an algorithm
    pick = {}
    for x in d["sets"]:
        mask = x["mask"]
        for name in x["algs"]:
            if name == "auto":
                continue
            mod = x["model"]
            one = mod["models"][name] if "models" in mod else mod["model"]    # a one-algorithm set: collmodel/1
            for c in one["layouts"]:
                lay = (c["N"], c["ppn"])
                rank = 0 if model.masks.get(lay, 0) == mask else 1 if mask == 0 else 2
                if (name, lay) not in pick or rank < pick[(name, lay)][0]:
                    pick[(name, lay)] = (rank, c["log2_t"])
    for (name, lay), (_, c) in pick.items():
        algo(name).set_curve(lay, c, d["sizes"])
    model.runs.append({"mode": "import", "from": path, "journal": log or None, "meta": d.get("meta")})
    return model


# ---- main ------------------------------------------------------------------------

def file_format(path):
    """The model file format of path (model_file.format_of)."""
    try:
        return model_file.format_of(path)
    except OSError as e:
        sys.exit(f"{path}: {e}")


def convert(inputs, inner_selection=None):
    """[(source, variant)] of the inputs, in order."""
    out, v3, v3_path = [], None, None

    def end_v3():
        nonlocal v3
        if v3 is not None:
            out.append((v3_path, v3))
            v3 = None

    for spec in inputs:
        path, log = spec, None
        if not os.path.exists(path) and ":" in spec:
            path, _, log = spec.rpartition(":")
        fmt = file_format(path)
        if fmt == FORMAT_V3:
            v3 = import_v3(v3, path, json.load(open(path)), log, inner_selection)
            v3_path = path
            continue
        end_v3()
        if log:
            sys.exit(f"{spec}: a journal goes only with a collmodel/3 file")
        if fmt not in (FORMAT_V4, FORMAT_V5):
            sys.exit(f"{path}: not a model file of a JSON format ({fmt})"
                     + ("; tools/convert_v6.py converts it" if fmt == "collmodel/6" else ""))
        d = json.load(open(path))
        units = [(d, v4_tags(d))] if fmt == FORMAT_V4 else [(u, None) for u in d["units"]]
        for u, tags in units:
            try:
                out.append((path, variant_from_v6(dict(u, tags=tags) if tags else u, path)))
            except (KeyError, ValueError) as e:
                sys.exit(f"{path}: {type(e).__name__}: {e}")
    end_v3()
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", metavar="OLD", help="model files (MODEL3[:JOURNAL] for collmodel/3)")
    ap.add_argument("--out", required=True, help="the collmodel/7 file to write (*.model)")
    ap.add_argument("--inner-selection", metavar="F1.json",
                    help="the stage-1 tuning file a collmodel/3 stage-2 file ran with")
    a = ap.parse_args(argv)
    if any(os.path.abspath(p.partition(":")[0]) == os.path.abspath(a.out) for p in a.inputs):
        sys.exit("--out must not be one of the inputs")
    seen, units = {}, []
    for path, v in convert(a.inputs, a.inner_selection):
        text = model_file.dumps([v], created="-")
        if v.key() in seen:
            if seen[v.key()][1] != text:
                sys.exit(f"{path}: unit {tag_str(v.tags)} is also in {seen[v.key()][0]}, with other data")
            continue
        seen[v.key()] = (path, text)
        units.append(v)
    tmp = a.out + ".tmp"
    model_file.save(tmp, units)
    model_file.load(tmp)            # it reads back
    os.replace(tmp, a.out)
    print(f"{a.out}: {len(units)} units: " + "; ".join(tag_str(v.tags) for v in units))


if __name__ == "__main__":
    main()
