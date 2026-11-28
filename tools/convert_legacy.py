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
import datetime
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from csel_tuner import modelfile  # noqa: E402
from csel_tuner.layouts import axis_values  # noqa: E402
from csel_tuner.model import FORMAT, Model, ModelFile, default_tags, tag_key, tag_str  # noqa: E402

FORMAT_V5 = "collmodel/5"       # JSON: {"format", "units": [unit]}
FORMAT_V4 = "collmodel/4"       # JSON: one unit, its tags from op and mem
FORMAT_V3 = "collmodel/3"       # JSON: stage files of collmodel 0.2, with their journals


def v4_tags(d):
    """A collmodel/4 file's tags: its op and mem, and inplace/counts from its last job that has them
    (collmodel --inplace and --counts came shortly before collmodel/5)."""
    job = next((j for j in reversed(d["data"]["jobs"]) if "inplace" in j or "counts" in j), {})
    return default_tags(d["op"], d.get("mem", "host"), bool(job.get("inplace")), job.get("counts") or "uniform")


def unit_dict(m, version):
    """The unit as collmodel/6 writes it, keeping fit version 1 (no penalty) as it came."""
    d = m.to_dict()
    if version == 1:
        d["fit"]["version"] = 1
        d["fit"]["penalty"] = {}
    return d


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
        model = Model(op, d["sizes"], layouts, d["domain"], d["conditions"])
        model.left_out = d.get("left_out", [])
        model.notes += ["precheck: " + n for n in d.get("precheck_notes", [])]
    elif d["conditions"] != model.conditions:
        sys.exit(f"{path}: other restrictions than the stage-1 file")
    inner = None
    if stage2:
        if not inner_selection:
            sys.exit(f"{path}: a stage-2 file needs --inner-selection (the stage-1 tuning file)")
        inner = model.add_inner_file(open(inner_selection).read())
    for name, x in d["algorithms"].items():
        if name == "auto":
            continue
        model.algorithms[name] = {"leaf": x["leaf"], "restrictions": x["restrictions"], "mask": x["mask"],
                                  "inner": x.get("inner", [])}
    model.masks = {(n, q): mk for n, q, mk in d["layout_masks"]}
    # journal: jobs, measurements, prechecks
    base = len(model.jobs)
    if log:
        jobs = -1
        for line in open(log):
            try:
                r = json.loads(line)
            except ValueError:
                break
            if "job" in r:
                model.add_job(dict(r["job"], end=r["time"], inner_selection=inner, imported_from=log))
                jobs += 1
                continue
            if "req" not in r or jobs < 0:
                continue
            req, rep, job = r["req"], r["rep"], base + jobs
            model.jobs[job]["end"] = r["time"]
            alg = req_alg(req, op)
            n, q = req["p"] // req["ppn"], req["ppn"]
            if req.get("probe"):
                model.add_precheck(job, alg, n, q, rep["status"] == "ok", rep.get("msg", ""))
            elif rep.get("status") == "ok" and alg != "auto":
                model.add_measurement(job, alg, n, q, req["m"], rep["t_us"], rep["wall_us"],
                                      inner=inner if model.is_compositional(alg) else None,
                                      anchor=req.get("tag") == "anchor", growth=req.get("tag") == "growth")
    else:
        print(f"{path}: no journal; the model has its curves but no measurements", file=sys.stderr)
        model.add_job({"imported_from": path, "inner_selection": inner})
    if not any(p for p in model.prechecks if p["job"] >= base):
        for n, q, ok in d.get("feasible", []):
            for name in d["algorithms"]:
                if name != "auto":
                    model.add_precheck(base, name, n, q, name in ok, "")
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
            if stage2 and model.is_compositional(name):
                model.fit_inner[name] = inner
    for (name, lay), (_, c) in pick.items():
        model.set_curve(name, lay, c)
    model.runs.append({"mode": "import", "from": path, "journal": log or None, "meta": d.get("meta")})
    return model


# ---- main ------------------------------------------------------------------------

def file_format(path):
    """collmodel/6, the "format" of a JSON file, or None."""
    try:
        return ModelFile.format_of(path)
    except OSError as e:
        sys.exit(f"{path}: {e}")


def convert(inputs, inner_selection=None):
    """[(source, unit dict)] of the inputs, in order."""
    out, v3, v3_path = [], None, None

    def end_v3():
        nonlocal v3
        if v3 is not None:
            out.append((v3_path, unit_dict(v3, 2)))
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
        if fmt == FORMAT:
            out += [(path, u.to_dict()) for u in ModelFile.load(path).units]
            continue
        if fmt not in (FORMAT_V4, FORMAT_V5):
            sys.exit(f"{path}: not a model file of a known format ({fmt})")
        d = json.load(open(path))
        units = [(d, v4_tags(d))] if fmt == FORMAT_V4 else [(u, None) for u in d["units"]]
        for u, tags in units:
            version = u["fit"].get("version")
            try:
                m = Model.from_dict(u, path, tags)
            except (KeyError, ValueError) as e:
                sys.exit(f"{path}: {type(e).__name__}: {e}")
            out.append((path, unit_dict(m, version)))
    end_v3()
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", metavar="OLD", help="model files (MODEL3[:JOURNAL] for collmodel/3)")
    ap.add_argument("--out", required=True, help="the collmodel/6 file to write (*.model)")
    ap.add_argument("--inner-selection", metavar="F1.json",
                    help="the stage-1 tuning file a collmodel/3 stage-2 file ran with")
    a = ap.parse_args(argv)
    if any(os.path.abspath(p.partition(":")[0]) == os.path.abspath(a.out) for p in a.inputs):
        sys.exit("--out must not be one of the inputs")
    seen, units = {}, []
    for path, d in convert(a.inputs, a.inner_selection):
        k = tag_key(d["tags"])
        text = json.dumps(d, sort_keys=True)
        if k in seen:
            if seen[k][1] != text:
                sys.exit(f"{path}: unit {tag_str(d['tags'])} is also in {seen[k][0]}, with other data")
            continue
        seen[k] = (path, text)
        units.append(d)
    created = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    tmp = a.out + ".tmp"
    modelfile.write(tmp, units, created)
    ModelFile.load(tmp)             # it reads back
    os.replace(tmp, a.out)
    print(f"{a.out}: {len(units)} units: " + "; ".join(tag_str(d["tags"]) for d in units))


if __name__ == "__main__":
    main()
