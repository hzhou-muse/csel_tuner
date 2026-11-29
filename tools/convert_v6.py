#!/usr/bin/env python3
"""Convert collmodel/6 model files to collmodel/7, their param-map units to a collparam/1 file.

    tools/convert_v6.py OLD.model... --out NEW.model [--params-out MAPS.model]

Each OLD is read with its includes resolved (collmodel/6's rule: a later unit replaces an earlier
one with the same tags as a whole), so NEW is self-contained. What changes (docs/model_file.md,
"Converting collmodel/6"):
    - the tags are flat (the input conditions beside coll, launch, datatype, counts);
    - an algorithm measured under several inner selections becomes one algorithm (a coll_algo) per
      selection, each with its records and the curves at the layouts it measured last;
    - the leaf parameters an algorithm ran with (info "params") and its param map become its key
      (theta=..., map=rule@hash, the map's hash now of its rule, version and constants);
    - a param-map unit (tags kind=param_map) goes to MAPS.model, collparam/1: its measurements with
      their parameters, its map as the fit; without --params-out such a unit is an error;
    - the curves stay as they were; left_out is derived from the prechecks.
A unit given twice with the same content is written once; with other content, both blocks are
written and the later merges onto the earlier when the file is read (collmodel/7's rule).
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import v6  # noqa: E402
from csel_tuner import model_file  # noqa: E402
from csel_tuner.variant import param_variant, tag_str  # noqa: E402


def convert(paths):
    """([select_variant], [param_variant]) of the inputs, in order, identical units once."""
    sel, par, seen = [], [], {}
    for path in paths:
        fmt = model_file.format_of(path)
        if fmt != "collmodel/6":
            sys.exit(f"{path}: {fmt or 'not a model file'}, not collmodel/6"
                     + (" (tools/convert_legacy.py converts the JSON formats)" if fmt and fmt.startswith("collmodel/") else ""))
        try:
            units = v6.resolve(path)
        except (OSError, ValueError) as e:
            sys.exit(f"{path}: {e}")
        for u in units:
            text = json.dumps(u, sort_keys=True)
            k = json.dumps(u["tags"], sort_keys=True)
            if seen.get(k) == text:
                continue
            seen[k] = text
            try:
                v = v6.variant_from_v6(u, path)
            except (KeyError, ValueError) as e:
                sys.exit(f"{path}: {tag_str(v6.flat_tags(u['tags']))}: {type(e).__name__}: {e}")
            (par if isinstance(v, param_variant) else sel).append(v)
    return sel, par


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", metavar="OLD", help="collmodel/6 files")
    ap.add_argument("--out", required=True, help="the collmodel/7 file to write")
    ap.add_argument("--params-out", metavar="MAPS", help="the collparam/1 file for the param-map units")
    a = ap.parse_args(argv)
    outs = [a.out] + ([a.params_out] if a.params_out else [])
    if any(os.path.abspath(p) in map(os.path.abspath, outs) for p in a.inputs):
        sys.exit("--out and --params-out must not be inputs")
    sel, par = convert(a.inputs)
    if par and not a.params_out:
        sys.exit("param-map units (" + "; ".join(tag_str(v.tags) for v in par) + "): give --params-out")
    for path, vs in ((a.out, sel), (a.params_out, par)):
        if path is None:
            continue
        model_file.save(path, vs)
        model_file.load(path)           # it reads back
        print(f"{path}: {len(vs)} units: " + "; ".join(tag_str(v.tags) for v in vs))


if __name__ == "__main__":
    main()
