#!/usr/bin/env python3
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import v6  # noqa: E402
from csel_tuner import model_file  # noqa: E402
from csel_tuner.variant import tag_str  # noqa: E402


def convert(paths):
    out, seen = [], {}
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
            out.append(v)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description='Convert collmodel/6 model files to collmodel/7 (docs/model_file.md).')
    ap.add_argument("inputs", nargs="+", metavar="OLD", help="collmodel/6 files")
    ap.add_argument("--out", required=True, help="the collmodel/7 file to write")
    a = ap.parse_args(argv)
    if os.path.abspath(a.out) in map(os.path.abspath, a.inputs):
        sys.exit("--out must not be an input")
    vs = convert(a.inputs)
    model_file.save(a.out, vs)
    model_file.load(a.out)           # it reads back
    print(f"{a.out}: {len(vs)} units: " + "; ".join(tag_str(v.tags) for v in vs))


if __name__ == "__main__":
    main()
