"""Model files: how variants are stored, and the only IO of the model layer (nothing of a file is
kept in memory between a load and a save).

    vs = load("m.model")                   # [coll_variant]: the included files' first, then the
                                           # file's own blocks; a later block merges onto an earlier one
    v = one(vs, {"coll": "bcast"})         # (variant.py) the variant a selection names
    save("m.model", vs, includes)          # a whole file
    append("m.model", v)                   # one more block at its end

Two headers, one syntax (docs/model_file.md): collmodel/7, a selection model file (select_variant,
its algorithm keys with theta, param map or inner selection), and collparam/1, a parameter model
file (param_variant: the measurements carry their parameters, the fit is a param map).
    - load: includes depth-first, relative to the including file, sha256 checked; blocks of one
      variant (tag_key) merge in file order (coll_variant.merge: later measurements replace earlier
      ones at their key, curves refit); a last block without @end (a write cut short) is left out
    - read: one file's own blocks and include lines, nothing resolved or merged
    - text: dumps() and loads(); trees (tuning files of inner selections and auto algorithms) are
      stored once per file in verbatim blocks, named by their hash
"""
import datetime
import gzip
import hashlib
import json
import os
import re

import numpy as np

from .algo_model import algo_fit
from .algo_params import param_map
from .coll_algo import catalog_entry, coll_algo, file_hash
from .variant import param_variant, select_variant, tag_str

SELECT, PARAM = "collmodel/7", "collparam/1"
CLASSES = {SELECT: select_variant, PARAM: param_variant}
FORMATS = {select_variant: SELECT, param_variant: PARAM}


class ParseError(ValueError):
    pass


# ---- load, save, append ------------------------------------------------------------


def load(path, report=None, _stack=()):
    """The variants of a model file with those of the files it includes (ValueError: not a model
    file of this format, an include missing, changed (sha256) or in a cycle, two blocks of a
    variant that cannot merge). report: a list that gets a line per merged block and per warning."""
    real = os.path.realpath(path)
    if real in _stack:
        raise ValueError("%s: include cycle: %s" % (path, " -> ".join(_stack[_stack.index(real):] + (real,))))
    includes, blocks, notes = read(path)
    out = []
    for inc in includes:
        sub = os.path.normpath(os.path.join(os.path.dirname(path), inc["path"]))
        try:
            if inc.get("sha256"):
                have = sha256_of(sub)
                if have != inc["sha256"]:
                    raise ValueError("%s: include %s: its sha256 is %s, not %s (the file changed)"
                                     % (path, inc["path"], have, inc["sha256"]))
            vs = load(sub, report, _stack + (real,))
        except OSError as e:
            raise ValueError("%s: include %s: %s" % (path, inc["path"], e))
        merge_into(out, vs, report)
    if report is not None:
        report += notes
    merge_into(out, blocks, report)
    return out


def merge_into(out, blocks, report=None):
    """Each block onto the variant of out with its key (coll_variant.merge), else appended."""
    at = {v.key(): v for v in out}
    for b in blocks:
        v = at.get(b.key())
        if v is None:
            at[b.key()] = b
            out.append(b)
            continue
        line = "merge: %s from %s onto the unit of %s" % (tag_str(b.tags), b.origin, v.origin)
        same = os.path.realpath(b.origin or "") == os.path.realpath(v.origin or "")
        if report is not None and not same and line not in report:     # a file included twice: once
            report.append(line)
            libs = [sorted({j["library"] for j in u.jobs if j.get("library")}) for u in (v, b)]
            if libs[0] and libs[1] and libs[0] != libs[1]:
                report.append("warning: %s: the earlier block ran %s, the later one %s"
                              % (tag_str(b.tags), " | ".join(libs[0]), " | ".join(libs[1])))
        try:
            v.merge(b)
        except ValueError as e:
            raise ValueError("%s: %s" % (b.origin, e))
        v.origin = b.origin


def read(path):
    """(include lines [{"path", "sha256"}], the file's own blocks as variants, notes) of one file,
    nothing resolved or merged; ValueError for another format."""
    fmt = format_of(path)
    if fmt not in CLASSES:
        raise ValueError("%s: %s; the tools read %s and %s: convert it once (tools/convert_v6.py for "
                         "collmodel/6, tools/convert_legacy.py for the JSON formats)"
                         % (path, "a %s file" % fmt if fmt else "not a model file", SELECT, PARAM))
    includes, blocks, notes = loads(_text(path), path)
    for b in blocks:
        b.origin = path
    return includes, blocks, notes


def save(path, variants, includes=()):
    """Write a whole file (atomically): its include lines and the variants, one block each. Selection
    and parameter variants do not mix in one file."""
    text = dumps(variants, includes, header=_header(variants))
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(text)
    os.replace(tmp, path)


def append(path, v):
    """One more block at the end of a file (created with v's header if it does not exist); trees
    the file lacks are written before it."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return save(path, [v])
    fmt = format_of(path)
    if fmt != FORMATS[type(v)]:
        raise ValueError("%s: a %s file; a %s block does not go into it" % (path, fmt, FORMATS[type(v)]))
    have = set(re.findall(r"^---- tree ([0-9a-f]+) ----$", _text(path), re.M))
    lines = [ln for h, t in _trees([v]).items() if h not in have for ln in _tree_lines(h, t)]
    lines += _block_lines(v)
    with open(path, "a") as f:
        f.write("\n".join(lines) + "\n")


def includes_for(targets, at):
    """Include lines for the model files targets in a file to be written at path at: each path
    relative to at, with its sha256."""
    base = os.path.dirname(os.path.abspath(at))
    return [{"path": os.path.relpath(os.path.abspath(t), base), "sha256": sha256_of(t)} for t in targets]


def rebase(includes, src, dst):
    """Include lines of the file src as a file at dst writes them (relative paths name the same files)."""
    old, new = (os.path.dirname(os.path.abspath(x)) for x in (src, dst))
    return [dict(i, path=i["path"] if os.path.isabs(i["path"]) else os.path.relpath(os.path.join(old, i["path"]), new))
            for i in includes]


def format_of(path):
    """The format of the file at path: its header (collmodel/7, collparam/1, collmodel/6), the
    "format" of a JSON file, or None; OSError if it cannot be read."""
    with open(path, "rb") as f:
        head = f.read(64)
    if head[:2] == b"\x1f\x8b":
        head = gzip.decompress(open(path, "rb").read())[:64]
    word = head.lstrip().split(None, 1)[0].decode(errors="replace") if head.strip() else ""
    if word in (SELECT, PARAM, "collmodel/6"):
        return word
    try:
        d = json.load(open(path))
    except ValueError:
        return None
    return d.get("format") if isinstance(d, dict) else None


def sha256_of(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def _text(path):
    raw = open(path, "rb").read()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    return raw.decode()


def _header(variants):
    kinds = {FORMATS[type(v)] for v in variants}
    if len(kinds) > 1:
        raise ValueError("selection and parameter variants in one file")
    return kinds.pop() if kinds else SELECT


# ---- writer --------------------------------------------------------------------------


def dumps(variants, includes=(), header=SELECT, created=None):
    created = created or datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out = ["%s created=%s" % (header, created),
           "# meas: N ppn m wall_us job flags(a: drift anchor, g: growth anchor)%s t_us..."
           % (" params..." if header == PARAM else ""),
           "# precheck: N ppn ok job msg"]
    for inc in includes:
        out.append(" ".join(["include", _path_word(inc["path"])]
                            + (["sha256=" + _sha(inc["sha256"])] if inc.get("sha256") else [])))
    for h, t in _trees(variants).items():
        out += _tree_lines(h, t)
    for v in variants:
        out += _block_lines(v)
    return "\n".join(out) + "\n"


def _trees(variants):
    """{hash: text} of the trees the variants' algorithms name."""
    out = {}
    for v in variants:
        for x in v.models.values():
            for a in (x.algo, x.algo.inner):
                if a is not None and a.tree is not None:
                    out[file_hash(a.tree)] = a.tree
    return out


def _tree_lines(h, text):
    if file_hash(text) != h or not text.endswith("\n"):
        raise ValueError("tree %s: its hash does not match, or it lacks a final newline" % h)
    return ["---- tree %s ----" % h, text[:-1], "---- end"]


def _block_lines(v):
    out = ["@unit " + " ".join("%s=%s" % (_name(k, "tag"), _tag_value(v.tags[k])) for k in v.tags)]
    u = lambda s: out.append("  " + s)
    u(" ".join(["layouts"] + [_lay(*l) for l in v.layouts]))
    u("domain " + _js(v.domain))
    u(" ".join(["conditions"] + [_name(c, "condition") for c in v.conditions]))
    grid = _common_grid(v)
    if grid:
        u(" ".join(["grid"] + [_num(m) for m in grid]))
    for lay in sorted(getattr(v, "masks", {})):
        if v.masks[lay]:
            u("mask %s %d" % (_lay(*lay), v.masks[lay]))
    for n in v.notes:
        if "\n" in n:
            raise ValueError("note %r: a note in a model file is one line" % n)
        u(("note " + n).rstrip())
    out += ["  job %d %s" % (i, _js(j)) for i, j in enumerate(v.jobs)]
    out += ["  run " + _js(r) for r in v.runs]
    param = isinstance(v, param_variant)
    for x in v.models.values():
        out += ["  @algo " + _algo_header(x, param)] + ["    " + s for s in _algo_lines(x, param)]
        for sec, lines in (("@fit", _fit_lines(x, grid, param)), ("@data", _data_lines(x, param))):
            if lines:
                out += ["    " + sec] + ["      " + s for s in lines]
    out.append("@end")
    return out


def _common_grid(v):
    grids = [tuple(x.fit.sizes) for x in v.models.values() if isinstance(x.fit, algo_fit)]
    return list(max(set(grids), key=grids.count)) if grids else None


def _algo_header(x, param):
    _name(x.name, "algorithm")
    if param:
        return x.name
    k = x.key()
    if "\n" in k or k.split()[0] != x.name:
        raise ValueError("algorithm key %r" % k)
    return _name(x.name, "algorithm") + k[len(x.name):]


def _algo_lines(x, param):
    """The identity lines: info, and the param map a selection file's map= names."""
    a, out = x.algo, []
    info = {"restrictions": a.restrictions}
    if a.entry is not None:
        info = {"leaf": a.entry.keys.get("func_name"), "restrictions": a.restrictions,
                "inner": [str(i) for i in a.entry.inner]}
    out.append("info " + _js(info))
    if isinstance(a.theta, param_map):
        out.append("map " + _js(a.theta.to_dict()))
    return out


def _fit_lines(x, grid, param):
    """The @fit lines (algo_fit or, in a parameter file, the param map)."""
    out = []
    if param:
        if isinstance(x.fit, param_map):
            out.append("map " + _js(x.fit.to_dict()))
        elif getattr(x, "stale_map", None):
            out.append("map " + _js(x.stale_map))
    elif isinstance(x.fit, algo_fit) and x.fit.curves:
        if list(x.fit.sizes) != list(grid or []):
            out.append(" ".join(["grid"] + [_num(m) for m in x.fit.sizes]))
        p = x.fit.layout_model().a
        for cls, k in (("intra", True), ("inter", False)):
            out.append(" ".join(["penalty", cls] + (["-"] if p[k] is None else [_num(round(float(y), 6)) for y in p[k]])))
        for lay, c in sorted(x.fit.curves.items()):
            out.append(" ".join(["curve", _lay(*lay)] + [_num(round(float(y), 6)) for y in c]))
    return out


def _data_lines(x, param):
    """The @data lines (algo_data): params, meas, precheck."""
    out = []
    names = sorted({k for r in x.data.meas for k in (r.get("params") or {})}) if param else []
    if names:
        out.append(" ".join(["params"] + [_name(n, "parameter") for n in names]))
    for r in x.data.meas:
        out.append(_meas_line(r, names))
    for r in x.data.precheck:
        if "\n" in r["msg"]:
            raise ValueError("precheck message %r: one line in a model file" % r["msg"])
        out.append(("precheck %d %d %d %d %s" % (r["N"], r["ppn"], 1 if r["ok"] else 0, r["job"], r["msg"])).rstrip())
    return out


_MEAS_KEYS = {"N", "ppn", "m", "t_us", "wall_us", "job", "anchor", "growth", "params"}


def _meas_line(r, names):
    extra = set(r) - _MEAS_KEYS
    if extra:
        raise ValueError("measurement %r: keys %s have no column in a model file" % (r, sorted(extra)))
    flags = ("a" if r.get("anchor") else "") + ("g" if r.get("growth") else "")
    p = r.get("params") or {}
    if names and set(p) != set(names):
        raise ValueError("measurement %r: parameters %s, the algorithm's %s" % (r, sorted(p), names))
    return " ".join(["meas", "%d" % r["N"], "%d" % r["ppn"], _num(r["m"]), _num(r["wall_us"]), "%d" % r["job"],
                     flags or "-"] + [_value(p[n]) for n in names] + [_num(t) for t in r["t_us"]])


def _js(v):
    return json.dumps(v, separators=(",", ":"))


def _num(x):
    """A number as the JSON writer gives it, so a round trip keeps ints and floats apart."""
    return json.dumps(x)


def _value(x):
    """A parameter value: a number or a bare word (JSON for anything else)."""
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return json.dumps(x)
    return _tag_value(x)


def _name(s, what):
    s = str(s)
    if not s or any(c.isspace() for c in s):
        raise ValueError("%s %r: a name in a model file must be non-empty and have no blanks" % (what, s))
    return s


_SHA = re.compile(r"^[0-9a-f]{64}$")
_BARE = re.compile(r"^[A-Za-z0-9_.+:-]+$")


def _sha(h):
    if not _SHA.match(str(h)):
        raise ValueError("sha256 %r: 64 lowercase hex digits" % h)
    return h


def _path_word(p):
    p = str(p)
    if not p or "\n" in p:
        raise ValueError("include path %r" % p)
    return _js(p) if any(c.isspace() for c in p) or p[0] in "\"{[" else p


def _lay(n, ppn):
    return "%dx%d" % (n, ppn)


def _bare_json(s):
    try:
        return json.loads(s)
    except ValueError:
        return None


def _tag_value(v):
    """A string as a bare word where it reads back as that string, else JSON."""
    if isinstance(v, str) and _BARE.match(v) and _bare_json(v) is None and v != "null":
        return v
    return _js(v)


# ---- reader --------------------------------------------------------------------------


def loads(text, path="<model>"):
    """(include lines, blocks as variants, notes) of a file's text. A last block without @end is
    left out, with a note."""
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    i, header, includes, trees, notes = 0, None, [], {}, []

    def fail(msg, at=None):
        raise ParseError("%s:%d: %s" % (path, (i if at is None else at) + 1, msg))

    # first pass: the header, includes and trees (a block may name a tree defined after it)
    spans = []                      # (start, end) of each @unit ... @end block
    start = None
    while i < len(lines):
        line = lines[i].strip()
        if not line or line.startswith("#"):
            i += 1
            continue
        if header is None:
            header = line.split(None, 1)[0]
            if header not in CLASSES:
                fail("not a %s or %s file" % (SELECT, PARAM))
            i += 1
            continue
        if line.startswith("---- tree ") and line.endswith(" ----"):
            if start is not None:
                fail("a tree inside a @unit block (trees come between blocks)")
            label, at = line[len("---- tree "):-len(" ----")].strip(), i
            body = []
            i += 1
            while i < len(lines) and lines[i].rstrip() != "---- end":
                body.append(lines[i])
                i += 1
            if i == len(lines):
                fail("tree %s has no '---- end'" % label, at)
            content = "".join(b + "\n" for b in body)
            if file_hash(content) != label:
                fail("tree %s: its content hashes to %s (edited?); algorithms name it by the label"
                     % (label, file_hash(content)), at)
            trees[label] = content
        elif line.startswith("include ") or line == "include":
            if spans or start is not None:
                fail("include after a @unit (includes come first)")
            includes.append(_include(line[len("include"):], fail))
        elif line.startswith("@unit"):
            if start is not None:
                fail("@unit inside a block (no @end before it)")
            start = i
        elif line == "@end":
            if start is None:
                fail("@end outside a block")
            spans.append((start, i))
            start = None
        elif start is None:
            fail("%r outside a block" % line.split()[0])
        i += 1
    if header is None:
        raise ParseError("%s: empty, not a %s or %s file" % (path, SELECT, PARAM))
    if start is not None:
        notes.append("warning: %s: the last block (line %d) has no @end (a write cut short); left out"
                     % (path, start + 1))
    blocks = []
    for s, e in spans:
        blocks.append(_block(lines, s, e, CLASSES[header], trees, path))
    return includes, blocks, notes


def _include(rest, fail):
    s = rest.strip()
    if s.startswith('"'):
        p, end = json.JSONDecoder().raw_decode(s)
        s = s[end:]
    else:
        p, _, s = s.partition(" ")
    rest = s.split()
    if not p or len(rest) > 1 or (rest and not rest[0].startswith("sha256=")):
        fail("include takes PATH [sha256=HEX]")
    h = rest[0][len("sha256="):] if rest else None
    if h is not None and not _SHA.match(h):
        fail("include %s: sha256 %r is not 64 lowercase hex digits" % (p, h))
    return {"path": p, "sha256": h}


def _block(lines, s, e, cls, trees, path):
    i = s

    def fail(msg):
        raise ParseError("%s:%d: %s" % (path, i + 1, msg))
    tags = _keyvals(lines[s].strip()[len("@unit"):], fail)
    if "coll" not in tags or "launch" not in tags:
        fail("@unit without coll= and launch=")
    v = cls(tags)
    grid, masks, algo = None, {}, None
    for i in range(s + 1, e):
        line = lines[i].strip()
        if not line or line.startswith("#"):
            continue
        key, rest = (line.split(None, 1) + [""])[:2]
        f = rest.split()
        try:
            if key == "@algo":
                if algo is not None:
                    _finish_algo(v, algo, grid, trees, fail)
                algo = {"head": rest, "section": None, "seen": set(), "info": {}, "map": None, "fit_map": None,
                        "params": [], "meas": [], "precheck": [], "curves": {}, "penalty": {}, "grid": None}
            elif algo is None:
                if key == "layouts":
                    v.layouts = sorted(tuple(_parse_lay(x)) for x in f)
                elif key == "domain":
                    v.domain = json.loads(rest)
                elif key == "conditions":
                    v.conditions = f
                elif key == "grid":
                    grid = [_number(x) for x in f]
                elif key == "mask":
                    masks[tuple(_parse_lay(f[0]))] = int(f[1])
                elif key == "note":
                    v.notes.append(rest)
                elif key == "job":
                    if int(f[0]) != len(v.jobs):
                        fail("job %s out of order (expected %d)" % (f[0], len(v.jobs)))
                    v.jobs.append(json.loads(rest[len(f[0]):]))
                elif key == "run":
                    v.runs.append(json.loads(rest))
                else:
                    fail("unknown unit line %r" % key)
            else:
                _algo_line(algo, key, rest, f, fail)
        except ParseError:
            raise
        except (ValueError, IndexError, KeyError) as x:
            fail("%s: %s" % (key, x))
    if algo is not None:
        _finish_algo(v, algo, grid, trees, fail)
    for lay in masks:
        if lay not in v.layouts:
            raise ParseError("%s: unit %s: mask %s is not one of its layouts" % (path, tag_str(tags), _lay(*lay)))
    if masks:
        if not isinstance(v, select_variant):
            raise ParseError("%s: unit %s: masks in a parameter file" % (path, tag_str(tags)))
        v.masks = {lay: masks.get(lay, 0) for lay in v.layouts}
    elif isinstance(v, select_variant):
        v.masks = {lay: 0 for lay in v.layouts}
    return v


_FLAGS = re.compile(r"^(a?)(g?)$")


_SECTIONS = {None: ("info", "map"), "@fit": ("grid", "penalty", "curve", "map"), "@data": ("params", "meas", "precheck")}


def _algo_line(a, key, rest, f, fail):
    if key in ("@fit", "@data"):
        if rest:
            fail("%s takes nothing" % key)
        if key in a["seen"]:
            fail("%s twice in an @algo section" % key)
        a["section"] = key
        a["seen"].add(key)
        return
    sec = a["section"]
    if key not in _SECTIONS[sec]:
        where = [s or "@algo" for s in _SECTIONS if key in _SECTIONS[s]]
        fail("%s line in %s (it belongs in %s)" % (key, sec or "@algo", " or ".join(where))
             if where else "unknown @algo line %r" % key)
    if key == "info":
        a["info"] = json.loads(rest)
    elif key == "map":
        a["fit_map" if sec else "map"] = json.loads(rest)
    elif key == "params":
        a["params"] = f
    elif key == "grid":
        a["grid"] = [_number(x) for x in f]
    elif key == "penalty":
        if f[0] not in ("intra", "inter"):
            fail("penalty class %r (intra or inter)" % f[0])
        a["penalty"][f[0] == "intra"] = None if f[1:] == ["-"] else [_number(x) for x in f[1:]]
    elif key == "curve":
        a["curves"][tuple(_parse_lay(f[0]))] = np.array([_number(x) for x in f[1:]])
    elif key == "meas":
        k = len(a["params"])
        if len(f) < 7 + k:
            fail("meas needs N ppn m wall_us job flags %st_us..." % ("params " if k else ""))
        fl = _FLAGS.match("" if f[5] == "-" else f[5])
        if not fl:
            fail("meas flags %r (a, g or -)" % f[5])
        r = {"N": int(f[0]), "ppn": int(f[1]), "m": _number(f[2]), "t_us": [_number(x) for x in f[6 + k:]],
             "wall_us": _number(f[3]), "job": int(f[4])}
        if k:
            r["params"] = {n: _param_value(x) for n, x in zip(a["params"], f[6:6 + k])}
        if fl.group(1):
            r["anchor"] = True
        if fl.group(2):
            r["growth"] = True
        a["meas"].append(r)
    elif key == "precheck":
        parts = rest.split(None, 4)
        if len(parts) < 4 or parts[2] not in ("0", "1"):
            fail("precheck needs N ppn ok(0/1) job [msg]")
        a["precheck"].append({"N": int(parts[0]), "ppn": int(parts[1]), "ok": parts[2] == "1",
                         "msg": parts[4] if len(parts) > 4 else "", "job": int(parts[3])})


def _finish_algo(v, a, grid, trees, fail):
    """The model (algo_model, algo_param_model) of an @algo section, from its header (the coll_algo key) and lines."""
    words = a["head"].split()
    if not words:
        fail("@algo without a name")
    name, args = words[0], dict(w.split("=", 1) for w in words[1:])
    info = a["info"]

    def tree(h):
        if h not in trees:
            fail("%s: tree %s is not in the file" % (name, h))
        return trees[h]
    stale = None
    if isinstance(v, param_variant):
        if a["map"] is not None:
            fail("%s: a map line outside @fit in a parameter file (its fit is the map)" % name)
    elif a["fit_map"] is not None:
        fail("%s: a map line in @fit of a selection file (map= names the map, outside @fit)" % name)
    if name == "auto":
        algo = coll_algo.auto(v.coll, tree(args["tree"]) if "tree" in args else None, info.get("restrictions", ()))
    else:
        keys = {}
        if info.get("leaf"):
            keys["func_name"] = info["leaf"]
        if info.get("restrictions"):
            keys["restrictions"] = ",".join(info["restrictions"])
        if info.get("inner"):
            keys["inner"] = ",".join(info["inner"])
        entry = catalog_entry(v.coll, name, keys)
        theta = None
        if "theta" in args:
            theta = {}
            for kv in args["theta"].split(","):
                k, _, x = kv.partition(":")
                theta[k] = json.loads(x)
        elif "map" in args:
            if a["map"] is None:
                fail("%s: map=%s without its map line" % (name, args["map"]))
            theta = param_map.from_dict(name, a["map"])
        elif a["map"] is not None:
            fail("%s: a map line without map= in its key" % name)
        inner = None
        if "inner" in args:
            inner = coll_algo.auto(v.coll, None if args["inner"] == "auto" else tree(args["inner"]))
        algo = coll_algo(entry, theta, inner)
        if a["fit_map"] is not None:                   # a parameter model's fit
            try:
                pm = param_map.from_dict(name, a["fit_map"])
            except ValueError:
                pm, stale = None, a["fit_map"]
            a["fit"] = pm
    want = a["head"].strip()
    if not isinstance(v, param_variant) and algo.key() != " ".join(words):
        fail("@algo %s: its key is %r (edited?)" % (want, algo.key()))
    x = v.model(algo)
    if x.data.meas or x.data.precheck:
        fail("@algo %s twice in a block" % want)
    x.data.meas, x.data.precheck = a["meas"], a["precheck"]
    if stale is not None:
        x.stale_map = stale
    if isinstance(v, param_variant):
        x.fit = a.get("fit")
    elif a["curves"]:
        sizes = a["grid"] or grid
        if not sizes:
            fail("%s: curves without a grid" % want)
        pen = a["penalty"] if len(a["penalty"]) == 2 else None
        x.fit = algo_fit(sizes, a["curves"], pen)


def _keyvals(text, fail):
    """'a=b c={"x":1}' -> {"a": "b", "c": {"x": 1}}: a value starting with {, [ or " is JSON,
    else a bare word (a number, true, false and null read as JSON)."""
    out, s, dec = {}, text.strip(), json.JSONDecoder()
    while s:
        k, eq, s = s.partition("=")
        k = k.strip()
        if not eq or not k or any(c.isspace() for c in k):
            fail("expected KEY=VALUE at %r" % (k + eq + s)[:40])
        if s[:1] in ("{", "[", '"'):
            v, end = dec.raw_decode(s)
            s = s[end:]
        else:
            m = re.match(r"(\S*)(.*)", s, re.S)
            v, s = m.group(1), m.group(2)
            j = _bare_json(v)
            v = v if j is None and v != "null" else j
        out[k] = v
        s = s.lstrip()
    return out


def _parse_lay(s):
    n, x, q = s.partition("x")
    if not x:
        raise ValueError("layout %r is not NxPPN" % s)
    return [int(n), int(q)]


def _number(s):
    """A number as the writer gives it (json.dumps): an int unless it has a point or an exponent."""
    return float(s) if "." in s or "e" in s or "E" in s else int(s)


def _param_value(s):
    j = _bare_json(s)
    return s if j is None and s != "null" else j
