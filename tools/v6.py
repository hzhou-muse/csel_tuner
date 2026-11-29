"""collmodel/6, the text model file before collmodel/7, for the converters only
(tools/convert_v6.py, tools/convert_legacy.py): its reader and writer (unit dicts, the collmodel/5
JSON unit), the adapters between a unit dict and a variant, and the resolution of its includes
(a later unit replaces an earlier one with the same tags as a whole).

    units, includes = read_all("old.model")            # unit dicts, include lines
    v = variant_from_v6(units[0])                      # a select_variant, or a param_variant for a
                                                       # param-map unit (tags kind=param_map)
    units = resolve("old.model")                       # every unit, includes resolved
"""
import gzip
import hashlib
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from csel_tuner.algo_model import algo_fit  # noqa: E402
from csel_tuner.algo_params import param_map  # noqa: E402
from csel_tuner.coll_algo import catalog_entry, coll_algo, file_hash  # noqa: E402
from csel_tuner.kinds import RECIPES, canon_condition  # noqa: E402
from csel_tuner.variant import param_variant, select_variant, tag_key, tag_str  # noqa: E402

FIT_VERSION = 2          # 2: the penalty a(m) of each algorithm stored; 1 refits it on load


def resolve(path, _stack=()):
    """The unit dicts of a collmodel/6 file with those of its includes, depth-first; a later unit
    replaces an earlier one with the same tags (ValueError: a cycle, a missing or changed include)."""
    real = os.path.realpath(path)
    if real in _stack:
        raise ValueError("%s: include cycle" % path)
    units, includes = read_all(path)
    out, at = [], {}
    for inc in includes:
        sub = os.path.normpath(os.path.join(os.path.dirname(path), inc["path"]))
        if inc.get("sha256") and hashlib.sha256(open(sub, "rb").read()).hexdigest() != inc["sha256"]:
            raise ValueError("%s: include %s changed (sha256)" % (path, inc["path"]))
        for u in resolve(sub, _stack + (real,)):
            k = tag_key(u["tags"])
            if k in at:
                out[at[k]] = u
            else:
                at[k] = len(out)
                out.append(u)
    for u in units:
        k = tag_key(u["tags"])
        if k in at:
            out[at[k]] = u
        else:
            at[k] = len(out)
            out.append(u)
    return out


MAGIC = "collmodel/6"
_BARE = re.compile(r"^[A-Za-z0-9_.+:-]+$")


def is_text_model(head):
    """Whether the first bytes of a file are a collmodel/6 file (gzip is unwrapped by read)."""
    return head.lstrip()[:len(MAGIC)] == MAGIC.encode()


def _text(path):
    raw = open(path, "rb").read()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    return raw.decode()


def read(path):
    """The units (as collmodel/5 unit dicts, for model.Model.from_dict) and the created stamp of a
    .model file, gzipped or not; ParseError for a file with includes (see read_all)."""
    return loads(_text(path), path)


def read_all(path):
    """The units and the include lines ([{"path", "sha256"}], unresolved) of a .model file."""
    includes = []
    units, _ = loads(_text(path), path, includes)
    return units, includes


def write(path_or_file, units, created, includes=()):
    """units: collmodel/5 unit dicts (Model.to_dict); includes: [{"path", "sha256"}]."""
    text = dumps(units, created, includes)
    if hasattr(path_or_file, "write"):
        path_or_file.write(text)
    else:
        with open(path_or_file, "w") as f:
            f.write(text)


# ---- writer --------------------------------------------------------------


def dumps(units, created, includes=()):
    out = ["%s created=%s" % (MAGIC, created),
           "# meas: N ppn m wall_us job flags(a: anchor, g: growth, p<k>: params k) inner t_us...",
           "# pre: N ppn ok job msg"]
    for inc in includes:
        out.append(" ".join(["include", _path_word(inc["path"])]
                            + (["sha256=" + _sha(inc["sha256"])] if inc.get("sha256") else [])))
    for u in units:
        out += _unit_lines(u)
    return "\n".join(out) + "\n"


def _js(v):
    return json.dumps(v, separators=(",", ":"))


def _params_key(d):
    return json.dumps(d, sort_keys=True, separators=(",", ":"))


def _num(x):
    """A number as the JSON writer would give it, so text and JSON round trips agree."""
    return json.dumps(x)


def _name(s, what):
    s = str(s)
    if not s or any(c.isspace() for c in s):
        raise ValueError("%s %r: a name in a .model file must be non-empty and have no blanks" % (what, s))
    return s


_SHA = re.compile(r"^[0-9a-f]{64}$")


def _sha(h):
    if not _SHA.match(str(h)):
        raise ValueError("sha256 %r: 64 lowercase hex digits" % h)
    return h


def _path_word(p):
    """A path as a bare word, or as JSON where it has blanks or starts like JSON."""
    p = str(p)
    if not p or "\n" in p:
        raise ValueError("include path %r" % p)
    return _js(p) if any(c.isspace() for c in p) or p[0] in "\"{[" else p


def _lay(n, ppn):
    return "%dx%d" % (n, ppn)


def _bare_json(s):
    """A bare word that reads as JSON (a number, true, false, null), else None."""
    try:
        return json.loads(s)
    except ValueError:
        return None


def _tag_value(v):
    """A string as a bare word where it reads back as that string, else JSON."""
    if isinstance(v, str) and _BARE.match(v) and _bare_json(v) is None and v != "null":
        return v
    return _js(v)


def _unit_lines(u):
    tags = u["tags"]
    out = ["@unit " + " ".join("%s=%s" % (_name(k, "tag"), _tag_value(tags[k])) for k in tags)]
    out.append(" ".join(["sizes"] + [_num(m) for m in u["sizes"]]))
    out.append("domain " + _js(u["domain"]))
    out.append(" ".join(["layouts"] + [_lay(*l) for l in u["layouts"]]))
    out.append(" ".join(["conditions"] + [_name(c, "condition") for c in u["conditions"]]))
    out += ["mask %s %d" % (_lay(n, q), m) for n, q, m in u["layout_masks"] if m]
    out.append(" ".join(["left_out"] + [_name(a, "algorithm") for a in u["left_out"]]))
    fit = u["fit"]
    out.append("fit_version %d" % fit["version"])
    for n in u["notes"]:
        if "\n" in n:
            raise ValueError("note %r: a note in a .model file is one line" % n)
        out.append(("note " + n).rstrip())
    data = u["data"]
    out += ["job %d %s" % (i, _js(j)) for i, j in enumerate(data["jobs"])]
    out += ["run " + _js(r) for r in u["runs"]]
    for h, text in data["inner_files"].items():
        if file_hash(text) != h or not text.endswith("\n"):
            raise ValueError("inner file %s: its hash does not match, or it lacks a final newline" % h)
        out += ["---- %s ----" % h, text[:-1], "---- end"]

    algs = list(u["algorithms"])
    seen = set(algs)
    for r in data["measurements"] + data["prechecks"]:
        if r["alg"] not in seen:
            seen.add(r["alg"])
            algs.append(r["alg"])
    for a in list(fit["curves"]) + list(fit.get("penalty", {})) + list(fit["inner"]):
        if a not in seen:
            seen.add(a)
            algs.append(a)
    meas, pre = {}, {}
    for r in data["measurements"]:
        meas.setdefault(r["alg"], []).append(r)
    for r in data["prechecks"]:
        pre.setdefault(r["alg"], []).append(r)
    for a in algs:
        out.append("@algo " + _name(a, "algorithm"))
        if a in u["algorithms"]:
            out.append("info " + _js(u["algorithms"][a]))
        if a in fit["inner"]:
            out.append("fit_inner " + _name(fit["inner"][a], "hash"))
        p = fit.get("penalty", {}).get(a)
        if p is not None:
            for cls in ("intra", "inter"):
                v = p[cls]
                out.append(" ".join(["penalty", cls] + (["-"] if v is None else [_num(x) for x in v])))
        for c in fit["curves"].get(a, []):
            out.append(" ".join(["curve", _lay(c["N"], c["ppn"])] + [_num(x) for x in c["log2_t"]]))
        pnum = {}
        for r in meas.get(a, []):
            if r.get("params") is not None:
                k = _params_key(r["params"])
                if k not in pnum:
                    pnum[k] = len(pnum)
                    out.append("params %d %s" % (pnum[k], k))
        for r in meas.get(a, []):
            out.append(_meas_line(r, pnum))
        for r in pre.get(a, []):
            if "\n" in r["msg"]:
                raise ValueError("precheck message %r: one line in a .model file" % r["msg"])
            out.append(("pre %d %d %d %d %s" % (r["N"], r["ppn"], 1 if r["ok"] else 0, r["job"],
                                                r["msg"])).rstrip())
    return out


_MEAS_KEYS = {"alg", "N", "ppn", "m", "t_us", "wall_us", "job", "inner", "anchor", "growth", "params"}
_FLAGS = re.compile(r"^(a?)(g?)(?:p(\d+))?$")


def _meas_line(r, pnum):
    extra = set(r) - _MEAS_KEYS
    if extra:
        raise ValueError("measurement %r: keys %s have no column in a .model file" % (r, sorted(extra)))
    flags = ("a" if r.get("anchor") else "") + ("g" if r.get("growth") else "") + \
        ("p%d" % pnum[_params_key(r["params"])] if r.get("params") is not None else "")
    return " ".join(["meas", "%d" % r["N"], "%d" % r["ppn"], _num(r["m"]), _num(r["wall_us"]), "%d" % r["job"],
                     flags or "-", _name(r["inner"], "hash") if r.get("inner") else "-"]
                    + [_num(t) for t in r["t_us"]])


# ---- reader --------------------------------------------------------------


class ParseError(ValueError):
    pass


def loads(text, path="<model>", includes=None):
    """[unit dict], created; the include lines appended to includes (a list), else refused."""
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    units, created = [], None
    u = alg = None
    i = 0

    def fail(msg):
        raise ParseError("%s:%d: %s" % (path, i + 1, msg))

    while i < len(lines):
        raw = lines[i]
        line = raw.strip()
        if not line or line.startswith("#"):
            i += 1
            continue
        if created is None:
            if not line.startswith(MAGIC):
                fail("not a %s file" % MAGIC)
            created = _keyvals(line[len(MAGIC):], fail).get("created", "")
            i += 1
            continue
        if line.startswith("---- ") and line.endswith(" ----") and len(line) > 10:
            label, start = line[5:-5].strip(), i
            body = []
            i += 1
            while i < len(lines) and lines[i].rstrip() != "---- end":
                body.append(lines[i])
                i += 1
            if i == len(lines):
                i = start
                fail("block %s has no '---- end'" % label)
            if u is None:
                i = start
                fail("block %s outside a unit" % label)
            content = "".join(b + "\n" for b in body)
            if file_hash(content) != label:
                i = start
                fail("inner file %s: its content hashes to %s (edited?); measurements name it by the label"
                     % (label, file_hash(content)))
            u["data"]["inner_files"][label] = content
            i += 1
            continue
        key, rest = (line.split(None, 1) + [""])[:2]
        f = rest.split()
        try:
            if key == "include":
                if units:
                    fail("include after a @unit (includes come first)")
                if includes is None:
                    fail("a file with includes (read it with model.ModelFile.load)")
                includes.append(_include(rest, fail))
            elif key == "@unit":
                u = _new_unit(_keyvals(rest, fail))
                units.append(u)
                alg = None
            elif u is None:
                fail("%s before any @unit" % key)
            elif key == "@algo":
                if len(f) != 1:
                    fail("@algo takes one name")
                alg = f[0]
            elif alg is None:
                _unit_line(u, key, rest, f, fail)
            else:
                _algo_line(u, alg, key, rest, f, fail)
        except (ValueError, IndexError, KeyError) as e:
            if isinstance(e, ParseError):
                raise
            fail("%s: %s" % (key, e))
        i += 1
    if created is None:
        raise ParseError("%s: empty, not a %s file" % (path, MAGIC))
    return [_finish(u, path) for u in units], created


def _include(rest, fail):
    """'PATH [sha256=HEX]' -> {"path", "sha256"}."""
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


def _keyvals(text, fail):
    """'a=b c={"x":1}' -> {"a": "b", "c": {"x": 1}}: a value starting with {, [ or " is JSON,
    else a bare word."""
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


def _new_unit(tags):
    return {"tags": tags, "sizes": [], "domain": {}, "layouts": [], "conditions": [], "algorithms": {},
            "layout_masks": [], "left_out": [], "notes": [],
            "data": {"jobs": [], "measurements": [], "prechecks": [], "inner_files": {}},
            "fit": {"version": FIT_VERSION, "inner": {}, "curves": {}, "penalty": {}}, "runs": [],
            "_masks": {}, "_params": {}}


def _parse_lay(s):
    n, x, q = s.partition("x")
    if not x:
        raise ValueError("layout %r is not NxPPN" % s)
    return [int(n), int(q)]


def _number(s):
    """A number as the writer gives it (json.dumps): an int unless it has a point or an exponent
    (so "nan" and "inf" are refused)."""
    return float(s) if "." in s or "e" in s or "E" in s else int(s)


def _unit_line(u, key, rest, f, fail):
    if key == "sizes":
        u["sizes"] = [_number(x) for x in f]
    elif key == "domain":
        u["domain"] = json.loads(rest)
    elif key == "layouts":
        u["layouts"] = [_parse_lay(x) for x in f]
    elif key == "conditions":
        u["conditions"] = f
    elif key == "mask":
        u["_masks"][tuple(_parse_lay(f[0]))] = int(f[1])
    elif key == "left_out":
        u["left_out"] = f
    elif key == "fit_version":
        u["fit"]["version"] = int(f[0])
    elif key == "note":
        u["notes"].append(rest)
    elif key == "job":
        if int(f[0]) != len(u["data"]["jobs"]):
            fail("job %s out of order (expected %d)" % (f[0], len(u["data"]["jobs"])))
        u["data"]["jobs"].append(json.loads(rest[len(f[0]):]))
    elif key == "run":
        u["runs"].append(json.loads(rest))
    else:
        fail("unknown unit line %r" % key)


def _algo_line(u, alg, key, rest, f, fail):
    fit = u["fit"]
    if key == "info":
        u["algorithms"][alg] = json.loads(rest)
    elif key == "fit_inner":
        fit["inner"][alg] = f[0]
    elif key == "penalty":
        if f[0] not in ("intra", "inter"):
            fail("penalty class %r (intra or inter)" % f[0])
        fit["penalty"].setdefault(alg, {"intra": None, "inter": None})[f[0]] = \
            None if f[1:] == ["-"] else [_number(x) for x in f[1:]]
    elif key == "curve":
        n, q = _parse_lay(f[0])
        fit["curves"].setdefault(alg, []).append({"N": n, "ppn": q, "log2_t": [_number(x) for x in f[1:]]})
    elif key == "meas":
        if len(f) < 8:
            fail("meas needs N ppn m wall_us job flags inner t_us...")
        r = {"alg": alg, "N": int(f[0]), "ppn": int(f[1]), "m": _number(f[2]),
             "t_us": [_number(x) for x in f[7:]], "wall_us": _number(f[3]), "job": int(f[4])}
        if f[6] != "-":
            r["inner"] = f[6]
        fl = _FLAGS.match(f[5]) if f[5] != "-" else _FLAGS.match("")
        if not fl:
            fail("meas flags %r (a, g, p<k> or -)" % f[5])
        if fl.group(1):
            r["anchor"] = True
        if fl.group(2):
            r["growth"] = True
        if fl.group(3) is not None:
            pnum = u["_params"].get(alg, {})
            if int(fl.group(3)) not in pnum:
                fail("meas flag p%s: no params line %s above it" % (fl.group(3), fl.group(3)))
            r["params"] = dict(pnum[int(fl.group(3))])
        u["data"]["measurements"].append(r)
    elif key == "params":
        pnum = u["_params"].setdefault(alg, {})
        if int(f[0]) != len(pnum):
            fail("params %s out of order (expected %d)" % (f[0], len(pnum)))
        pnum[int(f[0])] = json.loads(rest[len(f[0]):])
    elif key == "pre":
        parts = rest.split(None, 4)
        if len(parts) < 4 or parts[2] not in ("0", "1"):
            fail("pre needs N ppn ok(0/1) job [msg]")
        u["data"]["prechecks"].append({"alg": alg, "N": int(parts[0]), "ppn": int(parts[1]), "ok": parts[2] == "1",
                                       "msg": parts[4] if len(parts) > 4 else "", "job": int(parts[3])})
    else:
        fail("unknown @algo line %r" % key)


def _finish(u, path):
    """The unit dict as model.Model.from_dict takes it (masks over the layouts, 0 by default)."""
    masks = u.pop("_masks")
    u.pop("_params")
    for lay in masks:
        if list(lay) not in u["layouts"]:
            raise ParseError("%s: unit %s: mask %s is not one of its layouts" % (path, u["tags"], _lay(*lay)))
    u["layout_masks"] = [[n, q, masks.get((n, q), 0)] for n, q in u["layouts"]]
    return u


# ---- collmodel/6 unit dicts --------------------------------------------------------


def flat_tags(tags):
    """A collmodel/6 unit's tags with its "variant" flattened, coll first."""
    out = {k: v for k, v in tags.items() if k != "variant"}
    out.update(tags.get("variant", {}))
    return dict({"coll": out.pop("coll")}, **out)


def map_of(alg, d):
    """The param map of a collmodel/6 entry (its stored hash is of the earlier identity, which named
    the algorithm: not checked); ValueError for another rule version."""
    return param_map.from_dict(alg, {k: v for k, v in d.items() if k != "hash"})


def entry_of(op, name, info):
    keys = {}
    if info.get("leaf"):
        keys["func_name"] = info["leaf"]
    if info.get("restrictions"):
        keys["restrictions"] = ",".join(canon_condition(r) for r in info["restrictions"])
    if info.get("inner"):
        keys["inner"] = ",".join(info["inner"])
    return catalog_entry(op, name, keys)


def param_from_v6(d, path=""):
    """A param_variant from a param-map unit of a collmodel/6 file (tags kind=param_map, algoparam's
    output): its tags without kind, each algorithm's records with their parameters, its map as the
    fit (a map of another rule version kept raw, as stale_map, for algoparam --refit)."""
    tags = flat_tags(d["tags"])
    tags.pop("kind")
    v = param_variant(tags, d["layouts"], d["domain"], [canon_condition(c) for c in d["conditions"]])
    v.notes, v.runs, v.jobs = list(d.get("notes", [])), list(d.get("runs", [])), list(d["data"]["jobs"])
    names = list(d["algorithms"]) + [r["alg"] for r in d["data"]["measurements"] if r["alg"] not in d["algorithms"]]
    for name in dict.fromkeys(names):
        info = d["algorithms"].get(name) or {}
        x = v.model(coll_algo(entry_of(tags["coll"], name, info)))
        x.data.meas = [{k: val for k, val in r.items() if k not in ("alg", "inner")}
                       for r in d["data"]["measurements"] if r["alg"] == name]
        if info.get("param_map"):
            try:
                x.fit = map_of(name, info["param_map"])
            except ValueError:
                x.stale_map = info["param_map"]
    return v


def variant_from_v6(d, path=""):
    """A select_variant from a collmodel/6 unit dict (read), or a param_variant for a param-map unit
    (param_from_v6). An algorithm's records under other inner selections than its curves' go to
    models of their own (one coll_algo per inner selection); a curve to the model of the latest
    measurement at its layout (else of fit_inner); its prechecks to the model with its curves."""
    if d["tags"].get("kind") == "param_map":
        return param_from_v6(d, path)
    tags = flat_tags(d["tags"])
    op = tags["coll"]
    v = select_variant(tags, d["layouts"], d["domain"], [canon_condition(c) for c in d["conditions"]])
    v.masks = {(n, q): m for n, q, m in d["layout_masks"]}
    v.notes, v.runs = list(d.get("notes", [])), list(d.get("runs", []))
    data, fit = d["data"], d["fit"]
    v.jobs = list(data["jobs"])
    if fit.get("version") not in (1, FIT_VERSION):
        raise ValueError("%s: fit version %s, this tool has %d" % (path, fit.get("version"), FIT_VERSION))
    trees = data["inner_files"]
    names = list(d["algorithms"])
    for r in data["measurements"] + data["prechecks"]:
        if r["alg"] not in names:
            names.append(r["alg"])
    for a in list(fit["curves"]) + list(fit.get("penalty", {})) + list(fit.get("inner", {})):
        if a not in names:
            names.append(a)
    for name in names:
        info = d["algorithms"].get(name) or {}
        entry = entry_of(op, name, info)
        theta = map_of(name, info["param_map"]) if info.get("param_map") else info.get("params")
        fit_inner = fit.get("inner", {}).get(name)

        def algo_under(h):
            if not entry.inner or h is None:
                return coll_algo(entry, theta)
            if h not in trees:
                raise ValueError("%s: %s: inner selection %s is not in the unit" % (path, name, h))
            return coll_algo(entry, theta, inner=coll_algo.auto(op, trees[h]))
        primary = v.model(algo_under(fit_inner))
        for r in data["measurements"]:
            if r["alg"] == name:
                x = v.model(algo_under(r.get("inner"))) if entry.inner else primary
                x.data.meas.append({k: val for k, val in r.items() if k not in ("alg", "inner")})
        for r in data["prechecks"]:
            if r["alg"] == name:
                primary.data.precheck.append({k: val for k, val in r.items() if k != "alg"})
        if fit["curves"].get(name):
            # a curve belongs to the inner selection of the latest measurement at its layout, else fit_inner's
            at = {}
            for r in data["measurements"]:
                if r["alg"] == name and r.get("inner") and not r.get("anchor") and not r.get("growth"):
                    at[(r["N"], r["ppn"])] = r["inner"]
            p = fit.get("penalty", {}).get(name)
            owners = {}
            for c in fit["curves"][name]:
                lay = (c["N"], c["ppn"])
                x = v.model(algo_under(at.get(lay, fit_inner))) if entry.inner else primary
                owners.setdefault(x.key(), (x, {}))[1][lay] = np.array(c["log2_t"])
            for x, curves in owners.values():
                pen = None if p is None or len(owners) > 1 else {True: p["intra"], False: p["inter"]}
                x.fit = algo_fit(d["sizes"], curves, pen)
    return v


def variant_to_v6(v):
    """The collmodel/6 unit dict of a select_variant (what modelfile.dumps writes): one section per
    algorithm name, its models' curves together (fitted()); ValueError for two models of one name
    under the same inner selection."""
    if isinstance(v, param_variant):
        return param_to_v6(v)
    r6 = lambda x: [round(float(y), 6) for y in x]
    rn = lambda x: None if x is None else r6(x)
    fitted = v.fitted()
    tags = {"coll": v.coll, "variant": {k: v.tags[k] for k in RECIPES if k in v.tags}}
    tags.update({k: val for k, val in v.tags.items() if k != "coll" and k not in RECIPES})
    algorithms, meas, pre, trees = {}, [], [], {}
    fit = {"version": FIT_VERSION, "inner": {}, "curves": {}, "penalty": {}}
    for name in v.names():
        xs = v.by_name(name)
        main = fitted.get(name) or xs[0]
        e, algo = main.algo.entry, main.algo
        info = {"leaf": e.keys.get("func_name"), "restrictions": algo.restrictions,
                "mask": algo.mask(v.conditions), "inner": [str(i) for i in e.inner]}
        if isinstance(algo.theta, dict):
            info["params"] = algo.theta
        elif algo.theta is not None:
            info["param_map"] = algo.theta.to_dict()

        algorithms[name] = info
        inner_of = {}
        for x in xs:
            h = None
            if x.algo.inner is not None and x.algo.inner.tree is not None:
                h = file_hash(x.algo.inner.tree)
                trees[h] = x.algo.inner.tree
            if h in inner_of:
                raise ValueError("%s: %s: models %s and %s in one collmodel/6 section"
                                 % (tag_str(v.tags), name, inner_of[h].key(), x.key()))
            inner_of[h] = x
            meas += [dict(r, alg=name, **({"inner": h} if h else {})) for r in x.data.meas]
            pre += [dict(r, alg=name) for r in x.data.precheck]
        if name in fitted:
            f = fitted[name].fit
            last = [x for x in xs if x.has_fit][-1]
            h = next((k for k, x in inner_of.items() if x is last), None)
            if h:
                fit["inner"][name] = h
            fit["curves"][name] = [{"N": l[0], "ppn": l[1], "log2_t": r6(c)} for l, c in sorted(f.curves.items())]
            p = f.layout_model().a
            fit["penalty"][name] = {"intra": rn(p[True]), "inter": rn(p[False])}
    return {
        "tags": tags, "what": "%s-latency" % v.coll,
        "sizes": v.sizes, "domain": v.domain, "layouts": [list(l) for l in v.layouts],
        "conditions": v.conditions, "algorithms": algorithms,
        "layout_masks": [[l[0], l[1], v.masks.get(l, 0)] for l in v.layouts],
        "left_out": v.left_out(), "notes": v.notes,
        "data": {"jobs": v.jobs, "measurements": meas, "prechecks": pre, "inner_files": trees},
        "fit": fit, "runs": v.runs,
    }


def param_to_v6(v):
    """The collmodel/6 param-map unit of a param_variant (tags kind=param_map), as algoparam wrote it."""
    tags = {"coll": v.coll, "variant": {k: v.tags[k] for k in RECIPES if k in v.tags}}
    tags.update({k: val for k, val in v.tags.items() if k != "coll" and k not in RECIPES}, kind="param_map")
    algorithms, meas = {}, []
    for x in v.models.values():
        info = {"leaf": x.algo.entry.keys.get("func_name"), "restrictions": [], "mask": 0, "inner": []}
        if x.fit is not None:
            info["param_map"] = x.fit.to_dict()
        algorithms[x.name] = info
        meas += [dict(r, alg=x.name) for r in x.data.meas]
    return {"tags": tags, "what": "%s-latency" % v.coll, "sizes": [1], "domain": v.domain,
            "layouts": [list(l) for l in v.layouts], "conditions": v.conditions, "algorithms": algorithms,
            "layout_masks": [[l[0], l[1], 0] for l in v.layouts], "left_out": [], "notes": v.notes,
            "data": {"jobs": v.jobs, "measurements": meas, "prechecks": [], "inner_files": {}},
            "fit": {"version": FIT_VERSION, "inner": {}, "curves": {}, "penalty": {}}, "runs": v.runs}
