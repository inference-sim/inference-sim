# Original to inference-sim.
"""The upgrade report of design 12.4: what moving an engine to another commit changes, and what it blocks.

The functions are the library: the dashboard imports them to grade a run with the same diff the
upgrade preflight uses (design 11.3), so the grade and the report cannot disagree. main() is a thin
command line over them: it reads an engine's committed lists, derives the new commit's from a
source checkout with the engine's own generators, and prints the report as JSON.

The report has five parts.
  surface       the items the new commit adds or removes, each added item with the status the
                engine's status.json gives it, or "unstatused" (an item no one has decided on); the
                items present at both whose facts (every key but the status and the line numbers,
                such as a default, a condition or a priority list) differ, each with its status and
                the keys that differ; the transformers_fallback
                items are the Transformers-backed fallback paths
  fields        the fields added, removed or changed in status (the new list is derived from --source
                unless --new-fields gives it; a new field is "unstatused"), for a demand (field -> value ->
                points the dashboard could not run) which of it the engine models, and, for an engine
                whose gen_fields writes fields/declarations.json (SGLang), the declarations (type,
                default, choices, ...) that changed; null for an engine without one
  source        the ported files (every "Derived from" line of a Go file's header, file level) whose
                upstream file changed, with its new path when it was renamed; the changed upstream
                files that a Go comment cites (a path relative to python/sglang/srt/ resolved) and no
                header names; the host and graph code paths whose function hashes changed, and the
                code-path entries whose class or function moved to another file (code_path_moves);
                and the kernel implementations whose code hash changed
  models        for each catalog model: its entry, how the engine supports it before and after, the
                models that run only through a Transformers fallback, and the missing coefficients
  coefficients  the CodeIDs and kernel code hashes of the new commit that no registry coefficient names
                (code_ids null, with code_ids_unknown, when the code paths could not be hashed)

A coefficient names the code it was fitted for (code_ids, kernel_impls), so one the new commit does
not name is missing for every model on the engine; the report does not attribute it to one model.

Usage (-B: no __pycache__ in the checkouts the generators are loaded from):
    python3 -I -B upgrade_report.py --engine vllm|sglang --repo <inference-sim checkout> \\
        --source <engine git checkout at the new commit> [--old-source <checkout at the pin>] \\
        [--demand demand.json] [--new-fields fields.json] [--new-kernel-impls kernel_impls.json]
"""

import argparse
import ast
import gzip
import importlib.util
import inspect
import json
import os
import re
import subprocess
import sys

FALLBACK = "transformers_fallback"
DERIVED = re.compile(r"^// Derived from (\S+) at ", re.M)
COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
# A Go string literal (interpreted or raw), and a path in one anchored to a line (a.py:42 or
# a.py:42-46@rev): a refusal or reason that cites upstream. A bare path in a string is data.
STRING = re.compile(r'"(?:[^"\\\n]|\\.)*"|`[^`]*`')
LINE_CITE = re.compile(r"((?:[A-Za-z0-9_][A-Za-z0-9_./-]*/)?[A-Za-z0-9_][A-Za-z0-9_.-]*\.py):\d")
PY_PATH = re.compile(r"(?:[A-Za-z0-9_][A-Za-z0-9_./-]*/)?[A-Za-z0-9_][A-Za-z0-9_.-]*\.py\b")
CODE_IDS = re.compile(r"\bcode_ids:\s*\[([^\]]*)\]")
IMPLS = re.compile(r"\bkernel_impls:\s*\[(.*)\]\s*$", re.M)
HASH = re.compile(r"\bcode_hash:\s*([0-9a-f]{64})")
ARCH = re.compile(r"^\s+architecture:\s*(\S+)\s*$", re.M)


# The keys of a surface item that are not a fact of the source: what status.json adds (the
# committed items carry it, the derived ones do not) and where the oracle records a divergence.
# Every other key is compared; a site is compared by file (LINE), so a move to another file is a
# change and a move within a file is not.
SURFACE_IGNORED = frozenset(("status", "issue", "reason", "evidence", "why", "citation", "refusal", "recorded",
                             "direct", "divergence_issue", "recorded_in", "lines"))
# The keys of a surface item that hold only line numbers: a difference in them alone makes the item
# relined, never changed.
SURFACE_LINE_KEYS = frozenset(("site", "lines"))
# The keys of a field declaration that say where it is, not what it is.
DECLARATION_IGNORED = frozenset(("site", "read_at"))
# A site in a value ("mem_cache/x.py:430", "a.py:12-14"): compared by file, not by line, so an edit
# above it is no change.
LINE = re.compile(r"(\.py):\d+(?:-\d+)?")
# The directories a comment's upstream path may be relative to, tried in order when the path does
# not exist as written: SGLang's comments cite most files relative to python/sglang/srt/.
CITE_ROOTS = {"sglang": ("python/sglang/srt/", "python/sglang/", "python/"), "vllm": ()}


def _same(a, b):
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def _unlined(v, drop=frozenset()):
    """v with every site's line numbers removed, and the keys in drop removed from nested records."""
    if isinstance(v, str):
        return LINE.sub(r"\1", v)
    if isinstance(v, list):
        return [_unlined(x, drop) for x in v]
    if isinstance(v, dict):
        return {k: _unlined(x, drop) for k, x in v.items() if k not in drop}
    return v


def changed_keys(old, new, ignored, drop=frozenset()):
    """{key: {"from", "to"}} for each key of two records, but the ignored ones, whose content differs
    (sites inside a value compared by file, not by line). A key on one side only is a change even when
    the other side's value is null: it carries "added" or "removed", and null on the side that lacks it."""
    out = {}
    for k in sorted((set(old) | set(new)) - ignored):
        a, b = old.get(k), new.get(k)
        if (k in old) != (k in new):
            out[k] = {"from": a, "to": b, ("added" if k in new else "removed"): True}
        elif not _same(_unlined(a, drop), _unlined(b, drop)):
            out[k] = {"from": a, "to": b}
    return out


def surface_diff(old_items, new_items, statuses):
    """The surface items a commit adds, removes or changes. old_items are the committed surface.json
    items, new_items the items derived at the commit ({id, category, site, ...}), statuses the
    engine's status.json "items". Every added item carries its status, or "unstatused". An item at
    both is changed when any key that is a fact of the source differs (SURFACE_IGNORED aside); "keys"
    lists them, and "from" and "to" are its "value". A status given for the old facts does not carry over.
    "relined" are the items whose facts differ only in the line numbers of the sites they record."""
    old = {i["id"]: i for i in old_items}
    new = {i["id"]: i for i in new_items}
    added = []
    for k in sorted(set(new) - set(old)):
        st = statuses.get(k) or {}
        row = {"id": k, "category": new[k]["category"], "site": new[k]["site"], "status": st.get("status", "unstatused")}
        for extra in ("issue", "reason"):
            if extra in st:
                row[extra] = st[extra]
        added.append(row)
    removed = [{"id": k, "category": old[k]["category"], "status": old[k]["status"]} for k in sorted(set(old) - set(new))]
    changed, relined = [], []
    for k in sorted(set(old) & set(new)):
        keys = changed_keys(old[k], new[k], SURFACE_IGNORED)
        if not keys and any(not _same(old[k].get(f), new[k].get(f))
                            for f in (set(old[k]) | set(new[k])) - (SURFACE_IGNORED - SURFACE_LINE_KEYS)):
            relined.append(k)
        if keys:
            changed.append({"id": k, "category": new[k]["category"], "status": (statuses.get(k) or {}).get("status", "unstatused"),
                            "from": old[k].get("value"), "to": new[k].get("value"), "keys": keys})
    by_status = {}
    for r in added:
        by_status[r["status"]] = by_status.get(r["status"], 0) + 1
    return {
        "added": added,
        "removed": removed,
        "changed": changed,
        "relined": relined,
        "distance": {"added": len(added), "removed": len(removed), "changed": len(changed), "relined": len(relined),
                     "unstatused": by_status.get("unstatused", 0),
                     "added_by_status": dict(sorted(by_status.items()))},
        "transformers_fallback": [r["id"] for r in added if r["category"] == FALLBACK],
    }


def _covers(fld, value):
    vc = fld.get("value_classes") or {}
    if vc.get("type") in ("enumerated", "boolean") and "covered" in vc:
        return value in vc["covered"]
    return None


def field_demand(old_fields, new_fields, demand):
    """The field changes of a commit and what a demand needs of it. old_fields and new_fields are
    the "fields" of fields.json; demand is {field name: {value: points}}, the points the dashboard
    could not run for lack of that field's value ("" is the field with no value in view). A row is
    blocked when the field is absent or not modelled, or its value is outside the covered classes
    (numeric classes are not evaluated here)."""
    old = {(f["source"], f["name"]): f for f in old_fields}
    new = {(f["source"], f["name"]): f for f in new_fields}
    changed = [{"name": k[1], "source": k[0], "from": old[k]["status"], "to": new[k]["status"]}
               for k in sorted(set(old) & set(new)) if old[k]["status"] != new[k]["status"]]
    by_name = {}
    for f in new_fields:
        by_name.setdefault(f["name"], []).append(f)
    rows = []
    for name, values in demand.items():
        fields = by_name.get(name)
        for value, points in values.items():
            if not fields:
                rows.append({"field": name, "value": value, "points": points, "status": "absent", "blocked": True})
                continue
            modelled = [f for f in fields if f["status"] == "modelled"]
            status = "modelled" if modelled else fields[0]["status"]
            seen = [c for c in (_covers(f, value) for f in modelled) if c is not None] if value else []
            value_covered = any(seen) if seen else None
            rows.append({"field": name, "value": value, "points": points, "status": status,
                         "value_covered": value_covered, "blocked": status != "modelled" or value_covered is False})
    rows.sort(key=lambda r: (-r["points"], r["field"], r["value"]))
    return {
        "added": [{"name": k[1], "source": k[0], "status": new[k]["status"]} for k in sorted(set(new) - set(old))],
        "removed": [{"name": k[1], "source": k[0]} for k in sorted(set(old) - set(new))],
        "status_changed": changed,
        "demand": rows,
        "blocked_points": sum(r["points"] for r in rows if r["blocked"]),
    }


def declaration_diff(old, new):
    """Per section of two fields/declarations.json documents (server_args, cli_only, env, ...): the
    names added and removed, and each name whose declaration (type, default, choices, resolvable,
    flags, ...) differs, with the keys that do (sites aside). A field whose status is unchanged can
    still have a new default; this is where it shows."""
    out = {}
    for sec in sorted(k for k in set(old) | set(new) if isinstance(old.get(k, new.get(k)), dict)):
        o, n = old.get(sec) or {}, new.get(sec) or {}
        changed = []
        for k in sorted(set(o) & set(n)):
            keys = changed_keys(o[k], n[k], DECLARATION_IGNORED, DECLARATION_IGNORED) if isinstance(o[k], dict) and isinstance(n[k], dict) \
                else ({} if _same(_unlined(o[k], DECLARATION_IGNORED), _unlined(n[k], DECLARATION_IGNORED)) else {"": {"from": o[k], "to": n[k]}})
            if keys:
                changed.append({"name": k, "keys": keys})
        out[sec] = {"added": sorted(set(n) - set(o)), "removed": sorted(set(o) - set(n)), "changed": changed}
    return out


def new_field_list(gen, src, status, old_fields):
    """The fields of the new commit, derived from its source by the engine's gen_fields (gen): each
    field the pin lists keeps its row (status, value classes), a new one is "unstatused". status is
    the engine's fields/status.json, for the env reads it lists by hand. A tree the generator cannot
    read (an env read by a name it cannot list) stops the report rather than diffing nothing."""
    try:
        keys = gen.field_keys(src, status)
    except SystemExit as e:
        raise SystemExit("upgrade_report: cannot derive the new commit's fields from --source; update the engine's "
                         "fields/status.json, or pass --new-fields (a fields.json for the new commit):\n%s" % e)
    old = {(f["source"], f["name"]): f for f in old_fields}
    return [old.get((s, n)) or {"name": n, "source": s, "status": "unstatused"} for s, n in keys]


def code_path_diff(old_table, new_table):
    """Per path (host, graphs): the CodeIDs and the functions whose hash changed, appeared or went."""
    old = {p["path"]: p for p in old_table["paths"]}
    out = []
    for p in new_table["paths"]:
        o = old.get(p["path"], {"code_id": None, "functions": []})
        of = {f["id"]: f["hash"] for f in o["functions"]}
        nf = {f["id"]: f["hash"] for f in p["functions"]}
        out.append({"path": p["path"], "from": o["code_id"], "to": p["code_id"],
                    "changed": sorted(k for k in nf if k in of and of[k] != nf[k]),
                    "added": sorted(set(nf) - set(of)), "removed": sorted(set(of) - set(nf))})
    return out


def kernel_impls_diff(old, new):
    """The kernel implementations whose selection (primitive, selection, library, variant, target
    arch) is new, gone or has another code hash; hashes are the new code hashes of the added and
    changed ones, which a coefficient fitted for the build must be refitted or moved for."""
    def key(i):
        return (i["primitive"], i["selection"], i["library"], i["variant"], i["target_arch"])
    o = {key(i): i["code_hash"] for i in old["implementations"]}
    n = {key(i): i["code_hash"] for i in new["implementations"]}
    added = sorted(k for k in n if k not in o)
    changed = sorted(k for k in n if k in o and o[k] != n[k])
    return {"added": added, "removed": sorted(k for k in o if k not in n), "changed": changed,
            "hashes": sorted({n[k] for k in added + changed})}


def header(text):
    """A Go file's header: the lines before its package clause."""
    m = re.search(r"^package ", text, re.M)
    return text[:m.start()] if m else text


def derived_files(texts):
    """{upstream path: [file]} from every "Derived from <path> at ..." line of each file's header
    (a file ported from several upstream files has one per file); texts is {file: text}. The unit
    is a file: a ported Go file is not mapped to a function."""
    out = {}
    for name, text in texts.items():
        for u in dict.fromkeys(DERIVED.findall(header(text))):
            out.setdefault(u, []).append(name)
    return {k: sorted(v) for k, v in sorted(out.items())}


def cited_files(texts):
    """{upstream path: [file]} for every upstream path (a/b.py) a comment of a file names, or a string
    of it names with a line (a/b.py:42); texts is {file: text}. A citation is not a port: these files are reported apart from derived_files."""
    out = {}
    for name, text in texts.items():
        for c in COMMENT.findall(text):
            for u in PY_PATH.findall(c):
                out.setdefault(u, set()).add(name)
        for lit in STRING.findall(COMMENT.sub("", text)):
            for u in LINE_CITE.findall(lit):
                out.setdefault(u, set()).add(name)
    return {k: sorted(v) for k, v in sorted(out.items())}


def resolve_cited(cited, roots, exists, tree=(), new_tree=()):
    """cited (the cited_files) keyed by the upstream path each citation names: a path that does not
    exist as written (exists(path) is false) is tried under each of roots in order, and the first
    that exists names it. Failing that, a citation relative to a subdirectory (kv/alloc/demand.py) or
    a bare file name names the one file that ends with it: first in tree, the pin's upstream files under
    roots (the citation was written against the pin, and a file the range deletes or renames is only
    there), then in new_tree, the target's. A name that several files share, or none, stays as written."""
    out = {}
    for u, files in cited.items():
        full = u if exists(u) else next((r + u for r in roots if exists(r + u)), None)
        if full is None:
            full = u
            for t in (tree, new_tree):
                hits = [p for p in t if p.endswith("/" + u)]
                if hits:
                    full = hits[0] if len(hits) == 1 else u
                    break
        out.setdefault(full, set()).update(files)
    return {k: sorted(v) for k, v in sorted(out.items())}


def find_symbol(root, fid, find_function, refused):
    """Where a code-path entry "<file>::<qualified name>" is at a commit: [fid] when it resolves as
    written, else every "<file>::<qualified name>" under the entry's top directory that defines the
    qualified name (a class or function moved to another file; git's rename detection sees only
    whole files)."""
    rel, qual = fid.split("::", 1)

    def defines(path):
        try:
            with open(os.path.join(root, path), encoding="utf-8") as f:
                text = f.read()
        except OSError:
            return False
        parts = qual.split(".")
        if not all(re.search(r"^\s*(?:async\s+)?(?:def|class)\s+%s\b" % re.escape(p), text, re.M) for p in parts):
            return False
        try:
            find_function(ast.parse(text, filename=path), qual, path)
        except (refused, SyntaxError):
            return False
        return True
    if defines(rel):
        return [fid]
    top = rel.split("/", 1)[0]
    found = []
    for d, dirs, files in os.walk(os.path.join(root, top)):
        dirs[:] = sorted(x for x in dirs if not x.startswith(".") and x not in ("test", "tests", "__pycache__"))
        for fn in sorted(files):
            if fn.endswith(".py"):
                path = os.path.relpath(os.path.join(d, fn), root).replace(os.sep, "/")
                if defines(path):
                    found.append(path + "::" + qual)
    return found


def code_path_moves(root, spec, find_function, refused):
    """The code-path spec entries that do not resolve at the commit in root: each with the one entry
    it moved to ("to"), or "to" null and the candidates (none: gone; several: ambiguous)."""
    out = []
    for path in sorted(spec["paths"]):
        for e in spec["paths"][path]:
            where = find_symbol(root, e["id"], find_function, refused)
            if where != [e["id"]]:
                out.append({"path": path, "id": e["id"], "to": where[0] if len(where) == 1 else None, "candidates": where})
    return out


def code_paths_at(cp, root, spec, old_table):
    """(code_path_diff or {"error"}, {path: CodeID} or None, code_path_moves, why unknown or None) at
    the commit in root; cp is substrate/tools/codepaths/gen_code_paths.py. A spec entry that moved to
    another file is hashed where it is now, as the spec updated for the commit would name it. An
    entry found nowhere or in several files, or any other refusal, leaves the CodeIDs unknown (None)."""
    spec = json.loads(json.dumps(spec))
    moves = code_path_moves(root, spec, cp.find_function, cp.Refused)
    for m in moves:
        if m["to"] is None:
            why = "%s: %s is in %d files at %s%s" % (m["path"], m["id"], len(m["candidates"]), spec["engine"]["commit"],
                                                    (": " + ", ".join(m["candidates"])) if m["candidates"] else "")
            return {"error": why}, None, moves, why
        next(e for e in spec["paths"][m["path"]] if e["id"] == m["id"])["id"] = m["to"]
    try:
        new_table = cp.generate(root, spec)
    except cp.Refused as e:
        return {"error": str(e)}, None, moves, str(e)
    return code_path_diff(old_table, new_table), {p["path"]: p["code_id"] for p in new_table["paths"]}, moves, None


def source_diff(derived, changed_files, code_paths, kernel_impls, renames=None, cited=None):
    """The ported files whose upstream file changed in the commit range, each with the path a
    renamed upstream file has now (renames is {old: new}); the changed upstream files that comments
    cite (cited, the cited_files) and no header names; code_paths (the code_path_diff) and
    kernel_impls (the kernel_impls_diff, or None when the engine has none)."""
    renames = renames or {}
    # a comment may cite a renamed file by its new path: that path changed too
    changed = set(changed_files) | set(renames.values())

    def row(u, f):
        return dict({"upstream": u, "files": f}, **({"renamed_to": renames[u]} if u in renames else {}))
    return {
        "ported_files_changed": [row(u, f) for u, f in derived.items() if u in changed],
        "cited_files_changed": [row(u, f) for u, f in (cited or {}).items() if u in changed and u not in derived],
        "code_paths": code_paths,
        "kernel_impls": kernel_impls,
    }


def uncovered(code_ids, impl_hashes, covered_code_ids, covered_hashes, unknown=None):
    """The new commit's CodeIDs ({path: id}) and the new code hashes of its added or changed kernel
    implementations that no coefficient names. code_ids None is a commit whose code paths could not
    be hashed: its "code_ids" is null and "code_ids_unknown" says why (an empty map would read as
    "no coefficient is missing")."""
    out = {"code_ids": None if code_ids is None else {p: c for p, c in sorted(code_ids.items()) if c not in covered_code_ids},
           "kernel_code_hashes": sorted(h for h in set(impl_hashes) if h not in covered_hashes)}
    if code_ids is None:
        out["code_ids_unknown"] = unknown or "the code paths could not be hashed"
    return out


def model_report(models, old_arch, new_arch, missing):
    """models is {name: architecture} (the catalog); old_arch and new_arch are {architecture:
    "native" | "transformers"} before and after (old_arch None when no old tree is given); an
    architecture in neither table is "unregistered", which the engine runs through its Transformers
    backend or refuses. missing is the uncovered coefficients."""
    rows = []
    for name, arch in sorted(models.items()):
        after = new_arch.get(arch, "unregistered")
        before = None if old_arch is None else old_arch.get(arch, "unregistered")
        rows.append({"model": name, "architecture": arch, "catalog_entry": True, "support": {"from": before, "to": after},
                     "changed": None if before is None else before != after,
                     "transformers_only": after != "native", "missing_coefficients": missing})
    return {"models": rows, "transformers_only": [r["model"] for r in rows if r["transformers_only"]]}


# ----------------------------------------------------------------------------------------------
# The command line: reading the repository and the checkouts.


def load_json(path):
    """The JSON document at path, or at path + ".gz" when only that is committed (fields.json, SUB-13)."""
    if not os.path.exists(path) and os.path.exists(path + ".gz"):
        with gzip.open(path + ".gz", "rt", encoding="utf-8") as f:
            return json.load(f)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_module(path, name):
    """The module at path, imported with no __pycache__ written beside it or its imports, so a run
    leaves the checkout as it was."""
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, os.path.dirname(path))
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.pop(0)
    return mod


def catalog_models(catalog):
    """{model: architecture} from each catalog entry's derived graph."""
    out = {}
    models = os.path.join(catalog, "models")
    for name in sorted(os.listdir(models)):
        g = os.path.join(models, name, "graph.yaml")
        if os.path.isfile(g):
            with open(g, encoding="utf-8") as f:
                m = ARCH.search(f.read())
            if m:
                out[name] = m.group(1)
    return out


def coverage(coefficients):
    """(CodeIDs, kernel code hashes) that some registry coefficient names."""
    ids, hashes = set(), set()
    for fn in sorted(os.listdir(coefficients)):
        if not fn.endswith(".yaml"):
            continue
        with open(os.path.join(coefficients, fn), encoding="utf-8") as f:
            text = f.read()
        for m in CODE_IDS.finditer(text):
            ids.update(x.strip() for x in m.group(1).split(",") if x.strip())
        for m in IMPLS.finditer(text):
            hashes.update(HASH.findall(m.group(1)))
    return ids, hashes


def go_sources(root):
    out = {}
    for d, _, files in os.walk(root):
        for fn in files:
            if fn.endswith(".go"):
                p = os.path.join(d, fn)
                with open(p, encoding="utf-8") as f:
                    out[os.path.relpath(p, root)] = f.read()
    return out


# The repository directories outside the engine's whose Go files cite upstream too: the cost model
# (substrate/kernel) and the driver and CLI price and drive what the engine decides.
CITING_DIRS = ("substrate", "sim", "cmd", "internal")


def citing_sources(repo, base):
    """{file: text} of every Go file that may cite upstream: the engine directory's (keyed relative to
    it, as go_sources keys them) and those of CITING_DIRS (keyed relative to the engine directory too,
    ../../substrate/...)."""
    out = go_sources(base)
    for top in CITING_DIRS:
        for rel, text in go_sources(os.path.join(repo, top)).items():
            out[os.path.relpath(os.path.join(repo, top, rel), base)] = text
    return out


def git(src, *args):
    r = subprocess.run(["git", "-C", src] + list(args), capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit("upgrade_report: git %s: %s" % (" ".join(args), r.stderr.strip()))
    return r.stdout.strip()


def upstream_changes(src, pin, commit):
    """The upstream files the range changed, by their path at the pin, and {old: new} for the ones
    it renamed (git's rename detection; a ported file's header names the old path)."""
    changed, renames = [], {}
    for line in git(src, "diff", "-M", "--name-status", pin, commit).splitlines():
        parts = line.split("\t")
        if parts[0].startswith("R"):
            renames[parts[1]] = parts[2]
        if not parts[0].startswith("A"):
            changed.append(parts[1])
    return changed, renames


def derive_items(gen, src, repo, manifest):
    """The generators differ in signature: vLLM's derive(src, repo, manifest) reads the metric
    manifest, SGLang's derive(src, repo) the oracle's tree-core divergences, from the engine
    directory (repo)."""
    params = inspect.signature(gen.derive).parameters
    if len(params) == 3:
        return gen.derive(src, repo, manifest)
    return gen.derive(src, repo) if "repo" in params else gen.derive(src)


def build_report(a):
    base = os.path.join(a.repo, "engines", a.engine)
    surf = os.path.join(base, "tools", "surface")
    gen = load_module(os.path.join(surf, "gen_surface.py"), "gen_surface_" + a.engine)
    cp = load_module(os.path.join(a.repo, "substrate", "tools", "codepaths", "gen_code_paths.py"), "gen_code_paths")
    old_table = load_json(os.path.join(base, "code_paths.json"))
    commit, pin = git(a.source, "rev-parse", "HEAD"), old_table["engine"]["commit"]
    gen.UPSTREAM["tag"], gen.UPSTREAM["commit"] = gen.resolve_upstream(base, a.source, None, None)

    report = {"engine": a.engine, "from": {"version": old_table["engine"]["version"], "commit": pin}, "to": {"commit": commit}}
    statuses = load_json(os.path.join(surf, "status.json")).get("items", {})
    report["surface"] = surface_diff(load_json(os.path.join(base, "surface.json"))["items"],
                                     derive_items(gen, a.source, base, a.manifest), statuses)

    old_fields = load_json(os.path.join(base, "fields.json"))["fields"]
    gf = load_module(os.path.join(base, "fields", "gen_fields.py"), "gen_fields_" + a.engine)
    if a.new_fields:
        new_fields = load_json(a.new_fields)["fields"]
    else:
        new_fields = new_field_list(gf, a.source, load_json(os.path.join(base, "fields", "status.json")), old_fields)
    report["fields"] = field_demand(old_fields, new_fields, load_json(a.demand) if a.demand else {})
    decl_path = os.path.join(base, "fields", "declarations.json")
    report["fields"]["declarations"] = None
    if os.path.isfile(decl_path):
        report["fields"]["declarations"] = declaration_diff(load_json(decl_path), gf.declarations(a.source))

    spec = load_json(os.path.join(base, "code_paths", "spec.json"))
    spec["engine"]["commit"] = commit
    paths, new_ids, moves, unknown = code_paths_at(cp, a.source, spec, old_table)
    impls, new_hashes = None, []
    impls_path = os.path.join(base, "kernel_impls.json")
    if os.path.isfile(impls_path):
        old_impls = load_json(impls_path)
        new_impls = load_json(a.new_kernel_impls) if a.new_kernel_impls else old_impls
        impls = kernel_impls_diff(old_impls, new_impls)
        new_hashes = impls["hashes"]
    changed, renames = upstream_changes(a.source, pin, commit) if pin != commit else ([], {})
    texts = go_sources(base)
    changed_set = set(changed) | set(renames.values())
    roots = CITE_ROOTS[a.engine]
    def py_tree(rev):
        return [p for p in git(a.source, "ls-tree", "-r", "--name-only", rev).splitlines()
                if p.endswith(".py") and any(p.startswith(r) for r in roots)] if roots else []
    cited = resolve_cited(cited_files(citing_sources(a.repo, base)), roots,
                          lambda p: p in changed_set or os.path.isfile(os.path.join(a.source, p)),
                          py_tree(pin), py_tree("HEAD"))
    report["source"] = source_diff(derived_files(texts), changed, paths, impls, renames, cited)
    report["source"]["code_path_moves"] = moves

    ids, hashes = coverage(a.coefficients or os.path.join(a.repo, "substrate", "registry", "coefficients"))
    report["coefficients"] = uncovered(new_ids, new_hashes, ids, hashes, unknown)
    old_arch = gen.model_architectures(a.old_source) if a.old_source else None
    report["models"] = model_report(catalog_models(a.catalog or os.path.join(a.repo, "substrate", "catalog")),
                                    old_arch, gen.model_architectures(a.source), report["coefficients"])
    return report


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--engine", required=True, choices=("vllm", "sglang"))
    ap.add_argument("--repo", default=".", help="the inference-sim checkout (default: the working directory)")
    ap.add_argument("--source", required=True, help="a git checkout of the engine at the new commit; it must hold the pin too")
    ap.add_argument("--old-source", help="a checkout at the pin, for the models' old support (omitted: not reported)")
    ap.add_argument("--demand", help='JSON {"field": {"value": points}}')
    ap.add_argument("--new-fields", help="the fields.json gen_fields wrote for the new commit (default: derived from --source)")
    ap.add_argument("--new-kernel-impls", help="the kernel_impls.json gen_kernel_impls wrote for the new commit")
    ap.add_argument("--manifest", help="vLLM only: the metric manifest for the new commit")
    ap.add_argument("--catalog", help="default: <repo>/substrate/catalog")
    ap.add_argument("--coefficients", help="default: <repo>/substrate/registry/coefficients")
    json.dump(build_report(ap.parse_args(argv)), sys.stdout, indent=1, sort_keys=True)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
