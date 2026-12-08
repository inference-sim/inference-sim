# Original to inference-sim.
"""Tests for upgrade_report.py on small synthetic fixtures (no engine source, no network).

Run: python3 -I engines/upgrade/test_upgrade_report.py
"""

import json
import os
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import upgrade_report as ur  # noqa: E402


def item(id_, category="connector", status="modelled"):
    return {"id": id_, "category": category, "site": "x.py:1", "status": status}


class TestSurfaceDiff(unittest.TestCase):
    def test_every_added_item_has_a_status(self):
        old = [item("connector:A"), item("connector:B", status="refused")]
        new = [item("connector:A"), item("connector:C"), item("connector:D"), item("transformers_fallback:auto", "transformers_fallback")]
        statuses = {"connector:C": {"status": "refused", "issue": "https://github.com/inference-sim/inference-sim/issues/2286"},
                    "transformers_fallback:auto": {"status": "refused", "issue": "i"}}
        d = ur.surface_diff(old, new, statuses)
        self.assertEqual({r["id"]: r["status"] for r in d["added"]},
                         {"connector:C": "refused", "connector:D": "unstatused", "transformers_fallback:auto": "refused"})
        self.assertEqual(d["added"][0]["issue"], "https://github.com/inference-sim/inference-sim/issues/2286")
        self.assertEqual(d["removed"], [{"id": "connector:B", "category": "connector", "status": "refused"}])
        self.assertEqual(d["distance"], {"added": 3, "removed": 1, "changed": 0, "relined": 0, "unstatused": 1,
                                         "added_by_status": {"refused": 2, "unstatused": 1}})
        self.assertEqual(d["transformers_fallback"], ["transformers_fallback:auto"])

    # Review of #2796: a key one side lacks is not the same as a key whose value is null.
    def test_a_key_gained_with_a_null_value_is_a_change(self):
        old = [item("engine_default:X.a", "engine_default")]
        new = [dict(item("engine_default:X.a", "engine_default"), default=None)]
        d = ur.surface_diff(old, new, {})
        self.assertEqual([c["id"] for c in d["changed"]], ["engine_default:X.a"])
        self.assertEqual(d["changed"][0]["keys"], {"default": {"from": None, "to": None, "added": True}})

    # Review of #2796 (jgchn): an item whose site moves to another file is changed; one whose site or
    # lines differ only in line numbers is relined, not dropped; a nested site in a value is compared by file.
    def test_a_site_in_another_file_is_a_change_and_line_moves_are_relined(self):
        old = [dict(item("a:moved"), site="x.py:1"), dict(item("a:lines"), site="x.py:1", lines=[3]),
               dict(item("a:nested"), when={"site": "m.py:4", "op": "eq"})]
        new = [dict(item("a:moved"), site="y.py:1"), dict(item("a:lines"), site="x.py:9", lines=[7]),
               dict(item("a:nested"), when={"site": "n.py:4", "op": "eq"})]
        d = ur.surface_diff(old, new, {})
        self.assertEqual(sorted(c["id"] for c in d["changed"]), ["a:moved", "a:nested"])
        self.assertEqual(d["changed"][0]["keys"], {"site": {"from": "x.py:1", "to": "y.py:1"}})
        self.assertEqual(d["relined"], ["a:lines"])

    def test_an_item_whose_value_differs_is_changed_and_keeps_no_old_verdict(self):
        old = [dict(item("engine_default:CacheConfig.DEFAULT_BLOCK_SIZE", "engine_default"), value=16),
               dict(item("engine_default:CacheConfig.cache_dtype", "engine_default"), value="auto"),
               item("connector:A")]
        new = [dict(item("engine_default:CacheConfig.DEFAULT_BLOCK_SIZE", "engine_default"), value=64),
               dict(item("engine_default:CacheConfig.cache_dtype", "engine_default"), value="auto"),
               item("connector:A")]
        d = ur.surface_diff(old, new, {"engine_default:CacheConfig.DEFAULT_BLOCK_SIZE": {"status": "modelled"}})
        self.assertEqual(d["changed"], [{"id": "engine_default:CacheConfig.DEFAULT_BLOCK_SIZE", "category": "engine_default",
                                         "status": "modelled", "from": 16, "to": 64,
                                         "keys": {"value": {"from": 16, "to": 64}}}])
        self.assertEqual((d["distance"]["changed"], d["added"], d["removed"]), (1, [], []))

    def test_a_value_compares_by_content_not_by_key_order(self):
        old = [dict(item("kv_report_mode:full", "kv_report_mode"), value={"a": 1, "b": [1, 2]})]
        new = [dict(item("kv_report_mode:full", "kv_report_mode"), value={"b": [1, 2], "a": 1})]
        self.assertEqual(ur.surface_diff(old, new, {})["changed"], [])

    def test_no_change_is_zero_distance(self):
        items = [item("connector:A")]
        d = ur.surface_diff(items, items, {})
        self.assertEqual(d["distance"]["added"] + d["distance"]["removed"], 0)

    def test_a_status_for_an_item_that_exists_does_not_make_it_added(self):
        items = [item("connector:A")]
        self.assertEqual(ur.surface_diff(items, items, {"connector:A": {"status": "refused"}})["added"], [])


def field(name, status="modelled", source="config", **vc):
    f = {"name": name, "source": source, "status": status}
    if vc:
        f["value_classes"] = vc
    return f


class TestFieldDemand(unittest.TestCase):
    OLD = [field("a"), field("b", "not_modelled"), field("gone")]
    NEW = [field("a"), field("b", "modelled"), field("backend", type="enumerated", values=["x", "y", "z"], covered=["x"]),
           field("flag", type="boolean", covered=["true"]), field("n", type="numeric", covered_classes=[0]),
           field("off", "not_modelled")]

    def test_added_removed_and_status_changed(self):
        d = ur.field_demand(self.OLD, self.NEW, {})
        self.assertEqual([f["name"] for f in d["added"]], ["backend", "flag", "n", "off"])
        self.assertEqual(d["removed"], [{"name": "gone", "source": "config"}])
        self.assertEqual(d["status_changed"], [{"name": "b", "source": "config", "from": "not_modelled", "to": "modelled"}])

    def test_demand_is_blocked_by_status_by_value_and_by_absence(self):
        demand = {"backend": {"x": 5, "y": 7}, "flag": {"true": 1, "false": 2}, "off": {"": 11},
                  "missing": {"": 3}, "n": {"4": 9}, "a": {"": 1}}
        rows = {(r["field"], r["value"]): r for r in ur.field_demand(self.OLD, self.NEW, demand)["demand"]}
        self.assertFalse(rows[("backend", "x")]["blocked"])
        self.assertTrue(rows[("backend", "y")]["blocked"])
        self.assertEqual(rows[("backend", "y")]["value_covered"], False)
        self.assertFalse(rows[("flag", "true")]["blocked"])
        self.assertTrue(rows[("flag", "false")]["blocked"])
        self.assertTrue(rows[("off", "")]["blocked"])
        self.assertEqual(rows[("missing", "")]["status"], "absent")
        self.assertIsNone(rows[("n", "4")]["value_covered"])
        self.assertFalse(rows[("n", "4")]["blocked"])
        self.assertFalse(rows[("a", "")]["blocked"])

    def test_blocked_points_sum_and_order(self):
        demand = {"backend": {"x": 5, "y": 7}, "off": {"": 11}}
        d = ur.field_demand(self.OLD, self.NEW, demand)
        self.assertEqual(d["blocked_points"], 18)
        self.assertEqual([r["points"] for r in d["demand"]], [11, 7, 5])


class FakeFieldGenerator:
    """What new_field_list uses of an engine's gen_fields: one call, field_keys, which raises
    SystemExit when it cannot read the tree."""
    def __init__(self, keys=None, refusal=None):
        self.keys, self.refusal = keys, refusal

    def field_keys(self, src, status):
        if self.refusal:
            raise SystemExit(self.refusal)
        return self.keys


class TestNewFieldList(unittest.TestCase):
    # #2779 item 3: without --new-fields the field diff was the old list against itself, {} with no word.
    def test_the_new_fields_come_from_the_source_with_the_status_at_the_pin(self):
        old = [field("a", type="boolean", covered=["true"]), field("gone", "not_modelled")]
        new = ur.new_field_list(FakeFieldGenerator([("config", "a"), ("config", "added"), ("env", "VLLM_X")]), "src", {}, old)
        self.assertEqual(new, [field("a", type="boolean", covered=["true"]), field("added", "unstatused"),
                               field("VLLM_X", "unstatused", "env")])
        d = ur.field_demand(old, new, {})
        self.assertEqual([f["name"] for f in d["added"]], ["added", "VLLM_X"])
        self.assertEqual(d["removed"], [{"name": "gone", "source": "config"}])

    def test_a_tree_the_generator_cannot_read_fails_with_a_message(self):
        with self.assertRaises(SystemExit) as e:
            ur.new_field_list(FakeFieldGenerator(refusal="gen_fields: dynamic_reads entries missing"), "src", {}, [])
        self.assertIn("--new-fields", str(e.exception))
        self.assertIn("gen_fields: dynamic_reads entries missing", str(e.exception))


def table(**paths):
    return {"paths": [{"path": p, "code_id": cid, "functions": [{"id": k, "hash": h} for k, h in fns.items()]}
                      for p, (cid, fns) in paths.items()]}


class TestSourceDiff(unittest.TestCase):
    def test_code_path_diff(self):
        old = table(host=("c1", {"f::a": "h1", "f::b": "h2", "f::gone": "h3"}), graphs=("g1", {"g::x": "h"}))
        new = table(host=("c2", {"f::a": "h1", "f::b": "h9", "f::new": "h4"}), graphs=("g1", {"g::x": "h"}))
        d = {p["path"]: p for p in ur.code_path_diff(old, new)}
        self.assertEqual((d["host"]["from"], d["host"]["to"]), ("c1", "c2"))
        self.assertEqual((d["host"]["changed"], d["host"]["added"], d["host"]["removed"]), (["f::b"], ["f::new"], ["f::gone"]))
        self.assertEqual((d["graphs"]["changed"], d["graphs"]["added"], d["graphs"]["removed"]), ([], [], []))

    def test_kernel_impls_diff(self):
        def impl(variant, h, prim="attention.decode"):
            return {"primitive": prim, "selection": "s", "library": "l", "variant": variant, "target_arch": "sm_90a", "code_hash": h}
        old = {"implementations": [impl("a", "1"), impl("b", "2"), impl("c", "3")]}
        new = {"implementations": [impl("a", "1"), impl("b", "9"), impl("d", "4")]}
        d = ur.kernel_impls_diff(old, new)
        self.assertEqual([k[3] for k in d["added"]], ["d"])
        self.assertEqual([k[3] for k in d["removed"]], ["c"])
        self.assertEqual([k[3] for k in d["changed"]], ["b"])
        self.assertEqual(d["hashes"], ["4", "9"])

    def test_derived_files_and_ported_files_changed(self):
        texts = {"a.go": "// Original to x.\n// Derived from vllm/v1/a.py at vLLM v0.33.0 (abc).\n",
                 "b.go": "// Derived from vllm/v1/a.py at vLLM v0.33.0 (abc).\n",
                 "c.go": "// Derived from vllm/v1/c.py at vLLM v0.33.0 (abc).\n", "d.go": "// nothing\n"}
        derived = ur.derived_files(texts)
        self.assertEqual(derived, {"vllm/v1/a.py": ["a.go", "b.go"], "vllm/v1/c.py": ["c.go"]})
        d = ur.source_diff(derived, ["vllm/v1/a.py", "vllm/other.py"], [], None)
        self.assertEqual(d["ported_files_changed"], [{"upstream": "vllm/v1/a.py", "files": ["a.go", "b.go"]}])
        self.assertEqual(ur.source_diff(derived, [], [], None)["ported_files_changed"], [])


def git(d, *args):
    subprocess.run(["git", "-C", d, "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"] + list(args),
                   check=True, capture_output=True)


class TestUpstreamChanges(unittest.TestCase):
    # #2779 item 4: tiering/async_lookup.py moved to kv_offload/async_lookup.py (R100); the ported
    # file's header names the old path, which --name-only does not list.
    def test_a_renamed_upstream_file_is_reported_with_its_new_path(self):
        old, new = "vllm/v1/kv_offload/tiering/async_lookup.py", "vllm/v1/kv_offload/async_lookup.py"
        with tempfile.TemporaryDirectory() as d:
            git(d, "init", "-q")
            for rel, text in ((old, "def lookup():\n    return 1\n" * 20), ("vllm/a.py", "x = 1\n"), ("vllm/b.py", "y = 1\n")):
                os.makedirs(os.path.dirname(os.path.join(d, rel)), exist_ok=True)
                with open(os.path.join(d, rel), "w") as f:
                    f.write(text)
            git(d, "add", "-A")
            git(d, "commit", "-qm", "pin")
            pin = subprocess.run(["git", "-C", d, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
            git(d, "mv", old, new)
            with open(os.path.join(d, "vllm/a.py"), "w") as f:
                f.write("x = 2\n")
            git(d, "commit", "-qam", "move")
            changed, renames = ur.upstream_changes(d, pin, "HEAD")
        self.assertEqual(sorted(changed), ["vllm/a.py", old])
        self.assertEqual(renames, {old: new})
        derived = {old: ["core/connector/tiering/asynclookup.go"], "vllm/b.py": ["b.go"]}
        self.assertEqual(ur.source_diff(derived, changed, [], None, renames)["ported_files_changed"],
                         [{"upstream": old, "renamed_to": new, "files": ["core/connector/tiering/asynclookup.go"]}])


class TestCitedFiles(unittest.TestCase):
    # #2779 item 5: BLIS cites upstream files in comments, not only in "Derived from" headers.
    TEXTS = {"core/kv/capacity.go": "// Original to blis-vllm.\n// per group (vllm/v1/core/kv_cache_planning.py:896-1017)\n"
                                    "var x = \"vllm/not_a_comment.py\"\n",
             "core/kv/pool.go": "// Derived from vllm/v1/core/block_pool.py at vLLM v0.33.0 (abc).\n"
                                "// see vllm/v1/core/block_pool.py:10 and vllm/v1/core/kv_cache_planning.py\n",
             "core/x.go": "\t// vllm/v1/simple_kv_offload/manager.py:40, vllm/v1/unchanged.py\n"}

    def test_cited_files_are_read_from_comments_only(self):
        self.assertEqual(ur.cited_files(self.TEXTS), {
            "vllm/v1/core/block_pool.py": ["core/kv/pool.go"],
            "vllm/v1/core/kv_cache_planning.py": ["core/kv/capacity.go", "core/kv/pool.go"],
            "vllm/v1/simple_kv_offload/manager.py": ["core/x.go"],
            "vllm/v1/unchanged.py": ["core/x.go"]})

    def test_changed_cited_files_are_their_own_section_without_the_ported_ones(self):
        changed = ["vllm/v1/core/block_pool.py", "vllm/v1/core/kv_cache_planning.py", "vllm/v1/simple_kv_offload/manager.py",
                   "vllm/not_a_comment.py"]
        d = ur.source_diff(ur.derived_files(self.TEXTS), changed, [], None, {}, ur.cited_files(self.TEXTS))
        self.assertEqual(d["ported_files_changed"], [{"upstream": "vllm/v1/core/block_pool.py", "files": ["core/kv/pool.go"]}])
        self.assertEqual(d["cited_files_changed"], [
            {"upstream": "vllm/v1/core/kv_cache_planning.py", "files": ["core/kv/capacity.go", "core/kv/pool.go"]},
            {"upstream": "vllm/v1/simple_kv_offload/manager.py", "files": ["core/x.go"]}])

    def test_a_block_comment_citation_is_read(self):
        # Review of #2780: a /* ... */ comment is a comment too.
        texts = {"core/y.go": "package y\n/* follows vllm/v1/worker/gpu_input_batch.py */\nvar s = \"vllm/in_a_string.py\"\n"}
        self.assertEqual(ur.cited_files(texts), {"vllm/v1/worker/gpu_input_batch.py": ["core/y.go"]})

    def test_a_line_anchored_citation_in_a_string_is_read(self):
        # A refusal or reason string cites upstream as path:lines(@rev); a bare path in a string is data.
        texts = {"core/r.go": 'package r\nvar a = "refused (vllm/v1/a.py:42-46@v0.32.0)"\n'
                              'var b = []string{"vllm/v1/b.py"}\nvar c = `see vllm/v1/c.py:7`\n'}
        self.assertEqual(ur.cited_files(texts), {"vllm/v1/a.py": ["core/r.go"], "vllm/v1/c.py": ["core/r.go"]})

    def test_go_files_outside_the_engine_directory_are_read_for_citations(self):
        # The engine's cost model and the driver cite upstream too (substrate/kernel, sim): a git diff -M
        # of the pin range found 23 changed files only those cite. They are keyed relative to the engine
        # directory; the engine's own files keep their keys.
        with tempfile.TemporaryDirectory() as repo:
            for rel, text in {"engines/vllm/core/a.go": "// vllm/a.py\n", "substrate/kernel/b.go": "// vllm/b.py\n",
                              "sim/c.go": "// vllm/c.py\n", "cmd/d.go": "// vllm/d.py\n", "docs/e.go": "// vllm/e.py\n"}.items():
                os.makedirs(os.path.dirname(os.path.join(repo, rel)), exist_ok=True)
                with open(os.path.join(repo, rel), "w") as f:
                    f.write(text)
            texts = ur.citing_sources(repo, os.path.join(repo, "engines", "vllm"))
        self.assertEqual(ur.cited_files(texts), {"vllm/a.py": ["core/a.go"], "vllm/b.py": ["../../substrate/kernel/b.go"],
                                                 "vllm/c.py": ["../../sim/c.go"], "vllm/d.py": ["../../cmd/d.go"]})

    def test_a_file_cited_by_its_new_name_after_a_rename_is_reported(self):
        # Review of #2780: changed_files holds the path at the pin; a comment may already name the new path.
        texts = {"core/z.go": "package z\n// see vllm/v1/kv_offload/async_lookup.py\n"}
        d = ur.source_diff({}, ["vllm/v1/kv_offload/tiering/async_lookup.py"], [], None,
                           {"vllm/v1/kv_offload/tiering/async_lookup.py": "vllm/v1/kv_offload/async_lookup.py"},
                           ur.cited_files(texts))
        self.assertEqual(d["cited_files_changed"], [{"upstream": "vllm/v1/kv_offload/async_lookup.py", "files": ["core/z.go"]}])


class TestModels(unittest.TestCase):
    def test_support_before_and_after_and_transformers_only(self):
        models = {"m1": "LlamaForCausalLM", "m2": "NewForCausalLM", "m3": "TfForCausalLM", "m4": "OddForCausalLM"}
        old = {"LlamaForCausalLM": "native", "NewForCausalLM": "transformers", "TfForCausalLM": "transformers"}
        new = {"LlamaForCausalLM": "native", "NewForCausalLM": "native", "TfForCausalLM": "transformers"}
        r = ur.model_report(models, old, new, {"code_ids": {"host": "c"}})
        rows = {m["model"]: m for m in r["models"]}
        self.assertEqual(rows["m1"]["support"], {"from": "native", "to": "native"})
        self.assertTrue(rows["m2"]["changed"])
        self.assertEqual(rows["m4"]["support"], {"from": "unregistered", "to": "unregistered"})
        self.assertEqual(r["transformers_only"], ["m3", "m4"])
        self.assertEqual(rows["m1"]["missing_coefficients"], {"code_ids": {"host": "c"}})
        self.assertTrue(all(m["catalog_entry"] for m in r["models"]))

    def test_without_an_old_tree_the_change_is_unknown(self):
        row = ur.model_report({"m": "A"}, None, {"A": "native"}, {})["models"][0]
        self.assertEqual((row["support"]["from"], row["changed"]), (None, None))

    def test_uncovered_coefficients(self):
        u = ur.uncovered({"host": "h1", "graphs": "g1"}, ["k1", "k2", "k2"], {"h1"}, {"k1"})
        self.assertEqual(u, {"code_ids": {"graphs": "g1"}, "kernel_code_hashes": ["k2"]})


class TestReadingTheRepository(unittest.TestCase):
    def test_catalog_models_reads_the_derived_graph(self):
        with tempfile.TemporaryDirectory() as d:
            for name, text in (("m1", "global:\n  architecture: LlamaForCausalLM\n"), ("m2", "global:\n  other: 1\n")):
                os.makedirs(os.path.join(d, "models", name))
                with open(os.path.join(d, "models", name, "graph.yaml"), "w") as f:
                    f.write(text)
            os.makedirs(os.path.join(d, "models", "m3"))
            self.assertEqual(ur.catalog_models(d), {"m1": "LlamaForCausalLM"})

    def test_coverage_reads_code_ids_and_kernel_hashes(self):
        h1, h2 = "a" * 64, "b" * 64
        text = ("  - x:\n      code_ids: [%s, %s]\n      kernel_impls: [{library: l, variant: v, code_hash: %s}]\n"
                "      measured_on: [{library: l, variant: v, code_hash: %s}]\n" % (h1, h2, h1, h2))
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "c.yaml"), "w") as f:
                f.write(text)
            with open(os.path.join(d, "ignored.txt"), "w") as f:
                f.write("code_ids: [%s]" % ("c" * 64))
            ids, hashes = ur.coverage(d)
        self.assertEqual(ids, {h1, h2})
        self.assertEqual(hashes, {h1})


class TestDeriveItems(unittest.TestCase):
    # #2795 item 3: SGLang's derive(src, repo=".") was called without repo, so it read
    # ./oracle/treecore-divergences.json from the working directory and stopped.
    def test_each_generator_gets_the_engine_directory_its_signature_names(self):
        calls = []

        class VLLM:
            def derive(self, src, repo, manifest):
                calls.append(("vllm", src, repo, manifest))

        class SGLang:
            def derive(self, src, repo="."):
                calls.append(("sglang", src, repo))

        class Bare:
            def derive(self, src):
                calls.append(("bare", src))
        for gen in (VLLM(), SGLang(), Bare()):
            ur.derive_items(gen, "src", "engines/x", "m.json")
        self.assertEqual(calls, [("vllm", "src", "engines/x", "m.json"), ("sglang", "src", "engines/x"), ("bare", "src")])


HERE = os.path.dirname(os.path.abspath(__file__))
CP = ur.load_module(os.path.join(HERE, "..", "..", "substrate", "tools", "codepaths", "gen_code_paths.py"), "gen_code_paths")


def write(root, rel, text):
    os.makedirs(os.path.dirname(os.path.join(root, rel)), exist_ok=True)
    with open(os.path.join(root, rel), "w") as f:
        f.write(text)


class TestSGLang(unittest.TestCase):
    """#2795: the report on SGLang, from the pin c4af57ff to main 01bf6252."""

    # item 8: only 5 of 583 SGLang items carry a "value"; the rest record conditions, defaults, kinds.
    def test_an_item_whose_facts_differ_is_changed_with_the_keys_that_differ(self):
        old = [dict(item("kv_event_merge:BlockStored", "kv_event_merge"), when="tail.medium == event.medium", issue="i"),
               dict(item("engine_setting:P", "engine_setting"), kind="getenv", default="auto"),
               dict(item("tree_cache:RadixCache", "tree_cache"), selected="managers/schedule_policy.py:261")]
        new = [dict(item("kv_event_merge:BlockStored", "kv_event_merge"), when="tail.medium == event.medium and salt"),
               dict(item("engine_setting:P", "engine_setting"), kind="env", default="auto", site="environ.py:1000"),
               dict(item("tree_cache:RadixCache", "tree_cache"), selected="managers/schedule_policy.py:267")]
        d = ur.surface_diff(old, new, {})
        self.assertEqual({r["id"]: r["keys"] for r in d["changed"]}, {
            "kv_event_merge:BlockStored": {"when": {"from": "tail.medium == event.medium",
                                                    "to": "tail.medium == event.medium and salt"}},
            "engine_setting:P": {"kind": {"from": "getenv", "to": "env"}, "site": {"from": "x.py:1", "to": "environ.py:1000"}}})
        self.assertEqual((d["relined"], d["distance"]["changed"], d["distance"]["relined"]), (["tree_cache:RadixCache"], 2, 1))

    def test_a_site_that_moves_to_another_file_is_a_change(self):
        old = [dict(item("req_pool:P", "req_pool"), built="mem_cache/a.py:10")]
        new = [dict(item("req_pool:P", "req_pool"), built="mem_cache/b.py:10")]
        self.assertEqual(ur.surface_diff(old, new, {})["changed"][0]["keys"],
                         {"built": {"from": "mem_cache/a.py:10", "to": "mem_cache/b.py:10"}})

    # item 9: a field whose status is unchanged can have a new default.
    def test_declarations_that_changed_are_listed_with_their_keys(self):
        old = {"kind": "SGLangDeclarations", "server_args": {
            "max_prefill_tokens": {"site": "python/sglang/srt/arg_groups/fields/schedule.py:80", "type": "int", "default": 16384},
            "hicache_host_memory_mode": {"site": "m.py:1", "type": "str", "default": "cache"},
            "same": {"site": "m.py:2", "type": "bool", "default": False}, "gone": {"type": "int"}},
            "env": {"SGLANG_X": {"type": "EnvInt", "default": 4, "read_at": ["a.py:1"]}}}
        new = {"kind": "SGLangDeclarations", "server_args": {
            "max_prefill_tokens": {"site": "python/sglang/srt/arg_groups/fields/schedule.py:90", "type": "int", "default": 16384,
                                   "resolvable": True},
            "hicache_host_memory_mode": {"site": "m.py:1", "type": "Optional[str]", "default": None},
            "same": {"site": "m.py:9", "type": "bool", "default": False}, "new": {"type": "int"}},
            "env": {"SGLANG_X": {"type": "EnvInt", "default": 4, "read_at": ["a.py:7", "b.py:1"]}}}
        d = ur.declaration_diff(old, new)
        self.assertEqual(d["server_args"], {"added": ["new"], "removed": ["gone"], "changed": [
            {"name": "hicache_host_memory_mode", "keys": {"default": {"from": "cache", "to": None},
                                                          "type": {"from": "str", "to": "Optional[str]"}}},
            {"name": "max_prefill_tokens", "keys": {"resolvable": {"from": None, "to": True, "added": True}}}]})
        self.assertEqual(d["env"], {"added": [], "removed": [], "changed": []})
        self.assertNotIn("kind", d)

    # Review of #2796: no default and an explicit None default are different declarations.
    def test_a_declaration_that_gains_an_explicit_null_default_is_changed(self):
        old = {"server_args": {"x": {"type": "str"}, "y": {"type": "str", "default": None}}}
        new = {"server_args": {"x": {"type": "str", "default": None}, "y": {"type": "str"}}}
        d = ur.declaration_diff(old, new)
        self.assertEqual(d["server_args"]["changed"], [
            {"name": "x", "keys": {"default": {"from": None, "to": None, "added": True}}},
            {"name": "y", "keys": {"default": {"from": None, "to": None, "removed": True}}}])

    # Review of #2796: a short citation of a file the range deletes or renames resolves against the pin's
    # tree, which the citation was written against, so the change is still reported.
    def test_a_short_citation_of_a_file_removed_upstream_resolves_against_the_pin(self):
        texts = {"core/cache/iface.go": "package cache\n// KVDemand (kv/alloc/demand.py@c4af57ff)\n"}
        pin_tree = ["python/sglang/srt/mem_cache/kv/alloc/demand.py"]
        new_tree = ["python/sglang/srt/mem_cache/kv/demand_v2.py"]
        cited = ur.resolve_cited(ur.cited_files(texts), ur.CITE_ROOTS["sglang"], lambda p: False, pin_tree, new_tree)
        self.assertEqual(cited, {"python/sglang/srt/mem_cache/kv/alloc/demand.py": ["core/cache/iface.go"]})
        d = ur.source_diff({}, ["python/sglang/srt/mem_cache/kv/alloc/demand.py"], [], None, {}, cited)
        self.assertEqual([r["upstream"] for r in d["cited_files_changed"]], ["python/sglang/srt/mem_cache/kv/alloc/demand.py"])

    # item 10: SGLang's comments cite most files relative to python/sglang/srt/.
    def test_a_short_form_citation_resolves_under_the_engine_roots(self):
        texts = {"core/sched/overlap.go": "package sched\n// managers/overlap_utils.py:40 and python/sglang/srt/managers/io.py\n",
                 "core/x.go": "package x\n// sglang/srt/mem_cache/registry.py:151, tools/surface/gen_surface.py\n"}
        tree = {"python/sglang/srt/managers/overlap_utils.py", "python/sglang/srt/managers/io.py",
                "python/sglang/srt/mem_cache/registry.py"}
        cited = ur.resolve_cited(ur.cited_files(texts), ur.CITE_ROOTS["sglang"], tree.__contains__)
        self.assertEqual(cited, {"python/sglang/srt/managers/io.py": ["core/sched/overlap.go"],
                                 "python/sglang/srt/managers/overlap_utils.py": ["core/sched/overlap.go"],
                                 "python/sglang/srt/mem_cache/registry.py": ["core/x.go"],
                                 "tools/surface/gen_surface.py": ["core/x.go"]})
        d = ur.source_diff({}, ["python/sglang/srt/managers/overlap_utils.py"], [], None, {}, cited)
        self.assertEqual(d["cited_files_changed"],
                         [{"upstream": "python/sglang/srt/managers/overlap_utils.py", "files": ["core/sched/overlap.go"]}])

    # Smoke of the SGLang upgrade skill: comments also cite a file by a path relative to a subdirectory
    # (kv/alloc/demand.py) or by its bare name (static_kv_storage.py). Each resolves to the one upstream
    # file it can name; a name two files share stays as written.
    def test_a_subdirectory_or_bare_citation_resolves_when_one_upstream_file_matches(self):
        texts = {"core/cache/iface.go": "package cache\n// KVDemand (kv/alloc/demand.py@c4af57ff)\n",
                 "core/cache/store.go": "package cache\n// see static_kv_storage.py and helpers.py\n"}
        tree = ["python/sglang/srt/mem_cache/kv/alloc/demand.py", "python/sglang/srt/mem_cache/static_kv_storage.py",
                "python/sglang/srt/managers/helpers.py", "python/sglang/srt/mem_cache/helpers.py"]
        cited = ur.resolve_cited(ur.cited_files(texts), ur.CITE_ROOTS["sglang"], set(tree).__contains__, tree)
        self.assertEqual(cited["python/sglang/srt/mem_cache/kv/alloc/demand.py"], ["core/cache/iface.go"])
        self.assertEqual(cited["python/sglang/srt/mem_cache/static_kv_storage.py"], ["core/cache/store.go"])
        self.assertEqual(cited["helpers.py"], ["core/cache/store.go"])

    # item 11: config/serverargs_gen.go carries 13 headers.
    def test_every_derived_from_line_of_the_header_counts(self):
        h = "// Derived from python/sglang/srt/arg_groups/fields/%s.py at SGLang v1.0.0+c4af57ff93f3 (c4af).\n"
        texts = {"config/serverargs_gen.go": "// SPDX-License-Identifier: Apache-2.0\n" + h % "device" + h % "disagg"
                 + "//\n// Code generated; DO NOT EDIT.\n\npackage config\n\n" + h % "body_is_not_a_header"}
        self.assertEqual(ur.derived_files(texts), {
            "python/sglang/srt/arg_groups/fields/device.py": ["config/serverargs_gen.go"],
            "python/sglang/srt/arg_groups/fields/disagg.py": ["config/serverargs_gen.go"]})

    # items 6, 7, 12: Req moved from managers/schedule_batch.py to managers/req.py, which git's
    # rename detection does not see; the code paths then stopped and the CodeIDs read as {}.
    SPEC = {"engine": {"kind": "sglang", "version": "v1", "commit": None}, "paths": {
        "host": [{"id": "python/sglang/srt/managers/schedule_batch.py::Req._check_token_based_finish", "why": "w"},
                 {"id": "python/sglang/srt/managers/scheduler.py::Scheduler.run", "why": "w"}],
        "graphs": [{"id": "python/sglang/srt/managers/scheduler.py::Scheduler.run", "why": "w"}]}}

    def tree(self, d, req_file):
        write(d, "python/sglang/srt/managers/scheduler.py", "class Scheduler:\n    def run(self):\n        return 1\n")
        write(d, "python/sglang/srt/managers/schedule_batch.py", "class ScheduleBatch:\n    pass\n")
        if req_file:
            write(d, req_file, "class Req:\n    def _check_token_based_finish(self):\n        return 2\n")
        git(d, "init", "-q")
        git(d, "add", "-A")
        git(d, "commit", "-qm", "c")
        spec = json.loads(json.dumps(self.SPEC))
        spec["engine"]["commit"] = subprocess.run(["git", "-C", d, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        return spec

    def test_a_code_path_entry_that_moved_is_hashed_where_it_is_and_reported(self):
        with tempfile.TemporaryDirectory() as d:
            spec = self.tree(d, "python/sglang/srt/managers/req.py")
            paths, ids, moves, unknown = ur.code_paths_at(CP, d, spec, {"paths": []})
        self.assertIsNone(unknown)
        self.assertEqual(moves, [{"path": "host", "id": "python/sglang/srt/managers/schedule_batch.py::Req._check_token_based_finish",
                                  "to": "python/sglang/srt/managers/req.py::Req._check_token_based_finish",
                                  "candidates": ["python/sglang/srt/managers/req.py::Req._check_token_based_finish"]}])
        host = next(p for p in paths if p["path"] == "host")
        self.assertIn("python/sglang/srt/managers/req.py::Req._check_token_based_finish", host["added"])
        self.assertEqual(sorted(ids), ["graphs", "host"])
        self.assertEqual(spec["paths"]["host"][0]["id"], self.SPEC["paths"]["host"][0]["id"])  # the caller's spec stays

    def test_a_code_path_entry_found_nowhere_leaves_the_code_ids_unknown(self):
        with tempfile.TemporaryDirectory() as d:
            spec = self.tree(d, None)
            paths, ids, moves, unknown = ur.code_paths_at(CP, d, spec, {"paths": []})
        self.assertIsNone(ids)
        self.assertEqual((moves[0]["to"], moves[0]["candidates"]), (None, []))
        self.assertRegex(unknown, r"host: python/sglang/srt/managers/schedule_batch.py::Req._check_token_based_finish is in 0 files")
        self.assertEqual(paths, {"error": unknown})
        u = ur.uncovered(ids, [], set(), set(), unknown)
        self.assertEqual((u["code_ids"], u["code_ids_unknown"]), (None, unknown))

    def test_a_code_path_entry_defined_in_two_files_is_ambiguous(self):
        with tempfile.TemporaryDirectory() as d:
            write(d, "python/sglang/srt/managers/req_copy.py", "class Req:\n    def _check_token_based_finish(self):\n        return 3\n")
            spec = self.tree(d, "python/sglang/srt/managers/req.py")
            _, ids, moves, unknown = ur.code_paths_at(CP, d, spec, {"paths": []})
        self.assertIsNone(ids)
        self.assertEqual((moves[0]["to"], len(moves[0]["candidates"])), (None, 2))
        self.assertRegex(unknown, r"is in 2 files")

    def test_a_refused_code_path_table_leaves_the_code_ids_unknown(self):
        with tempfile.TemporaryDirectory() as d:
            spec = self.tree(d, "python/sglang/srt/managers/req.py")
            spec["engine"]["commit"] = "0" * 40
            paths, ids, _, unknown = ur.code_paths_at(CP, d, spec, {"paths": []})
        self.assertIsNone(ids)
        self.assertRegex(paths["error"], r"not the spec's release")

    def test_loading_a_generator_writes_no_bytecode(self):
        with tempfile.TemporaryDirectory() as d:
            write(d, "gen.py", "import helper\nX = helper.Y\n")
            write(d, "helper.py", "Y = 1\n")
            saved = sys.dont_write_bytecode
            sys.dont_write_bytecode = False
            try:
                self.assertEqual(ur.load_module(os.path.join(d, "gen.py"), "gen_bytecode_test").X, 1)
            finally:
                sys.dont_write_bytecode = saved
                sys.modules.pop("helper", None)
            self.assertEqual(sorted(os.listdir(d)), ["gen.py", "helper.py"])


if __name__ == "__main__":
    unittest.main()
