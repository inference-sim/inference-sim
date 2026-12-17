"""Tests of overlay.py: every committed manifest is well formed, and on a local fixture repository
(no network) a good fetch builds and applies, while a tampered diff or file sha256, a missing commit,
a diff that touches other files, a tampered source, built file or missing target is refused with
nothing copied. Run: python3 -I engines/vllm/oracle/overlay/test_overlay.py. With ORACLE_VLLM_SOURCE
naming a vLLM checkout at the pin, each committed overlay is also fetched (from vLLM's repository,
unless the checkout has the commits), built from it and checked file by file."""

import gzip
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("overlay", os.path.join(HERE, "overlay.py"))
overlay = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(overlay)

PIN = "3b3ffc977c2acdaebfd3b02ac61ad88584266408"
PRS = {"72024": "6cec31a283237fa7de954aa80f7b370e25aa4c15", "71223": "42df5c5d3588efcce8cd643aa311da26443c223f"}


def git(cwd, *args):
    env = dict(os.environ, GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "init.defaultBranch=main", *args],
                          cwd=cwd, check=True, capture_output=True, text=True, env=env).stdout


class Committed(unittest.TestCase):
    def test_every_manifest_is_well_formed_and_no_vllm_file_is_committed(self):
        self.assertEqual(sorted(d for d in os.listdir(HERE) if d.isdigit()), sorted(PRS))
        for pr, head in PRS.items():
            m = overlay.load(pr)
            self.assertEqual(m["head"], head)
            self.assertEqual(m["pin"], PIN)
            self.assertEqual(os.listdir(os.path.join(HERE, pr)), ["manifest.json"])

    @unittest.skipUnless(os.environ.get("ORACLE_VLLM_SOURCE"), "ORACLE_VLLM_SOURCE names no pin checkout")
    def test_every_overlay_fetches_and_builds_from_the_pin(self):
        src = os.environ["ORACLE_VLLM_SOURCE"]
        for pr in PRS:
            m = overlay.load(pr)
            diff = overlay.fetch_diff(m, src)
            with tempfile.TemporaryDirectory() as work:
                overlay.build(m, src, work, diff)
                for e in m["files"]:
                    self.assertEqual(overlay.sha256(os.path.join(work, e["path"])), e["sha256"], e["path"])


class Synthetic(unittest.TestCase):
    """A small overlay made like the committed ones, against a local fixture repository: upstream
    has the pin (the merge base) on main and the PR's head on a branch; source is a depth-1 clone
    of main, so the head must be fetched."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        up = self.upstream = os.path.join(self.tmp, "upstream")
        os.makedirs(os.path.join(up, "vllm", "sub"))
        for p, t in (("vllm/a.py", "a = 1\n"), ("vllm/sub/b.py", "b = 1\n")):
            with open(os.path.join(up, p), "w") as f:
                f.write(t)
        git(up, "init", "-q")
        git(up, "config", "uploadpack.allowAnySHA1InWant", "true")
        git(up, "add", ".")
        git(up, "commit", "-qm", "pin")
        base = git(up, "rev-parse", "HEAD").strip()
        git(up, "checkout", "-qb", "pr")
        for p, t in (("vllm/a.py", "a = 2\n"), ("vllm/sub/c.py", "c = 1\n"), ("README", "not vllm\n")):
            with open(os.path.join(up, p), "w") as f:
                f.write(t)
        git(up, "add", ".")
        git(up, "commit", "-qm", "pr")
        head = git(up, "rev-parse", "HEAD").strip()
        git(up, "checkout", "-q", "main")
        diff = git(up, "diff", "--full-index", base, head, "--", "vllm/*.py").encode()
        self.remote = "file://" + up
        self.source = os.path.join(self.tmp, "source")
        git(self.tmp, "clone", "-q", "--depth=1", "--branch", "main", self.remote, self.source)
        self.root = os.path.join(self.tmp, "overlay")
        os.makedirs(os.path.join(self.root, "1"))
        self.manifest = {
            "pr": 1, "head": head, "merge_base": base, "pin": base,
            "patch_sha256": hashlib.sha256(diff).hexdigest(),
            "files": [{"path": "vllm/a.py", "status": "modified", "sha256": hashlib.sha256(b"a = 2\n").hexdigest()},
                      {"path": "vllm/sub/c.py", "status": "added", "sha256": hashlib.sha256(b"c = 1\n").hexdigest()}],
        }
        self.write_manifest()
        self.pkg = os.path.join(self.tmp, "site", "vllm")
        os.makedirs(os.path.join(self.pkg, "sub"))
        with open(os.path.join(self.pkg, "a.py"), "w") as f:
            f.write("a = 1\n")

    def write_manifest(self):
        with open(os.path.join(self.root, "1", "manifest.json"), "w") as f:
            json.dump(self.manifest, f)

    def build(self):
        m = overlay.load("1", self.root)
        diff = overlay.fetch_diff(m, self.source, self.remote)
        work = os.path.join(self.tmp, "work")
        overlay.build(m, self.source, work, diff)
        return m, work

    def main(self, *argv):
        orig = overlay.HERE
        overlay.HERE = self.root
        try:
            return overlay.main(list(argv))
        finally:
            overlay.HERE = orig

    def assert_untouched(self):
        with open(os.path.join(self.pkg, "a.py")) as f:
            self.assertEqual(f.read(), "a = 1\n")
        self.assertFalse(os.path.exists(os.path.join(self.pkg, "sub", "c.py")))

    def test_good_fetch_builds_and_applies(self):
        self.assertFalse(overlay._has_commit(self.source, self.manifest["head"]))
        m, work = self.build()
        self.assertTrue(overlay._has_commit(self.source, self.manifest["head"]))
        self.assertEqual(git(self.source, "rev-parse", "HEAD").strip(), self.manifest["pin"])
        overlay.apply(m, work, self.pkg)
        with open(os.path.join(self.pkg, "a.py")) as f:
            self.assertEqual(f.read(), "a = 2\n")
        with open(os.path.join(self.pkg, "sub", "c.py")) as f:
            self.assertEqual(f.read(), "c = 1\n")

    def test_verify_command_passes_and_copies_nothing(self):
        self.assertEqual(self.main("verify", "1", "--source", self.source, "--remote", self.remote), 0)
        self.assert_untouched()

    def test_tampered_patch_sha256_is_refused(self):
        self.manifest["patch_sha256"] = "0" * 64
        self.write_manifest()
        with self.assertRaisesRegex(overlay.OverlayError, "diff sha256"):
            self.build()
        self.assertEqual(self.main("verify", "1", "--source", self.source, "--remote", self.remote), 1)

    def test_diff_not_the_manifests_is_refused_by_build(self):
        m = overlay.load("1", self.root)
        diff = overlay.fetch_diff(m, self.source, self.remote)
        with self.assertRaisesRegex(overlay.OverlayError, "not the manifest's"):
            overlay.build(m, self.source, os.path.join(self.tmp, "work"), diff + b" \n")

    def test_missing_commit_is_refused(self):
        self.manifest["head"] = "1" * 40
        self.write_manifest()
        with self.assertRaisesRegex(overlay.OverlayError, "git fetch"):
            self.build()

    def test_missing_manifest_patch_sha256_is_refused(self):
        del self.manifest["patch_sha256"]
        self.write_manifest()
        with self.assertRaisesRegex(overlay.OverlayError, "no patch_sha256"):
            overlay.load("1", self.root)

    def test_diff_and_manifest_must_list_the_same_files(self):
        self.manifest["files"].pop()
        self.write_manifest()
        with self.assertRaisesRegex(overlay.OverlayError, "the diff touches"):
            self.build()

    def test_source_not_at_the_pin_is_refused(self):
        self.manifest["pin"] = "2" * 40
        self.write_manifest()
        self.assertEqual(self.main("verify", "1", "--source", self.source, "--remote", self.remote), 1)

    def test_tampered_source_file_is_refused(self):
        with open(os.path.join(self.source, "vllm", "a.py"), "a") as f:
            f.write("# tampered\n")
        with self.assertRaises(overlay.OverlayError):
            self.build()

    def test_wrong_file_sha256_is_refused(self):
        self.manifest["files"][0]["sha256"] = "0" * 64
        self.write_manifest()
        with self.assertRaisesRegex(overlay.OverlayError, "built sha256"):
            self.build()

    def test_tampered_built_file_is_refused_and_nothing_copied(self):
        m, work = self.build()
        with open(os.path.join(work, "vllm", "sub", "c.py"), "a") as f:
            f.write("# tampered\n")
        with self.assertRaisesRegex(overlay.OverlayError, "built copy"):
            overlay.apply(m, work, self.pkg)
        self.assert_untouched()

    def test_missing_target_dir_is_refused_and_nothing_copied(self):
        m, work = self.build()
        shutil.rmtree(os.path.join(self.pkg, "sub"))
        with self.assertRaisesRegex(overlay.OverlayError, "no installed directory"):
            overlay.apply(m, work, self.pkg)
        with open(os.path.join(self.pkg, "a.py")) as f:
            self.assertEqual(f.read(), "a = 1\n")

    def test_modified_file_not_installed_is_refused(self):
        m, work = self.build()
        os.remove(os.path.join(self.pkg, "a.py"))
        with self.assertRaisesRegex(overlay.OverlayError, "not installed"):
            overlay.apply(m, work, self.pkg)


class Stamp(unittest.TestCase):
    def test_stamp_records_the_overlay_in_provenance_only(self):
        rec = overlay.record(overlay.load("71223"))
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "a.json"), "w") as f:
                json.dump({"provenance": {"tier": 2}, "steps": []}, f)
            with gzip.open(os.path.join(d, "b.json.gz"), "wt") as f:
                json.dump({"provenance": {"tier": 3}}, f)
            with open(os.path.join(d, "proof.json"), "w") as f:
                json.dump({"field": "x", "result": {}}, f)
            stamped, skipped = overlay.stamp(rec, d)
            self.assertEqual(len(stamped), 2)
            self.assertEqual([os.path.basename(p) for p in skipped], ["proof.json"])
            with open(os.path.join(d, "a.json")) as f:
                a = json.load(f)
            self.assertEqual(a["provenance"]["overlay"]["head"], PRS["71223"])
            self.assertEqual(a["provenance"]["tier"], 2)
            with gzip.open(os.path.join(d, "b.json.gz"), "rt") as f:
                self.assertEqual(json.load(f)["provenance"]["overlay"], rec)
            with open(os.path.join(d, "proof.json")) as f:
                self.assertNotIn("overlay", json.load(f))

    def test_stamp_with_nothing_to_stamp_fails(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(overlay.OverlayError):
                overlay.stamp({"pr": 1}, d)


if __name__ == "__main__":
    unittest.main()
