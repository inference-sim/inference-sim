"""Tests of overlay.py: every committed overlay's patch and manifest agree, and a tampered patch,
source file or built file, a missing target or an unlisted file is refused with nothing copied.
Run: python3 -I engines/vllm/oracle/overlay/test_overlay.py. With ORACLE_VLLM_SOURCE naming a vLLM
checkout at the pin, each committed overlay is also built from it and checked file by file."""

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
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=cwd, check=True,
                          capture_output=True, text=True).stdout


class Committed(unittest.TestCase):
    def test_every_overlay_agrees_with_its_manifest(self):
        self.assertEqual(sorted(d for d in os.listdir(HERE) if d.isdigit()), sorted(PRS))
        for pr, head in PRS.items():
            m = overlay.load(pr)
            self.assertEqual(m["head"], head)
            self.assertEqual(m["pin"], PIN)
            with open(os.path.join(HERE, pr, m["patch"]), "rb") as f:
                self.assertEqual(hashlib.sha256(f.read()).hexdigest(), m["patch_sha256"])

    @unittest.skipUnless(os.environ.get("ORACLE_VLLM_SOURCE"), "ORACLE_VLLM_SOURCE names no pin checkout")
    def test_every_overlay_builds_from_the_pin(self):
        for pr in PRS:
            m = overlay.load(pr)
            with tempfile.TemporaryDirectory() as work:
                overlay.build(m, os.environ["ORACLE_VLLM_SOURCE"], work)
                for e in m["files"]:
                    self.assertEqual(overlay.sha256(os.path.join(work, e["path"])), e["sha256"], e["path"])


class Synthetic(unittest.TestCase):
    """A small overlay made like the committed ones: a pin tree, a PR diff of vllm/*.py, a manifest."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        repo = os.path.join(self.tmp, "repo")
        os.makedirs(os.path.join(repo, "vllm", "sub"))
        for p, t in (("vllm/a.py", "a = 1\n"), ("vllm/sub/b.py", "b = 1\n")):
            with open(os.path.join(repo, p), "w") as f:
                f.write(t)
        git(repo, "init", "-q")
        git(repo, "add", ".")
        git(repo, "commit", "-qm", "pin")
        base = git(repo, "rev-parse", "HEAD").strip()
        self.source = os.path.join(self.tmp, "source")
        shutil.copytree(repo, self.source, ignore=shutil.ignore_patterns(".git"))
        for p, t in (("vllm/a.py", "a = 2\n"), ("vllm/sub/c.py", "c = 1\n")):
            with open(os.path.join(repo, p), "w") as f:
                f.write(t)
        git(repo, "add", ".")
        git(repo, "commit", "-qm", "pr")
        head = git(repo, "rev-parse", "HEAD").strip()
        self.root = os.path.join(self.tmp, "overlay")
        os.makedirs(os.path.join(self.root, "1"))
        self.patch = os.path.join(self.root, "1", "vllm.patch")
        with open(self.patch, "w") as f:
            f.write(git(repo, "diff", "--full-index", base, head, "--", "vllm/*.py"))
        self.manifest = {
            "pr": 1, "head": head, "merge_base": base, "pin": base, "patch": "vllm.patch",
            "patch_sha256": overlay.sha256(self.patch),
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
        work = os.path.join(self.tmp, "work")
        overlay.build(m, self.source, work, self.root)
        return m, work

    def test_build_and_apply(self):
        m, work = self.build()
        overlay.apply(m, work, self.pkg)
        with open(os.path.join(self.pkg, "a.py")) as f:
            self.assertEqual(f.read(), "a = 2\n")
        with open(os.path.join(self.pkg, "sub", "c.py")) as f:
            self.assertEqual(f.read(), "c = 1\n")

    def test_tampered_patch_is_refused(self):
        with open(self.patch, "a") as f:
            f.write(" \n")
        with self.assertRaisesRegex(overlay.OverlayError, "patch sha256"):
            overlay.load("1", self.root)

    def test_patch_and_manifest_must_list_the_same_files(self):
        self.manifest["files"].pop()
        self.write_manifest()
        with self.assertRaisesRegex(overlay.OverlayError, "the patch touches"):
            overlay.load("1", self.root)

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
        with open(os.path.join(self.pkg, "a.py")) as f:
            self.assertEqual(f.read(), "a = 1\n")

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

    def test_tampered_overlay_fails_the_command(self):
        with open(self.patch, "a") as f:
            f.write(" \n")
        orig = overlay.HERE
        overlay.HERE = self.root
        try:
            self.assertEqual(overlay.main(["verify", "1"]), 1)
        finally:
            overlay.HERE = orig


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
