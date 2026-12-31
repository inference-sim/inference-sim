# Original to blis-sglang.
"""Laws of the engine-agreement space and of record.py --reuse, with no SGLang checkout.

  - every value of every factor, and every pair of values of two factors (the model one of them),
    is in at least one case of each kind;
  - a model's own cases depend on nothing but the model: removing a model from the catalog changes
    only the cases that ran on it (its own, and the shared rows it ranked highest for);
  - record.py --reuse keeps a verdict only when the commit, the oracle code, the locked environment, the
    manifest, the case, its chip's facts and its models' configuration hashes are all unchanged.

The choice lists are the committed cases' (the generator reads them from SGLang at the pin).

Usage: python -I oracle/agreement/test_agreement_space.py
"""
import ast
import gzip
import hashlib
import importlib.util
import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ORACLE = os.path.dirname(HERE)
CATALOG = os.path.join(HERE, "..", "..", "..", "..", "substrate", "catalog")


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


gen = load("gen_cases")
record = load("record")
COMMITTED = json.load(gzip.open(os.path.join(HERE, "cases.json.gz")))
CHOICES = COMMITTED["choices"]
KINDS = (("layouts", {"chip": sorted(COMMITTED["chips"]), **gen.LAYOUT}, gen.SEED),
         ("options", {"chip": sorted(COMMITTED["chips"]), **gen.LAYOUT, **{o: [None] + v for o, v in CHOICES.items()}}, gen.SEED + 1))
MODELS = ["model-%02d" % i for i in range(24)]


def key(v):
    return json.dumps(v, sort_keys=True)


class Space(unittest.TestCase):
    def test_every_pair_is_covered(self):
        for kind, factors, seed in KINDS:
            full = {"model": MODELS, **factors}
            rows = [{"model": m, **r} for _, m, r in gen.draw(kind, factors, MODELS, seed)]
            names = list(full)
            for i, a in enumerate(names):
                for b in names[i + 1:]:
                    seen = {(key(r[a]), key(r[b])) for r in rows}
                    for x in full[a]:
                        for y in full[b]:
                            self.assertIn((key(x), key(y)), seen, "%s: no case has %s=%s with %s=%s" % (kind, a, x, b, y))

    def test_a_model_moves_only_its_own_cases(self):
        for kind, factors, seed in KINDS:
            with_all = {n: (m, r) for n, m, r in gen.draw(kind, factors, MODELS, seed)}
            for gone in (MODELS[0], MODELS[11], MODELS[-1]):
                rest = {n: (m, r) for n, m, r in gen.draw(kind, factors, [m for m in MODELS if m != gone], seed)}
                for n, (m, r) in with_all.items():
                    if m == gone:
                        continue
                    self.assertEqual(rest.get(n), (m, r), "%s: case %s on %s moved when %s left" % (kind, n, m, gone))
                for n, (m, r) in rest.items():
                    if with_all[n][0] != m:
                        self.assertEqual(with_all[n][0], gone, "%s: case %s moved from %s, not from %s" % (kind, n, with_all[n][0], gone))

    def test_the_generator_writes_each_models_configuration_hash(self):
        for m in sorted(os.listdir(os.path.join(CATALOG, "models"))):
            if not os.path.exists(os.path.join(CATALOG, "models", m, "model.yaml")):
                continue
            got = gen.config_sha256(CATALOG, m)
            self.assertRegex(got or "", "^[0-9a-f]{64}$", "%s: no configuration hash" % m)
            plain = os.path.join(CATALOG, "models", m, "config.json")
            if os.path.exists(plain):
                with open(plain, "rb") as f:
                    self.assertEqual(got, hashlib.sha256(f.read()).hexdigest(), m)


class Harness(unittest.TestCase):
    def test_the_hash_covers_every_oracle_module_the_harness_imports(self):
        """harness_sha256 covers each oracle module that any hashed one imports, at the top or inside a
        function (stubs, which the forked children import), so a change to one re-records."""
        sys.path.insert(0, ORACLE)
        try:
            record.load_harness()
        finally:
            sys.path.remove(ORACLE)
        files = set(record.harness_files())
        for f in sorted(files):
            for node in ast.walk(ast.parse(open(f).read(), f)):
                names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                    [node.module] if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module else []
                for n in names:
                    mod = os.path.realpath(os.path.join(ORACLE, n.split(".")[0] + ".py"))
                    if os.path.exists(mod):
                        self.assertIn(mod, files, "%s imports %s, which harness_sha256 leaves out" % (os.path.relpath(f, ORACLE), n))
        self.assertIn(os.path.realpath(os.path.join(ORACLE, "stubs.py")), files)


class Reuse(unittest.TestCase):
    def setUp(self):
        self.dir = os.path.join(os.environ.get("TMPDIR", "/tmp"), "agreement-reuse-%d" % os.getpid())
        os.makedirs(self.dir, exist_ok=True)
        self.cases = {"chips": {"h100": {"capability": [9, 0]}, "b200": {"capability": [10, 0]}},
                      "models": {"a": {"config_sha256": "1" * 64}, "b": {"config_sha256": "2" * 64}, "d": {"config_sha256": "3" * 64}},
                      "cases": [{"name": "x", "model": "a", "chip": "h100", "args": {"tp": 1}},
                                {"name": "y", "model": "b", "chip": "b200", "args": {"tp": 2}},
                                {"name": "z", "model": "a", "drafter": "d", "chip": "h100", "args": {"tp": 1}}]}
        self.verdicts = [{"name": "x", "accepted": True}, {"name": "y", "accepted": False, "message": "no"},
                         {"name": "z", "accepted": True}]

    def committed(self, commit="c1", harness="h1", cases=None, env=None):
        blob = json.dumps(cases or self.cases).encode()
        cp, vp = os.path.join(self.dir, "cases.json.gz"), os.path.join(self.dir, "verdicts.json")
        with open(cp, "wb") as f:
            f.write(gzip.compress(blob))
        with open(vp, "w") as f:
            json.dump({"provenance": {"commit": commit, "harness_sha256": harness, "cases_sha256": hashlib.sha256(blob).hexdigest(),
                                      **record.environment(), **(env or {})},
                       "verdicts": self.verdicts}, f)
        return [vp, cp]

    def reused(self, spec, **kw):
        return sorted(record.reusable(self.committed(**kw), spec, "c1", "h1"))

    def edited(self, edit):
        spec = json.loads(json.dumps(self.cases))
        edit(spec)
        return spec

    def test_unchanged_inputs_reuse_every_verdict(self):
        self.assertEqual(self.reused(self.cases), ["x", "y", "z"])

    def test_another_commit_oracle_code_lock_or_manifest_reuses_nothing(self):
        self.assertEqual(self.reused(self.cases, commit="c0"), [])
        self.assertEqual(self.reused(self.cases, harness="h0"), [])
        self.assertEqual(self.reused(self.cases, env={"requirements_lock_sha256": "0" * 64}), [])
        self.assertEqual(self.reused(self.cases, env={"mock_version": "gpu-mock/0+0"}), [])

    def test_verdicts_not_of_the_given_cases_are_not_reused(self):
        paths = self.committed()
        with open(paths[1], "wb") as f:
            f.write(gzip.compress(json.dumps(self.edited(lambda s: s["cases"].pop())).encode()))
        self.assertEqual(sorted(record.reusable(paths, self.cases, "c1", "h1")), [])

    def test_a_changed_input_re_records_only_its_cases(self):
        self.assertEqual(self.reused(self.edited(lambda s: s["cases"][1]["args"].update(tp=4))), ["x", "z"])
        self.assertEqual(self.reused(self.edited(lambda s: s["chips"]["b200"].update(capability=[10, 3]))), ["x", "z"])
        self.assertEqual(self.reused(self.edited(lambda s: s["models"]["a"].update(config_sha256="9" * 64))), ["y"])
        self.assertEqual(self.reused(self.edited(lambda s: s["models"]["d"].update(config_sha256="9" * 64))), ["x", "y"])

    def test_a_new_case_is_recorded(self):
        spec = self.edited(lambda s: s["cases"].append({"name": "w", "model": "b", "chip": "h100", "args": {}}))
        self.assertEqual(self.reused(spec), ["x", "y", "z"])


if __name__ == "__main__":
    sys.exit(unittest.main(argv=[sys.argv[0]], exit=False).result.wasSuccessful() is False)
