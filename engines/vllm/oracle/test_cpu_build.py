# Original to blis-vllm.
"""Tests for oracle/cpu_build.py: the finder sets HAS_TRITON on the module it targets, once, without
re-entering itself; and, where vLLM and triton-cpu are installed (the oracle environment on CI's
x86 runner), vllm.triton_utils reports HAS_TRITON True through it.

Run: python3 -I oracle/test_cpu_build.py
"""
import importlib.util
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SHIM = os.path.join(HERE, "cpu_build.py")


def run(code, extra_path):
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
    env["PYTHONPATH"] = os.pathsep.join(extra_path)
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)


LOAD = textwrap.dedent(f"""
    import importlib.util as u
    def load():
        s = u.spec_from_file_location("blis_cpu_build", {SHIM!r})
        m = u.module_from_spec(s); s.loader.exec_module(m); return m
""")


class CpuBuild(unittest.TestCase):
    def fake_tree(self, cpu_backend=True):
        d = tempfile.mkdtemp()
        os.makedirs(os.path.join(d, "vllm", "triton_utils"))
        os.makedirs(os.path.join(d, "triton", "backends"))
        for p in ("vllm/__init__.py", "vllm/triton_utils/__init__.py", "triton/__init__.py"):
            open(os.path.join(d, p), "w").close()
        with open(os.path.join(d, "vllm", "triton_utils", "importing.py"), "w") as f:
            f.write("HAS_TRITON = False\n")
        with open(os.path.join(d, "triton", "backends", "__init__.py"), "w") as f:
            f.write("backends = {%s}\n" % ("'cpu': None" if cpu_backend else ""))
        return d

    def test_loaded_twice_one_finder_sets_has_triton(self):
        d = self.fake_tree()
        r = run(LOAD + textwrap.dedent("""
            load(); load()
            import sys
            n = sum(type(f).__name__ == "_Finder" for f in sys.meta_path)
            import vllm.triton_utils.importing as m
            print(n, m.HAS_TRITON)
        """), [d])
        self.assertEqual(r.stdout.split(), ["1", "True"], r.stderr)

    def test_without_a_cpu_backend_it_changes_nothing(self):
        d = self.fake_tree(cpu_backend=False)
        r = run(LOAD + "load()\nimport vllm.triton_utils.importing as m\nprint(m.HAS_TRITON)\n", [d])
        self.assertEqual(r.stdout.split(), ["False"], r.stderr)

    @unittest.skipUnless(importlib.util.find_spec("vllm") and importlib.util.find_spec("triton"),
                         "needs the oracle environment (vLLM and triton-cpu installed)")
    def test_vllm_triton_utils_reports_triton_in_the_oracle_environment(self):
        r = run(LOAD + "load()\nimport vllm.triton_utils as t\nprint(t.HAS_TRITON)\n", [])
        self.assertEqual(r.stdout.split()[-1:], ["True"], r.stderr[-2000:])


if __name__ == "__main__":
    unittest.main()
