# Original to blis-vllm.
"""Tests for oracle/cpus.py: the CPUs a process may use are the fewest of its cgroup's CPU quota,
its CPU affinity and the machine's count, and a pool of vLLM workers is sized from them. A CI runner
pod with a 4-CPU limit on a 224-CPU node reports os.cpu_count() 224; a pool of 223 workers, each
importing vLLM, wedged every oracle runner (Cannot fork).

Run: python3 -I oracle/test_cpus.py
"""
import importlib.util
import os
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


cpus = load("blis_oracle_cpus", os.path.join(HERE, "cpus.py"))


def cgroup(files):
    d = tempfile.mkdtemp()
    for name, text in files.items():
        os.makedirs(os.path.dirname(os.path.join(d, name)), exist_ok=True)
        with open(os.path.join(d, name), "w") as f:
            f.write(text)
    return d


class CPUs(unittest.TestCase):
    def test_the_fewest_of_quota_affinity_and_count(self):
        node = set(range(224))
        for files, affinity, count, want in [
            ({"cpu.max": "400000 100000\n"}, node, 224, 4),                # a 4-CPU pod on a 224-CPU node
            ({"cpu.max": "250000 100000\n"}, node, 224, 3),                # 2.5 CPUs, rounded up
            ({"cpu.max": "50000 100000\n"}, node, 224, 1),                 # half a CPU is one
            ({"cpu.max": "max 100000\n"}, node, 224, 224),                 # no quota
            ({"cpu.max": "max 100000\n"}, {0, 1}, 224, 2),                 # the affinity is fewer
            ({"cpu/cpu.cfs_quota_us": "800000\n", "cpu/cpu.cfs_period_us": "100000\n"}, node, 224, 8),  # cgroup v1
            ({"cpu/cpu.cfs_quota_us": "-1\n", "cpu/cpu.cfs_period_us": "100000\n"}, node, 224, 224),    # v1, no quota
            ({}, node, 6, 6),                                              # no cgroup files: the fewer count
            ({"cpu.max": "garbage\n"}, node, 224, 224),                    # unreadable: no quota
        ]:
            with self.subTest(files=files, count=count):
                with mock.patch.object(os, "sched_getaffinity", return_value=affinity, create=True), \
                        mock.patch.object(os, "cpu_count", return_value=count):
                    self.assertEqual(cpus.cpus(cgroup(files)), want)

    def test_no_affinity_call_falls_back_to_the_count(self):
        with mock.patch.object(os, "cpu_count", return_value=None):
            with mock.patch.object(os, "sched_getaffinity", side_effect=AttributeError, create=True):
                self.assertEqual(cpus.cpus(cgroup({})), 1)


class AttentionBackendPool(unittest.TestCase):
    def test_the_pool_is_sized_from_the_pods_quota_not_the_nodes_cpus(self):
        oracle = load("blis_attnbackend_oracle", os.path.join(HERE, "attnbackend", "oracle.py"))
        with mock.patch.object(os, "sched_getaffinity", return_value=set(range(224)), create=True), \
                mock.patch.object(os, "cpu_count", return_value=224):
            self.assertEqual(oracle.workers(cgroup({"cpu.max": "400000 100000\n"})), 3)
            self.assertEqual(oracle.workers(cgroup({"cpu.max": "100000 100000\n"})), 1)


if __name__ == "__main__":
    unittest.main()
