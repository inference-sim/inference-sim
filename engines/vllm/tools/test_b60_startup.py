import copy
from pathlib import Path
import unittest

import yaml

from b60_startup import IMAGE_VERSION, import_scenario


class TestB60StartupImport(unittest.TestCase):
    def setUp(self):
        template = Path(__file__).resolve().parents[3] / "examplescenarios/qwen2.5-7b-b60-vllm-tp1.yaml"
        self.docs = list(yaml.safe_load_all(template.read_text()))
        settings = {
            "max_model_len": 12288,
            "max_num_seqs": 32,
            "max_num_batched_tokens": 4096,
            "block_size": 64,
        }
        self.sample = {
            "version": 1,
            "vllm_version": IMAGE_VERSION,
            "catalog_model": "qwen2.5-7b-instruct",
            "gpu_memory_utilization": 0.8,
            "tp": 2,
            "ranks": [
                {
                    "rank": rank, "device": "Intel Arc Pro B60",
                    "kv_bytes": budget, "num_gpu_blocks": 320, **settings,
                }
                for rank, budget in [(0, 3200010000), (1, 3200000003)]
            ],
            **settings,
        }

    def test_import_uses_exact_limiting_rank_and_measured_settings(self):
        scenario, deployment = import_scenario(self.sample, self.docs, "sampled-tp2")
        pool = deployment["pools"][0]
        self.assertEqual((scenario["name"], deployment["name"]), ("sampled-tp2", "sampled-tp2"))
        self.assertEqual(scenario["cluster"]["gpus_per_node"], 2)
        self.assertEqual(pool["parallel"], {"tp": 2, "pp": 1, "dp": 1})
        self.assertEqual(pool["engine"]["kv_cache_memory_bytes"], 3200000003)
        self.assertEqual(pool["engine"]["max_model_len"], 12288)
        self.assertEqual(pool["engine"]["max_num_batched_tokens"], 4096)

    def test_refuses_incomplete_or_mismatched_sample(self):
        for field, value, reason in [
            ("rank", 0, "every TP rank"),
            ("kv_bytes", 0, "invalid kv_bytes"),
            ("block_size", 32, "resolved block_size differently"),
        ]:
            with self.subTest(field=field):
                sample = copy.deepcopy(self.sample)
                sample["ranks"][1][field] = value
                with self.assertRaisesRegex(ValueError, reason):
                    import_scenario(sample, self.docs, "sampled-tp2")
        self.docs[0]["model"] = "different-model"
        with self.assertRaisesRegex(ValueError, "matching single-node B60"):
            import_scenario(self.sample, self.docs, "sampled-tp2")
