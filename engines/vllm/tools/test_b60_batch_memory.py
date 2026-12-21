import unittest

from b60_batch_memory import fit_factorial, geometry, predict
from b60_startup import IMAGE_VERSION


class TestB60BatchMemory(unittest.TestCase):
    def test_crossed_grid_separates_batch_dimensions_and_predicts_an_unseen_batch(self):
        calibrated = fit_factorial({
            (16, 2048): 138000,
            (32, 2048): 158000,
            (16, 4096): 158000,
            (32, 4096): 178000,
        })
        config = {
            "model_type": "qwen2", "hidden_size": 128, "intermediate_size": 512,
            "vocab_size": 1024, "num_attention_heads": 4, "num_key_value_heads": 2,
            "num_hidden_layers": 2, "tie_word_embeddings": True,
        }
        model = {
            "version": 1, "vllm_version": IMAGE_VERSION, "visible_bytes": 10000000,
            "by_tp": {"2": {**calibrated, "geometry": geometry(config, 2)}},
        }
        self.assertEqual(predict(model, config, 2, 20, 3072, 0.5)["runtime_bytes"], 153000)
        self.assertEqual(predict(model, config, 2, 24, 3072, 0.5)["runtime_bytes"], 158000)
        smaller = {**config, "hidden_size": 64, "intermediate_size": 256}
        self.assertEqual(predict(model, smaller, 2, 20, 3072, 0.5)["runtime_bytes"], 138000)

    def test_refuses_training_with_confounded_dimensions(self):
        with self.assertRaisesRegex(ValueError, "complete two-by-two"):
            fit_factorial({(16, 2048): 138000, (32, 4096): 178000})
