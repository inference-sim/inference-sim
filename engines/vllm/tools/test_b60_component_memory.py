import unittest

from b60_component_memory import at_batch, breakdown, on_batch_track


class TestB60ComponentMemory(unittest.TestCase):
    def test_breakdown_accounts_for_released_cache_without_double_counting_peak(self):
        rank = {
            "requested_bytes": 800,
            "kv_bytes": 580,
            "profile": {
                "initial": {"free_bytes": 1000, "allocated_bytes": 20, "reserved_bytes": 40},
                "after_cleanup": {
                    "free_bytes": 840, "allocated_bytes": 100, "reserved_bytes": 130,
                    "peak_bytes": 160,
                },
            },
        }
        self.assertEqual(breakdown(rank), {
            "live_bytes": 80, "cached_bytes": 10, "driver_untracked_bytes": 70,
            "headroom_bytes": 60,
        })
        with self.assertRaisesRegex(ValueError, "do not reconcile"):
            breakdown({**rank, "kv_bytes": 581})

    def test_local_curve_preserves_a_drop_and_does_not_extrapolate(self):
        curve = {
            "seq_limits": [16, 32],
            "token_anchors": {
                "3000": {"driver_untracked_bytes": 900},
                "3300": {"driver_untracked_bytes": 990},
                "3500": {"driver_untracked_bytes": 780},
                "4000": {"driver_untracked_bytes": 820},
            },
            "bytes_per_seq": {"driver_untracked_bytes": 0},
        }
        self.assertEqual(at_batch(curve, 24, 24, 3400)["driver_untracked_bytes"], 885)
        with self.assertRaisesRegex(ValueError, "outside the calibrated"):
            at_batch(curve, 24, 24, 4100)

    def test_batch_track_does_not_treat_an_unseen_sequence_count_as_valid(self):
        curve = {"anchors": [
            {"seqs": 8, "tokens": 1024, "terms": {"live_bytes": 1000}},
            {"seqs": 24, "tokens": 3072, "terms": {"live_bytes": 3000}},
        ]}
        self.assertEqual(on_batch_track(curve, 12, 1536), {"live_bytes": 1500})
        with self.assertRaisesRegex(ValueError, "outside the calibrated joint"):
            on_batch_track(curve, 20, 1536)
