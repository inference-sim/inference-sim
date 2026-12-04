# Original to blis-sglang.
"""run_pd.py's pure helpers: the refusals of what the first port does not model, the split of a scenario
into each side's leg, and the bootstrap rooms. Standard library only (SGLang is not imported).

Usage: python3 -I oracle/test_run_pd.py
"""
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_pd  # noqa: E402

SCENARIO = {
    "overlap": False, "seed": 0, "max_steps": 10,
    "prefill": {"page_size": 1}, "decode": {"page_size": 1, "server_args": {"num_reserved_decode_tokens": 4}},
    "requests": [
        {"rid": "a", "arrival_step": 2, "prompt": [1, 2], "max_new_tokens": 5, "bootstrap_room": 7},
        {"rid": "b", "arrival_step": 0, "decode_arrival_step": 3, "prompt": [3], "max_new_tokens": 2, "prefill_max_new_tokens": 2},
        {"rid": "c", "arrival_step": 1, "decode_arrival_step": None, "prompt": [4], "max_new_tokens": 2},
    ],
}


class RunPD(unittest.TestCase):
    def test_accepts_the_default_path(self):
        self.assertEqual(run_pd.refused(SCENARIO), [])

    def test_refuses_unmodelled_server_args_and_takes_the_overlap_loops(self):
        sc = {**SCENARIO, "overlap": True, "prefill": {"server_args": {"disaggregation_decode_enable_radix_cache": True, "bogus": 1}}}
        bad = run_pd.refused(sc)
        self.assertEqual(len(bad), 2)
        self.assertTrue(any("radix" in b for b in bad))
        self.assertTrue(any("bogus" in b for b in bad))
        self.assertFalse(any("overlap" in b for b in bad))
        self.assertTrue(run_pd.side_scenario({**SCENARIO, "overlap": True}, "decode")["overlap"])
        self.assertFalse(run_pd.side_scenario(SCENARIO, "decode")["overlap"])

    def test_legs(self):
        pre, dec = run_pd.side_scenario(SCENARIO, "prefill"), run_pd.side_scenario(SCENARIO, "decode")
        self.assertEqual([(r["rid"], r["arrival_step"], r["max_new_tokens"]) for r in pre["requests"]],
                         [("a", 2, 1), ("b", 0, 2), ("c", 1, 1)])
        # c was refused by the prefill server and never sent to the decode server.
        self.assertEqual([(r["rid"], r["arrival_step"], r["max_new_tokens"]) for r in dec["requests"]],
                         [("a", 2, 5), ("b", 3, 2)])
        self.assertNotIn("prefill", pre)

    def test_rooms(self):
        rooms = run_pd.rooms_of(SCENARIO)
        self.assertEqual({room: r["rid"] for room, r in rooms.items()}, {7: "a", 1001: "b", 1002: "c"})
        dup = {"requests": [{"rid": "x", "bootstrap_room": 1}, {"rid": "y", "bootstrap_room": 1}]}
        with self.assertRaises(SystemExit):
            run_pd.rooms_of(dup)


if __name__ == "__main__":
    unittest.main()
