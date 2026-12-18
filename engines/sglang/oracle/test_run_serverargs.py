# Original to blis-sglang.
"""Tests for run_serverargs.run_case: the refusal recorded is the one SGLang's resolve_once raised,
even when reading the model facts afterwards raises a check of its own (ModelConfig's
_verify_quantization on a case SGLang refused earlier, on a removed option).

Usage: python3 -I oracle/test_run_serverargs.py   (stdlib only: SGLang's modules are stand-ins)
"""
import os
import sys
import types
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import run_serverargs  # noqa: E402


def fake_sglang(resolve_error):
    class ServerArgs:
        def __init__(self, model_path, **kw):
            self.model_path = model_path

        def resolve_once(self):
            raise resolve_error

    server_args = types.ModuleType("sglang.srt.server_args")
    server_args.ServerArgs = ServerArgs
    base = types.ModuleType("sglang.srt.arg_groups.model_override_base")
    base.resolved_view = lambda sa: sa
    return {"sglang": types.ModuleType("sglang"), "sglang.srt": types.ModuleType("sglang.srt"),
            "sglang.srt.arg_groups": types.ModuleType("sglang.srt.arg_groups"),
            "sglang.srt.arg_groups.model_override_base": base, "sglang.srt.server_args": server_args}


class RunCase(unittest.TestCase):
    def run_one(self, facts):
        removed = ValueError("--moe-a2a-backend: flashinfer was removed in SGLang 1.0; use flashinfer_nvlink_one_sided.")
        with mock.patch.dict(sys.modules, fake_sglang(removed)), \
                mock.patch.object(run_serverargs, "restore_cuda", lambda chip: None), \
                mock.patch.object(run_serverargs, "model_facts", facts):
            return run_serverargs.run_case({"name": "c", "model": "m", "args": {}}, {}, "/models")

    def test_a_model_facts_check_does_not_replace_the_refusal_sglang_raised(self):
        def facts(sa):
            raise ValueError("Unknown quantization method: gptq.")
        out = self.run_one(facts)
        self.assertEqual(out["refused"]["message"],
                         "--moe-a2a-backend: flashinfer was removed in SGLang 1.0; use flashinfer_nvlink_one_sided.")
        self.assertNotIn("model_facts", out)

    def test_facts_that_read_are_recorded_with_the_refusal(self):
        out = self.run_one(lambda sa: {"architecture": "X"})
        self.assertIn("was removed", out["refused"]["message"])
        self.assertEqual(out["model_facts"], {"architecture": "X"})


if __name__ == "__main__":
    unittest.main()
