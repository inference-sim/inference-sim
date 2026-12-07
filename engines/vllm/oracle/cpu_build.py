# Original to blis-vllm.
"""Answer HAS_TRITON as vLLM's CPU build of the pinned commit computes it on CI's x86 runner.

The oracle installs vLLM CI's CUDA wheel of the commit (oracle/requirements.txt) beside
triton-cpu (oracle/requirements.lock). vllm/triton_utils/importing.py counts Triton's CPU backend
only when vLLM's version says "cpu" (vllm_version_matches_substr), so with the CUDA wheel it finds
no active driver and sets HAS_TRITON False, and CpuPlatform.check_and_update_config refuses to
start on x86 (vllm/platforms/cpu.py:255-256@3b3ffc97). A CPU build of the same commit with the
same triton-cpu sets it True. This sets it True as that build does, right after the module
computes it, when Triton's CPU backend is installed; it replaces no decision code (only the CPU
platform's start-up check and the model-runner choice read it), and no Triton kernel runs in the
oracle (oracle/mocks.json, "vllm.triton_utils.importing.HAS_TRITON").

It is loaded at interpreter start by a .pth file the oracle environment writes into the venv's
site-packages (.github/actions/oracle-env-vllm), since every oracle script runs as `python -I`,
which still reads .pth files.
"""
import importlib.abc
import importlib.util
import sys

TARGET = "vllm.triton_utils.importing"


class _Loader(importlib.abc.Loader):
    def __init__(self, inner):
        self.inner = inner

    def create_module(self, spec):
        return self.inner.create_module(spec)

    def exec_module(self, module):
        self.inner.exec_module(module)
        backends = importlib.util.find_spec("triton.backends")
        if backends is not None:
            from triton.backends import backends as installed

            if "cpu" in installed:
                module.HAS_TRITON = True


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != TARGET:
            return None
        for finder in sys.meta_path:
            if finder is self:
                continue
            spec = finder.find_spec(name, path, target) if hasattr(finder, "find_spec") else None
            if spec is not None and spec.loader is not None:
                spec.loader = _Loader(spec.loader)
                return spec
        return None


def install() -> None:
    if not any(isinstance(f, _Finder) for f in sys.meta_path):
        sys.meta_path.insert(0, _Finder())


install()
