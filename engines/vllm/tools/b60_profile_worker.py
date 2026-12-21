"""Optional vLLM 0.35 XPU profiling observer for the B60 startup sampler."""

from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch
from vllm.utils.mem_utils import MemorySnapshot
from vllm.v1.worker import gpu_worker
from vllm.v1.worker.xpu_worker import XPUWorker


def snapshot_fields(snapshot):
    return {
        "free_bytes": snapshot.free_memory,
        "allocated_bytes": snapshot.torch_allocated,
        "reserved_bytes": snapshot.torch_memory,
        "peak_bytes": snapshot.torch_peak,
    }


class ProfileWorker(XPUWorker):
    def determine_available_memory(self):
        native_profile = gpu_worker.memory_profiling

        @contextmanager
        def observe(*args, **kwargs):
            extra = {}
            empty_cache = torch.accelerator.empty_cache

            def observe_empty_cache():
                extra["after_gc"] = snapshot_fields(MemorySnapshot(device=self.device))
                empty_cache()

            with ExitStack() as cleanup:
                with native_profile(*args, **kwargs) as profile:
                    yield profile
                    before_cleanup = MemorySnapshot(device=self.device)
                    cleanup.enter_context(
                        patch.object(torch.accelerator, "empty_cache", observe_empty_cache)
                    )
            self.b60_profile_snapshots = {
                "initial": snapshot_fields(profile.before_create),
                "before_forward": snapshot_fields(profile.before_profile),
                "before_cleanup": snapshot_fields(before_cleanup),
                "after_gc": extra["after_gc"],
                "after_cleanup": snapshot_fields(profile.after_profile),
            }

        # Inspect the snapshots from the same profiling pass that sizes the cache.
        with patch.object(gpu_worker, "memory_profiling", observe):
            return super().determine_available_memory()
