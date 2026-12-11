# Original to blis-vllm.
"""--draft-kv-pool plan oracle for build pr-72024: what vLLM 3b3ffc97 plus `vllm-project/vllm#72024`
(head 6cec31a283237fa7de954aa80f7b370e25aa4c15) plans for a KV cache spec, on a CPU, as vLLM wrote it.
It needs the PR's files (CacheConfig.draft_kv_pool): CI's oracle-traces-vllm.yml runs it when its input
overlay is 72024. Without them it refuses to run.

For each case (oracle/scenarios/overlay-72024/*.json stating "kv_plan") it builds vLLM's own ModelConfig,
SchedulerConfig, CacheConfig (draft_kv_pool and its fraction as the case states them), SpeculativeConfig
and VllmConfig, as tests/v1/core/utils.py create_scheduler builds them, and runs the planning that
oracle/run_scheduler.py layer_groups runs at start-up: resolve_kv_cache_layout, get_global_kv_cache_groups
and get_kv_cache_configs (vllm/v1/core/kv_cache_planning.py:1537-1700, 1821-1867@6cec31a2) over the
case's KV layer configs (run_scheduler.layer_specs), recorded by run_scheduler.kv_plan_record.

It records the plan twice:
  platform        as the CPU platform leaves the config: CpuPlatform turns async scheduling off
                  (vllm/platforms/cpu.py:358-360@6cec31a2), so max_concurrent_batches is the
                  pipeline's alone;
  async_restored  with scheduler_config.async_scheduling set back to the case's value after that
                  override, and the layer configs rebuilt from the restored config (their
                  DFlashSlidingWindowManager max_in_flight_steps read max_concurrent_batches), as a
                  GPU platform leaves them.

Replaced (listed in the output's `replacements`; none is a decision):
  scheduler_config.async_scheduling   the CPU platform's override, set back to the case's value

Usage:
    python3 -I oracle/draftpool/oracle_plan.py <vllm checkout + overlay> json
"""
import glob
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ORACLE = os.path.dirname(HERE)
_spec = importlib.util.spec_from_file_location("run_scheduler", os.path.join(ORACLE, "run_scheduler.py"))
rs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rs)

PR, HEAD = 72024, "6cec31a283237fa7de954aa80f7b370e25aa4c15"
REPLACEMENTS = [{
    "symbol": "vllm.config.SchedulerConfig.async_scheduling",
    "kind": "platform",
    "how": "async_restored only: CpuPlatform.check_and_update_config sets it False "
           "(vllm/platforms/cpu.py:358-360@6cec31a2); it is set back to the case's value after VllmConfig "
           "is built, as a GPU platform leaves it, and the layer configs are rebuilt from that config",
}]


def build(cfg: dict):
    from vllm.config import (  # noqa: E402
        CacheConfig,
        ModelConfig,
        ParallelConfig,
        SchedulerConfig,
        SpeculativeConfig,
        VllmConfig,
    )

    model_config = ModelConfig(model=rs.checkpoint_dir(cfg["model_checkpoint"]), dtype="float16", seed=42,
                               skip_tokenizer_init=True, max_model_len=cfg["max_model_len"])
    sched = dict(max_num_seqs=cfg["max_num_seqs"], max_num_batched_tokens=cfg["max_num_batched_tokens"],
                 max_model_len=cfg["max_model_len"],
                 long_prefill_token_threshold=cfg.get("long_prefill_token_threshold", 0),
                 is_encoder_decoder=model_config.is_encoder_decoder, watermark=0.0,
                 policy=cfg.get("scheduling_policy", "fcfs"))
    sched.update(cfg.get("scheduler_config", {}))
    scheduler_config = SchedulerConfig(**sched)
    cache = {k: v for k, v in cfg.get("cache_config", {}).items()
             if k in ("draft_kv_pool", "draft_kv_pool_cache_fraction")}
    cache_config = CacheConfig(block_size=cfg["block_size"], gpu_memory_utilization=0.9, cache_dtype="auto",
                               enable_prefix_caching=cfg.get("enable_prefix_caching", False), **cache)
    parallel_config = ParallelConfig()
    spec = cfg["speculative"]
    speculative_config = SpeculativeConfig(target_model_config=model_config, target_parallel_config=parallel_config,
                                           method=spec["method"], num_speculative_tokens=spec["num_speculative_tokens"])
    return VllmConfig(model_config=model_config, scheduler_config=scheduler_config, cache_config=cache_config,
                      parallel_config=parallel_config, speculative_config=speculative_config)


def plan(cfg: dict, vllm_config) -> dict:
    rs.pool_sizes.clear()
    rs.layer_groups(dict(cfg, kv_startup_check=True, kv_plan=True), vllm_config)
    out = rs.pool_sizes[-1]
    rs.pool_sizes.clear()
    return out


def run_case(vllm_root: str, path: str) -> dict:
    with open(path) as f:
        sc = json.load(f)
    cfg = sc["config"]
    stated_async = cfg.get("scheduler_config", {}).get("async_scheduling")
    vllm_config = build(cfg)
    rec = {"case": sc["name"], "scenario": os.path.relpath(path, ORACLE),
           "provenance": rs.provenance(vllm_root, path), "plans": {}}
    rec["plans"]["platform"] = dict(plan(cfg, vllm_config),
                                    async_scheduling=bool(vllm_config.scheduler_config.async_scheduling))
    if stated_async is not None:
        vllm_config = build(cfg)
        vllm_config.scheduler_config.async_scheduling = stated_async
        rec["plans"]["async_restored"] = dict(plan(cfg, vllm_config),
                                              async_scheduling=bool(vllm_config.scheduler_config.async_scheduling))
    return rec


def main() -> None:
    if len(sys.argv) != 3 or sys.argv[2] != "json":
        sys.exit(__doc__)
    vllm_root = sys.argv[1]
    if vllm_root not in sys.path:
        sys.path.append(vllm_root)
    os.environ.setdefault("VLLM_LOGGING_LEVEL", "ERROR")
    from vllm.config import CacheConfig  # noqa: E402
    if "draft_kv_pool" not in getattr(CacheConfig, "__dataclass_fields__", {}):
        sys.exit(f"this vLLM has no CacheConfig.draft_kv_pool: overlay `vllm-project/vllm#{PR}` first")
    cases = []
    for path in sorted(glob.glob(os.path.join(ORACLE, "scenarios", "overlay-72024", "*.json"))):
        with open(path) as f:
            if json.load(f)["config"].get("kv_plan"):
                cases.append(run_case(vllm_root, path))
    if not cases:
        sys.exit("no kv_plan case under oracle/scenarios/overlay-72024")
    # A top-level provenance, which oracle/overlay/overlay.py stamp marks with the overlay (it stamps a
    # recording's top-level "provenance" only): the run's vLLM, as the first case's provenance states it.
    prov = {k: v for k, v in cases[0]["provenance"].items() if k not in ("scenario_sha256", "oracle_inputs")}
    print(json.dumps({"pr": PR, "head": HEAD, "provenance": prov, "replacements": REPLACEMENTS, "cases": cases},
                     indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
