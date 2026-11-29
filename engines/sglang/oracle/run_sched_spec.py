# Original to blis-sglang.
"""Scheduler runner for speculative decoding: SGLang's own Scheduler on CPU with the EAGLE worker's
draft and verify forward passes replaced by scripted ones (inference-sim/inference-sim#2355).

It is oracle/run_sched.py with a scenario that sets the speculative ServerArgs (an EAGLE chain: top-k
1, `speculative_num_steps` draft steps, `speculative_num_draft_tokens` = steps + 1) and a draft model
configuration named by "draft_model_dir" (a directory of oracle/models/, configuration only). SGLang
builds the target and draft workers, the pools the draft takes its share of, and the scheduler's whole
speculative path as released: the draft-aware KV sizing, the allocation reserve of every decode step,
the result processing that commits the tokens a verify accepts, the release of the KV past them.

What is replaced is the model: EAGLEWorkerV2.forward_batch_generation. For a prefill it runs the
target's forward pass (the model runner the mock list names) and returns the result with the draft's
carried input; for a decode it returns the result a verify pass would, with each request's
accepted-draft count taken from the scenario (`accepted`: request id to a list of counts, each in
0..speculative_num_steps, used in turn and repeated). The tokens are the scenario's sampled token.

Added to each forward pass of the trace: for a decode, the draft width the pass verified and each
request's accepted count.

Usage: python -I oracle/run_sched_spec.py <sglang checkout> <scenario.json> [out.json]
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import run_sched  # noqa: E402
import run_sched_mamba  # noqa: E402  (its import registers the hybrid hooks; they are taken and composed below)

HYBRID = dict(run_sched.HOOKS)

EXTRA_SERVER_ARGS = ("speculative_algorithm", "speculative_num_steps", "speculative_eagle_topk",
                     "speculative_num_draft_tokens", "speculative_draft_model_path", "max_running_requests") + run_sched_mamba.EXTRA_SERVER_ARGS

# Per request, the position in its list of accepted counts; and the run the scheduler's process makes.
_TURN: dict = {}
RUN = None


def config(s, cfg: dict) -> dict:
    """The speculative settings the scheduler resolved, and the hybrid model's when it is one."""
    from sglang.srt.runtime_context import get_spec

    if getattr(s.req_to_token_pool, "mamba_pool", None) is not None:
        cfg = HYBRID["config"](s, cfg)
    cfg["speculative_num_steps"] = int(get_spec().speculative_num_steps)
    cfg["speculative_num_draft_tokens"] = int(get_spec().speculative_num_draft_tokens)
    return cfg


def extend(Base):
    """The run class: the hybrid scenario's recording of the tracking arrays beneath the speculative one."""

    def both(Base):
        return spec_extend(HYBRID["run"](Base))

    plain, hybrid = spec_extend(Base), both(Base)

    class Dispatch:
        def __new__(cls, scenario, sglang_root):
            return (hybrid if "model_dir" in scenario else plain)(scenario, sglang_root)

    return Dispatch


def spec_extend(Base):
    class SpecRun(Base):
        def __init__(self, scenario, sglang_root):
            global RUN
            super().__init__(scenario, sglang_root)
            RUN = self

    return SpecRun


def setup(scenario: dict) -> None:
    """Name the draft configuration, and replace the EAGLE worker's forward passes."""
    extra = scenario.setdefault("server_args", {})
    if "draft_model_dir" in scenario:
        extra["speculative_draft_model_path"] = os.path.join(os.path.dirname(HERE), "oracle", "models", scenario["draft_model_dir"])
    if "model_dir" in scenario:
        # A hybrid target (its own MTP layer is the draft): the configuration of the model, the platform
        # answers and the pinned memory of oracle/run_sched_mamba.py.
        HYBRID["setup"](scenario)
    import harness
    import torch

    from sglang.srt.managers.utils import GenerationBatchResult
    from sglang.srt.speculative import eagle_worker_v2
    from sglang.srt.speculative.eagle_info import EagleDraftInput

    # A pool built for speculation warms the Triton kernel that copies the KV bytes of accepted tree
    # nodes. The pool's bytes are not modelled (the mocked model runner never writes them), and a CPU
    # has no Triton launch: the kernel is not run.
    from sglang.srt.mem_cache import memory_pool

    memory_pool.copy_all_layer_kv_cache_func = lambda *args, **kwargs: None

    # The draft shares the target's embedding and output head: weights of the empty model.
    def share_nothing(worker):
        worker.init_token_map()

    eagle_worker_v2.EagleDraftWorker._share_target_embed_and_head = share_nothing

    # The draft's attention backend and CUDA graphs are GPU kernels and captures: not built, as the
    # target's are not (harness.install).
    eagle_worker_v2.EagleDraftWorker.init_attention_backends = lambda worker: None
    eagle_worker_v2.EagleDraftWorker.init_cuda_graphs = lambda worker: None
    eagle_worker_v2.EAGLEWorkerV2.init_attention_backends = lambda worker: None
    eagle_worker_v2.EAGLEWorkerV2.init_cuda_graphs = lambda worker: None

    # The Triton kernel that writes each request's new KV slots into its row of the request pool
    # (mem_cache/allocation.py assign_req_to_token_pool): the scheduler reads the rows back, so it
    # is replaced by its definition in torch, not left out.
    def assign_rows(req_pool_indices, req_to_token, start_offset, end_offset, out_cache_loc, batch_size):
        taken = 0
        for i in range(batch_size):
            n = int(end_offset[i]) - int(start_offset[i])
            req_to_token[int(req_pool_indices[i]), int(start_offset[i]):int(end_offset[i])] = out_cache_loc[taken:taken + n].to(req_to_token.dtype)
            taken += n

    for module in list(sys.modules.values()):
        if getattr(module, "assign_req_to_token_pool_func", None) is not None and module.__name__.startswith("sglang."):
            module.assign_req_to_token_pool_func = assign_rows

    # The CPU platform turns the overlap schedule off under speculation (speculative_hook.py:76-86); the
    # GPU the scenario stands for runs it, and the scheduler's overlap loop is what is under test.
    from sglang.srt.arg_groups import speculative_hook

    speculative_hook._disable_overlap_schedule_for_cpu = lambda server_args: None

    # The Triton kernel the overlap loop gathers the relayed speculative inputs with is a row gather
    # (kernels/ops/speculative/gather_spec_extras.py): replaced by its definition in torch.
    def gather_rows(indices, topk_p_buf, topk_index_buf, output_tokens_buf, hidden_states_buf):
        hidden = None if hidden_states_buf is None else hidden_states_buf[indices]
        return topk_p_buf[indices], topk_index_buf[indices], output_tokens_buf[indices], hidden

    for module in list(sys.modules.values()):
        if getattr(module, "gather_spec_extras", None) is not None and module.__name__.startswith("sglang."):
            module.gather_spec_extras = gather_rows

    accepted = scenario["accepted"]
    token = scenario["sampled_token"]

    def carried(bs, token_ids):
        """The draft's input to the next verify, as the batch filters and merges it: a row a request."""
        return EagleDraftInput(bonus_tokens=token_ids.to(torch.int32), topk_p=torch.zeros((bs, 1)),
                               topk_index=torch.zeros((bs, 1), dtype=torch.int64))

    def scripted(worker, batch, on_publish=None, grammar_barrier=None, pp_proxy_tensors=None):
        if batch.forward_mode.is_extend() or batch.is_extend_in_batch:
            out = worker.target_worker.forward_batch_generation(batch)
            out.new_seq_lens = batch.seq_lens
            if on_publish is not None:
                on_publish(out.new_seq_lens)
            out.next_draft_input = carried(len(batch.reqs), out.next_token_ids)
            return out
        n = worker.speculative_num_draft_tokens
        steps = worker.speculative_num_steps
        bs = len(batch.reqs)
        counts = []
        for r in batch.reqs:
            seq = accepted[r.rid]
            i = _TURN.get(r.rid, 0)
            _TURN[r.rid] = i + 1
            counts.append(seq[i % len(seq)])
        accept_lens = torch.tensor([c + 1 for c in counts], dtype=torch.int32)
        predict = torch.full((bs * n,), token, dtype=torch.int32)
        accept_index = torch.arange(bs * (steps + 1), dtype=torch.int32).reshape(bs, steps + 1)
        if getattr(batch.req_to_token_pool, "mamba_pool", None) is not None:
            # eagle_prepare_for_verify rebuilds the track indices from the requests before the verify
            # forward (speculative/spec_utils.py prepare_mamba_track_for_verify); the worker is not run,
            # the scheduler-visible effect on the batch is.
            from sglang.srt.speculative.spec_utils import prepare_mamba_track_for_verify

            prepare_mamba_track_for_verify(batch)
        rec = {"mode": "TARGET_VERIFY", "batch_size": bs, "seq_lens": batch.seq_lens.tolist(), "draft_tokens": n,
               "accepted": counts, "available_tokens": int(batch.token_to_kv_pool_allocator.available_size()),
               "loop": harness.running_loop(RUN)}
        RUN.record_forward(rec)
        if on_publish is not None:
            on_publish(batch.seq_lens + accept_lens)
        return GenerationBatchResult(
            logits_output=None, next_token_ids=predict, can_run_cuda_graph=False, speculative_num_draft_tokens=n,
            next_draft_input=carried(bs, torch.full((bs,), token)),
            accept_lens=accept_lens, accept_index=accept_index, new_seq_lens=batch.seq_lens + accept_lens)

    eagle_worker_v2.EAGLEWorkerV2.forward_batch_generation = scripted


run_sched.HOOKS.update(server_args=EXTRA_SERVER_ARGS, inputs=("oracle/run_sched_spec.py", "oracle/run_sched_mamba.py"), run=extend, config=config, setup=setup)

if __name__ == "__main__":
    sys.exit(run_sched.main())
