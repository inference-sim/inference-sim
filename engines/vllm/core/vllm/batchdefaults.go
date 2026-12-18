// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from vllm/engine/arg_utils.py at vLLM v0.35.0+3b3ffc977c2a (3b3ffc977c2acdaebfd3b02ac61ad88584266408).
// The translation covers get_batch_defaults and _set_default_max_num_seqs_and_batched_tokens_args.

package vllm

import "strings"

// BatchInput is what vLLM 3b3ffc97 resolves an unstated max_num_seqs and max_num_batched_tokens
// from (EngineArgs._set_default_max_num_seqs_and_batched_tokens_args,
// vllm/engine/arg_utils.py:3235-3324@3b3ffc97, with get_batch_defaults, :3023-3123@3b3ffc97). Zero in
// MaxNumSeqs or MaxNumBatchedTokens is unstated.
type BatchInput struct {
	MaxNumSeqs          int
	MaxNumBatchedTokens int

	// DeviceMemoryBytes and DeviceName are the GPU's total memory and name, which vLLM reads
	// from the platform (current_platform.get_device_total_memory and get_device_name,
	// :3043-3044@3b3ffc97).
	DeviceMemoryBytes int64
	DeviceName        string
	// GB10 is whether the GPU is a GB10 (DGX Spark, compute capability 12.1), which vLLM keeps on
	// the small tier whatever its memory (current_platform.is_device_capability((12, 1)),
	// :3045-3047@3b3ffc97, 2631afd3fe).
	GB10 bool
	// BatchedDPMoE is ParallelConfig.use_batched_dp_moe: all2all_backend deepep_low_latency,
	// nixl_ep or alltoall_batched, with expert parallelism, at data_parallel_size above 1
	// (vllm/config/parallel.py use_batched_dp_moe).
	BatchedDPMoE bool
	// ThroughputMode is performance_mode "throughput" (vllm/config/vllm.py:547@3b3ffc97,
	// default "balanced"). The deployment schema has no field for it, so a deployment always
	// resolves as balanced.
	ThroughputMode bool
	// ChunkedPrefill is enable_chunked_prefill as resolved (ResolveChunkedPrefill): the engine
	// block's stated value, else true. Off, an unstated token budget is raised to max_model_len.
	ChunkedPrefill bool
	// MaxModelLen is the resolved context bound, which caps an unstated token budget.
	MaxModelLen int
}

// BatchResolution is the two settings as vLLM 3b3ffc97 resolves them, and for each, where its
// value came from: "stated", or the rule that set it.
type BatchResolution struct {
	MaxNumSeqs, MaxNumBatchedTokens             int
	MaxNumSeqsSource, MaxNumBatchedTokensSource string
}

// The settings' sources when the deployment does not state them.
const (
	SourceStated = "stated"
	// sourceBatchDefaults names the rule an unstated value came from, for the source report.
	sourceBatchDefaults = "vLLM 3b3ffc97 OpenAI-API-server default for the GPU " +
		"(EngineArgs.get_batch_defaults, vllm/engine/arg_utils.py:3023-3123@3b3ffc97; " +
		"_set_default_max_num_seqs_and_batched_tokens_args, :3235-3324)"
	sourceBatchedDP = "vLLM 3b3ffc97 default under a batched data-parallel MoE " +
		"(SchedulerConfig.DEFAULT_MAX_NUM_BATCHED_TOKENS_FOR_BATCHED_DP, " +
		"vllm/config/scheduler.py:41@3b3ffc97; vllm/engine/arg_utils.py:3250-3254)"
)

const gib = int64(1) << 30 // GiB_bytes (vllm/utils/mem_constants.py:18@3b3ffc97)

// ResolveBatch resolves max_num_seqs and max_num_batched_tokens as vLLM 3b3ffc97's vllm serve
// does, in the OpenAI-API-server usage context (vllm/entrypoints/cli/serve.py:192@3b3ffc97).
// A stated value is kept, and checked by the engine as it is today (config.go resolve).
func ResolveBatch(in BatchInput) BatchResolution {
	// get_batch_defaults, OPENAI_API_SERVER column (vllm/engine/arg_utils.py:3057-3091@3b3ffc97):
	// at least 160 GiB, 16384 tokens and 1024 sequences (:3057-3066); at least 70 GiB, not an
	// A100 by name and not a GB10, 8192 and 1024 (:3067-3080); otherwise 2048 and 256
	// (:3081-3090). The A100 exclusion is by device name (:3054-3056, 3069), the GB10 one by
	// compute capability (:3045-3047, 3070). The TPU and CPU branches (:3092-3121) are not this
	// engine's platform.
	name := strings.ToLower(in.DeviceName)
	tokens, seqs := 2048, 256
	switch {
	case in.DeviceMemoryBytes >= 160*gib:
		tokens, seqs = 16384, 1024
	case in.DeviceMemoryBytes >= 70*gib && !strings.Contains(name, "a100") && !in.GB10:
		tokens, seqs = 8192, 1024
	}
	r := BatchResolution{MaxNumSeqs: in.MaxNumSeqs, MaxNumBatchedTokens: in.MaxNumBatchedTokens,
		MaxNumSeqsSource: SourceStated, MaxNumBatchedTokensSource: SourceStated}
	if in.MaxNumBatchedTokens <= 0 {
		r.MaxNumBatchedTokensSource = sourceBatchDefaults
		r.MaxNumBatchedTokens = tokens
		if in.BatchedDPMoE {
			// use_batched_dp_moe takes 256 before the usage context's default (:3112-3116).
			r.MaxNumBatchedTokens = 256
			r.MaxNumBatchedTokensSource = sourceBatchedDP
		}
	}
	if in.MaxNumSeqs <= 0 {
		r.MaxNumSeqs = seqs
		r.MaxNumSeqsSource = sourceBatchDefaults
	}
	// Throughput mode doubles each value it defaulted (:3129-3134).
	if in.ThroughputMode {
		if in.MaxNumBatchedTokens <= 0 {
			r.MaxNumBatchedTokens *= 2
			r.MaxNumBatchedTokensSource += "; doubled by performance_mode throughput (:3129-3134)"
		}
		if in.MaxNumSeqs <= 0 {
			r.MaxNumSeqs *= 2
			r.MaxNumSeqsSource += "; doubled by performance_mode throughput (:3129-3134)"
		}
	}
	if in.MaxNumBatchedTokens <= 0 {
		if !in.ChunkedPrefill && in.MaxModelLen > r.MaxNumBatchedTokens {
			// Without chunked prefill a prompt must fit in one step: max(max_model_len, budget)
			// (:3136-3146).
			r.MaxNumBatchedTokens = in.MaxModelLen
			r.MaxNumBatchedTokensSource += "; raised to max_model_len without chunked prefill (:3140-3146)"
		}
		// The multimodal prefix-LM floor (:3147-3161) applies to multimodal models only, which
		// this engine does not run.
		// Capped at max_num_seqs x max_model_len (:3164-3170).
		if in.MaxModelLen > 0 && r.MaxNumSeqs*in.MaxModelLen < r.MaxNumBatchedTokens {
			r.MaxNumBatchedTokens = r.MaxNumSeqs * in.MaxModelLen
			r.MaxNumBatchedTokensSource += "; capped at max_num_seqs x max_model_len (:3164-3170)"
		}
	}
	if in.MaxNumSeqs <= 0 && r.MaxNumBatchedTokens < r.MaxNumSeqs {
		// An unstated max_num_seqs is capped at the token budget (:3178-3180).
		r.MaxNumSeqs = r.MaxNumBatchedTokens
		r.MaxNumSeqsSource += "; capped at max_num_batched_tokens (:3178-3180)"
	}
	return r
}
