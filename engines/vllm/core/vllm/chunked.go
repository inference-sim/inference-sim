// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from vllm/config/scheduler.py at vLLM v0.35.0+3b3ffc977c2a (3b3ffc977c2acdaebfd3b02ac61ad88584266408).
// Also vllm/model_executor/models/config.py (the Mamba hook, which no longer asserts chunked prefill) and
// vllm/v1/core/sched/scheduler.py (the waiting-queue check that chunked prefill off changes).

package vllm

import (
	"fmt"

	"github.com/inference-sim/inference-sim/engines/vllm/core/kv"
)

// chunkedInput is what checkChunkedPrefill reads besides the engine block: the values the rest of
// resolve has already settled.
type chunkedInput struct {
	prefixCaching bool
	maxModelLen   int
	budget        int
	groups        []kv.Group
	method        string // the drafter's method, "" for none
	pp            int
}

// chunkedOffKnown names what the committed scenarios run with chunked prefill off, so each
// refusal below can say what is covered.
const chunkedOffKnown = "oracle/scenarios/chunked-prefill-off*.json and oracle/scenarios-t3/t3-chunked-prefill-off*.json " +
	"run vLLM's Scheduler with it off on one full-attention KV group, with and without prefix caching, " +
	"preemption, KV events, a long-prefill cap, priority scheduling and async scheduling at one pipeline stage; " +
	"oracle/scenarios/connector/nixl-chunked-off-*.json run it with the NIXL connector as a prefiller, a decoder (a pull that " +
	"fails and recomputes included) and both at once; oracle/scenarios-dp*/*-chunked-off.json run it under data parallelism, " +
	"alone, with KV pressure, and with NIXL as a producer, a consumer, an async consumer and a consumer whose pull fails"

// ResolveChunkedPrefill is the enable_chunked_prefill that runs: the stated value, else True, the
// default of a causal decoder (SchedulerConfig, vllm/config/scheduler.py:165@3b3ffc97;
// EngineArgs sets it to ModelConfig.is_chunked_prefill_supported, true for a generative decoder,
// vllm/engine/arg_utils.py:3125-3132, vllm/config/model.py:2479-2525@3b3ffc97).
//
// The other places that change it do not apply to a causal decoder with a KV cache, which is
// all this engine runs: an encoder-decoder model turns it off (config/scheduler.py:405-409@3b3ffc97), a
// model with no KV cache groups turns it off (vllm/v1/engine/core.py:196-201@3b3ffc97), a model
// whose prefill is not causal turns it off in its config hook (HRM-Text,
// models/config.py:1093-1100@3b3ffc97; a prefix-LM model, _verify_prefix_lm_serving,
// models/config.py:1786-1842@3b3ffc97), the CPU platform on RISC-V turns it off
// (arg_utils.py:3040-3049; vllm/platforms/cpu.py:525), and a multimodal budget shrinks when it is
// off (vllm/multimodal/encoder_budget.py:169). MiniMax-M3 and DeepSeek-V4 are none of these.
// vLLM only warns when a generative model's chunked prefill is disabled by hand
// (arg_utils.py:3000-3009), and when a Turing GPU runs float32 with it on (vllm/config/vllm.py:1681);
// TurboQuant reserves a workspace for it (vllm/v1/attention/backends/turboquant_attn.py:250@3b3ffc97), which
// is memory, the cost model's.
func ResolveChunkedPrefill(stated *bool) bool {
	return stated == nil || *stated
}

// checkChunkedPrefill refuses enable_chunked_prefill false where vLLM refuses it, and
// where this engine has no oracle evidence that its scheduler matches vLLM's. The scheduler's
// code for it is one line in the waiting loop (core/sched/scheduler.go, vllm/v1/core/sched/
// scheduler.py:1443@3b3ffc97); a configuration is allowed only if a committed scenario runs it
// with the setting off (chunkedOffKnown). On is vLLM's default and is checked by every other
// scenario, so it passes here.
func checkChunkedPrefill(c Config, chunked bool, in chunkedInput) error {
	if chunked {
		return nil
	}
	e := c.Engine
	// vLLM's own refusals first, with its messages.
	if in.budget < in.maxModelLen {
		return fmt.Errorf("vllm: enable_chunked_prefill false: max_num_batched_tokens (%d) is smaller than max_model_len (%d). "+
			"This effectively limits the maximum sequence length to max_num_batched_tokens and makes vLLM reject longer "+
			"sequences. Please increase max_num_batched_tokens or decrease max_model_len "+
			"(vllm/config/scheduler.py:434-447@3b3ffc97)", in.budget, in.maxModelLen)
	}
	// What this engine does not model with it off.
	var with string
	switch {
	case in.method != "":
		with = "speculative decoding"
	case e.MaxLoRAs > 0:
		with = "max_loras"
	case c.KVOffload != nil:
		with = "a KV offload tier"
	case in.pp > 1:
		with = "pipeline parallelism"
	case len(in.groups) > 1:
		with = "hybrid KV cache groups"
	case c.MambaModel && in.prefixCaching:
		// vLLM ran this until b3a483bc56, when the Mamba hook asserted chunked prefill under
		// prefix caching; at the pin the hook no longer asserts it (MambaModelConfig,
		// vllm/model_executor/models/config.py:1361-1366@3b3ffc97), and no oracle scenario runs
		// Mamba's align-mode split with chunked prefill off.
		with = "a Mamba model with enable_prefix_caching"
	case e.LongPrefillTokenThresholdAdaptive != nil && *e.LongPrefillTokenThresholdAdaptive:
		with = "long_prefill_token_threshold_adaptive"
	case e.MaxNumScheduledTokens != 0:
		with = "max_num_scheduled_tokens"
	case e.Watermark != nil && *e.Watermark != 0:
		with = "watermark"
	case e.MaxNumActiveSeqs != 0:
		with = "max_num_active_seqs"
	}
	if with != "" {
		return fmt.Errorf("vllm: enable_chunked_prefill false with %s is not modelled: no oracle scenario runs vLLM's "+
			"scheduler with both (%s)", with, chunkedOffKnown)
	}
	return nil
}
