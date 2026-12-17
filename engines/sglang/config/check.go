// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2023-2024 SGLang Team
// Derived from python/sglang/srt/arg_groups/validation_hook.py at SGLang v1.0.0+c4af57ff93f3 (c4af57ff93f301846fa1da4c31f8523c08c7510d).
// Derived from python/sglang/srt/arg_groups/overrides.py at SGLang v1.0.0+c4af57ff93f3 (c4af57ff93f301846fa1da4c31f8523c08c7510d).

package config

import (
	"fmt"
	"strings"
)

// CheckServerArgs is the part of check_server_args (validation_hook.py:172+) that reads the
// scheduler's priority settings. SGLang runs it after resolution (engine.py:1165, server_args.py:508),
// not inside resolve_once, so Resolve does not call it; the engine does, on the resolved arguments.
// The other checks of that function are not yet ported (inference-sim/inference-sim#2344).
func CheckServerArgs(a *ServerArgs) error {
	const site = "sglang/srt/arg_groups/validation_hook.py:check_server_args"
	if a.EnablePriorityScheduling {
		if a.SchedulePolicy != "fcfs" && a.SchedulePolicy != "lof" {
			return &UpstreamRefusal{Site: site, Message: "To use priority scheduling, schedule_policy must be 'fcfs' or 'lof'. '" +
				a.SchedulePolicy + "' is not supported."}
		}
	}
	if a.RetractionPolicy == "priority" && !a.EnablePriorityScheduling {
		return &UpstreamRefusal{Site: site, Message: "--retraction-policy priority requires --enable-priority-scheduling"}
	}
	// :298-301.
	if a.PpMaxMicroBatchSize != nil && *a.PpMaxMicroBatchSize < 1 {
		return &UpstreamRefusal{Site: site, Message: fmt.Sprintf("pp_max_micro_batch_size must be a positive integer or None (for auto-compute). Got: %d", *a.PpMaxMicroBatchSize)}
	}
	if a.PpSize > 1 {
		return checkPipelineParallelCompat(a)
	}
	return nil
}

// checkPipelineParallelCompat is check_pipeline_parallel_compat (validation_hook.py:221-285@c4af57ff), which
// check_server_args runs when pp_size is above 1 (:335-336), with SGLANG_ENABLE_PP_SPEC unset (a scenario
// states no environment for it) and no min_free_slots_delay (not accepted). Each rule is an assert.
func checkPipelineParallelCompat(a *ServerArgs) error {
	const site = "sglang/srt/arg_groups/validation_hook.py:check_pipeline_parallel_compat"
	fail := func(msg string) error { return &UpstreamRefusal{Site: site, Message: msg} }
	if !a.DisableOverlapSchedule {
		return fail("Pipeline parallelism is not compatible with overlap schedule")
	}
	if alg := a.SpeculativeAlgorithm; alg != nil {
		switch u := strings.ToUpper(*alg); {
		case u == "DSPARK" || u == "DFLASH":
			if a.DisaggregationMode != "prefill" {
				return fail(fmt.Sprintf("Pipeline parallel %s requires disaggregation-mode=prefill", *alg))
			}
		case u != "EAGLE" || a.EnableMultiLayerEagle:
			return fail("Pipeline parallelism currently only supports EAGLE (non-multi-layer) speculative decoding")
		case a.DisaggregationMode != "prefill":
			return fail("PP + speculative decoding (MTP) is only supported on prefill nodes (disaggregation-mode=prefill)")
		}
	}
	if a.SchedulerRecvInterval > 1 {
		return fail("--scheduler-recv-interval > 1 is not supported with pipeline parallelism; use --scheduler-recv-interval 1")
	}
	return nil
}

// pipelineParallelOverlapDisable is _pipeline_parallel_overlap_disable (overrides.py:1936-1940@c4af57ff),
// the post-process pass the pipeline runs before handle_speculative_decoding (pipeline.py:335): pipeline
// parallelism turns the overlap schedule off.
func (r *resolver) pipelineParallelOverlapDisable() {
	if r.cfg.PpSize > 1 {
		r.declare("_pipeline_parallel_overlap_disable", "disable_overlap_schedule", true)
	}
}
