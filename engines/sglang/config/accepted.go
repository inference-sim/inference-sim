// Original to blis-sglang.

package config

import (
	"fmt"
	"sort"
	"strings"
)

// The input space Resolve models: the inputs the oracle's cases cover (oracle/serverargs/cases.json).
// Every other input is refused by name with the open issue that models it, so Resolve never
// resolves a configuration by a guess (X1, X28).
const issueRest = "inference-sim/inference-sim#2344"

// acceptedFields are the ServerArgs fields a user may set away from their defaults. A field
// with a value list accepts only those values; nil accepts any value of the field's type.
var acceptedFields = map[string][]any{
	"model_path":      nil,
	"random_seed":     nil,
	"tp_size":         nil,
	"dp_size":         nil,
	"attn_dp_size":    nil,
	"ep_size":         nil,
	"moe_a2a_backend": {"none", "deepep"},
	// The DP controller's balancing methods an attention-DP group runs (data_parallel_controller.py:106-157,
	// 877-917@c4af57ff); follow_bootstrap_room is a prefill node's.
	"load_balance_method":             {"auto", "round_robin", "total_requests", "total_tokens", "follow_bootstrap_room"},
	"chunked_prefill_size":            nil,
	"max_running_requests":            nil,
	"page_size":                       nil,
	"schedule_policy":                 nil,
	"scheduler_recv_interval":         nil,
	"disable_radix_cache":             nil,
	"enable_hierarchical_cache":       nil,
	"hicache_storage_backend":         {nil, "file"},
	"hicache_ratio":                   nil,
	"disaggregation_mode":             {"null", "prefill", "decode"},
	"disaggregation_transfer_backend": {"nixl", "mooncake"},
	// The settings of the prefill and decode nodes' normal loops, which the scheduler reads
	// (core/sched/disagg*.go, replayed against oracle/scenarios-pd): the reservation, the poll
	// cadence, the decode rows beyond the running set, the early allocation policy (the only
	// one), no optimistic prefill, and the bootstrap port, which only names the address.
	// A P/D node runs the overlap loops (event_loop_overlap_disagg_*, the default) or, with
	// disable_overlap_schedule, the normal ones; the scheduler reads the setting.
	"disable_overlap_schedule":                {nil, true, false},
	"disaggregation_decode_allocation_policy": {"early"},
	"disaggregation_decode_polling_interval":  nil,
	"disaggregation_decode_extra_slots":       nil,
	"disaggregation_bootstrap_port":           nil,
	"num_reserved_decode_tokens":              nil,
	"optimistic_prefill_attempts":             {0},
	"mem_fraction_static":                     nil,
	// The user's cap on the KV token pool. Resolution reads it once, to cap the prefill CUDA graph's
	// max_bs (arg_groups/memory_hook.py:265-268@c4af57ff; memory.go). The pool takes the smaller of the
	// profiled capacity and the cap, page-aligned (KVCacheConfigurator._apply_token_constraints and
	// config_from_budget, mem_cache/kv_cache_configurator.py:3410-3432, 3525-3560; the default and
	// hybrid configurators' calculate_pool_sizes_from_max_tokens, pool_configurator.py:776-780@c4af57ff),
	// which core/cache TokenCapacity and core/sglang PoolPlan already do. mem_fraction_static still
	// sets the budget the profiled capacity comes from; the cap only lowers it.
	"max_total_tokens": nil,
	// EAGLE3 resolves as EAGLE does: both are is_eagle() and run _handle_eagle_family
	// (speculative_spec_info.py:104-118, :255-266@297e54fd); NEXTN is renamed EAGLE first. The flag
	// enable_multi_layer_eagle is read by no resolution step modelled here (it selects the worker,
	// speculative_spec_info.py:354, and a DP-coordination check).
	"speculative_algorithm": {nil, "EAGLE", "NEXTN", "EAGLE3"},
	// A separate EAGLE3 draft checkpoint, for the architectures eagleSeparateDraft names (checkAccepted): the
	// path to it and the revision SGLang resolves it at ("main" when unstated).
	"speculative_draft_model_path":     nil,
	"speculative_draft_model_revision": nil,
	"speculative_num_steps":            nil,
	"speculative_eagle_topk":           nil,
	"speculative_num_draft_tokens":     nil,
	"enable_multi_layer_eagle":         nil,
	// The InferenceX h200 recipes of DeepSeek-R1 and GLM-5 (oracle cases dsr1-h200-tp8-recipe-*,
	// glm5-h200-tp8-recipe, dsv3-h200-tp8-fa3-explicit, dsv3-h200-tp1-fusion-flag). Each is either
	// read by the scheduler or the lowering (fields/status.json cites the traces and tests) or proven
	// inert to every decision there.
	"max_prefill_tokens":        nil,
	"tokenizer_worker_num":      nil,
	"kv_cache_dtype":            {"auto", "bf16", "bfloat16", "fp8_e4m3", "fp8_e5m2"},
	"quantization":              {nil, "fp8", "modelopt_fp4", "modelopt_mixed"},
	"tokenizer_path":            nil,
	"model_loader_extra_config": nil,
	"dsa_prefill_backend":       {nil, "flashmla_sparse", "flashmla_kv", "trtllm", "fa3"},
	"dsa_decode_backend":        {nil, "flashmla_sparse", "flashmla_kv", "trtllm", "fa3"},
	"cuda_graph_max_bs_decode":  nil,
	// dsv4 is the backend SGLang's resolution sets for DeepSeek-V4 whatever the user states
	// (model_overrides/deepseek_v4.py _deepseek_v4_overrides: overrides["attention_backend"] = "dsv4"),
	// so stating it changes no resolved value; the InferenceX recipes state it.
	// A stated trtllm_mla, trtllm_mha or triton backend runs the same resolution steps as a resolved one
	// (attention_hook.py:110-278, speculative_hook.py:1371-1375@c4af57ff), which config ports; the oracle's
	// nightly cases state each on the chips the nightly runs (B200, GB300). The plan prices attention by the
	// graph's attention kind, so the backend is a substitution each Result names (lower: attention_backend).
	"attention_backend": {nil, "flashinfer", "fa3", "dsa", "dsv4", "trtllm_mla", "trtllm_mha", "triton"},
	// The MoE runners the lowering prices: auto, and the runners SGLang's resolution selects itself on the
	// accepted models (flashinfer_trtllm, flashinfer_mxfp4, triton). A stated runner takes the place of auto in
	// handle_moe_kernel_config (moe_hook.py:68-178@c4af57ff), which config ports; any other runner is refused here.
	"moe_runner_backend":                  {"auto", "flashinfer_trtllm", "flashinfer_mxfp4", "triton"},
	"stream_interval":                     nil,
	"decode_log_interval":                 nil,
	"flashinfer_allreduce_fusion_backend": {nil, "auto"},
	"host":                                nil,
	"port":                                nil,
	"trust_remote_code":                   nil,
	"served_model_name":                   nil,
	"tool_call_parser":                    nil,
	"reasoning_parser":                    nil,
	"context_length":                      nil,
	// Pipeline parallelism (core/sched pp.go, lower Plan.Stages); a depth above 0 buffers the last stage's
	// outputs, which the port does not model.
	"pp_size":                 nil,
	"pp_max_micro_batch_size": nil,
	"pp_async_batch_depth":    {0},
	// The hybrid (Mamba) pool settings of the Qwen3.5 family (qwen35.go): the strategy of the Mamba
	// radix cache, the dtype of its SSM states, and the vision tower's attention backend.
	"mamba_radix_cache_strategy": {"auto", "no_buffer", "extra_buffer", "extra_buffer_lazy"},
	"mamba_ssm_dtype":            {nil, "float32", "bfloat16", "float16"},
	// The sizes and cadence of the hybrid model's state pool and checkpoints, which the scheduler
	// reads (core/sglang plan.go mambaConfig, PoolPlan) and its oracle covers (oracle/scenarios-sched-mamba).
	"max_mamba_cache_size":           nil,
	"mamba_full_memory_ratio":        nil,
	"mamba_track_interval":           nil,
	"hybrid_cache_checkpoints_level": {2, 3},
	"mm_attention_backend":           {nil, "sdpa", "fa3", "fa4", "triton_attn", "flashinfer_cudnn"},
	// The scheduler's queue, priority, truncation and retraction settings: each is read by the
	// scheduler port (core/sched) and covered by its oracle goldens (fields/status.json cites them);
	// no resolution step reads any of them (CheckServerArgs carries the two start-up rules).
	"enable_priority_scheduling":               nil,
	"priority_scheduling_preemption_threshold": nil,
	"schedule_low_priority_values_first":       nil,
	"abort_on_priority_when_disabled":          nil,
	"disable_priority_preemption":              nil,
	"max_queued_requests":                      nil,
	"prefill_max_requests":                     nil,
	"allow_auto_truncate":                      nil,
	"retraction_policy":                        {"length", "priority"},
}

// refusedFieldIssue names, for a field another open issue covers, that issue instead of the
// general one. A family is the settings of one feature the engine does not model: the issue that
// models the feature is the one a user waits on.
var refusedFieldIssue = func() map[string]string {
	const repo = "inference-sim/inference-sim#"
	m := map[string]string{}
	put := func(issue string, names ...string) {
		for _, n := range names {
			m[n] = repo + issue
		}
	}
	put("2448", "attn_cp_size", "dcp_size", "enable_prefill_cp", "cp_strategy", "dcp_comm_backend")
	put("2805", "disaggregation_mode", "disaggregation_bootstrap_port", "disaggregation_decode_allocation_policy",
		"disaggregation_decode_extra_slots", "disaggregation_decode_polling_interval", "disaggregation_enable_kv_checksum")
	put("2352", "disaggregation_decode_enable_offload_kvcache", "disaggregation_decode_enable_radix_cache",
		"disaggregation_decode_host_receive_threshold", "disaggregation_decode_retraction_backup")
	put("2353", "disaggregation_ib_device", "disaggregation_transfer_backend")
	put("2341", "enable_hierarchical_cache", "hicache_ratio", "hicache_host_memory_fraction", "hicache_host_memory_mode", "hicache_io_backend",
		"hicache_mem_layout", "hicache_size", "hicache_write_policy")
	put("2342", "hicache_storage_backend", "hicache_storage_prefetch_policy", "hicache_storage_prefetch_retry_max_attempts",
		"hicache_storage_prefetch_retry_poll_interval", "file_storage_path")
	put("2459", "hicache_storage_backend_extra_config")
	put("2356", "load_balance_method", "moe_dp_size", "enable_dp_lm_head", "enable_dp_attention_local_control_broadcast")
	put("2357", "deepep_config", "deepep_dispatcher_output_dtype", "deepep_mode", "deepep_v2_mode", "fuseep_mode",
		"enable_eplb", "eplb_algorithm", "eplb_min_rebalancing_utilization_threshold", "eplb_rebalance_layers_per_chunk",
		"eplb_rebalance_num_iterations", "ep_dispatch_algorithm", "ep_num_redundant_experts", "init_expert_location",
		"enable_two_batch_overlap", "tbo_token_distribution_threshold", "expert_distribution_recorder_buffer_size",
		"expert_distribution_recorder_mode", "expert_balancedness_report_mode", "moe_a2a_backend")
	put("2358", "pp_size", "pp_max_micro_batch_size", "pp_async_batch_depth")
	put("2359", "swa_full_tokens_ratio", "disable_hybrid_swa_memory", "swa_prefix_tails")
	put("2366", "mamba_backend", "mamba_full_memory_ratio", "mamba_max_states_per_path", "mamba_track_interval", "max_mamba_cache_size")
	for _, n := range FieldNames() {
		switch {
		case strings.HasPrefix(n, "speculative_dspark_"):
			put("2454", n)
		case n == "speculative_dflash_draft_kv_ring":
			put("2456", n)
		case strings.HasPrefix(n, "speculative_"):
			put("2355", n)
		}
	}
	return m
}()

// refusedValueIssue names, for a field Resolve models at some values only, the open issue that
// models one value it refuses; a value absent here takes the field's issue.
var refusedValueIssue = map[string]map[string]string{
	"moe_a2a_backend": {"mooncake": "inference-sim/inference-sim#2450"},
	"hicache_storage_backend": {
		"mooncake": "inference-sim/inference-sim#2443", "aibrix": "inference-sim/inference-sim#2445", "eic": "inference-sim/inference-sim#2445",
		"simm": "inference-sim/inference-sim#2445", "mori": "inference-sim/inference-sim#2445", "tensorcast": "inference-sim/inference-sim#2445",
	},
	// The algorithms outside the EAGLE family are the surface list's remainder (Stage 9); the EAGLE
	// issue closes when the family is modelled, and a refusal must not then cite a closed issue.
	"speculative_algorithm": {
		"DSPARK":     "inference-sim/inference-sim#2454",
		"STANDALONE": "inference-sim/inference-sim#2460", "NGRAM": "inference-sim/inference-sim#2460",
		"DFLASH": "inference-sim/inference-sim#2460", "UNO": "inference-sim/inference-sim#2460",
		"FROZEN_KV_MTP": "inference-sim/inference-sim#2460",
	},
	"disaggregation_transfer_backend": {
		"mooncake": "inference-sim/inference-sim#2446", "mooncake_tcp": "inference-sim/inference-sim#2446",
		// The fake backend completes a transfer at the step a scenario names; the default P/D path runs on the oracle's scenario backend (v0.22.0), and the fake one as a user setting remains.
		"fake": "inference-sim/inference-sim#2805",
	},
}

// refusalIssue is the open issue that models name at value v: the value's own, else the field's,
// else the general one.
func refusalIssue(name string, v any) string {
	if sv, isString := v.(string); isString {
		if i, ok := refusedValueIssue[name][sv]; ok {
			return i
		}
	}
	if i, ok := refusedFieldIssue[name]; ok {
		return i
	}
	return issueRest
}

// acceptedModels are the architectures (after SGLang's config translation) and the chips each
// is modelled on, by compute capability major. The DeepSeek family on SM100 reads the checkpoint's
// first expert tensor (_deepseek_moe_quant_resolution, overrides.py:763-843@297e54fd); that is the
// model fact HasFP8WeightsInCheckpoint.
var acceptedModels = map[string][]int{
	"Qwen2ForCausalLM":                   {8, 9, 10, 12},
	"Qwen3ForCausalLM":                   {8, 9, 10, 12},
	"LlamaForCausalLM":                   {8, 9, 10, 12},
	"MistralForCausalLM":                 {8, 9, 10, 12},
	"GraniteForCausalLM":                 {8, 9, 10, 12},
	"GlmMoeDsaForCausalLM":               {8, 9, 10, 12},
	"DeepseekV3ForCausalLM":              {8, 9, 10, 12},
	"DeepseekV4ForCausalLM":              {8, 9, 10, 12},
	"Qwen3_5MoeForConditionalGeneration": {8, 9, 10, 12},
	"KimiK25ForConditionalGeneration":    {8, 9, 10, 12},
	"MiniMaxM2ForCausalLM":               {8, 9, 10, 12},
	"GptOssForCausalLM":                  {8, 9, 10, 12},
	"Qwen3_5ForConditionalGeneration":    {8, 9, 10, 12},
	"MixtralForCausalLM":                 {8, 9, 10, 12},
	"Qwen3MoeForCausalLM":                {8, 9, 10, 12},
	"NemotronHForCausalLM":               {8, 9, 10, 12},
	"LagunaForCausalLM":                  {8, 9, 10, 12},
}

// checkAccepted refuses an input outside the space Resolve models.
func checkAccepted(args *ServerArgs, in Input) error {
	if args.ModelPath == "" {
		return fmt.Errorf("model_path: SGLang's ServerArgs requires it (python/sglang/srt/arg_groups/fields/model.py:51@297e54fd)")
	}
	if err := checkSettingPairs(args); err != nil {
		return err
	}
	def := Defaults()
	for _, name := range FieldNames() {
		if !differs(args, &def, name) {
			continue
		}
		// An empty custom_weight_loader is the value SGLang's resolution gives an unset one
		// (model_path_hook.py handle_load_format: `if custom_weight_loader is None: = []`), and a server's
		// own record of its resolved arguments states it; it loads no custom weight loader, so it is the
		// default, not a setting.
		if name == "custom_weight_loader" && len(args.CustomWeightLoader) == 0 {
			continue
		}
		v := args.value(name)
		allowed, ok := acceptedFields[name]
		if !ok {
			return &NotModelled{Name: name, Value: v,
				Reason: "Resolve does not model this field away from its default", Issue: refusalIssue(name, v)}
		}
		if allowed != nil && !contains(allowed, v) {
			return &NotModelled{Name: name, Value: v,
				Reason: fmt.Sprintf("Resolve models only %v for this field", allowed), Issue: refusalIssue(name, v)}
		}
	}
	if args.SpeculativeAlgorithm != nil &&
		(args.SpeculativeNumSteps == nil || args.SpeculativeEagleTopk == nil || args.SpeculativeNumDraftTokens == nil) {
		return &NotModelled{Name: "speculative_num_steps", Value: nil,
			Reason: "Resolve models speculative decoding with speculative_num_steps, speculative_eagle_topk and speculative_num_draft_tokens all stated",
			Issue:  issueRest}
	}
	// A prefill or decode node with pp_size above 1 runs event_loop_pp_disagg_prefill or _decode
	// (_dispatch_event_loop_once, scheduler.py:7111-7135@c4af57ff), which the port does not run yet.
	if args.PpSize > 1 && (args.DisaggregationMode == "prefill" || args.DisaggregationMode == "decode") {
		return &NotModelled{Name: "pp_size", Value: args.PpSize,
			Reason: "Resolve models pipeline parallelism on a colocated pool (event_loop_pp) only", Issue: refusalIssue("pp_size", args.PpSize)}
	}
	if args.DisaggregationMode != "null" && args.DisaggregationTransferBackend != "nixl" && args.DisaggregationTransferBackend != "mooncake" {
		return &NotModelled{Name: "disaggregation_transfer_backend", Value: args.DisaggregationTransferBackend,
			Reason: "Resolve models P/D disaggregation over nixl", Issue: refusalIssue("disaggregation_transfer_backend", args.DisaggregationTransferBackend)}
	}
	separate := args.SpeculativeAlgorithm != nil && upper(*args.SpeculativeAlgorithm) == "EAGLE3" &&
		args.SpeculativeDraftModelPath != nil && eagleSeparateDraft[in.Model.Architecture]
	if args.SpeculativeDraftModelPath != nil && !separate {
		return &NotModelled{Name: "speculative_draft_model_path", Value: *args.SpeculativeDraftModelPath,
			Reason: "Resolve models a separate draft checkpoint only for EAGLE3 on the architectures the oracle's cases state one for (speculative.go eagleSeparateDraft)",
			Issue:  refusalIssue("speculative_algorithm", "EAGLE3")}
	}
	if args.SpeculativeAlgorithm != nil && !separate && !eagleDraftInTarget[in.Model.Architecture] && !eagleDraftPathless[in.Model.Architecture] {
		return &NotModelled{Name: "speculative_algorithm", Value: *args.SpeculativeAlgorithm,
			Reason: "Resolve models speculative decoding only for a model whose MTP draft ships in its own checkpoint (a separate draft checkpoint, which EAGLE3 normally names, resolves speculative_draft_model_revision and is not modelled)",
			Issue:  refusalIssue("speculative_algorithm", *args.SpeculativeAlgorithm)}
	}
	chips, ok := acceptedModels[in.Model.Architecture]
	if !ok {
		return &NotModelled{Name: "architecture", Value: in.Model.Architecture,
			Reason: "Resolve does not model this architecture's resolution", Issue: issueRest}
	}
	cc := in.Chip.Capability
	// SM90 (H100, H200), SM100 (B200) and SM103 (B300): SGLang's resolution reads the major only.
	if (cc != [2]int{9, 0} && cc != [2]int{10, 0} && cc != [2]int{10, 3} && cc != [2]int{8, 0} && cc != [2]int{8, 9} && cc != [2]int{12, 0}) || !containsInt(chips, cc[0]) {
		return &NotModelled{Name: "chip", Value: fmt.Sprintf("sm%d%d", cc[0], cc[1]),
			Reason: "Resolve does not model " + in.Model.Architecture + " on this chip", Issue: issueRest}
	}
	if in.Chip.MemoryMiB <= 0 {
		return &NotModelled{Name: "chip", Value: in.Chip.MemoryMiB,
			Reason: "the chip's memory must be stated", Issue: issueRest}
	}
	if in.Model.IsMultimodal && in.Model.HasVisionConfig && in.Model.VisionHiddenSize == nil {
		return &NotModelled{Name: "architecture", Value: in.Model.Architecture,
			Reason: "Resolve does not model the vision-encoder memory adjustment", Issue: issueRest}
	}
	return nil
}

func contains(l []any, v any) bool {
	for _, x := range l {
		if x == v {
			return true
		}
		// ServerArgs.value returns JSON numbers as float64, even for integer choices.
		if want, ok := x.(int); ok {
			if n, ok := asInt(v); ok && n == want {
				return true
			}
		}
	}
	return false
}

func containsInt(l []int, v int) bool {
	for _, x := range l {
		if x == v {
			return true
		}
	}
	return false
}

// RefusalIssue is the open issue a refusal of the field by name cites when the field is set away
// from its default and Resolve does not model it, and false when the field has no issue of its own.
func RefusalIssue(name string) (string, bool) {
	i, ok := refusedFieldIssue[name]
	return i, ok
}

// ValueRefusalIssue is the open issue a refusal cites when the field is set to the value v, away
// from its default and not modelled: the value's own issue, else the field's, else the general one.
// It is what the start-up refusal prints, so the surface list (surface.json) can be held to it.
func ValueRefusalIssue(name string, v any) string { return refusalIssue(name, v) }

// AcceptsValue reports whether Resolve accepts the field set to the value: the field is accepted and
// its value list, if it has one, holds the value.
func AcceptsValue(name string, v any) bool {
	allowed, ok := acceptedFields[name]
	return ok && (allowed == nil || contains(allowed, v))
}

// AcceptedFields lists the fields Resolve accepts away from their defaults, sorted.
func AcceptedFields() []string {
	out := make([]string, 0, len(acceptedFields))
	for k := range acceptedFields {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

// checkSettingPairs refuses the pairs of settings SGLang accepts singly and refuses together, with
// SGLang's message (SIM-9). It runs before the field-by-field check: a pair SGLang refuses is
// refused for SGLang's reason, not for the port's not modelling one of its members.
//
// create_tree_cache (mem_cache/registry.py:261-271@297e54fd) refuses --radix-eviction-policy tlru
// on a tree cache that is not UnifiedRadixCache. default_radix_cache_factory
// (registry.py:83-153@297e54fd) selects FlexKVRadixCache, a RadixCache subclass
// (storage/flexkv/flexkv_radix_cache.py:73@297e54fd), for enable_flexkv unless the radix cache is
// disabled, LMCache is on or the unified cache's external linker is.
func checkSettingPairs(args *ServerArgs) error {
	if args.RadixEvictionPolicy == "tlru" && args.EnableFlexkv &&
		!args.DisableRadixCache && !args.EnableLmcache && !args.EnableUnifiedCacheExternalLinker {
		return &UpstreamRefusal{Site: "sglang/srt/mem_cache/registry.py:create_tree_cache",
			Message: "--radix-eviction-policy tlru requires UnifiedRadixCache, but tree_cache is FlexKVRadixCache. " +
				"Drop the flag or the option that selected another tree cache for this model."}
	}
	return nil
}
