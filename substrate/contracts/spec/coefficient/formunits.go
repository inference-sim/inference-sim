package coefficient

import (
	"regexp"
	"sync"

	"github.com/inference-sim/inference-sim/substrate/contracts/vocab"
)

// FormUnits is the unit each coefficient family must have: the unit the formula that reads it
// requires (design SUB-16). The cost model reads a coefficient by name and multiplies it by a
// size or a count, so an entry in another unit prices wrongly without any error; this table
// is what makes the mismatch a load-time refusal. A family is matched by the name's prefix up
// to a variant suffix (a data type, a hardware part, a rank count, a backend).
//
// The table is the one place the unit of a family is written. The registry validator and the
// cost model both read it, so they cannot disagree about what a formula needs.
var FormUnits = []FormUnit{
	{`^activation_buffer_count_`, vocab.UnitDimensionless, "a count of buffers, a multiplier on the activation size"},
	{`^activation_scratch_floor_bytes$`, vocab.UnitBytesPerRank, "bytes on one rank"},
	{`^attention_(decode|prefill)_floor(_|$)`, vocab.UnitMicrosecondsPerXfer, "the launch floor of one kernel call, in microseconds"},
	{`^attention_(decode|prefill)_launch_floor_`, vocab.UnitMicrosecondsPerXfer, "the launch floor of one kernel call, in microseconds"},
	{`^attention_(decode|prefill)_split_floor_`, vocab.UnitMicrosecondsPerXfer, "the launch floor of one kernel call, in microseconds"},
	{`^attention_(decode|prefill)_(throughput_|serial_)?rate(_|$)`, vocab.UnitBytesPerMicrosecond, "a byte rate; the form divides KV bytes by it"},
	{`^attention_(decode|prefill)_per_token_`, vocab.UnitMicrosecondsPerToken, "microseconds per token, times a token count"},
	{`^attention_prefill_per_request_`, vocab.UnitMicrosecondsPerRequest, "microseconds per request, times a request count"},
	{`^attention_prefill_work_scale(_trtllm_gen_kv_(bf16|fp8)|_sparse_mla_kv_fp8)?$`, vocab.UnitDimensionless, "a multiplier on the prefill work"},
	{`^collective_floor_`, vocab.UnitMicrosecondsPerXfer, "the floor of one collective call, in microseconds"},
	{`^collective_(peak|transition)_rate_`, vocab.UnitBytesPerMicrosecond, "a byte rate; the form divides message bytes by it"},
	{`^cudagraph_capture_bytes_per_(mixed|decode)_token_`, vocab.UnitBytesPerToken, "graph-pool bytes on one rank per token of a capture ceiling; the form multiplies it by a token count"},
	{`^cudagraph_capture_(floor_bytes_[a-z_]+|bytes_(none|full|piecewise|full_and_piecewise|full_decode_only))$`, vocab.UnitBytesPerRank, "graph-pool bytes on one rank"},
	{`^engine_workspace_bytes$`, vocab.UnitBytesPerRank, "bytes on one rank"},
	{`^nccl_communicator_bytes_`, vocab.UnitBytesPerRank, "bytes on one rank"},
	{`^nontorch_in_budget_bytes_`, vocab.UnitBytesPerRank, "non-torch bytes one rank grows inside the KV budget"},
	{`^fabric_bandwidth_efficiency$`, vocab.UnitDimensionless, "an efficiency, a fraction of the fabric's peak"},
	{`^gemm_eps_max_`, vocab.UnitDimensionless, "an efficiency asymptote, a fraction of the peak"},
	{`^gemm_(m|n|k)_half_`, vocab.UnitTokens, "the size at which half the asymptote is reached, in the dimension's elements"},
	{`^gemm_floor_`, vocab.UnitMicrosecondsPerXfer, "the per-layer floor of a grouped-experts kernel, in microseconds"},
	{`^gemm_hbm_eff_`, vocab.UnitDimensionless, "a grouped kernel's effective weight-stream rate, a fraction of the derated HBM bandwidth"},
	{`^hbm_derate$`, vocab.UnitDimensionless, "a fraction of the datasheet bandwidth"},
	{`^host_admission_per_request$`, vocab.UnitMicrosecondsPerRequest, "microseconds per request"},
	{`^host_admission_per_token(_|$)`, vocab.UnitMicrosecondsPerToken, "microseconds per prompt token"},
	{`^host_completion$`, vocab.UnitMicrosecondsPerRequest, "microseconds per request"},
	{`^host_gather_rate_uva$`, vocab.UnitBytesPerMicrosecond, "a byte rate"},
	{`^host_launch_(eager_|blocking_)?per_kernel$`, vocab.UnitMicrosecondsPerXfer, "microseconds per kernel launch"},
	{`^host_launch_eager_per_layer$`, vocab.UnitMicrosecondsPerLayer, "microseconds per layer"},
	{`^host_link_bandwidth$`, vocab.UnitBytesPerMicrosecond, "a byte rate"},
	{`^host_output_token$`, vocab.UnitMicrosecondsPerToken, "microseconds per emitted token"},
	{`^engine_step_device_overhead$`, vocab.UnitMicrosecondsPerStep, "microseconds of device time per step"},
	{`^engine_step_factor$`, vocab.UnitDimensionless, "a multiplier on the time of every step, device and host"},
	{`^host_replay_graph_per_step$`, vocab.UnitMicrosecondsPerStep, "microseconds per replayed step"},
	{`^host_step_per_request$`, vocab.UnitMicrosecondsPerRequest, "microseconds per scheduled request"},
	{`^mhc_floor_`, vocab.UnitMicrosecondsPerXfer, "the floor of one kernel call, in microseconds"},
	{`^mhc_rate_`, vocab.UnitBytesPerMicrosecond, "a byte rate"},
	{`^moe_a2a_floor_`, vocab.UnitMicrosecondsPerXfer, "the floor of one all-to-all call, in microseconds"},
	{`^moe_a2a_rate_`, vocab.UnitBytesPerMicrosecond, "a byte rate"},
	{`^moe_routing_imbalance_median$`, vocab.UnitDimensionless, "a ratio of the busiest rank's load to the mean"},
	{`^offload_tier_[a-z0-9_]+_(read|write)_rate$`, vocab.UnitBytesPerMicrosecond, "a byte rate; TierTime divides the transfer's bytes by it"},
	{`^offload_tier_[a-z0-9_]+_base_latency$`, vocab.UnitMicrosecondsPerXfer, "the floor of one transfer, in microseconds"},
	{`^recurrent_(decode|prefill)_floor_`, vocab.UnitMicrosecondsPerXfer, "the floor of one scan call, in microseconds"},
	{`^recurrent_(decode|prefill)_rate_`, vocab.UnitTokens, "tokens per microsecond past the floor; the form divides a token count by it"},
	{`^recurrent_prefill_(scan|head)_rate_`, vocab.UnitTokens, "tokens (or value-head-tokens) per microsecond of the chunk scan or of the head-parallel kernels; the form divides by it"},
}

// FormUnit is one row of FormUnits: names matching Pattern must carry Unit.
type FormUnit struct {
	Pattern string
	Unit    vocab.Unit
	Why     string // what the formula does with the value
}

var formUnitRes = func() []*regexp.Regexp {
	out := make([]*regexp.Regexp, len(FormUnits))
	for i, f := range FormUnits {
		out[i] = regexp.MustCompile(f.Pattern)
	}
	return out
}()

// RequiredUnit returns the unit a formula requires of the coefficient name, and false when no
// family in FormUnits covers the name.
func RequiredUnit(name string) (FormUnit, bool) {
	// Every validation of every entry asks, and the families are a few dozen patterns tried in
	// order, so the answer for a name is kept: the table is fixed after init and the answer is a
	// function of the name alone.
	if v, ok := requiredUnitCache.Load(name); ok {
		r := v.(requiredUnitResult)
		return r.unit, r.found
	}
	r := requiredUnitResult{}
	for i, re := range formUnitRes {
		if re.MatchString(name) {
			r = requiredUnitResult{FormUnits[i], true}
			break
		}
	}
	requiredUnitCache.Store(name, r)
	return r.unit, r.found
}

type requiredUnitResult struct {
	unit  FormUnit
	found bool
}

// requiredUnitCache maps a coefficient name to RequiredUnit's answer for it.
var requiredUnitCache sync.Map
