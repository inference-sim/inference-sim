// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from vllm/config/parallel.py at vLLM v0.35.0+3b3ffc977c2a (3b3ffc977c2acdaebfd3b02ac61ad88584266408):
// ParallelConfig.use_ubatching and num_ubatches (:850-856) and set_dcp_defaults (:817-830). Also
// vllm/v1/worker/ubatch_utils.py (check_ubatch_thresholds, :139-147) and
// vllm/model_executor/models/config.py (MistralLarge4ForCausalLM, :149-179, and
// GlmMoeDsaForCausalLM, :190-207).

package lower

import "fmt"

// DBO is the dual-batch-overlap settings of a pool.
type DBO struct {
	// Enable is enable_dbo, and UBatchSize ubatch_size.
	Enable     bool
	UBatchSize int
	// DecodeThreshold and PrefillThreshold are dbo_decode_token_threshold and
	// dbo_prefill_token_threshold, with vLLM's defaults (32 and 512) already applied by the caller.
	DecodeThreshold, PrefillThreshold int
}

// Ubatches is how many micro-batches a step is split into when it splits: num_ubatches when
// ubatching is on (enable_dbo, or ubatch_size above 1), else 1.
func (d DBO) Ubatches() int {
	if !d.Enable && d.UBatchSize <= 1 {
		return 1
	}
	if d.Enable {
		return 2
	}
	return d.UBatchSize
}

// Splits is check_ubatch_thresholds: a step splits when ubatching is on and its token count
// reaches the decode threshold for a uniform-decode batch, else the prefill threshold.
func (d DBO) Splits(tokens int, uniformDecode bool) bool {
	if !d.Enable && d.UBatchSize <= 1 {
		return false
	}
	if uniformDecode {
		return tokens >= d.DecodeThreshold
	}
	return tokens >= d.PrefillThreshold
}

// DCP is the decode-context-parallel communication settings a pool resolves to.
type DCP struct {
	// Backend is "ag_rs" or "a2a"; QReplicate is dcp_q_replicate.
	Backend    string
	QReplicate bool
}

// DCPModelPreference is what a model's verify_and_update_config hook passes to set_dcp_defaults,
// for a pool of prefill-context-parallel size pcp. The stock preference (ag_rs, no query
// replication) applies when the model sets none. GlmMoeDsaForCausalLM sets a2a with query
// replication (models/config.py:190-207@3b3ffc97); MistralLarge4ForCausalLM sets a2a when pcp is 1,
// as PCP with DCP supports only the all-gather and reduce-scatter (:149-161@3b3ffc97). A
// PixtralForConditionalGeneration whose text model is mistral_large_4 runs the Mistral Large 4
// hook too (:182-187@3b3ffc97); that is not modelled here, as the preference is by architecture.
func DCPModelPreference(architecture string, pcp int) DCP {
	switch {
	case architecture == "GlmMoeDsaForCausalLM":
		return DCP{Backend: "a2a", QReplicate: true}
	case architecture == "MistralLarge4ForCausalLM" && pcp == 1:
		return DCP{Backend: "a2a"}
	}
	return DCP{Backend: "ag_rs"}
}

// DCPResolve is set_dcp_defaults: a stated value is kept and an unstated one takes the model's
// preference. A stated backend outside the two names is refused (the Literal of parallel.py:40).
func DCPResolve(statedBackend string, statedQReplicate *bool, model DCP) (DCP, error) {
	out := model
	if statedBackend != "" {
		if statedBackend != "ag_rs" && statedBackend != "a2a" {
			return DCP{}, fmt.Errorf("lower: dcp_comm_backend %q is not ag_rs or a2a (vllm/config/parallel.py:40)", statedBackend)
		}
		out.Backend = statedBackend
	}
	if statedQReplicate != nil {
		out.QReplicate = *statedQReplicate
	}
	return out, nil
}
