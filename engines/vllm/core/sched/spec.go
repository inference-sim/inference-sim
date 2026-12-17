// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from vllm/config/speculative.py at vLLM v0.35.0+3b3ffc977c2a (3b3ffc977c2acdaebfd3b02ac61ad88584266408).
// Also vllm/config/vllm.py (num_lookahead_tokens, num_prefill_lookahead_tokens).

package sched

import "fmt"

// Spec is what speculative decoding changes in the scheduler and the KV cache manager. Its
// zero value is speculative decoding off.
type Spec struct {
	// NumTokens is num_speculative_tokens, K: the drafts each decode step verifies.
	NumTokens int
	// DraftSlots is max_num_new_slots_for_drafting: input-budget slots each scheduled request
	// takes beyond its scheduled tokens (vllm/config/speculative.py:2110-2119@3b3ffc97).
	DraftSlots int
	// Lookahead is num_lookahead_tokens: KV slots past the scheduled tokens the drafter
	// writes (vllm/config/vllm.py:717-731@3b3ffc97).
	Lookahead int
	// PrefillLookahead is num_prefill_lookahead_tokens: prefill tokens past the computed
	// range the drafter reads (vllm/config/vllm.py:733-748@3b3ffc97).
	PrefillLookahead int
	// HashLookahead is the speculator config's num_hash_lookahead_tokens
	// (vllm/v1/worker/gpu/spec_decode/speculator_config.py:158-164@3b3ffc97): the next tokens the
	// drafter's own KV at a position depends on, which prefix-cache block hashes must cover. It is
	// num_prefill_lookahead_tokens for eagle, eagle3 and mtp (draft_kv_depends_on_lookahead,
	// spec_decode/eagle/config.py:43-44@3b3ffc97) and 0 for the rest; dflash and dspark build that KV
	// from the target's hidden state alone. vLLM 3b3ffc97 has no EAGLE block drop (7fb48d1567).
	HashLookahead int
	// DraftQueryPass is a speculator config whose max_num_draft_seqs is not None: DFlash and
	// DSpark (vllm/v1/worker/gpu/spec_decode/dflash/config.py:113-116@3b3ffc97; None for the
	// rest, speculator_config.py:171-175@3b3ffc97). The drafter runs a pass of
	// num_lookahead_tokens query rows a request inside max_num_batched_tokens, which caps
	// max_num_active_seqs (VllmConfig._set_max_num_scheduled_tokens,
	// vllm/config/vllm.py:2565-2585@3b3ffc97).
	DraftQueryPass bool
}

// SpecOptions are the speculative-decoding settings a deployment states, and the drafter
// facts its checkpoint carries.
type SpecOptions struct {
	// Method is speculative_config.method: eagle, eagle3, mtp, dflash, dspark, draft_model,
	// ngram, ngram_gpu, suffix, ...
	Method string
	// NumTokens is num_speculative_tokens.
	NumTokens int
	// ParallelDrafting is parallel_drafting. It changes no number ResolveSpec derives: vLLM
	// refuses it true for a method whose speculator does not draft in parallel and otherwise
	// ignores it, since dflash and dspark always draft in parallel
	// (vllm/config/speculative.py:2026-2035@3b3ffc97; CheckParallelDrafting).
	ParallelDrafting bool
	// NextnPredictLayers is an MTP drafter's num_nextn_predict_layers; 0 means 1.
	NextnPredictLayers int
	// DraftModelType is the MTP drafter checkpoint's hf_config.model_type, "" when unknown.
	// use_multi_module_mtp is false for "minimax_m3_mtp" whatever its module count
	// (vllm/config/speculative.py:2132-2146@3b3ffc97), so that drafter reads one token ahead.
	DraftModelType string
	// SampleFromAnchor is a DFlash or DSpark drafter's sample_from_anchor. nil is the
	// method's default: false for DFlash (DFlashSpeculatorConfig.sample_from_anchor,
	// vllm/v1/worker/gpu/spec_decode/dflash/config.py:72-102@3b3ffc97) and true for DSpark
	// (dspark/config.py:200-205@3b3ffc97).
	SampleFromAnchor *bool
}

// ResolveSpec derives the scheduler's speculative-decoding numbers exactly as vLLM's
// SpeculativeConfig and VllmConfig properties do.
func ResolveSpec(o SpecOptions) Spec {
	if o.NumTokens <= 0 {
		return Spec{}
	}
	k := o.NumTokens
	// uses_target_hidden_states: EagleSpeculatorConfig and its subclasses (eagle3, mtp) and
	// DFlashSpeculatorConfig and its DSpark subclass
	// (vllm/v1/worker/gpu/spec_decode/eagle/config.py:40@3b3ffc97, dflash/config.py:19@3b3ffc97).
	useEagle := o.Method == "eagle" || o.Method == "eagle3" || o.Method == "mtp" ||
		o.Method == "dflash" || o.Method == "dspark"
	draftModel := o.Method == "draft_model" // StandaloneARSpeculatorConfig, standalone_ar/config.py:8-11@3b3ffc97
	s := Spec{NumTokens: k, DraftQueryPass: o.Method == "dflash" || o.Method == "dspark"}

	// max_num_new_slots_for_drafting (vllm/config/speculative.py:2110-2119@3b3ffc97): 0
	// (speculator_config.py:166-169@3b3ffc97) but for the autoregressive draft model's one
	// unsliced token (standalone_ar/config.py:24-27@3b3ffc97). parallel_drafting changes nothing
	// (vLLM commit 42379a4c24, vLLM PR 63205).
	if draftModel {
		s.DraftSlots = 1
	}

	// num_lookahead_tokens (vllm/config/vllm.py:717-731@3b3ffc97): K for the EAGLE family and
	// the draft model (eagle/config.py:64-66@3b3ffc97, standalone_ar/config.py:20-22@3b3ffc97); for
	// DFlash and DSpark num_query_tokens, K plus one bonus query unless the drafter samples
	// from the anchor (dflash/config.py:104-111@3b3ffc97; anchor-first DFlash is vLLM commit
	// e2052f5c7a, vLLM PR 68827).
	anchor := o.Method == "dspark"
	if o.SampleFromAnchor != nil {
		anchor = *o.SampleFromAnchor
	}
	switch {
	case (o.Method == "dflash" || o.Method == "dspark") && !anchor:
		s.Lookahead = k + 1
	case useEagle || draftModel:
		s.Lookahead = k
	}

	// num_prefill_lookahead_tokens (vllm/config/vllm.py:733-748@3b3ffc97): 1 for a drafter
	// that uses the target's hidden states (speculator_config.py:151-155@3b3ffc97).
	if useEagle {
		s.PrefillLookahead = 1
		// use_multi_module_mtp (vllm/config/speculative.py:2132-2146@3b3ffc97) selects
		// MultiModuleMTPSpeculatorConfig, whose prefill lookahead is K
		// (vllm/v1/worker/gpu/spec_decode/multi_module_mtp/config.py:15-20@3b3ffc97).
		if o.Method == "mtp" && min(max(o.NextnPredictLayers, 1), k) > 1 && o.DraftModelType != "minimax_m3_mtp" {
			s.PrefillLookahead = k
		}
		// num_hash_lookahead_tokens (speculator_config.py:158-164@3b3ffc97): EagleSpeculatorConfig
		// and its subclasses (eagle3, mtp, multi-module mtp) set draft_kv_depends_on_lookahead.
		if o.Method != "dflash" && o.Method != "dspark" {
			s.HashLookahead = s.PrefillLookahead
		}
	}
	return s
}

// parallelDraftingMethods are the methods whose speculator config sets parallel_drafting
// (DFlashSpeculatorConfig and its subclasses DSpark, DFlash2, DSpine, LiLiCorr and XPress, and
// DFlySpeculatorConfig; vllm/v1/worker/gpu/spec_decode/dflash/config.py:20@3b3ffc97,
// dfly/config.py:20@3b3ffc97; SpeculatorConfig.parallel_drafting is False,
// speculator_config.py:59@3b3ffc97).
var parallelDraftingMethods = map[string]bool{"dflash": true, "dflash2": true, "dspark": true, "dspine": true,
	"lilicorr": true, "xpress": true, "dfly": true}

// CheckParallelDrafting is SpeculativeConfig.__post_init__'s parallel_drafting check
// (vllm/config/speculative.py:2026-2029@3b3ffc97): parallel_drafting true is refused for a method
// whose speculator does not draft in parallel, such as draft_model or eagle3. False or unset is
// accepted (vLLM only warns that the field is deprecated).
func CheckParallelDrafting(o SpecOptions) error {
	if o.ParallelDrafting && !parallelDraftingMethods[o.Method] {
		return fmt.Errorf("parallel_drafting is not supported by method '%s'.", o.Method) //nolint:staticcheck // vLLM's message, verbatim (vllm/config/speculative.py:2029@3b3ffc97)
	}
	return nil
}
