// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2023-2024 SGLang Team
// Derived from python/sglang/srt/configs/model_config.py at SGLang v1.0.0+c4af57ff93f3 (c4af57ff93f301846fa1da4c31f8523c08c7510d).
// Derived from python/sglang/srt/layers/quantization/base_config.py at SGLang v1.0.0+c4af57ff93f3 (c4af57ff93f301846fa1da4c31f8523c08c7510d).

package config

import "strings"

// compatibleQuantization is compatible_quantization_methods of ModelConfig._verify_quantization
// (configs/model_config.py:2320-2333): a stated quantization kept over the checkpoint's method it
// lists.
var compatibleQuantization = map[string][]string{
	"modelopt_fp8":     {"modelopt"},
	"modelopt_fp4":     {"modelopt", "fp8"},
	"modelopt_mixed":   {"modelopt"},
	"nvfp4_online":     {"fp8", "modelopt_fp8"},
	"minimax_m3_nvfp4": {"mxfp8"},
	"petit_nvfp4":      {"modelopt"},
	"w8a8_int8":        {"compressed-tensors", "compressed_tensors"},
	"w8a8_fp8":         {"compressed-tensors", "compressed_tensors"},
	"auto-round-int8":  {"compressed-tensors", "compressed_tensors"},
}

// modelConfigQuantization is ModelConfig.quantization after _verify_quantization (configs/
// model_config.py:2334-2425) for a target model: the stated --quantization against the checkpoint's
// parsed method (ModelFacts.QuantMethod, or ModelQuantization for a checkpoint whose ModelOpt block
// is outside config.json). A ModelOpt checkpoint's method replaces any stated one but an online
// requantization (_modelopt_override_quantization_method, base_config.py:223-253; ModelOptMixedPrecision
// Config.override_quantization_method, modelopt_quant.py:832-838); a stated method that is neither the
// checkpoint's nor compatible with it is SGLang's ValueError. A checkpoint with no method keeps the stated
// one.
func (r *resolver) modelConfigQuantization() *string {
	var user *string
	if r.cfg.Quantization != nil {
		u := strings.ToLower(*r.cfg.Quantization)
		user = &u
	}
	ck := r.model.QuantMethod
	if ck == nil {
		ck = r.model.ModelQuantization
	}
	if ck == nil {
		return user
	}
	c := *ck
	requant := user != nil && (*user == "nvfp4_online" || *user == "quark_mxfp4")
	switch c {
	case "modelopt_fp8", "modelopt_fp4", "modelopt_mixed":
		if !requant {
			return &c
		}
	}
	switch {
	case user == nil || *user == c:
		return &c
	case contains2(compatibleQuantization[*user], c), *user == "quark_mxfp4":
		return user
	}
	panic(refusal{&UpstreamRefusal{Site: "sglang/srt/configs/model_config.py:_verify_quantization", Message: "Quantization method specified in the model config (" +
		c + ") does not match the quantization method specified in the `quantization` argument (" + *user + ")."}})
}

// ModelConfigQuantization is ModelConfig.quantization for a checkpoint's facts and a stated
// --quantization (nil when none), the value the resolution reads: the same rule modelConfigQuantization
// applies, exposed so a comparison with SGLang's own ModelConfig can state the argument it was built
// with. A stated method SGLang refuses against the checkpoint's is its error.
func ModelConfigQuantization(facts ModelFacts, stated *string) (q *string, err error) {
	defer func() {
		if p := recover(); p != nil {
			rf, ok := p.(refusal)
			if !ok {
				panic(p)
			}
			err = rf.err
		}
	}()
	r := &resolver{model: facts}
	r.cfg.Quantization = stated
	return r.modelConfigQuantization(), nil
}
