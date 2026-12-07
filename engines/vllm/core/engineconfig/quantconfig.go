// Original to blis-vllm.

package engineconfig

import (
	"fmt"

	"gopkg.in/yaml.v3"
)

// QuantizationConfig is vLLM's --quantization-config, QuantizationConfigArgs
// (vllm/config/quantization.py:198-215@3b3ffc97): the per-layer-kind specs that quantization
// "online" reads (resolve_quantization_config, :333-338). Only linear and moe are taken; ignore and
// targets are refused when stated, as they are not modelled.
type QuantizationConfig struct {
	Linear *QuantSpec `yaml:"linear,omitempty"`
	MoE    *QuantSpec `yaml:"moe,omitempty"`
}

// QuantSpec is a QuantSpec (vllm/config/quantization.py:113-135@3b3ffc97): a weight key and an
// optional activation key. vLLM takes a bare string as the weight key alone (the shorthand form,
// docs/features/quantization/online.md), so {"moe": "mxfp8"} is {"moe": {"weight": "mxfp8"}}.
type QuantSpec struct {
	Weight     string  `yaml:"weight,omitempty"`
	Activation *string `yaml:"activation,omitempty"`
}

// UnmarshalYAML takes the bare-string form as the weight key.
func (q *QuantSpec) UnmarshalYAML(n *yaml.Node) error {
	if n.Kind == yaml.ScalarNode {
		q.Weight = n.Value
		return nil
	}
	type plain QuantSpec
	var p plain
	dec := n.Decode
	if err := dec(&p); err != nil {
		return err
	}
	*q = QuantSpec(p)
	return nil
}

// OnlineMoEWeight is the weight key quantization "online" quantizes the routed experts to, and
// whether the linear layers stay as stored; "" when the block does not quantize experts online.
// A key outside the ones modelled is an error naming it.
func (e Engine) OnlineMoEWeight() (string, error) {
	if e.Quantization != "online" {
		if e.QuantizationConfig != nil {
			return "", fmt.Errorf("quantization_config is read only with quantization \"online\" here; " +
				"vLLM merges it into a shorthand's config, which is not modelled (vllm/config/quantization.py:333-360@3b3ffc97)")
		}
		return "", nil
	}
	qc := e.QuantizationConfig
	if qc == nil || (qc.MoE == nil && qc.Linear == nil) {
		// Without a config the value is the checkpoint's to resolve: vLLM serves a quantized
		// checkpoint with its own method (core/quantization), and the lowering refuses an online
		// value it cannot price.
		return "", nil
	}
	if qc.Linear != nil {
		return "", fmt.Errorf("quantization_config.linear is not modelled for online quantization; only " +
			"moe: mxfp8 is (inference-sim/inference-sim#2889)")
	}
	if qc.MoE.Weight != "mxfp8" || qc.MoE.Activation != nil {
		return "", fmt.Errorf("quantization_config.moe %+v is not modelled for online quantization; only "+
			"mxfp8 is (inference-sim/inference-sim#2889)", *qc.MoE)
	}
	return "mxfp8", nil
}
