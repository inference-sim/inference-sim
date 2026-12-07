// Original to blis-sglang.

// Package vendorfacts reads, for tests, the facts of a checkpoint that SGLang derives from its own
// config.json and that the oracle's recording predates. Each fact is SGLang's predicate applied to the
// vendor configuration in the catalog, never to the catalog graph, so a test that compares it with the
// lowering's reading of the graph checks the deriver and the lowering together.
package vendorfacts

import (
	"encoding/json"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
)

// KimiInt4 is is_kimi_k2_k25_thinking_int4 of _deepseek_moe_quant_resolution
// (arg_groups/overrides.py:959-965@c4af57ff) on the catalog model's config.json: quant_method
// compressed-tensors and group_0 weights of 4 bits, group_size 32, strategy group, type int. The
// quantization_config is the top-level one or, for a multimodal class, its text_config's, which
// KimiK25Config propagates (configs/kimi_k25.py:158-159). A model with no config.json in catalogDir is false.
func KimiInt4(catalogDir, model string) (bool, error) {
	b, err := os.ReadFile(filepath.Join(catalogDir, model, "config.json"))
	if errors.Is(err, fs.ErrNotExist) {
		return false, nil
	}
	if err != nil {
		return false, err
	}
	type weights struct {
		NumBits   int    `json:"num_bits"`
		GroupSize int    `json:"group_size"`
		Strategy  string `json:"strategy"`
		Type      string `json:"type"`
	}
	type quant struct {
		QuantMethod  string `json:"quant_method"`
		ConfigGroups map[string]struct {
			Weights *weights `json:"weights"`
		} `json:"config_groups"`
	}
	var c struct {
		Quant      *quant `json:"quantization_config"`
		TextConfig struct {
			Quant *quant `json:"quantization_config"`
		} `json:"text_config"`
	}
	if err := json.Unmarshal(b, &c); err != nil {
		return false, err
	}
	q := c.Quant
	if q == nil {
		q = c.TextConfig.Quant
	}
	if q == nil || q.QuantMethod != "compressed-tensors" {
		return false, nil
	}
	w := q.ConfigGroups["group_0"].Weights
	return w != nil && w.NumBits == 4 && w.GroupSize == 32 && w.Strategy == "group" && w.Type == "int", nil
}
