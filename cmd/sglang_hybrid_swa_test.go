package cmd

import (
	"path/filepath"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/engines/sglang/sglangengine"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
)

// A hybrid sliding-window model's KV budget is split as SGLang's HybridSWAPoolConfigurator splits it: the
// full pool is the budget over full_cell + swa_full_tokens_ratio (0.8) x swa_cell, not over the full layers'
// cell alone (model_executor/pool_configurator.py:928-946, 1051-1060@c4af57ff). The token counts are
// SGLang's own config_from_budget at the pin, run on these budgets and shapes (page size 1).
func TestSGLangHybridSWAPoolIsSGLangsSplit(t *testing.T) {
	const name = "gpt-oss-120b-h200-sglang-tp8.yaml"
	for _, tc := range []struct {
		model, tp    string
		defaults     bool
		budget       int64
		cell, tokens int64
	}{
		// Laguna-S-2.1: 12 full and 36 window layers. Before the split BLIS held 16,736,549 tokens at tp 8.
		{model: "laguna-s-2.1", tp: "8", defaults: true, budget: 102829358954, cell: 20890, tokens: 4922514},
		{model: "laguna-s-2.1", tp: "4", defaults: true, budget: 74040725266, cell: 41780, tokens: 1772191},
		// GPT-OSS-120B: 18 full and 18 window layers, at the scenario's mem_fraction_static 0.85.
		{model: "gpt-oss-120b", tp: "8", budget: 116663075290, cell: 8295, tokens: 14065282},
	} {
		t.Run(tc.model+"-tp"+tc.tp, func(t *testing.T) {
			dir := sglangScenarioCopy(t, name, func(s string) string {
				s = strings.Replace(s, "model: gpt-oss-120b", "model: "+tc.model, 1)
				if tc.defaults {
					s = strings.Replace(s, "    engine:\n      mem_fraction_static: 0.85\n      context_length: 32768\n", "    engine: {}\n", 1)
				}
				s = strings.Replace(s, "gpus_per_node: 8", "gpus_per_node: "+tc.tp, 1)
				return strings.Replace(s, "tp: 8", "tp: "+tc.tp, 1)
			})
			_, data := sglangTestSpec(t, name)
			spec := engine.Spec{Kind: engineKindSGLang, UpstreamVersion: "1.0.0+c4af57ff93f3", Roots: contractRoots(filepath.Join(dir, name)), Seed: 1}
			pool, err := sglangHost{data: data}.Open(spec)
			if err != nil {
				t.Fatal(err)
			}
			m, err := sglangengine.MemoryOfPool(pool, spec)
			if err != nil {
				t.Fatal(err)
			}
			if m.AllocatableBytes != tc.budget || m.PerTokenBytes != tc.cell || m.TokensPerRank != tc.tokens {
				t.Errorf("budget %d B, cell %d B, %d tokens; want SGLang's %d B, %d B, %d tokens",
					m.AllocatableBytes, m.PerTokenBytes, m.TokensPerRank, tc.budget, tc.cell, tc.tokens)
			}
		})
	}
}
