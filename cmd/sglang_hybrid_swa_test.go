package cmd

import (
	"fmt"
	"path/filepath"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/engines/sglang/sglangengine"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
)

// A hybrid sliding-window model's KV budget is split as SGLang's HybridSWAPoolConfigurator splits it: the
// full pool is the budget over full_cell + swa_full_tokens_ratio (0.8) x swa_cell, not over the full layers'
// cell alone (model_executor/pool_configurator.py:928-946, 1051-1060@c4af57ff). The token counts are
// SGLang's own config_from_budget at the pin, with page size 1 on H200 and 64 on B200.
func TestSGLangHybridSWAPoolIsSGLangsSplit(t *testing.T) {
	for _, tc := range []struct {
		model, tp    string
		label        string
		scenario     string
		defaults     bool
		engine       string // replaces the engine block when set
		budget       int64
		cell, tokens int64
	}{
		// Laguna-S-2.1: 12 full and 36 window layers. Before the split BLIS held 16,736,549 tokens at tp 8.
		{model: "laguna-s-2.1", tp: "8", defaults: true, budget: 102829358954, cell: 20890, tokens: 4922514},
		{model: "laguna-s-2.1", tp: "4", defaults: true, budget: 74040725266, cell: 41780, tokens: 1772191},
		// SWARequestCapPoolConfigurator: max_running_requests with the radix cache disabled and chunked prefill
		// sizes the SWA pool from the request cap (57,473 tokens), so the cell is the full layers' alone; with the
		// radix cache on the ratio sizes it.
		{model: "laguna-s-2.1", tp: "8", label: "-request-cap", engine: rcEngine(true), budget: 103866303184, cell: 6144, tokens: 16732903},
		{model: "laguna-s-2.1", tp: "8", label: "-radix-cache", engine: rcEngine(false), budget: 103866303184, cell: 20890, tokens: 4972153},
		// GPT-OSS-120B: 18 full and 18 window layers, at the scenario's mem_fraction_static 0.85.
		{model: "gpt-oss-120b", tp: "8", budget: 116663075290, cell: 8295, tokens: 14065282},
		{model: "gpt-oss-120b", tp: "8", label: "-b200", scenario: "gpt-oss-120b-b200-sglang-tp8.yaml",
			budget: 151582375755, cell: 8295, tokens: 18275264},
		// EAGLE3 adds one full layer at the target's 256 B. The drafter itself stores 512 B.
		// The split uses (19 + 0.8 x 18) x 256 B, rounded up only for the reported cell
		// (model_executor/pool_configurator.py:857-889,912-946@c4af57ff).
		{model: "gpt-oss-120b", tp: "8", label: "-b200-eagle3", scenario: "gpt-oss-120b-b200-sglang-eagle3.yaml",
			budget: 151462383435, cell: 8551, tokens: 17714048},
	} {
		t.Run(tc.model+"-tp"+tc.tp+tc.label, func(t *testing.T) {
			name := tc.scenario
			if name == "" {
				name = "gpt-oss-120b-h200-sglang-tp8.yaml"
			}
			dir := sglangScenarioCopy(t, name, func(s string) string {
				s = strings.Replace(s, "model: gpt-oss-120b", "model: "+tc.model, 1)
				block := "    engine:\n      mem_fraction_static: 0.85\n      context_length: 32768\n"
				if tc.defaults {
					s = strings.Replace(s, block, "    engine: {}\n", 1)
				} else if tc.engine != "" {
					s = strings.Replace(s, block, tc.engine, 1)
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

// rcEngine is an engine block at max_running_requests 64 and chunked_prefill_size 8192, with the radix cache
// disabled or not.
func rcEngine(disableRadixCache bool) string {
	return fmt.Sprintf("    engine:\n      max_running_requests: 64\n      chunked_prefill_size: 8192\n      disable_radix_cache: %t\n", disableRadixCache)
}
