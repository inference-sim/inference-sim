package v0_33

import (
	"encoding/json"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"

	"github.com/inference-sim/inference-sim/engines/vllm/core/engineconfig"
	"github.com/inference-sim/inference-sim/engines/vllm/internal/testgz"
)

// The refusals a decode-context-parallel width meets at start-up are vLLM's: its own
// validate_nvfp4_kv_cache_with_mla and ModelConfig.verify_with_parallel_config, run unmodified by
// oracle/dcp/oracle.py at the commit the engine models, say which layouts start; the pack refuses
// the same layouts. The table is core/lowering/testdata/vllm_dcp.json (CI regenerates and compares it).
func TestDecodeContextRefusalsAreVLLMs(t *testing.T) {
	raw, err := testgz.ReadFile("../../lowering/testdata/vllm_dcp.json")
	if err != nil {
		t.Fatal(err)
	}
	var o struct {
		Commit   string `json:"commit"`
		Refusals []struct {
			Kind       string  `json:"kind"`
			DCP        int     `json:"dcp"`
			CacheDType string  `json:"cache_dtype"`
			Heads      int     `json:"heads"`
			KVHeads    int     `json:"kv_heads"`
			TP         int     `json:"tp"`
			Refused    *string `json:"refused"`
		} `json:"refusals"`
	}
	if err := json.Unmarshal(raw, &o); err != nil || o.Commit != "0fda86a35419c9c70dbfada224c838c10fbb62ad" || len(o.Refusals) == 0 {
		t.Fatalf("not the DCP oracle's table of refusals at the engine's commit: %q, %v", o.Commit, err)
	}
	graph := func(q, kv int) *model.Graph {
		g := moe224Graph()
		g.LayerKinds[0].Nodes[0].NumQHeads, g.LayerKinds[0].Nodes[0].NumKVHeads = q, kv
		return g
	}
	for _, c := range o.Refusals {
		var rule string
		var e engineconfig.Engine
		var g *model.Graph
		switch c.Kind {
		case "nvfp4":
			rule, e, g = "dcp-nvfp4-latent-cache", engineconfig.Engine{CacheDType: c.CacheDType}, moe224Graph()
		case "heads":
			rule, g = "dcp-gqa-heads", graph(c.Heads, c.KVHeads)
		default:
			t.Fatalf("unknown refusal kind %q", c.Kind)
		}
		tp := max(c.TP, 1)
		p := run(t, dep(colocated(deployment.Parallelism{TP: tp, PP: 1, DP: 1, DCP: c.DCP}, e)), g)
		if got := fired(p, rule); got != (c.Refused != nil) {
			t.Errorf("%+v: %s fired %v, vLLM refuses %v (%v)", c, rule, got, c.Refused != nil, c.Refused)
		}
	}
	mla := moe224Graph()
	mla.LayerKinds[0].Nodes[0].AttentionKind = model.AttentionMLA
	if p := run(t, dep(colocated(deployment.Parallelism{TP: 8, PP: 1, DP: 1, DCP: 8}, engineconfig.Engine{})), mla); fired(p, "dcp-gqa-heads") {
		t.Errorf("the GQA head rule fired on a latent-attention model:\n%s", p.Error())
	}
}
