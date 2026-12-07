package v0_35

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
	if err := json.Unmarshal(raw, &o); err != nil || o.Commit != "3b3ffc977c2acdaebfd3b02ac61ad88584266408" || len(o.Refusals) == 0 {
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
			// vLLM 3b3ffc97 refuses no nvfp4 latent cache under DCP (b26e084013); the pack has no rule.
			if c.Refused != nil {
				t.Errorf("%+v: vLLM refuses it, and the pack has no dcp-nvfp4-latent-cache rule", c)
			}
			continue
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

// X18: each DCP refusal of the pack names a known-bad input it must fire on, and the nearest good
// inputs it must stay silent on. The modelled commit's scheduler oracle (oracle/scenarios/dcp) runs
// a DCP width over full-attention and latent-attention groups only, so a sliding-window or
// circular-buffer group, and speculation, beside a width above 1 are refused by name until modelled.
func TestDecodeContextBesideUnvalidatedGroupsAndSpeculationIsRefused(t *testing.T) {
	withNode := func(mut func(n *model.Node)) *model.Graph {
		g := moe224Graph()
		mut(&g.LayerKinds[0].Nodes[0])
		return g
	}
	swa := withNode(func(n *model.Node) { n.AttentionKind = model.AttentionSWA })
	windowCache := withNode(func(n *model.Node) { n.Caches = []model.Cache{{Name: "w", Kind: model.CacheWindow, Window: 128}} })
	ring := withNode(func(n *model.Node) { n.Caches = []model.Cache{{Name: "r", Kind: model.CacheState, Entries: 8}} })
	pl := func(dcp int) deployment.Parallelism { return deployment.Parallelism{TP: 16, PP: 1, DP: 1, DCP: dcp} }
	spec := engineconfig.Engine{Speculative: &engineconfig.Speculative{Method: "mtp", NumSpecTokens: 1}}

	for name, g := range map[string]*model.Graph{"sliding-window attention": swa, "a window cache": windowCache, "a state ring": ring} {
		if p := run(t, dep(colocated(pl(2), engineconfig.Engine{})), g); !fired(p, "dcp-window-groups") {
			t.Errorf("%s beside dcp 2 was not refused:\n%s", name, p.Error())
		}
		if p := run(t, dep(colocated(pl(1), engineconfig.Engine{})), g); fired(p, "dcp-window-groups") {
			t.Errorf("%s with dcp 1 was refused:\n%s", name, p.Error())
		}
	}
	if p := run(t, dep(colocated(pl(2), engineconfig.Engine{})), moe224Graph()); fired(p, "dcp-window-groups") {
		t.Errorf("a full-attention model beside dcp 2 was refused by the window rule:\n%s", p.Error())
	}
	if p := run(t, dep(colocated(pl(2), spec)), moe224Graph()); !fired(p, "dcp-speculation") {
		t.Errorf("speculation beside dcp 2 was not refused:\n%s", p.Error())
	}
	if p := run(t, dep(colocated(pl(1), spec)), moe224Graph()); fired(p, "dcp-speculation") {
		t.Errorf("speculation with dcp 1 was refused by the DCP rule:\n%s", p.Error())
	}
	if p := run(t, dep(colocated(pl(2), engineconfig.Engine{})), moe224Graph()); fired(p, "dcp-speculation") {
		t.Errorf("dcp 2 with no speculation was refused by the speculation rule:\n%s", p.Error())
	}
}

// With a prefill-context width the GQA head rule reads dcp // pcp, and does not apply when dcp does
// not exceed pcp (ModelConfig.verify_with_parallel_config, vllm/config/model.py:1714-1786@3b3ffc97).
func TestTheGQAHeadRuleReadsThePrefillContextWidth(t *testing.T) {
	graph := func(q, kv int) *model.Graph {
		g := moe224Graph()
		g.LayerKinds[0].Nodes[0].NumQHeads, g.LayerKinds[0].Nodes[0].NumKVHeads = q, kv
		return g
	}
	for _, c := range []struct {
		tp, pcp, dcp, q, kv int
		refused             bool
	}{
		{8, 2, 2, 32, 8, false},  // dcp not above pcp: no rule
		{8, 2, 4, 32, 8, true},   // tp not above the KV heads
		{16, 2, 4, 32, 4, false}, // dcp // pcp 2 of 4 replicas, 8 queries a KV head
		{16, 2, 6, 32, 4, true},  // dcp not divisible by pcp
		{16, 2, 12, 32, 4, true}, // dcp // pcp 6 above 4 replicas
		{16, 2, 4, 12, 4, true},  // 3 queries a KV head do not divide by dcp // pcp 2
		{16, 1, 2, 12, 4, true},  // without pcp: 3 queries a KV head do not divide by dcp 2
	} {
		p := run(t, dep(colocated(deployment.Parallelism{TP: c.tp, PP: 1, DP: 1, PCP: c.pcp, DCP: c.dcp}, engineconfig.Engine{})), graph(c.q, c.kv))
		if got := fired(p, "dcp-gqa-heads"); got != c.refused {
			t.Errorf("%+v: dcp-gqa-heads fired %v, vLLM refuses %v", c, got, c.refused)
		}
	}
}
