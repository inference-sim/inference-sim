package latencykernel

import (
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/enginefacts"
	"github.com/inference-sim/inference-sim/substrate/load"
)

// strideRules give every stated cache a pool group of its own, and the pool's block the widest
// page rounded up to the block-stride alignment the kernel passes: the block-outermost rule of
// _get_kv_cache_bytes_per_block (vllm/v1/core/kv_cache_planning.py:436-453@3b3ffc97).
type strideRules struct{ planRules }

func (strideRules) KVCacheGroups(in enginefacts.KVCacheGroupsInput) (enginefacts.KVCacheGrouping, error) {
	out := enginefacts.KVCacheGrouping{Packed: true}
	for _, l := range in.Layers {
		block := l.Cache.BlockSize
		if block < 1 {
			block = in.EngineBlockSize
		}
		g := enginefacts.KVCacheGroup{Layers: []string{l.Name}, BlockSize: block, PageBytes: l.Cache.BytesPerEntry * block}
		out.Groups = append(out.Groups, g)
		out.BytesPerBlock = max(out.BytesPerBlock, g.PageBytes)
	}
	if a := in.BlockStrideAlignment; a > 1 {
		out.BytesPerBlock = (out.BytesPerBlock + a - 1) / a * a
	}
	return out, nil
}

// The block-stride alignment the engine states (plan.CacheFormat.BlockStrideAlignment) reaches
// the engine's KV grouping, so the pool's block, and what a sequence holds, follow it. Before,
// the kernel passed none, and an alignment the plan stated changed no price.
func TestTheBlockStrideAlignmentTheEngineStatesMovesThePrice(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	open := func(align int) Inputs {
		body := fmt.Sprintf("kind: Scenario\nname: p\nmodel: deepseek-v4.1-flash\ncoefficients: %s\nengine: {kind: vllm}\n"+
			"cluster:\n  hardware: b200\n  fabric: ib-400g\n  nodes: 1\n  gpus_per_node: 8\n---\nkind: Deployment\nname: d\n"+
			"pools:\n  - role: colocated\n    nodes: 1\n    parallel: {tp: 8, pp: 1, dp: 1}\n",
			"[cost-model-primitives, cost-model-collectives, cost-model-host-overheads, cost-model-attention, cost-model-recurrent, cost-model-memory, cost-model-fabric, cost-model-offload-tiers]")
		dir := t.TempDir()
		if err := os.WriteFile(filepath.Join(dir, "s.yaml"), []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
		low := fixtureLowered()
		low.Plan.Cache.BlockStrideAlignment = align
		r := Repos{Scenarios: dir, Data: d, Release: testRelease,
			Rules: func(string) enginefacts.EngineRules { return strideRules{} }, DraftModel: noDrafter,
			Lower: func(in Inputs) (*plan.Lowered, error) {
				in.Lowered = &low
				return completeRuns(in).Lowered, nil
			}}
		in, err := OpenInputs("s.yaml", r, 0)
		if err != nil {
			t.Fatal(err)
		}
		return in
	}
	held := func(in Inputs) int64 {
		k, err := NewGrouped(in, strideRules{}.KVCacheGroups)
		if err != nil {
			t.Fatal(err)
		}
		return k.SequenceVariableBytes(1 << 14)
	}
	none, aligned := held(open(0)), held(open(1<<20+1))
	if none <= 0 {
		t.Fatalf("the fixture holds %d B for 16,384 tokens", none)
	}
	if aligned <= none {
		t.Errorf("a stated %d B alignment holds %d B for 16,384 tokens, no more than the %d B with none", 1<<20+1, aligned, none)
	}
}
