package latencykernel

import (
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/enginefacts"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
	"github.com/inference-sim/inference-sim/substrate/load"
)

// EngramBatch, one staging region a step for DP-sharded Engram tables
// (vllm/models/deepseek_v41/common/engram.py:1583-1690@3b3ffc97), is built only when every
// Engram wkv takes an MXFP8 linear kernel (can_fuse_query_quant,
// vllm/models/deepseek_v41/common/ops/query_quant.py:148-171@3b3ffc97), so the kernel prices
// the per-layer prefetch breaks instead (captureBreaksOf). LAW, the premise of that: every
// DeepSeek-V4.1 catalog graph with an Engram host table is an fp8 checkpoint whose wkv states no other
// width, so no catalog deployment builds the batch. A catalog entry that breaks it fails here,
// and EngramBatch must then be priced.
func TestNoCatalogEngramCheckpointBuildsTheEngramBatch(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	seen := 0
	for _, name := range d.Models() {
		g, err := d.Model(name)
		if err != nil {
			t.Fatal(err)
		}
		// EngramBatch is DeepSeek-V4.1's (vllm/models/deepseek_v41); Qwen4Exp's tables run
		// their own path.
		if g.Global.Architecture != enginefacts.ArchDeepseekV41 {
			continue
		}
		engram := false
		g.EachNode(func(_ string, n model.Node) {
			if n.Op == model.OpGather && n.ResidencyControl == model.ResidencyEngramCPUOffload {
				engram = true
			}
		})
		if !engram {
			continue
		}
		seen++
		if g.Global.QuantMethod != "fp8" || g.Global.WeightDType != model.DTypeFP8 {
			t.Errorf("%s holds Engram tables and is %q at %s: EngramBatch may be built for it",
				name, g.Global.QuantMethod, g.Global.WeightDType)
		}
		g.EachNode(func(at string, n model.Node) {
			if n.Role == "engram_wkv" && n.WeightDType != "" && n.WeightDType != model.DTypeFP8 {
				t.Errorf("%s %s states %s: EngramBatch may be built for it", name, at, n.WeightDType)
			}
		})
	}
	if seen == 0 {
		t.Fatal("no catalog graph holds an Engram table; the law tests nothing")
	}
}
