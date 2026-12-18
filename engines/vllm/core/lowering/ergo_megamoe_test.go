// Original to blis-vllm.

package lowering

import (
	"encoding/json"
	"fmt"
	"os"
	"reflect"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/core/engineconfig"
	"github.com/inference-sim/inference-sim/engines/vllm/core/vllmsettings"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
)

const (
	megaDEP2 = "tp: 4, pp: 1, dp: 2, enable_expert_parallel: true"
	megaTP4  = "tp: 4, pp: 1, dp: 1, enable_expert_parallel: true"
)

func megaBuild(s vllmsettings.Settings) vllmsettings.Settings {
	s.VLLMBuild = engineconfig.BuildMegaMoESP
	s.MoEBackend = "deep_gemm_mega_moe"
	return s
}

// Under build pr-71223, Ergo with --moe-backend deep_gemm_mega_moe builds ErgoMegaMoE
// (vllm/models/ergo/nvidia/model.py:99-102@42df5c5d) instead of the pin's refusal: MXFP4, MXFP8 and
// BF16 experts quantized online to MXFP8 run (mega_moe.py:77-83@42df5c5d); BF16 experts without the
// online config, a layout without expert parallelism, and SM90 (ReLU² is not an SM90 MXFP4 activation,
// MXFP8 is not an SM90 format, fused_moe/deep_gemm_mega_moe.py:238-247,419-427@42df5c5d) are refused
// with vLLM's messages. The pin's answers stay (TestErgoMoELowering).
func TestErgoMegaMoEUnderBuildPR71223(t *testing.T) {
	online := vllmsettings.Settings{Quantization: "online", QuantizationConfigMoE: "mxfp8"}
	for _, c := range []struct {
		name    string
		at      where
		s       vllmsettings.Settings
		refused string
	}{
		{"mxfp4 dep2", where{"ergo", "gb200-nvl72", megaDEP2}, megaBuild(vllmsettings.Settings{}), ""},
		{"mxfp4 tp4", where{"ergo", "gb200-nvl72", megaTP4}, megaBuild(vllmsettings.Settings{}), ""},
		{"mxfp8", where{"ergo-mxfp8", "gb200-nvl72", "tp: 4, pp: 1, dp: 4, enable_expert_parallel: true"}, megaBuild(vllmsettings.Settings{}), ""},
		{"bf16 online", where{"ergo-bf16", "gb200-nvl72", "tp: 4, pp: 1, dp: 4, enable_expert_parallel: true"}, megaBuild(online), ""},
		{"bf16 as stored", where{"ergo-bf16", "gb200-nvl72", "tp: 4, pp: 1, dp: 4, enable_expert_parallel: true"}, megaBuild(vllmsettings.Settings{}), "pass --quantization online"},
		{"no expert parallel", where{"ergo", "gb200-nvl72", "tp: 4, pp: 1, dp: 1"}, megaBuild(vllmsettings.Settings{}), "Ergo MegaMoE requires expert parallel"},
		{"sm90 mxfp4", where{"ergo", "h200", megaTP4}, megaBuild(vllmsettings.Settings{}), "not 'relu2'"},
		{"pin still refuses", where{"ergo", "gb200-nvl72", megaDEP2}, vllmsettings.Settings{MoEBackend: "deep_gemm_mega_moe"}, "oracle/mxfp4.py:454"},
	} {
		t.Run(c.name, func(t *testing.T) {
			l, err := tryLower(t, c.at, c.s)
			if c.refused != "" {
				if err == nil || !strings.Contains(err.Error(), c.refused) {
					t.Fatalf("err = %v, want a refusal with %q", err, c.refused)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if l.Plan.MoE.Routing != plan.RoutingSeparate {
				t.Errorf("routing %q, want separate (the gate and fused_topk_bias run before the MegaMoE launch)", l.Plan.MoE.Routing)
			}
		})
	}
}

// EPLB's omitted count must resolve before Ergo's physical-expert divisibility check:
// 256 experts over 12 ranks need 8 redundant experts. Explicit zero stays zero.
func TestErgoMegaMoEResolvesEPLBRedundantExperts(t *testing.T) {
	for _, c := range []struct {
		name    string
		count   *int
		want    int
		refused bool
	}{
		{"unstated", nil, 8, false},
		{"stated eight", new(8), 8, false},
		{"stated zero", new(0), 0, true},
	} {
		t.Run(c.name, func(t *testing.T) {
			s := megaBuild(vllmsettings.Settings{EPLB: &vllmsettings.EPLB{
				Enabled: true, NumRedundantExperts: c.count,
			}})
			l, err := tryLower(t, where{"ergo", "gb200-nvl72",
				"tp: 4, pp: 1, dp: 3, enable_expert_parallel: true"}, s)
			if c.refused {
				if err == nil || !strings.Contains(err.Error(), "256 experts do not divide evenly over 12 EP ranks") {
					t.Fatalf("err = %v, want explicit zero refused", err)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if got := l.Plan.MoE.RedundantExperts; got != c.want {
				t.Fatalf("redundant experts = %d, want %d", got, c.want)
			}
		})
	}
}

// use_sequence_parallel (vllm/models/ergo/nvidia/model.py:50-58@42df5c5d): MegaMoE with expert
// parallelism and TP > 1 token-shards the residual stream. Attention and the dense MLP all-gather
// their input and reduce-scatter their output (attention.py:58,111-112,137; moe.py:89,97-101@42df5c5d)
// instead of all-reducing it; ErgoMegaMoE fuses the replicated shared expert and reduces nothing
// itself (mega_moe.py:161-165@42df5c5d). The router, the experts, the shared expert and the norms
// after them run on the shard.
func TestErgoSequenceParallelResidualUnderBuildPR71223(t *testing.T) {
	g, err := data.Model("ergo")
	if err != nil {
		t.Fatal(err)
	}
	l := lowered(t, where{"ergo", "gb200-nvl72", megaDEP2}, megaBuild(vllmsettings.Settings{}))
	if !l.Plan.Collectives.SequenceParallelModel {
		t.Fatal("the plan does not state the model's own sequence parallelism")
	}
	if l.Plan.Collectives.SequenceParallelMoE {
		t.Error("ErgoMegaMoE routes the rank's shard itself; FusedMoE's sequence-parallel MoE is not built")
	}
	for _, r := range l.Plan.Collectives.Runs {
		if strings.HasPrefix(r.Section, "layer:") && r.Op == "AllReduce" && r.Runs {
			t.Errorf("%s AllReduce %q runs under the sequence-parallel residual", r.Section, r.Role)
		}
	}
	added := map[string][]plan.AddedCollective{}
	for _, c := range l.Plan.Collectives.Added {
		added[c.Section] = append(added[c.Section], c)
	}
	hidden2 := g.Global.HiddenSize * 2
	for _, lk := range g.LayerKinds {
		pairs := 2 // attention, and ErgoMLP on a dense layer
		if layerRunsRoutedExperts(lk.Nodes) {
			pairs = 1
		}
		var ag, rs int
		for _, c := range added[plan.LayerSection(lk.ID)] {
			if c.BytesPerToken != hidden2 {
				t.Errorf("%s %s moves %d B a token, want %d", lk.ID, c.Op, c.BytesPerToken, hidden2)
			}
			switch c.Op {
			case "AllGather":
				ag++
			case "ReduceScatter":
				rs++
			}
		}
		if ag != pairs || rs != pairs {
			t.Errorf("%s: %d all-gathers and %d reduce-scatters, want %d of each", lk.ID, ag, rs, pairs)
		}
	}
	for _, role := range []string{"router", "experts", "shared_up", "shared_down", "post_ffn_norm"} {
		found := false
		for _, r := range l.Plan.TokenShardedRoles {
			found = found || r == role
		}
		if !found {
			t.Errorf("role %q is not token-sharded", role)
		}
	}
	// TP 1 has nothing to shard (model.py:57@42df5c5d).
	if one := lowered(t, where{"ergo", "gb200-nvl72", "tp: 1, pp: 1, dp: 8, enable_expert_parallel: true"},
		megaBuild(vllmsettings.Settings{})); one.Plan.Collectives.SequenceParallelModel {
		t.Error("TP 1 is sequence-parallel")
	}
}

// VLLM_ENABLE_GEMM_RS is read for Ergo under build pr-71223 when the residual is sequence-parallel
// (model.py:159@42df5c5d); the fused wo + reduce-scatter is priced as the unfused GEMM and
// reduce-scatter, which the plan notes. At the pin, and under the build without MegaMoE, it changes
// nothing (TestGEMMRSChangesNothingForErgoAndIsRefusedWhereRead).
func TestErgoGEMMRSUnderBuildPR71223(t *testing.T) {
	at := where{"ergo", "gb200-nvl72", megaDEP2}
	with := lowered(t, at, megaBuild(vllmsettings.Settings{GEMMRS: "1"}))
	if !hasNote(with, "gemm_rs") {
		t.Error("the plan does not note how the fused GEMM + reduce-scatter is priced")
	}
	without := lowered(t, at, megaBuild(vllmsettings.Settings{}))
	if hasNote(without, "gemm_rs") {
		t.Error("the GEMM-RS note without VLLM_ENABLE_GEMM_RS")
	}
	if !reflect.DeepEqual(with.Plan, without.Plan) {
		t.Error("GEMM-RS changes the priced plan; it is priced as the unfused path")
	}
	noMega := vllmsettings.Settings{VLLMBuild: engineconfig.BuildMegaMoESP, GEMMRS: "1"}
	if l := lowered(t, at, noMega); hasNote(l, "gemm_rs") {
		t.Error("GEMM-RS noted without the sequence-parallel residual, where Ergo does not read it")
	}
}

func hasNote(l *plan.Lowered, name string) bool {
	for _, n := range l.Notes {
		if n.Name == name {
			return true
		}
	}
	return false
}

// ergoMegaMoETable is the build pr-71223 MegaMoE table oracle/ergomoe/oracle_pr71223.py records on CI
// (oracle-traces-vllm.yml with overlay 71223).
const ergoMegaMoETable = "../../oracle/ergomoe/ergomoe-pr71223.json"

// The lowering's answer under build pr-71223 is vLLM's own, case by case: where ErgoMegaMoE.__init__
// raises, the lowering refuses with its message; where it builds, the lowering accepts with separate
// routing and states the sequence-parallel residual exactly where use_sequence_parallel is true.
func TestErgoMegaMoEIsTheOraclesUnderBuildPR71223(t *testing.T) {
	raw, err := os.ReadFile(ergoMegaMoETable)
	if os.IsNotExist(err) {
		t.Skipf("%s is not recorded yet (dispatch oracle-traces-vllm.yml with overlay 71223)", ergoMegaMoETable)
	}
	if err != nil {
		t.Fatal(err)
	}
	var o struct {
		Provenance struct {
			Build string `json:"build"`
		} `json:"provenance"`
		Cases []struct {
			Checkpoint       string `json:"checkpoint"`
			Catalog          string `json:"catalog"`
			TP               int    `json:"tp"`
			DP               int    `json:"dp"`
			EP               bool   `json:"enable_expert_parallel"`
			Capability       string `json:"capability"`
			SequenceParallel *bool  `json:"sequence_parallel"`
			Raised           *struct {
				Message string `json:"message"`
			} `json:"raised"`
		} `json:"cases"`
	}
	if err := json.Unmarshal(raw, &o); err != nil {
		t.Fatal(err)
	}
	if o.Provenance.Build != engineconfig.BuildMegaMoESP || len(o.Cases) == 0 {
		t.Fatalf("%s: build %q with %d cases, want %s with some", ergoMegaMoETable, o.Provenance.Build, len(o.Cases), engineconfig.BuildMegaMoESP)
	}
	chips := map[string]string{"10.0": "gb200-nvl72", "9.0": "h200"}
	for _, c := range o.Cases {
		name := fmt.Sprintf("%s tp%d dp%d ep=%t sm%s", c.Checkpoint, c.TP, c.DP, c.EP, c.Capability)
		t.Run(name, func(t *testing.T) {
			chip, ok := chips[c.Capability]
			if !ok {
				t.Fatalf("no catalog chip for capability %s", c.Capability)
			}
			par := fmt.Sprintf("tp: %d, pp: 1, dp: %d", c.TP, c.DP)
			if c.EP {
				par += ", enable_expert_parallel: true"
			}
			s := vllmsettings.Settings{}
			if c.Checkpoint == "ergo-bf16+online-mxfp8" {
				s.Quantization, s.QuantizationConfigMoE = "online", "mxfp8"
			}
			l, err := tryLower(t, where{c.Catalog, chip, par}, megaBuild(s))
			if c.Raised != nil {
				if err == nil || !strings.Contains(err.Error(), c.Raised.Message) {
					t.Fatalf("vLLM raises %q; the lowering: %v", c.Raised.Message, err)
				}
				return
			}
			if err != nil {
				t.Fatalf("vLLM builds ErgoMegaMoE; the lowering refuses: %v", err)
			}
			if l.Plan.MoE.Routing != plan.RoutingSeparate {
				t.Errorf("routing %q, want separate", l.Plan.MoE.Routing)
			}
			if c.SequenceParallel == nil || l.Plan.Collectives.SequenceParallelModel != *c.SequenceParallel {
				t.Errorf("sequence-parallel residual %t, vLLM's use_sequence_parallel %v", l.Plan.Collectives.SequenceParallelModel, c.SequenceParallel)
			}
		})
	}
}

// ErgoMegaMoE moves its dispatch and combine inside its one DeepGEMM launch, over a symmetric buffer
// every EP rank maps, with no collective call (fused_moe/deep_gemm_mega_moe.py:1255-1284@42df5c5d), so
// the plan states the dispatch in-kernel for build pr-71223 with deep_gemm_mega_moe, on the dense
// dispatch auto resolves (allgather_reducescatter). The pin's Ergo MoE runs that dispatch as NCCL
// collectives, and its plan does not state it.
func TestErgoMegaMoEDispatchIsInKernelUnderBuildPR71223(t *testing.T) {
	for _, c := range []struct {
		name string
		at   where
		s    vllmsettings.Settings
		want bool
	}{
		{"megamoe dep2", where{"ergo", "gb200-nvl72", megaDEP2}, megaBuild(vllmsettings.Settings{}), true},
		{"megamoe tp4", where{"ergo", "gb200-nvl72", megaTP4}, megaBuild(vllmsettings.Settings{}), true},
		{"pin dep2", where{"ergo", "gb200-nvl72", megaDEP2}, vllmsettings.Settings{}, false},
	} {
		t.Run(c.name, func(t *testing.T) {
			l, err := tryLower(t, c.at, c.s)
			if err != nil {
				t.Fatal(err)
			}
			col := l.Plan.Collectives
			if !col.MoEDispatches || col.MoERoutedAll2All {
				t.Fatalf("dispatches %v, routed %v: want the dense dispatch", col.MoEDispatches, col.MoERoutedAll2All)
			}
			if col.MoEDispatchInKernel != c.want {
				t.Errorf("MoEDispatchInKernel = %v, want %v", col.MoEDispatchInKernel, c.want)
			}
		})
	}
}

// ErgoMegaMoE runs Ergo's BF16 shared expert inside its one launch (_fusable_shared_experts and
// forward, vllm/models/ergo/nvidia/mega_moe.py:107-127,164-167,264-276@42df5c5d), with or without the
// sequence-parallel residual, so the plan names the shared expert's GEMMs fused. The router is a
// launch of its own, and the pin's ErgoMoE fuses nothing.
func TestErgoMegaMoEFusesTheSharedExpertUnderBuildPR71223(t *testing.T) {
	want := []string{"shared_down", "shared_up"}
	for _, at := range []where{
		{"ergo", "gb200-nvl72", megaDEP2},
		{"ergo", "b300", "tp: 8, pp: 1, dp: 1, enable_expert_parallel: true"},
		{"ergo", "gb200-nvl72", "tp: 1, pp: 1, dp: 8, enable_expert_parallel: true"},
	} {
		if got := lowered(t, at, megaBuild(vllmsettings.Settings{})).Plan.FusedGEMMRoles; !reflect.DeepEqual(got, want) {
			t.Errorf("%s on %s: FusedGEMMRoles = %v, want %v", at.model, at.parallel, got, want)
		}
	}
	if got := lowered(t, where{"ergo", "gb200-nvl72", megaDEP2}, vllmsettings.Settings{}).Plan.FusedGEMMRoles; len(got) != 0 {
		t.Errorf("the pin's ErgoMoE: FusedGEMMRoles = %v, want none", got)
	}
}
