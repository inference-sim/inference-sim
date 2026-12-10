// Original to blis-vllm.

package lowering

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/core/vllmsettings"
	"github.com/inference-sim/inference-sim/engines/vllm/internal/testgz"
	"github.com/inference-sim/inference-sim/engines/vllm/internal/upstream"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
)

// beam_fusions.json is vLLM 3b3ffc97's own decisions for Beam, printed by oracle/beamfusion/oracle.py,
// which runs BeamDecoderLayer's __init__ and forward, the workspace, the boundary functions,
// BeamAttention.forward and compute_logits on a CPU with only the device facts, the process group and
// the kernels replaced.
type beamOracle struct {
	Commit string `json:"commit"`
	Tokens []int  `json:"tokens"`
	Cases  []struct {
		Case struct {
			Cap       int    `json:"cap"`
			TP        int    `json:"tp"`
			DP        int    `json:"dp"`
			PCP       int    `json:"pcp"`
			EP        bool   `json:"ep"`
			Multicast bool   `json:"multicast"`
			Experts   string `json:"experts"`
			DType     string `json:"dtype"`
			Hidden    int    `json:"hidden"`
			MaxTokens int    `json:"max_tokens"`
		} `json:"case"`
		Workspace       bool `json:"workspace"`
		OneShotMax      int  `json:"oneshot_max_tokens"`
		SmallBatchMax   int  `json:"small_batch_max_tokens"`
		SeparateNormMin int  `json:"separate_norm_min_tokens"`
		Kinds           map[string]struct {
			Steps map[string]struct {
				Attn     []string `json:"attn"`
				MLP      []string `json:"mlp"`
				Finalize *string  `json:"finalize"`
			} `json:"steps"`
		} `json:"kinds"`
	} `json:"cases"`
	KVInsert []struct {
		Backend      string   `json:"backend"`
		KV           string   `json:"kv_cache_dtype"`
		DCP          int      `json:"dcp"`
		TP           int      `json:"tp"`
		Merged       bool     `json:"merged_qkv_gate"`
		Projections  []string `json:"projections"`
		WrittenByQK  bool     `json:"kv_written_by_qk_norm_rope"`
		AttentionKVs bool     `json:"attention_given_kv"`
	} `json:"kv_insert"`
	Softcap []struct {
		Model    string   `json:"model"`
		Cap      *float64 `json:"final_logit_softcapping"`
		Rows     int      `json:"rows"`
		Vocab    int      `json:"vocab"`
		Launches []struct {
			Grid    []int  `json:"grid"`
			InPlace bool   `json:"in_place"`
			Width   int    `json:"width"`
			DType   string `json:"dtype"`
		} `json:"launches"`
	} `json:"softcap"`
}

func readBeamOracle(t *testing.T) beamOracle {
	t.Helper()
	b, err := testgz.ReadFile("testdata/beam_fusions.json")
	if err != nil {
		t.Fatal(err)
	}
	var o beamOracle
	if err := json.Unmarshal(b, &o); err != nil {
		t.Fatal(err)
	}
	if o.Commit != upstream.OracleCommit {
		t.Fatalf("beam_fusions.json was recorded at %s, the port models %s", o.Commit, upstream.OracleCommit)
	}
	if len(o.Cases) == 0 || len(o.Tokens) == 0 || len(o.KVInsert) == 0 || len(o.Softcap) == 0 {
		t.Fatal("beam_fusions.json has no cases")
	}
	return o
}

// beam's routed experts, as the catalog graph states them.
const beamTopK, beamExperts = 8, 256

// beamMismatches is how many of the oracle's answers resolve disagrees with: the workspace and its
// bounds, and each layer kind's boundary calls at each step size.
func beamMismatches(t *testing.T, o beamOracle, resolve func(beamLayout) beamBoundaries, report bool) int {
	t.Helper()
	bad := 0
	fail := func(format string, args ...any) {
		bad++
		if report {
			t.Errorf(format, args...)
		}
	}
	for _, c := range o.Cases {
		in := c.Case
		experts := in.Experts
		if experts == "other" {
			experts = ""
		}
		l := beamLayout{CapabilityMajor: in.Cap, TP: in.TP, DP: in.DP, PCP: in.PCP, ExpertParallel: in.EP,
			BF16: in.DType == "bfloat16", Hidden: in.Hidden, MaxTokens: in.MaxTokens, Multicast: in.Multicast,
			Experts: experts, TopK: beamTopK, NumExperts: beamExperts}
		b := resolve(l)
		if b.ws.Built != c.Workspace {
			fail("%+v: workspace built %v, vLLM %v", in, b.ws.Built, c.Workspace)
			continue
		}
		if c.Workspace && (b.ws.OneShotMax != c.OneShotMax || b.ws.SmallBatchMax != c.SmallBatchMax ||
			b.ws.SeparateNormMin != c.SeparateNormMin) {
			fail("%+v: bounds %d/%d/%d, vLLM %d/%d/%d", in, b.ws.OneShotMax, b.ws.SmallBatchMax, b.ws.SeparateNormMin,
				c.OneShotMax, c.SmallBatchMax, c.SeparateNormMin)
		}
		for kind, k := range c.Kinds {
			for n, want := range k.Steps {
				tokens, err := strconv.Atoi(n)
				if err != nil {
					t.Fatal(err)
				}
				got := b.step(kind == "moe", tokens)
				fin := ""
				if want.Finalize != nil {
					fin = *want.Finalize
				}
				if !slices.Equal(got.Attn, want.Attn) || !slices.Equal(got.MLP, want.MLP) || got.Finalize != fin {
					fail("%+v, %s layer, %d tokens: %+v, vLLM attn %v mlp %v finalize %q", in, kind, tokens, got,
						want.Attn, want.MLP, fin)
				}
			}
		}
	}
	return bad
}

func TestBeamBoundariesMatchTheRelease(t *testing.T) {
	o := readBeamOracle(t)
	beamMismatches(t, o, beamBoundariesFor, true)
}

// Each mutant changes one decision of the port; the oracle comparison must catch every one, so the
// table above constrains each rule it is meant to (a mutation check of TestBeamBoundariesMatchTheRelease).
func TestBeamOracleCatchesEachMutant(t *testing.T) {
	o := readBeamOracle(t)
	mutants := map[string]func(beamLayout) beamBoundaries{
		"multicast ignored": func(l beamLayout) beamBoundaries { l.Multicast = true; return beamBoundariesFor(l) },
		"tp16 allowed": func(l beamLayout) beamBoundaries {
			if l.TP == 16 {
				l.TP = 8
			}
			return beamBoundariesFor(l)
		},
		"capability 12 allowed": func(l beamLayout) beamBoundaries {
			if l.CapabilityMajor == 12 {
				l.CapabilityMajor = 10
			}
			return beamBoundariesFor(l)
		},
		"float16 allowed": func(l beamLayout) beamBoundaries { l.BF16 = true; return beamBoundariesFor(l) },
		"any hidden size": func(l beamLayout) beamBoundaries { l.Hidden = 5120; return beamBoundariesFor(l) },
		"separate norm one late": func(l beamLayout) beamBoundaries {
			b := beamBoundariesFor(l)
			b.ws.SeparateNormMin++
			return b
		},
		"one-shot bound one high": func(l beamLayout) beamBoundaries {
			b := beamBoundariesFor(l)
			b.ws.OneShotMax++
			return b
		},
		"small-batch bound one low": func(l beamLayout) beamBoundaries {
			b := beamBoundariesFor(l)
			b.ws.SmallBatchMax--
			return b
		},
		"MoE boundary fused under all-to-all": func(l beamLayout) beamBoundaries {
			b := beamBoundariesFor(l)
			b.MoEFused = b.ws.Built
			return b
		},
		"finalize deferred under expert parallelism": func(l beamLayout) beamBoundaries {
			ep := l.ExpertParallel
			l.ExpertParallel = false
			b := beamBoundariesFor(l)
			if ep {
				l.ExpertParallel = true
				b.MoEFused = beamBoundariesFor(l).MoEFused
			}
			return b
		},
		"finalize deferred for other experts": func(l beamLayout) beamBoundaries {
			l.Experts = beamTRTLLMNVFP4Monolithic
			return beamBoundariesFor(l)
		},
		"finalize never deferred": func(l beamLayout) beamBoundaries {
			b := beamBoundariesFor(l)
			b.DeferMax = 0
			return b
		},
	}
	for name, m := range mutants {
		if beamMismatches(t, o, m, false) == 0 {
			t.Errorf("mutant %q agrees with every case of the oracle", name)
		}
	}
}

// The KV insert and the gate projection: for each backend name, cache dtype, decode-context width and
// tensor-parallel width the oracle ran BeamAttention.forward at, the port says what vLLM did.
func TestBeamKVInsertAndGateProjectionMatchTheRelease(t *testing.T) {
	o := readBeamOracle(t)
	const kvHeads = 8 // the Beam target's num_key_value_heads (config.json)
	for _, r := range o.KVInsert {
		fused := beamKVInsertFused(r.Backend, r.KV, r.DCP)
		if fused != (r.WrittenByQK && !r.AttentionKVs) || r.WrittenByQK == r.AttentionKVs {
			t.Errorf("%+v: KV insert fused %v", r, fused)
		}
		merged := beamMergedQKVGate(kvHeads, r.TP)
		want := 2
		if merged {
			want = 1
		}
		if merged != r.Merged || len(r.Projections) != want {
			t.Errorf("%+v: merged %v", r, merged)
		}
	}
}

// The softcap is one launch per sampling step, over every gathered row, in place: one load and one
// store of each element at the logits' width.
func TestBeamSoftcapMatchesTheRelease(t *testing.T) {
	o := readBeamOracle(t)
	for _, r := range o.Softcap {
		if r.Cap == nil {
			t.Errorf("%s states no softcap, which the lowering applies to every Beam checkpoint", r.Model)
			continue
		}
		if len(r.Launches) != beamSoftcapLaunches {
			t.Fatalf("%s: %d launches, the port states %d", r.Model, len(r.Launches), beamSoftcapLaunches)
		}
		l := r.Launches[0]
		if !l.InPlace || l.Grid[0] != r.Rows || l.Width != r.Vocab || l.DType != "bfloat16" || beamSoftcapPasses != 2 {
			t.Errorf("%s: %+v", r.Model, l)
		}
	}
}

// Every Beam target checkpoint the catalog holds states final_logit_softcapping, which the lowering
// applies by architecture because the graph does not carry it.
func TestBeamCheckpointsStateTheSoftcap(t *testing.T) {
	dirs, err := filepath.Glob("../../../../substrate/catalog/models/beam-*")
	if err != nil || len(dirs) == 0 {
		t.Fatalf("no Beam catalog entries (%v)", err)
	}
	for _, d := range dirs {
		g, err := data.Model(filepath.Base(d))
		if err != nil {
			t.Fatal(err)
		}
		if !isBeam(g) {
			continue // the drafter
		}
		raw, err := os.ReadFile(filepath.Join(d, "config.json"))
		if err != nil {
			t.Fatal(err)
		}
		var c struct {
			Softcap *float64 `json:"final_logit_softcapping"`
		}
		if err := json.Unmarshal(raw, &c); err != nil || c.Softcap == nil {
			t.Errorf("%s: final_logit_softcapping is not stated (%v)", d, err)
		}
	}
}

// The per-layer launch changes on GB200's NVFP4 TP4 layout, had the catalog stated multicast: the dense
// layer's two boundaries each fuse (-2); an MoE layer's also hands its finalize to the boundary (-3);
// at the separate-norm bound the attention boundary splits again while the finalize boundary does not.
// Under expert parallelism the finalize stays in the experts (SIM-9 pairs on each bound).
func TestBeamBoundaryLaunchChanges(t *testing.T) {
	tp4 := beamLayout{CapabilityMajor: 10, TP: 4, DP: 1, PCP: 1, BF16: true, Hidden: 5120, MaxTokens: 8192,
		Multicast: true, Experts: beamTRTLLMNVFP4Modular, TopK: beamTopK, NumExperts: beamExperts}
	b := beamBoundariesFor(tp4)
	if !b.ws.Built || b.ws.SeparateNormMin != 4096 || b.DeferMax != 8192 {
		t.Fatalf("%+v", b)
	}
	for _, c := range []struct {
		moe          bool
		tokens, want int
	}{{false, 1, -2}, {true, 1, -3}, {false, 4095, -2}, {true, 4095, -3}, {false, 4096, 0}, {true, 4096, -2}} {
		if got := b.layerChange(c.moe, c.tokens); got != c.want {
			t.Errorf("moe %v at %d tokens: %d, want %d", c.moe, c.tokens, got, c.want)
		}
	}
	tep := tp4
	tep.ExpertParallel = true
	if got := beamBoundariesFor(tep).layerChange(true, 1); got != -2 {
		t.Errorf("TEP4 MoE layer: %d, want -2 (no deferred finalize)", got)
	}
	for _, c := range []struct {
		name string
		mut  func(*beamLayout)
	}{
		{"no multicast", func(l *beamLayout) { l.Multicast = false }},
		{"tp16", func(l *beamLayout) { l.TP = 16 }},
		{"capability 12", func(l *beamLayout) { l.CapabilityMajor = 12 }},
		{"hidden 9216", func(l *beamLayout) { l.Hidden = 9216 }},
	} {
		l := tp4
		c.mut(&l)
		if got := beamBoundariesFor(l); got.ws.Built || got.layerChange(true, 1) != 0 || got.layerChange(false, 1) != 0 {
			t.Errorf("%s: %+v changes launches", c.name, got)
		}
	}
	l := tp4
	l.Hidden = 8192
	if !beamBoundariesFor(l).ws.Built {
		t.Error("hidden 8192 is inside the kernel's range")
	}
	l = tp4
	l.TP = 8
	if !beamBoundariesFor(l).ws.Built {
		t.Error("tp8 is inside the kernel's group sizes")
	}
}

// The lowering of Beam on GB200: the softcap is in the sampling plan; the fused boundaries are not
// resolved (the catalog states no multicast) and say so; a bfloat16 KV cache on the selected backend
// drops each layer's cache-write launch, an fp8 one does not; at TP16 the gate projection launches
// apart.
func TestBeamLoweringOnGB200(t *testing.T) {
	nvfp4 := where{"beam-1.0-501b-a23b-nvfp4", "gb200-nvl72", "tp: 4, pp: 1, dp: 1"}
	l := lowered(t, nvfp4, vllmsettings.Settings{CacheDType: "fp8"})
	if l.Plan.Sampling.ProcessorLaunches != 1 || l.Plan.Sampling.ProcessorBytesPerElement != 4 {
		t.Errorf("sampling %+v, want the softcap's launch and 4 bytes an element", l.Plan.Sampling)
	}
	if v, ok := noted(l, "beam_allreduce_norm_fusion"); !ok || v != "not resolved" {
		t.Errorf("beam_allreduce_norm_fusion noted %q (%v)", v, ok)
	}
	if len(l.Plan.Launches) != 0 {
		t.Errorf("fp8 KV, merged gate, no workspace: launches %+v, want none", l.Plan.Launches)
	}
	bf16 := lowered(t, nvfp4, vllmsettings.Settings{CacheDType: "auto"})
	if got := bf16.Plan.Launches; len(got) != 1 || got[0].PerLayer != -1 || got[0].FromTokens != 1 {
		t.Errorf("bf16 KV: launches %+v, want -1 a layer at every step", got)
	}
	wide := lowered(t, where{"beam-1.0-501b-a23b", "gb200-nvl72", "tp: 16, pp: 1, dp: 1"}, vllmsettings.Settings{CacheDType: "fp8"})
	if got := wide.Plan.Launches; len(got) != 1 || got[0].PerLayer != 1 {
		t.Errorf("tp16: launches %+v, want +1 a layer (the gate projection)", got)
	}
	if _, ok := noted(wide, "beam_qkv_gate_projection"); !ok {
		t.Error("tp16: the separate gate projection is not noted")
	}
	plain := lowered(t, where{"qwen3-30b-a3b", "h200", "tp: 4, pp: 1, dp: 1"}, vllmsettings.Settings{})
	if len(plain.Plan.Launches) != 0 || plain.Plan.Sampling != (plan.SamplingPlan{}) {
		t.Errorf("a model that is not Beam: %+v %+v", plain.Plan.Launches, plain.Plan.Sampling)
	}
}
