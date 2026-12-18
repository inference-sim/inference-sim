package lowering

import (
	"bufio"
	"fmt"
	"os"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/enginefacts"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"

	vllmrules "github.com/inference-sim/inference-sim/engines/vllm/core/rulepack"
)

// The sharding the catalog graphs stated before the engines took it over (SUB-15): for every
// node of every graph that stated a tensor-parallel layout (tp) or a condition under which it
// exists (emit), one line of testdata/graph-sharding/pre-strip.tsv. The file is the oracle the
// engines' own rules are held to: it was written from the graphs once, before their markings were
// removed, and it is never regenerated from anything the engines compute.
//
//	model <TAB> section <TAB> op <TAB> role <TAB> k <TAB> tp <TAB> emit
//
// k counts the nodes of the same op and role in the section, from 0. A section is "embedding",
// "layer:<kind id>", "head", "speculator.embedding", "speculator.head", "speculator.sequential_head",
// or "encoder.<index>.<modality>.embedding", "encoder.<tower>.layer:<kind id>", "encoder.<tower>.projector".
const shardingOraclePath = "../../../../testdata/graph-sharding/pre-strip.tsv"

type shardingRow struct {
	model, section, op, role string
	k                        int
	tp, emit                 string
}

func (r shardingRow) String() string {
	return fmt.Sprintf("%s\t%s\t%s\t%s\t%d\t%s\t%s", r.model, r.section, r.op, r.role, r.k, r.tp, r.emit)
}

// readShardingOracle reads the recorded oracle.
func readShardingOracle(t *testing.T) []shardingRow {
	t.Helper()
	f, err := os.Open(shardingOraclePath)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = f.Close() }()
	var out []shardingRow
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		p := strings.Split(sc.Text(), "\t")
		if len(p) != 7 {
			t.Fatalf("a malformed oracle line %q", sc.Text())
		}
		var k int
		if _, err := fmt.Sscanf(p[4], "%d", &k); err != nil {
			t.Fatalf("a malformed oracle field %q: %v", p[4], err)
		}
		out = append(out, shardingRow{p[0], p[1], p[2], p[3], k, p[5], p[6]})
	}
	return out
}

// The engine's own rules say, of every node of every catalog graph, what the graphs stated before
// the move: the tensor-parallel layout of every node and the condition of every collective, "" for
// the nodes that stated none. The rule is the engine's; the oracle is what holds it to the move
// being byte-identical.
func TestTheEnginesShardingRulesAreWhatTheGraphsStated(t *testing.T) {
	want := map[string][2]string{}
	for _, r := range readShardingOracle(t) {
		want[fmt.Sprintf("%s\t%s\t%s\t%s\t%d", r.model, r.section, r.op, r.role, r.k)] = [2]string{r.tp, r.emit}
	}
	ents, err := os.ReadDir("../../../../substrate/catalog/models")
	if err != nil {
		t.Fatal(err)
	}
	checked, collectives := 0, 0
	for _, e := range ents {
		g, err := data.Model(e.Name())
		if err != nil {
			continue
		}
		s := shardingOf(vllmrules.Lookup(rulesVersion), g)
		section := func(name, class string, nodes []model.Node) {
			layerMoE := layerRunsRoutedExperts(nodes)
			seen := map[string]int{}
			for _, n := range nodes {
				k := string(n.Op) + "/" + n.Role
				key := fmt.Sprintf("%s\t%s\t%s\t%s\t%d", e.Name(), name, n.Op, n.Role, seen[k])
				seen[k]++
				exp := want[key]
				checked++
				if n.Op.Collective() {
					collectives++
					got, err := s.emitCondition(class, layerMoE, n)
					if err != nil {
						t.Errorf("%s: %v", key, err)
					} else if string(got) != exp[1] {
						t.Errorf("%s: the engine's condition is %q, the graph stated %q", key, got, exp[1])
					}
					continue
				}
				if got := s.tpLayout(n); string(got) != exp[0] {
					t.Errorf("%s: the engine's layout is %q, the graph stated %q", key, got, exp[0])
				}
			}
		}
		section("embedding", "embedding", g.Embedding)
		for _, lk := range g.LayerKinds {
			section("layer:"+lk.ID, "layer", lk.Nodes)
		}
		section("head", "head", g.Head)
		if sp := g.Speculator; sp != nil {
			section("speculator.embedding", "speculator.embedding", sp.Embedding)
			section("speculator.head", "speculator.head", sp.Head)
			section("speculator.sequential_head", "speculator.sequential_head", sp.SequentialHead)
		}
		if g.Encoder != nil {
			for ti, tw := range g.Encoder.Towers {
				tn := fmt.Sprintf("%d.%s", ti, tw.Modality)
				enc := func(name string, ns []model.EncoderNode) {
					seen := map[string]int{}
					for _, n := range ns {
						k := string(n.Op) + "/" + n.Role
						key := fmt.Sprintf("%s\t%s\t%s\t%s\t%d", e.Name(), name, n.Op, n.Role, seen[k])
						seen[k]++
						exp := want[key][0]
						checked++
						if tw.Parallel == model.EncoderReplicated {
							// The consumer reads an absent layout as replicated.
							if exp != "" && exp != string(plan.TPReplicated) {
								t.Errorf("%s: a replicated tower's node stated %q", key, exp)
							}
							continue
						}
						if got := s.encoderTPLayout(n); string(got) != exp {
							t.Errorf("%s: the engine's layout is %q, the graph stated %q", key, got, exp)
						}
					}
				}
				enc("encoder."+tn+".embedding", tw.Embedding)
				for _, lk := range tw.LayerKinds {
					enc("encoder."+tn+".layer:"+lk.ID, lk.Nodes)
				}
				enc("encoder."+tn+".projector", tw.Projector)
			}
		}
	}
	if checked < 5000 || collectives < 800 {
		t.Errorf("only %d nodes (%d collectives) were checked", checked, collectives)
	}
}

// The fused A-projection of a GLM DSA layer runs whole on every rank: vLLM builds it as
// DeepSeekV2FusedQkvAProjLinear, a MergedColumnParallelLinear with disable_tp=True
// (deepseek_v2.py:892-907@3b3ffc97, built at deepseek_v32/attention.py:259@3b3ffc97 and
// glm5next/common/attention.py:465-471@3b3ffc97). A node left at the default split charged a TP8 rank an eighth of its weight and
// work. The engine states it replicated for every GLM graph.
func TestGLMFusedAProjectionIsReplicated(t *testing.T) {
	for _, name := range []string{"glm-5", "glm-5.2", "glm-5.2-fp8", "glm-5.3", "glm-5.3-flash"} {
		g, err := data.Model(name)
		if err != nil {
			t.Fatal(err)
		}
		s := shardingOf(vllmrules.Lookup(rulesVersion), g)
		seen := 0
		for _, lk := range g.LayerKinds {
			for _, n := range lk.Nodes {
				if n.Role == "qkv_a_proj" {
					seen++
					if got := s.tpLayout(n); got != plan.TPReplicated {
						t.Errorf("%s layer kind %s: the engine divides qkv_a_proj as %q; vLLM runs it whole on every rank", name, lk.ID, got)
					}
				}
			}
		}
		if seen == 0 {
			t.Errorf("%s: no qkv_a_proj node found", name)
		}
	}
}

// A Qwen3.5 DeltaNet layer's packed in_proj_ba is a MergedColumnParallelLinear that maybe_disable_tp
// replicates where the quantization config is AutoAWQConfig, AutoGPTQConfig or INCConfig on CUDA
// (vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py:1278-1294@3b3ffc97),
// which the quant_method spellings awq, gptq, auto-round and inc build. Any other method (fp8,
// modelopt, compressed-tensors) or none splits it by columns, as the catalog's graphs stated for
// every Qwen3.5 entry. The deployment's stated method decides, in the plan's layouts.
func TestAQuantizedDeltaNetsInProjBAIsReplicatedWhereVLLMReplicatesIt(t *testing.T) {
	g, err := data.Model("qwen3.5-397b-a17b")
	if err != nil {
		t.Fatal(err)
	}
	// A method this kernel does not price is refused by name before any layout is stated; those
	// are checked at the rule itself, which is what decides once the method is priced.
	for q, want := range map[string]plan.TPLayout{"": plan.TPColumn, "fp8": plan.TPColumn, "modelopt": plan.TPColumn,
		"compressed-tensors": plan.TPColumn, "awq": plan.TPReplicated, "gptq": plan.TPReplicated,
		"auto-round": plan.TPReplicated, "inc": plan.TPReplicated} {
		s := shardingOf(vllmrules.Lookup(rulesVersion), g)
		s.quantization = q
		var got plan.TPLayout
		for _, lk := range g.LayerKinds {
			for _, n := range lk.Nodes {
				if n.Role == "recurrent_in_proj_ba" {
					got = s.tpLayout(n)
				}
			}
		}
		if got != want {
			t.Errorf("quantization %q: the rule gives in_proj_ba %q, want %q", q, got, want)
		}
	}
}

// The page the release's attention backends give each owned cache of the DeepSeek-V4 and V4.1 graphs
// is what the graphs stated before the engine took it over (testdata/graph-sharding/pre-strip-paging.tsv):
// every row of the recorded oracle, and no cache the oracle does not record.
func TestTheEnginesCachePagingIsWhatTheGraphsStated(t *testing.T) {
	f, err := os.Open("../../../../testdata/graph-sharding/pre-strip-paging.tsv")
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = f.Close() }()
	rules := vllmrules.Lookup(rulesVersion)
	recorded := map[string]bool{}
	rows := 0
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		p := strings.Split(sc.Text(), "\t")
		var family, block, align int
		if _, err := fmt.Sscanf(p[1], "%d", &family); err != nil {
			t.Fatalf("a malformed oracle field %q: %v", p[1], err)
		}
		if _, err := fmt.Sscanf(p[3], "%d", &block); err != nil {
			t.Fatalf("a malformed oracle field %q: %v", p[3], err)
		}
		if _, err := fmt.Sscanf(p[4], "%d", &align); err != nil {
			t.Fatalf("a malformed oracle field %q: %v", p[4], err)
		}
		g, err := data.Model(p[0])
		if err != nil {
			t.Fatal(err)
		}
		recorded[fmt.Sprintf("%s\t%d\t%s", p[0], family, p[2])] = true
		b, a, ok := rules.Paging(g.Global.Architecture, family, p[2])
		// The one correction to what the graphs stated: DeepSeek-V4.1's compressed and indexer caches
		// take 128-token pages on SM100, which the graph's 64 could not say (#2470). Every other row
		// is what the graphs stated, to the byte.
		if family == 10 && g.Global.Architecture == enginefacts.ArchDeepseekV41 && (p[2] == "compressed" || p[2] == "index") {
			if block != 64 {
				t.Errorf("%s: the oracle's SM100 %s page is %d, want the 64 the graph stated", p[0], p[2], block)
			}
			block = 128
		}
		if !ok || b != block || a != align {
			t.Errorf("%s on family %d: cache %s is paged %d tokens aligned to %d by the engine (%t), the graph stated %d and %d",
				p[0], family, p[2], b, a, ok, block, align)
		}
		rows++
	}
	if rows != 24 {
		t.Errorf("the oracle has %d rows, want 24", rows)
	}
	// And no owned cache the oracle does not record is paged by the engine.
	ents, _ := os.ReadDir("../../../../substrate/catalog/models")
	for _, e := range ents {
		g, err := data.Model(e.Name())
		if err != nil {
			continue
		}
		g.EachNode(func(_ string, n model.Node) {
			for _, c := range n.Caches {
				for _, family := range []int{9, 10} {
					if _, _, ok := rules.Paging(g.Global.Architecture, family, c.Name); ok && c.Owned &&
						!recorded[fmt.Sprintf("%s\t%d\t%s", e.Name(), family, c.Name)] {
						t.Errorf("%s: the engine pages cache %s on family %d, which the graph never stated", e.Name(), c.Name, family)
					}
				}
			}
		})
	}
}

// A checkpoint that declares gptq itself, with no quantization stated, gets the replicated in_proj_ba
// vLLM builds for it; a stated method wins over the checkpoint's.
func TestACheckpointsOwnQuantizationMethodDecidesInProjBAWhenNothingIsStated(t *testing.T) {
	base, err := data.Model("qwen3.5-397b-a17b")
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct {
		declared, stated string
		want             plan.TPLayout
	}{
		{"gptq", "", plan.TPReplicated}, {"awq", "", plan.TPReplicated}, {"GPTQ", "", plan.TPReplicated},
		{"fp8", "", plan.TPColumn}, {"", "", plan.TPColumn},
		{"fp8", "gptq", plan.TPReplicated}, {"gptq", "fp8", plan.TPColumn},
	} {
		g := *base
		g.Global.QuantMethod = c.declared
		s := shardingOf(vllmrules.Lookup(rulesVersion), &g)
		s.quantization = c.stated
		var got plan.TPLayout
		for _, lk := range g.LayerKinds {
			for _, n := range lk.Nodes {
				if n.Role == "recurrent_in_proj_ba" {
					got = s.tpLayout(n)
				}
			}
		}
		if got != c.want {
			t.Errorf("checkpoint declares %q, deployment states %q: in_proj_ba is %q, want %q", c.declared, c.stated, got, c.want)
		}
	}
}
