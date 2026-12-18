package lowering

import (
	"bufio"
	"fmt"
	"os"
	"sort"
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
//
// The file is frozen to the models it was recorded from (#3139). A model added later is held to it
// by the inputs the rules read (shardingCheck.rule): it needs no rows when every node's inputs
// already occur among the recorded models, and rows only for a node whose inputs are new.
const shardingOraclePath = "../../../../testdata/graph-sharding/pre-strip.tsv"

// recordedShardingModels is how many models the oracle records: the 100 it was recorded from, and
// ten added later that brought inputs of the rules no other recorded model has (a new architecture,
// a drafter's, or Llama 4 Maverick's dense layers in a MoE model): sarvam-105b, ergo, ergo-dspark,
// beam-1.0-501b-a23b, beam-1.0-501b-a23b-dflash2, granite-guardian-4.1-8b,
// llama-4-maverick-17b-128e-instruct, hy4-flash, granite-vision-5.0-4b and laguna-s-2.1-dflash. A
// new model adds rows only for inputs no recorded model has, which the test names when they are
// missing; a model whose inputs all occur adds none.
const recordedShardingModels = 110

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

// shardingCheck is one node of a catalog graph as the oracle and the engine's rules see it.
type shardingCheck struct {
	row string // the oracle line's key: model, section, op, role, k
	// rule is exactly the inputs the engine's rule reads for the node; "" for a node of a tower the
	// model code builds replicated, which no rule is asked about.
	rule string
	// emit is whether the node is a collective, whose condition (the oracle's emit field) is
	// compared; else its layout (the tp field).
	emit bool
	// engine is the rule's answer; nil where rule is "" (the consumer reads an absent layout as
	// replicated).
	engine func() (string, error)
}

// shardingChecks lists every node of a catalog graph with the inputs the rule that shards it reads:
//   - a decoder node's layout, tpLayout: the architecture and the node's op and role, and for a
//     GEMM recurrent_in_proj_ba alone the quantization method (s.method(); the test states no
//     deployment method, so it is the checkpoint's) (sharding.go:62-76);
//   - a collective's condition, emitCondition: the architecture (which also decides s.own), the
//     section class, whether the node's layer and whether the model run routed experts, and the
//     node's op and role (sharding.go:90-105);
//   - a node of a tensor-parallel tower, encoderTPLayout: the architecture and the node's op and role
//     (sharding.go:79-85); a replicated tower's nodes are asked of no rule (towerLayouts,
//     sharding.go:120-124), so a recorded one is only held to "" or replicated.
//
// The layer kind's id, the node's position and the model's name are read by no rule.
func shardingChecks(name string, g *model.Graph) []shardingCheck {
	s := shardingOf(vllmrules.Lookup(rulesVersion), g)
	var out []shardingCheck
	section := func(sn, class string, nodes []model.Node) {
		layerMoE := layerRunsRoutedExperts(nodes)
		seen := map[string]int{}
		for _, n := range nodes {
			k := string(n.Op) + "/" + n.Role
			c := shardingCheck{row: fmt.Sprintf("%s\t%s\t%s\t%s\t%d", name, sn, n.Op, n.Role, seen[k])}
			seen[k]++
			if n.Op.Collective() {
				c.emit = true
				c.rule = fmt.Sprintf("emit arch=%s section=%s layer_moe=%t model_moe=%t op=%s role=%s",
					s.arch, class, layerMoE, s.modelMoE, n.Op, n.Role)
				c.engine = func() (string, error) { v, err := s.emitCondition(class, layerMoE, n); return string(v), err }
			} else {
				c.rule = fmt.Sprintf("tp arch=%s op=%s role=%s", s.arch, n.Op, n.Role)
				if n.Op == model.OpGEMM && n.Role == "recurrent_in_proj_ba" {
					c.rule += " quant=" + s.method()
				}
				c.engine = func() (string, error) { return string(s.tpLayout(n)), nil }
			}
			out = append(out, c)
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
			enc := func(sn string, ns []model.EncoderNode) {
				seen := map[string]int{}
				for _, n := range ns {
					k := string(n.Op) + "/" + n.Role
					c := shardingCheck{row: fmt.Sprintf("%s\t%s\t%s\t%s\t%d", name, sn, n.Op, n.Role, seen[k])}
					seen[k]++
					if tw.Parallel != model.EncoderReplicated {
						c.rule = fmt.Sprintf("encoder tp arch=%s op=%s role=%s", s.arch, n.Op, n.Role)
						c.engine = func() (string, error) { return string(s.encoderTPLayout(n)), nil }
					}
					out = append(out, c)
				}
			}
			enc("encoder."+tn+".embedding", tw.Embedding)
			for _, lk := range tw.LayerKinds {
				enc("encoder."+tn+".layer:"+lk.ID, lk.Nodes)
			}
			enc("encoder."+tn+".projector", tw.Projector)
		}
	}
	return out
}

// The engine's own rules say, of every node of every catalog graph, what the graphs stated before
// the move: the tensor-parallel layout of every node and the condition of every collective, "" for
// the nodes that stated none. A recorded model is held to its own rows. A model the oracle does not
// record is held to what the recorded models' rows say for the same inputs of the rule, and a node
// whose inputs no recorded model has fails, naming them: only such a node needs rows.
func TestTheEnginesShardingRulesAreWhatTheGraphsStated(t *testing.T) {
	rows := map[string][2]string{}
	recorded := map[string]bool{}
	for _, r := range readShardingOracle(t) {
		rows[fmt.Sprintf("%s\t%s\t%s\t%s\t%d", r.model, r.section, r.op, r.role, r.k)] = [2]string{r.tp, r.emit}
		recorded[r.model] = true
	}
	if len(recorded) != recordedShardingModels {
		t.Errorf("the oracle records %d models, want %d: it is frozen, and a new model adds rows only for inputs of the rules no recorded model has",
			len(recorded), recordedShardingModels)
	}
	ents, err := os.ReadDir("../../../../substrate/catalog/models")
	if err != nil {
		t.Fatal(err)
	}
	checks := map[string][]shardingCheck{}
	var names []string
	for _, e := range ents {
		g, err := data.Model(e.Name())
		if err != nil {
			continue
		}
		checks[e.Name()] = shardingChecks(e.Name(), g)
		names = append(names, e.Name())
	}
	sort.Strings(names)
	field := func(c shardingCheck, v [2]string) string {
		if c.emit {
			return v[1]
		}
		return v[0]
	}
	// What the recorded models' rows say for each set of inputs. Two answers for the same inputs
	// would mean the rule reads an input the key leaves out.
	byRule, from := map[string]string{}, map[string]string{}
	for _, name := range names {
		if !recorded[name] {
			continue
		}
		for _, c := range checks[name] {
			if c.rule == "" {
				continue
			}
			v := field(c, rows[c.row])
			if prev, ok := byRule[c.rule]; ok && prev != v {
				t.Errorf("the oracle states %q for %s and %q for %s, both with the inputs %s: the rule reads an input the test does not key by",
					prev, from[c.rule], v, c.row, c.rule)
			}
			byRule[c.rule], from[c.rule] = v, c.row
		}
	}
	checked, collectives, inherited := 0, 0, 0
	for _, name := range names {
		for _, c := range checks[name] {
			var exp string
			switch {
			case recorded[name]:
				exp = field(c, rows[c.row])
			case c.rule == "":
				continue
			default:
				v, ok := byRule[c.rule]
				if !ok {
					t.Errorf("%s: no recorded model has a node with the inputs %s; record the model's rows in %s",
						c.row, c.rule, shardingOraclePath)
					continue
				}
				exp = v
				inherited++
			}
			checked++
			if c.emit {
				collectives++
			}
			if c.engine == nil {
				if exp != "" && exp != string(plan.TPReplicated) {
					t.Errorf("%s: a replicated tower's node stated %q", c.row, exp)
				}
				continue
			}
			got, err := c.engine()
			switch {
			case err != nil:
				t.Errorf("%s: %v", c.row, err)
			case got != exp:
				t.Errorf("%s: the engine's answer is %q, the graph stated %q (inputs %s)", c.row, got, exp, c.rule)
			}
		}
	}
	if checked < 5000 || collectives < 800 || inherited == 0 {
		t.Errorf("only %d nodes (%d collectives, %d of unrecorded models) were checked", checked, collectives, inherited)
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
// every row of the recorded oracle, and no cache the oracle does not record. The oracle is frozen to
// the models it was recorded from (#3139). Paging reads the architecture, the capability family and
// the cache's name (rules.Paging), so a model the oracle does not record is held to what the
// recorded rows say for the same three, and a cache it pages with a new three fails, naming them.
func TestTheEnginesCachePagingIsWhatTheGraphsStated(t *testing.T) {
	f, err := os.Open("../../../../testdata/graph-sharding/pre-strip-paging.tsv")
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = f.Close() }()
	rules := vllmrules.Lookup(rulesVersion)
	recorded := map[string]bool{}
	recordedModels := map[string]bool{}
	byRule := map[string][2]int{} // architecture, family, cache: the page and alignment the oracle gives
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
		recordedModels[p[0]] = true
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
		rk := fmt.Sprintf("arch=%s family=%d cache=%s", g.Global.Architecture, family, p[2])
		if prev, seen := byRule[rk]; seen && prev != [2]int{block, align} {
			t.Errorf("the oracle pages %s as %v and as %v: paging reads an input the test does not key by", rk, prev, [2]int{block, align})
		}
		byRule[rk] = [2]int{block, align}
		if !ok || b != block || a != align {
			t.Errorf("%s on family %d: cache %s is paged %d tokens aligned to %d by the engine (%t), the graph stated %d and %d",
				p[0], family, p[2], b, a, ok, block, align)
		}
		rows++
	}
	if rows != 24 {
		t.Errorf("the oracle has %d rows, want 24: it is frozen, and a new model adds rows only for an architecture, family and cache no recorded row has", rows)
	}
	// And no owned cache the oracle does not record is paged by the engine; a model the oracle does
	// not record is paged as the recorded rows page the same architecture, family and cache.
	ents, _ := os.ReadDir("../../../../substrate/catalog/models")
	inherited := 0
	for _, e := range ents {
		g, err := data.Model(e.Name())
		if err != nil {
			continue
		}
		g.EachNode(func(_ string, n model.Node) {
			for _, c := range n.Caches {
				if !c.Owned {
					continue
				}
				for _, family := range []int{9, 10} {
					b, a, ok := rules.Paging(g.Global.Architecture, family, c.Name)
					if recordedModels[e.Name()] {
						if ok && !recorded[fmt.Sprintf("%s\t%d\t%s", e.Name(), family, c.Name)] {
							t.Errorf("%s: the engine pages cache %s on family %d, which the graph never stated", e.Name(), c.Name, family)
						}
						continue
					}
					rk := fmt.Sprintf("arch=%s family=%d cache=%s", g.Global.Architecture, family, c.Name)
					exp, has := byRule[rk]
					switch {
					case ok && !has:
						t.Errorf("%s: the engine pages cache %s on family %d, and no recorded model has the inputs %s; record the model's rows in pre-strip-paging.tsv",
							e.Name(), c.Name, family, rk)
					case has && (!ok || b != exp[0] || a != exp[1]):
						t.Errorf("%s: cache %s is paged %d tokens aligned to %d by the engine (%t), the recorded rows for %s state %d and %d",
							e.Name(), c.Name, b, a, ok, rk, exp[0], exp[1])
					case has:
						inherited++
					}
				}
			}
		})
	}
	if inherited == 0 {
		t.Error("no cache of a model the oracle does not record was checked")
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
