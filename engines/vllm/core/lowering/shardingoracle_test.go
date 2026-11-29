package lowering

import (
	"bufio"
	"fmt"
	"os"
	"sort"
	"strings"
	"testing"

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

// catalogMarkings reads the markings off the catalog graphs as they stand.
func catalogMarkings(t *testing.T) []shardingRow {
	t.Helper()
	ents, err := os.ReadDir("../../../../substrate/catalog/models")
	if err != nil {
		t.Fatal(err)
	}
	var out []shardingRow
	for _, e := range ents {
		g, err := data.Model(e.Name())
		if err != nil {
			continue
		}
		section := func(name string, n int, opAt func(i int) (op, role, tp, emit string)) {
			seen := map[string]int{}
			for i := 0; i < n; i++ {
				op, role, tp, emit := opAt(i)
				k := seen[op+"/"+role]
				seen[op+"/"+role]++
				if tp != "" || emit != "" {
					out = append(out, shardingRow{e.Name(), name, op, role, k, tp, emit})
				}
			}
		}
		nodes := func(name string, ns []model.Node) {
			section(name, len(ns), func(i int) (string, string, string, string) {
				return string(ns[i].Op), ns[i].Role, string(ns[i].TP), string(ns[i].Emit)
			})
		}
		nodes("embedding", g.Embedding)
		for _, lk := range g.LayerKinds {
			nodes("layer:"+lk.ID, lk.Nodes)
		}
		nodes("head", g.Head)
		if sp := g.Speculator; sp != nil {
			nodes("speculator.embedding", sp.Embedding)
			nodes("speculator.head", sp.Head)
			nodes("speculator.sequential_head", sp.SequentialHead)
		}
		if g.Encoder != nil {
			for ti, tw := range g.Encoder.Towers {
				tn := fmt.Sprintf("%d.%s", ti, tw.Modality)
				enc := func(name string, ns []model.EncoderNode) {
					section(name, len(ns), func(i int) (string, string, string, string) {
						return string(ns[i].Op), ns[i].Role, string(ns[i].TP), ""
					})
				}
				enc("encoder."+tn+".embedding", tw.Embedding)
				for _, lk := range tw.LayerKinds {
					enc("encoder."+tn+".layer:"+lk.ID, lk.Nodes)
				}
				enc("encoder."+tn+".projector", tw.Projector)
			}
		}
	}
	sort.SliceStable(out, func(i, j int) bool { return out[i].String() < out[j].String() })
	return out
}

// readShardingOracle reads the recorded oracle.
func readShardingOracle(t *testing.T) []shardingRow {
	t.Helper()
	f, err := os.Open(shardingOraclePath)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	var out []shardingRow
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		p := strings.Split(sc.Text(), "\t")
		if len(p) != 7 {
			t.Fatalf("a malformed oracle line %q", sc.Text())
		}
		var k int
		fmt.Sscanf(p[4], "%d", &k)
		out = append(out, shardingRow{p[0], p[1], p[2], p[3], k, p[5], p[6]})
	}
	return out
}

// While the graphs still state their markings, the oracle is what they state; once removed, no
// graph states any that the oracle does not (a marking cannot come back under another value).
func TestNoCatalogGraphStatesAShardingTheOracleDoesNotRecord(t *testing.T) {
	recorded := map[string]bool{}
	for _, r := range readShardingOracle(t) {
		recorded[r.String()] = true
	}
	for _, r := range catalogMarkings(t) {
		if !recorded[r.String()] {
			t.Errorf("the graphs state %q, which the recorded pre-strip oracle does not", r)
		}
	}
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
							if exp != "" && exp != string(model.TPReplicated) {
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
