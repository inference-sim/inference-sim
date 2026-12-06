package lower

import (
	"bufio"
	"fmt"
	"os"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
)

// The engine's own sharding rules say, of every node of every catalog graph of an architecture this
// lowering serves, what the graphs stated before the move (SUB-15), as the recorded oracle
// (testdata/graph-sharding/pre-strip.tsv) has it: the tensor-parallel layout of the nodes that state
// one, "" for the rest, and the condition of every collective.
func TestTheEnginesShardingRulesAreWhatTheGraphsStated(t *testing.T) {
	f, err := os.Open("../../../testdata/graph-sharding/pre-strip.tsv")
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = f.Close() }()
	want := map[string][2]string{}
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		p := strings.Split(sc.Text(), "\t")
		want[strings.Join(p[:5], "\t")] = [2]string{p[5], p[6]}
	}
	ents, err := os.ReadDir("../../../substrate/catalog/models")
	if err != nil {
		t.Fatal(err)
	}
	checked, collectives := 0, 0
	for _, e := range ents {
		name := e.Name()
		g, err := contracts.LoadModelGraph("../../../substrate/catalog/models/" + name + "/graph.yaml")
		if err != nil {
			continue
		}
		if _, ok := archTable[g.Global.Architecture]; !ok && !drafterArchitectures[g.Global.Architecture] {
			continue
		}
		s := shardingOf(g)
		section := func(sn, class string, nodes []model.Node) {
			layerMoE := layerRunsRoutedExperts(nodes)
			seen := map[string]int{}
			for _, n := range nodes {
				k := string(n.Op) + "/" + n.Role
				key := fmt.Sprintf("%s\t%s\t%s\t%s\t%d", name, sn, n.Op, n.Role, seen[k])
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
	}
	if checked < 500 || collectives < 50 {
		t.Errorf("only %d nodes (%d collectives) were checked", checked, collectives)
	}
}
