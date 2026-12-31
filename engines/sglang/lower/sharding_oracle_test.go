package lower

import (
	"bufio"
	"fmt"
	"os"
	"sort"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
)

// shardingCheck is one node of a catalog graph as the oracle and the engine's rules see it.
type shardingCheck struct {
	row  string // the oracle line's key: model, section, op, role, k
	rule string // exactly the inputs the engine's rule reads for the node
	// emit is whether the node is a collective, whose condition (the oracle's emit field) is
	// compared; else its layout (the tp field).
	emit   bool
	engine func() (string, error)
}

// shardingChecks lists every node of a catalog graph with the inputs the rule that shards it reads:
//   - a node's layout, tpLayout: the architecture and the node's op and role (sharding.go:40-46);
//   - a collective's condition, emitCondition: the architecture, the section class, whether the
//     node's layer and whether the model run routed experts, and the node's op and role
//     (sharding.go:51-60).
//
// The layer kind's id, the node's position and the model's name are read by no rule.
func shardingChecks(name string, g *model.Graph) []shardingCheck {
	s := shardingOf(g)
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
	return out
}

// The engine's own sharding rules say, of every node of every catalog graph of an architecture this
// lowering serves, what the graphs stated before the move (SUB-15), as the recorded oracle
// (testdata/graph-sharding/pre-strip.tsv) has it: the tensor-parallel layout of the nodes that state
// one, "" for the rest, and the condition of every collective. The oracle is frozen to the models it
// records (#3139; the vLLM lowering's test counts them). A recorded model is held to its own rows; a
// model the oracle does not record is held to what the recorded models' rows say for the same inputs
// of the rule, and a node whose inputs no recorded model has fails, naming them: only such a node
// needs rows.
func TestTheEnginesShardingRulesAreWhatTheGraphsStated(t *testing.T) {
	const oracle = "../../../testdata/graph-sharding/pre-strip.tsv"
	f, err := os.Open(oracle)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = f.Close() }()
	rows := map[string][2]string{}
	recorded := map[string]bool{}
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		p := strings.Split(sc.Text(), "\t")
		if len(p) != 7 {
			t.Fatalf("a malformed oracle line %q", sc.Text())
		}
		rows[strings.Join(p[:5], "\t")] = [2]string{p[5], p[6]}
		recorded[p[0]] = true
	}
	ents, err := os.ReadDir("../../../substrate/catalog/models")
	if err != nil {
		t.Fatal(err)
	}
	checks := map[string][]shardingCheck{}
	var names []string
	for _, e := range ents {
		name := e.Name()
		g, err := contracts.LoadModelGraph("../../../substrate/catalog/models/" + name + "/graph.yaml")
		if err != nil {
			continue
		}
		if _, ok := archTable[g.Global.Architecture]; !ok && !drafterArchitectures[g.Global.Architecture] {
			continue
		}
		checks[name] = shardingChecks(name, g)
		names = append(names, name)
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
			exp := field(c, rows[c.row])
			if !recorded[name] {
				v, ok := byRule[c.rule]
				if !ok {
					t.Errorf("%s: no recorded model has a node with the inputs %s; record the model's rows in %s", c.row, c.rule, oracle)
					continue
				}
				exp = v
				inherited++
			}
			checked++
			if c.emit {
				collectives++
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
	if checked < 500 || collectives < 50 || inherited == 0 {
		t.Errorf("only %d nodes (%d collectives, %d of unrecorded models) were checked", checked, collectives, inherited)
	}
}
