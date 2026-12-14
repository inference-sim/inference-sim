// Original to blis-sglang.

package config_test

import (
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/fields"
	"gopkg.in/yaml.v3"

	"github.com/inference-sim/inference-sim/engines/sglang/config"
	"github.com/inference-sim/inference-sim/engines/sglang/lower"
)

// Every ServerArgs field of fields.json, set alone away from its default beside a model path, is
// taken by Resolve when write_as places it in the engine block (or the pool), and refused at its
// own name, as not modelled away from its default, when write_as places it none (or, for a field
// Resolve takes, refused by the pool lowering). A field with a
// value list is taken; whether a listed value runs is a check's verdict, logged here.
//
// An engine field is also written where write_as says, the engine block of a single-pool
// deployment (tp 1, pp 1, dp 1), and lowered as an SGLang pool is (lower.Args, then Resolve): the
// pool lowering takes it, and Resolve does not refuse it as not modelled. A field the pool lowering
// pins or refuses is not engine.
func TestEveryServerArgsFieldAwayFromItsDefaultIsTakenOrRefusedAsPlaced(t *testing.T) {
	l, err := fields.Load("../fields.json")
	if err != nil {
		t.Fatal(err)
	}
	n := map[fields.Placement]int{}
	onlyDefault, lowered := 0, 0
	var valueVerdicts, pinned []string
	for _, f := range l.Fields {
		if f.Source != fields.SourceConfig || f.WriteAs == nil || !config.IsField(f.Name) {
			continue
		}
		v, away := config.NonDefault(t, f.Name)
		if !away {
			onlyDefault++
		}
		args := map[string]any{"model_path": "/models/m", f.Name: v}
		if f.Name == "model_path" {
			args["model_path"] = "/models/other"
		}
		_, err := config.Resolve(config.Input{Args: args})
		refusedField, verdict := refusedAt(err, f.Name)
		if verdict {
			// A value outside the field's list: the field is taken, the value is not. That is the
			// verdict of a check on the scenario, not of the placement.
			valueVerdicts = append(valueVerdicts, fmt.Sprintf("%s=%v", f.Name, v))
		}
		n[f.WriteAs.In]++
		switch f.WriteAs.In {
		case fields.PlacementEngine, fields.PlacementPoolParallel, fields.PlacementDerived:
			if refusedField {
				t.Errorf("%s is placed %s, and Resolve refuses %v for it: %v", f.Name, f.WriteAs.In, v, err)
			}
		case fields.PlacementNone:
			if refusedField {
				break
			}
			// A field Resolve takes is none when the pool lowering refuses it away from its default.
			if _, lerr := lower.Args(lower.PoolInput{Deployment: singlePool(t, f.Name, v)}); lerr != nil {
				pinned = append(pinned, f.Name)
				break
			}
			t.Errorf("%s is placed none, and neither Resolve nor the pool lowering refuses %v for it: %v", f.Name, v, err)
		default:
			t.Errorf("%s: placed %+v", f.Name, *f.WriteAs)
		}
		if f.WriteAs.In != fields.PlacementEngine {
			continue
		}
		pa, err := lower.Args(lower.PoolInput{Deployment: singlePool(t, f.WriteAs.Path, v)})
		if err != nil {
			t.Errorf("%s is placed engine, and the pool lowering refuses %v for it: %v", f.Name, v, err)
			continue
		}
		if !sameJSON(pa[f.Name], v) {
			t.Errorf("%s is placed engine, and the pool lowering sets it to %v where the block states %v", f.Name, pa[f.Name], v)
		}
		_, err = config.Resolve(config.Input{Args: pa})
		if refused, _ := refusedAt(err, f.Name); refused {
			t.Errorf("%s is placed engine, and Resolve refuses the lowered pool's %v for it: %v", f.Name, v, err)
		}
		lowered++
	}
	if n[fields.PlacementEngine] < 50 || n[fields.PlacementNone] < 400 || lowered != n[fields.PlacementEngine] {
		t.Errorf("non-vacuity: placements %v, %d engine fields lowered", n, lowered)
	}
	t.Logf("placements of ServerArgs fields %v; %d engine fields lowered through the pool; none fields the pool lowering "+
		"refuses: %v; %d accepted fields whose value list holds only the default; listed values Resolve refused: %v",
		n, lowered, pinned, onlyDefault, valueVerdicts)
}

// refusedAt reports whether err refuses name as not modelled away from its default, and whether it
// refuses the value only (a value outside the field's list).
func refusedAt(err error, name string) (field, value bool) {
	var nm *config.NotModelled
	if !errors.As(err, &nm) || nm.Name != name {
		return false, false
	}
	return nm.Reason == config.AwayFromDefault, strings.HasPrefix(nm.Reason, config.OnlyValuesOf)
}

// singlePool is a deployment of one colocated pool on one GPU whose engine block states name: v,
// written as a tool writes it, through JSON.
func singlePool(t *testing.T, name string, v any) *deployment.Deployment {
	t.Helper()
	raw, err := json.Marshal(map[string]any{name: v})
	if err != nil {
		t.Fatal(err)
	}
	var doc yaml.Node
	if err := yaml.Unmarshal(raw, &doc); err != nil {
		t.Fatal(err)
	}
	return &deployment.Deployment{Pools: []deployment.Pool{{
		Role: deployment.RoleColocated, Nodes: 1, Parallel: deployment.Parallelism{TP: 1, PP: 1, DP: 1},
		Engine: deployment.NewEngineBlock(doc.Content[0]),
	}}}
}

func sameJSON(a, b any) bool {
	x, _ := json.Marshal(a)
	y, _ := json.Marshal(b)
	return string(x) == string(y)
}
