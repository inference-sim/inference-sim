// Original to blis-sglang.

package config

import (
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/fields"
)

// The refusals checkAccepted gives a field by its own setting.
const (
	awayFromDefault = "Resolve does not model this field away from its default"
	onlyValuesOf    = "Resolve models only "
)

// nonDefault is a value of the field, as JSON holds it, that differs from its default: for a field
// with a value list, a listed value other than the default (ok is false when the list holds only
// the default); otherwise a value of the field's type.
func nonDefault(t *testing.T, name string) (v any, ok bool) {
	t.Helper()
	def := Defaults()
	d := def.value(name)
	if allowed, has := acceptedFields[name]; has && allowed != nil {
		for _, a := range allowed {
			if !sameJSON(a, d) {
				return a, true
			}
		}
		return d, false
	}
	switch p := fieldIndex[name].ref(&def).(type) {
	case *bool:
		return !*p, true
	case *int:
		return *p + 1, true
	case *float64:
		return *p + 0.25, true
	case *string:
		return *p + "x", true
	case **bool:
		return p == nil || *p == nil || !**p, true
	case **int:
		if *p == nil {
			return 1, true
		}
		return **p + 1, true
	case **float64:
		if *p == nil {
			return 0.5, true
		}
		return **p + 0.25, true
	case **string:
		if *p == nil {
			return "x", true
		}
		return **p + "x", true
	case *[]string:
		return []any{"x"}, true
	case *[]int:
		return []any{1}, true
	case *[]float64:
		return []any{0.5}, true
	case **CudaGraphConfig:
		if *p == nil {
			return &CudaGraphConfig{}, true
		}
		return nil, true
	case *any:
		if *p == nil {
			return "x", true
		}
		return nil, true
	}
	t.Fatalf("%s: no non-default value for %T", name, fieldIndex[name].ref(&def))
	return nil, false
}

func sameJSON(a, b any) bool {
	x, _ := json.Marshal(a)
	y, _ := json.Marshal(b)
	return string(x) == string(y)
}

// Every ServerArgs field of fields.json, set alone away from its default beside a model path, is
// taken by Resolve when write_as places it in the engine block (or the pool), and refused at its
// own name, as not modelled away from its default, when write_as places it none. A field with a
// value list is taken; whether a listed value runs is a check's verdict, logged here.
func TestEveryServerArgsFieldAwayFromItsDefaultIsTakenOrRefusedAsPlaced(t *testing.T) {
	l, err := fields.Load("../fields.json")
	if err != nil {
		t.Fatal(err)
	}
	n := map[fields.Placement]int{}
	onlyDefault := 0
	var valueVerdicts []string
	for _, f := range l.Fields {
		if f.Source != fields.SourceConfig || f.WriteAs == nil || !IsField(f.Name) {
			continue
		}
		v, away := nonDefault(t, f.Name)
		if !away {
			onlyDefault++
		}
		args := map[string]any{"model_path": "/models/m", f.Name: v}
		if f.Name == "model_path" {
			args["model_path"] = "/models/other"
		}
		_, err := Resolve(Input{Args: args})
		var nm *NotModelled
		atName := errors.As(err, &nm) && nm.Name == f.Name
		refusedField := atName && nm.Reason == awayFromDefault
		if atName && strings.HasPrefix(nm.Reason, onlyValuesOf) {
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
			if !refusedField {
				t.Errorf("%s is placed none, and Resolve does not refuse %v for it as not modelled: %v", f.Name, v, err)
			}
		default:
			t.Errorf("%s: placed %+v", f.Name, *f.WriteAs)
		}
	}
	if n[fields.PlacementEngine] < 50 || n[fields.PlacementNone] < 400 {
		t.Errorf("non-vacuity: placements %v", n)
	}
	t.Logf("placements of ServerArgs fields %v; %d accepted fields whose value list holds only the default; "+
		"listed values Resolve refused: %v", n, onlyDefault, valueVerdicts)
}
