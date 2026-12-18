// Original to blis-sglang.

package config

import (
	"encoding/json"
	"testing"
)

// This file exports to the config_test package what its tests read of the package's internals.

// The refusals checkAccepted gives a field by its own setting.
const (
	AwayFromDefault = "Resolve does not model this field away from its default"
	OnlyValuesOf    = "Resolve models only "
)

// NonDefault is a value of the field, as JSON holds it, that differs from its default: for a field
// with a value list, a listed value other than the default (ok is false when the list holds only
// the default); otherwise a value of the field's type.
func NonDefault(t *testing.T, name string) (v any, ok bool) {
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
