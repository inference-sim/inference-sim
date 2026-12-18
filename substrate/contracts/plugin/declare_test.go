package plugin_test

import (
	"slices"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/plugin"
)

// The list of declared seams is process-wide, so this is the one test that declares any, under
// names no other test uses.

type namedSeam struct{ name string }

func (s namedSeam) Name() string    { return s.name }
func (s namedSeam) Names() []string { return nil }

func TestDeclaredSeamsAreSortedAndUnique(t *testing.T) {
	zeta := plugin.NewSeam[loop, report, struct{}, host]("declare-test-zeta", nil)
	alpha := plugin.NewSeam[loop, report, struct{}, host]("declare-test-alpha", nil)
	plugin.Declare(zeta)
	plugin.Declare(alpha)
	var got []string
	for _, s := range plugin.Declared() {
		if strings.HasPrefix(s.Name(), "declare-test-") {
			got = append(got, s.Name())
		}
	}
	if want := []string{"declare-test-alpha", "declare-test-zeta"}; !slices.Equal(got, want) {
		t.Errorf("Declared() = %v, want %v, sorted whatever the declaration order", got, want)
	}

	for _, c := range []struct {
		name string
		s    plugin.Carried
		want string
	}{
		{"a second seam of a declared name", namedSeam{"declare-test-alpha"}, "already declared"},
		{"a malformed name", namedSeam{"bad/name"}, "malformed"},
		{"an empty name", namedSeam{""}, "malformed"},
		{"nil", nil, "nil seam"},
		{"a typed nil", (*plugin.Seam[loop, report, struct{}, host])(nil), "nil seam"},
	} {
		t.Run(c.name, func(t *testing.T) {
			defer func() {
				v := recover()
				if v == nil || !strings.Contains(v.(string), c.want) {
					t.Errorf("Declare panicked with %v, want one saying %q", v, c.want)
				}
			}()
			plugin.Declare(c.s)
		})
	}
}
