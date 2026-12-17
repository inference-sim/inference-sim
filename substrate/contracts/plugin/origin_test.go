package plugin

import "testing"

// The package of a function is read from its symbol name whatever kind of function it is, and
// a '.' the toolchain escapes in the path's last element is restored.
func TestPackageOfSymbol(t *testing.T) {
	for sym, want := range map[string]string{
		"example.com/m/p.New":                              "example.com/m/p",
		"example.com/m/p.init.func1":                       "example.com/m/p",
		"example.com/m/p.init.0.func1":                     "example.com/m/p",
		"example.com/m/p.New[...]":                         "example.com/m/p",
		"example.com/m/p.New[go.shape.*example.com/m/q.T]": "example.com/m/p",
		"example.com/m/p.(*T).New-fm":                      "example.com/m/p",
		"gopkg.in/yaml%2ev3.Marshal":                       "gopkg.in/yaml.v3",
		"example.com/m/v2%2ex.F":                           "example.com/m/v2.x",
		"main.newPlugin":                                   "main",
		"main.main.func1":                                  "main",
		"nodot":                                            "",
	} {
		if got := packageOfSymbol(sym); got != want {
			t.Errorf("packageOfSymbol(%q) = %q, want %q", sym, got, want)
		}
	}
}
