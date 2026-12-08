package coefficient

import "testing"

// A point whose scenario states no client path is on the API path; a path-scoped entry admits only the path it lists; an entry that states no path admits both.
func TestClientPathScopeAdmitsOnlyItsPaths(t *testing.T) {
	batch := Scope{Hardware: []string{"b200"}, ClientPath: []string{"batch"}}
	api := Scope{Hardware: []string{"b200"}, ClientPath: []string{"api"}}
	either := Scope{Hardware: []string{"b200"}}
	for _, c := range []struct {
		path  string
		scope Scope
		want  bool
	}{
		{"batch", batch, true}, {"batch", api, false}, {"batch", either, true},
		{"api", batch, false}, {"api", api, true}, {"api", either, true},
		{"", batch, false}, {"", api, true}, {"", either, true},
	} {
		if got := c.scope.Admits(Point{Hardware: "b200", ClientPath: c.path}); got != c.want {
			t.Errorf("point path %q, scope %s: admits %v, want %v", c.path, c.scope.Describe(), got, c.want)
		}
	}
	if k1, k2 := batch.Key(), either.Key(); k1 == k2 {
		t.Errorf("a path-scoped entry and an unscoped one share the key %q", k1)
	}
	if batch.Empty() || !(Scope{}).Empty() {
		t.Error("Empty ignores the client path")
	}
}

// client_path precedes hardware: an entry that states a path beats one that does not, for a point on that path, whatever either says about the part; two entries that list
// different paths are not ordered.
func TestPrecedenceClientPath(t *testing.T) {
	batchOpenHW := Scope{ClientPath: []string{"batch"}}
	hwOnly := Scope{Hardware: []string{"b200"}}
	if cmp, ok := ComparePrecedence(batchOpenHW, hwOnly); !ok || cmp != -1 {
		t.Errorf("an entry stating the path should win over a part-wide one: cmp=%d ordered=%v", cmp, ok)
	}
	if _, ok := ComparePrecedence(Scope{ClientPath: []string{"batch"}}, Scope{ClientPath: []string{"api"}}); ok {
		t.Error("entries for different client paths were ordered")
	}
	order := PrecedenceOrder
	idx := func(d string) int {
		for i, x := range order {
			if x == d {
				return i
			}
		}
		return -1
	}
	if idx("tokenizer") >= idx("client_path") || idx("client_path") >= idx("hardware") {
		t.Errorf("client_path must come after tokenizer and before hardware: %v", order)
	}
}
