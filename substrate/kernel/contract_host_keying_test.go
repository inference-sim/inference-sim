package latencykernel

import (
	"fmt"
	"os"
	"regexp"
	"sort"
	"strings"
	"sync"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/scenario"
)

// Test 5 (design §9, VAL-14): an engine-path cost is selected by the identity of the code that does
// the work and the host CPU, never by a name. Changing the engine's name, or the model's catalog
// name (the same checkpoint), selects the same registry entries, and no host cost a price rests on
// comes from an entry scoped to a model, except the ones listed in modelScopedHostFile. That the
// code identity selects the entry is TestTheEnginePathCodeIDDecidesWhichHostCoefficientPrices's
// (codeid_test.go).
func TestContract_AHostCostIsKeyedByCodeIdentityAndHostCPUNotByName(t *testing.T) {
	if testing.Short() {
		t.Skip("prices every catalog model under several names")
	}
	_, cases := contractCases(t)
	listed := readModelScopedHost(t)
	var mu sync.Mutex
	seen := map[string]bool{}
	eachCase(t, cases, func(c perturbationCase) []string {
		k, err := New(c.in)
		if err != nil {
			return nil
		}
		base := entries(k)
		var out []string
		// The names: the engine's and the model's.
		for _, kind := range contractEngineKinds {
			in := withScenario(c.in, func(sc *scenario.Scenario) {
				if sc.Engine == nil {
					sc.Engine = &scenario.Engine{}
				}
				sc.Engine.Kind = kind
			})
			if kk, err := New(in); err == nil && entries(kk) != base {
				out = append(out, fmt.Sprintf("%s: engine %q selects other registry entries: %s", c.label, kind, firstDiff(base, entries(kk))))
			}
		}
		// The same checkpoint under another catalog name: the loader tells the kernel the
		// checkpoint's other names (load.Data.SameCheckpoint), and the prices rest on the same entries.
		g := *c.in.Model
		g.Name = g.Name + "-relabelled"
		in := c.in
		in.Model = &g
		in.SameCheckpoint = append(append([]string(nil), c.in.SameCheckpoint...), c.in.Model.Name)
		if kk, err := New(in); err == nil && entries(kk) != base {
			out = append(out, fmt.Sprintf("%s: the model's catalog name selects other registry entries: %s", c.label, firstDiff(base, entries(kk))))
		}
		// An engine-path host cost is never keyed by model (design §9, VAL-14).
		for _, o := range k.Provenance() {
			if o.Set == hostOverheadSet && strings.Contains(o.Scope, "model: ") {
				id := o.Name + " " + modelScope.FindString(o.Scope)
				mu.Lock()
				seen[id] = true
				mu.Unlock()
				if !listed[id] {
					out = append(out, fmt.Sprintf("%s: the host cost %s rests on an entry scoped to a model (%s)", c.label, o.Name, o.Scope))
				}
			}
		}
		return out
	})
	for id := range listed {
		if !seen[id] {
			t.Errorf("%s is listed in %s, but no price rests on it any more; delete its line", id, modelScopedHostFile)
		}
	}
}

// modelScope is the model part of a Provenance scope.
var modelScope = regexp.MustCompile(`model: [^;,]+`)

// modelScopedHostFile lists the engine-path host entries still scoped to a model, as
// "<entry name> model: <model>", each with the general form that would replace it: a ratchet that may
// only shrink.
const modelScopedHostFile = "testdata/host_entries_scoped_to_a_model.list"

func readModelScopedHost(t *testing.T) map[string]bool {
	t.Helper()
	b, err := os.ReadFile(modelScopedHostFile)
	if err != nil {
		t.Fatal(err)
	}
	out := map[string]bool{}
	for _, l := range strings.Split(string(b), "\n") {
		if l = strings.TrimSpace(l); l != "" && !strings.HasPrefix(l, "#") {
			k, _, _ := strings.Cut(l, " # ")
			out[strings.TrimSpace(k)] = true
		}
	}
	return out
}

// hostOverheadSet is the registry set of the engine-path host costs.
const hostOverheadSet = "cost-model-host-overheads"

// entries is the kernel's registry entries, sorted.
func entries(k *Kernel) string {
	var es []string
	for _, o := range k.Provenance() {
		es = append(es, fmt.Sprintf("%s/%s %s %s", o.Set, o.Name, o.Method, o.Scope))
	}
	sort.Strings(es)
	return strings.Join(es, "|")
}
