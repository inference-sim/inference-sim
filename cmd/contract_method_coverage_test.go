package cmd

import (
	"fmt"
	"sort"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/vocab"
)

// Method coverage (design T-M3, VAL-1, VAL-2, VAL-3): every coefficient a price uses, on every
// catalog model and chip an engine starts, has exactly one method from the list of §9.2, and the
// method mix is reported. A value the cost model supplies itself, because the registry has no
// entry, is an assumed value with its written reason; it is never a price without a method.
//
// The scenarios are the engine-agreement space's (contract_engine_agreement_test.go): every catalog
// model on every catalog chip, at the layouts and options of its covering arrays, each run once by
// blis for both tests. The test reads what each Result states it priced with
// (methodCoverageProblems, contract_prices_test.go).

func TestMethodCoverage_EveryPriceRestsOnACoefficientWithAMethod(t *testing.T) {
	if testing.Short() {
		t.Skip("runs blis on the engine-agreement space")
	}
	for _, engine := range agreementEngines {
		t.Run(engine, func(t *testing.T) {
			run := agreementOutcomes(t, engine)
			mix := map[string]int{}
			least := map[string]int{}
			pairs := map[string]bool{}
			for _, o := range run.outcomes {
				if !o.accepted {
					continue
				}
				problems, counts := methodCoverageProblems(o.result)
				for _, p := range problems {
					t.Errorf("%s (%s on %s): %s", o.c.Name, o.c.Model, o.c.Chip, p)
				}
				for m, n := range counts {
					mix[m] += n
				}
				least[leastTrusted(counts)]++
				pairs[o.c.Model+"/"+o.c.Chip] = true
			}
			if len(pairs) == 0 {
				t.Fatalf("no %s case ran, so no price was read", engine)
			}
			t.Logf("%s method mix over %d model and chip pairs: %s", engine, len(pairs), renderMix(mix))
			t.Logf("%s least trusted method of a run: %s", engine, renderMix(least))
		})
	}
}

func renderMix(m map[string]int) string {
	total := 0
	for _, n := range m {
		total += n
	}
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Slice(keys, func(i, j int) bool {
		ri, _ := vocab.Method(keys[i]).Rank()
		rj, _ := vocab.Method(keys[j]).Rank()
		return ri < rj || (ri == rj && keys[i] < keys[j])
	})
	var parts []string
	for _, k := range keys {
		parts = append(parts, fmt.Sprintf("%s %d (%.1f%%)", k, m[k], 100*float64(m[k])/float64(max(total, 1))))
	}
	return strings.Join(parts, ", ")
}

// leastTrusted is the method of the highest rank among the counted methods: the least trusted.
func leastTrusted(counts map[string]int) string {
	worst, rank := "", 0
	for m, n := range counts {
		if n == 0 {
			continue
		}
		if r, ranked := vocab.Method(m).Rank(); ranked && r > rank {
			worst, rank = m, r
		}
	}
	return worst
}
