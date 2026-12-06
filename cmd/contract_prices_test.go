package cmd

import (
	"encoding/json"
	"fmt"
	"strings"

	"github.com/inference-sim/inference-sim/substrate/contracts/vocab"
)

// What a Result states about the coefficients its prices used (design VAL-1, VAL-3), read by the
// contract tests that check that every price rests on a coefficient with a method (T-M1, T-M3):
// its selected coefficients (selected_entries), and each pool's kernel report (the count of its
// prices' coefficients by method, their total, and the values the cost model supplied itself).

type coverageResult struct {
	SelectedEntries struct {
		Coefficients []struct {
			Set    string `json:"set"`
			Name   string `json:"name"`
			Method string `json:"method"`
		} `json:"coefficients"`
	} `json:"selected_entries"`
	Reports struct {
		Kernel map[string]struct {
			MethodCounts map[string]int `json:"method_counts"`
			Total        int            `json:"total"`
			Assumptions  []struct {
				Name   string `json:"Name"`
				Method string `json:"Method"`
				Scope  string `json:"Scope"`
			} `json:"assumptions"`
		} `json:"kernel"`
	} `json:"reports"`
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

// methodCoverageProblems are the ways one Result breaks T-M3.
func methodCoverageProblems(raw []byte) (problems []string, counts map[string]int) {
	var r coverageResult
	if err := json.Unmarshal(raw, &r); err != nil {
		return []string{"stdout is not a Result: " + err.Error()}, nil
	}
	counts = map[string]int{}
	if len(r.SelectedEntries.Coefficients) == 0 {
		problems = append(problems, "the Result names no coefficient it priced with")
	}
	for _, c := range r.SelectedEntries.Coefficients {
		if !vocab.Method(c.Method).Valid() {
			problems = append(problems, fmt.Sprintf("coefficient %s/%s has method %q, not one of %v", c.Set, c.Name, c.Method, vocab.AllMethods()))
		}
	}
	if len(r.Reports.Kernel) == 0 {
		problems = append(problems, "the Result has no kernel report")
	}
	for pool, k := range r.Reports.Kernel {
		sum := 0
		for m, n := range k.MethodCounts {
			if !vocab.Method(m).Valid() {
				problems = append(problems, fmt.Sprintf("pool %s: %d prices' coefficients have method %q", pool, n, m))
			}
			sum += n
			counts[m] += n
		}
		if k.Total == 0 || sum != k.Total {
			problems = append(problems, fmt.Sprintf("pool %s: the methods account for %d of its %d coefficients", pool, sum, k.Total))
		}
		for _, a := range k.Assumptions {
			if a.Method != string(vocab.MethodAssumed) || strings.TrimSpace(a.Scope) == "" {
				problems = append(problems, fmt.Sprintf("pool %s: the value %s the cost model supplied has method %q and reason %q, not an assumed value with its reason", pool, a.Name, a.Method, a.Scope))
			}
		}
	}
	return problems, counts
}
