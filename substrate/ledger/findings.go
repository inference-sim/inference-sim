package ledger

import (
	"fmt"
	"sort"
	"strings"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/coefficient"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/kernelimpls"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/result"
	"github.com/inference-sim/inference-sim/substrate/validate/dataset"
	"github.com/inference-sim/inference-sim/substrate/validate/steward"
)

// FindingSources are what StewardFindings reads.
type FindingSources struct {
	Stewards *steward.Stewards
	Sources  *Sources
	// Sets are the registry's coefficient sets, by name.
	Sets map[string]*coefficient.Set
	// Tables are the kernel_impls tables of the engine releases the build pins (VAL-8).
	Tables []*kernelimpls.Table
	// Reports are the selected-entry reports of the runs given (conformance scenarios).
	Reports []result.SelectedEntries
	// Fit is the published fit list and Units the ledger's units, by source; nil before the
	// first release publishes it.
	Fit   *Published
	Units map[string][]Unit
	// Required is what the spaces must cover; nil skips coverage drift.
	Required *steward.Required
}

// namesChip reports whether an entry's scope names chip: the chip's own entry.
func namesChip(e coefficient.Entry, chip string) bool {
	for _, h := range e.Scope.Hardware {
		if strings.EqualFold(h, chip) {
			return true
		}
	}
	return false
}

// StewardFindings returns the refresh findings the substrate sees by itself on each stewarded
// chip (LIF-9): an entry of the chip served at rank 3 or lower while the ledger holds fit units
// on the chip (fit_available, VAL-2); an entry of the chip keyed to a kernel implementation no
// pinned engine release publishes and no run selects (unmatched_entry, VAL-8); and a space in
// force that no longer covers what is required of it (coverage_drift, D12), which a merged space
// is never refused for. The lane, disagreement and price findings are the dashboard's.
func StewardFindings(in FindingSources) ([]Finding, error) {
	out := []Finding{}
	fitOn := map[string]bool{}
	if in.Fit != nil {
		on := map[string]bool{}
		for _, id := range in.Fit.Units {
			on[id] = true
		}
		for src, chip := range in.Sources.stewardedChips() {
			for _, u := range in.Units[src] {
				if on[u.UnitID] {
					fitOn[chip] = true
				}
			}
		}
	}
	unmatched, err := dataset.FindUnselected(in.Sets, in.Reports, in.Tables)
	if err != nil {
		return nil, err
	}
	for _, chip := range sortedKeys(in.Stewards.Records()) {
		for _, set := range sortedKeys(in.Sets) {
			for _, e := range in.Sets[set].Coefficients {
				if r, ranked := e.Method.Rank(); fitOn[chip] && ranked && r >= 3 && namesChip(e, chip) {
					out = append(out, Finding{Chip: chip, Trigger: "fit_available",
						Detail: fmt.Sprintf("%s/%s is %s (rank %d) while the ledger holds fit units on %s", set, e.Name, e.Method, r, chip)})
				}
			}
		}
		for _, u := range unmatched {
			if len(u.Unpublished) > 0 && namesChip(u.Entry, chip) {
				out = append(out, Finding{Chip: chip, Trigger: "unmatched_entry", Detail: u.String()})
			}
		}
	}
	if in.Required != nil {
		for sp, qs := range steward.CoverageGaps(in.Stewards, in.Required) {
			var miss []string
			for _, q := range qs {
				miss = append(miss, fmt.Sprintf("%s on %s (%s)", q.Model, q.Layout, q.From))
			}
			out = append(out, Finding{Chip: sp.Chip, Engine: sp.Engine, Trigger: "coverage_drift",
				Detail: fmt.Sprintf("space version %d covers none of: %s", sp.Version, strings.Join(miss, "; "))})
		}
	}
	sort.SliceStable(out, func(i, j int) bool {
		a, b := out[i], out[j]
		return a.Chip+"/"+a.Engine+"/"+a.Trigger < b.Chip+"/"+b.Engine+"/"+b.Trigger
	})
	return out, nil
}
