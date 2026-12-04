package cmd

import (
	"math"
	"sort"

	"github.com/inference-sim/inference-sim/sim"
	"github.com/inference-sim/inference-sim/sim/cluster"
)

// classFigures states where the executed steps' time went by kernel class over the measured window, per phase (design section 9.5, VAL-16): for decode, prefill and mixed steps apart, how many
// steps, how long they ran in seconds, and each class's share of that time (the shares of a phase sum to one). The instances' steps are added, each class's seconds in proportion to its share.
// Absent for a run whose engine states no class times, and for a phase with no step in the window.
func classFigures(ledgers []*sim.ClassLedger, startUs, endUs int64) map[string]any {
	type acc struct {
		steps, seconds float64
		by             map[string]float64
	}
	got := map[string]*acc{}
	for _, l := range ledgers {
		for ph, sh := range l.Over(startUs, endUs) {
			a := got[ph]
			if a == nil {
				a = &acc{by: map[string]float64{}}
				got[ph] = a
			}
			a.steps += sh.Steps
			a.seconds += sh.Seconds
			for c, s := range sh.Shares {
				a.by[c] += float64(s * sh.Seconds) // float64(): no fused multiply-add (X6)
			}
		}
	}
	if len(got) == 0 {
		return nil
	}
	out := map[string]any{}
	phases := make([]string, 0, len(got))
	for ph := range got {
		phases = append(phases, ph)
	}
	sort.Strings(phases)
	for _, ph := range phases {
		a := got[ph]
		shares := map[string]float64{}
		for c, v := range a.by {
			// Six decimals: the class times are whole nanoseconds that the kernel's floating-point prices round, and
			// platforms differ in those prices' last bits, so a share is stated only as far as every platform agrees (X6).
			shares[c] = math.Round(v/a.seconds*1e6) / 1e6
		}
		out[ph] = map[string]any{"steps": a.steps, "seconds": a.seconds, "shares": shares}
	}
	return out
}

// ledgerGroups is every engine's class ledger as the cluster figure reports it: each
// data-parallel lockstep replica's ranks as one group, and each independent instance as a
// group of its own (an independent engine's time is its own).
func ledgerGroups(cs *cluster.ClusterSimulator) [][]*sim.ClassLedger {
	var groups [][]*sim.ClassLedger
	grouped := make(map[string]bool)
	for _, ranks := range cs.DPReplicas() {
		g := make([]*sim.ClassLedger, 0, len(ranks))
		for _, r := range ranks {
			grouped[string(r.ID())] = true
			g = append(g, &r.Metrics().Classes)
		}
		groups = append(groups, g)
	}
	for _, inst := range cs.Instances() {
		if !grouped[string(inst.ID())] {
			groups = append(groups, []*sim.ClassLedger{&inst.Metrics().Classes})
		}
	}
	return groups
}

// slowestRanks returns one ledger per engine the cluster actually ran over the window: each
// group's slowest rank's -- the rank whose measured class time over the window is the
// greatest, because a lockstep replica advances at its slowest rank, so that rank's classes
// are where the group's step time went (design section 9.5, VAL-16: a data-parallel group
// reports the slowest rank's classes). A flat sum over every rank would count the same
// lockstep step once per rank. The first rank wins a tie; an empty group states nothing.
func slowestRanks(groups [][]*sim.ClassLedger, startUs, endUs int64) []*sim.ClassLedger {
	var out []*sim.ClassLedger
	for _, g := range groups {
		var best *sim.ClassLedger
		var bestSeconds float64
		for _, l := range g {
			if l == nil {
				continue
			}
			var seconds float64
			for _, sh := range l.Over(startUs, endUs) {
				seconds += sh.Seconds
			}
			if best == nil || seconds > bestSeconds {
				best, bestSeconds = l, seconds
			}
		}
		if best != nil {
			out = append(out, best)
		}
	}
	return out
}

// addClassShares adds the cluster's class shares to the engine section's cluster block, and each instance's to its measured_window block, beside the busy figures. A run with no measured window,
// or an engine that states no class times, adds none. A data-parallel lockstep replica counts
// at its slowest rank (slowestRanks), not once per rank.
func addClassShares(eng map[string]any, cs *cluster.ClusterSimulator, sum sim.MeasuredSummary) {
	if sum.MeasuredWindowS <= 0 {
		return
	}
	var each = map[string]*sim.ClassLedger{}
	for _, inst := range cs.Instances() {
		each[string(inst.ID())] = &inst.Metrics().Classes
	}
	if c, ok := eng["cluster"].(map[string]any); ok {
		if f := classFigures(slowestRanks(ledgerGroups(cs), sum.WindowStartUs, sum.WindowEndUs), sum.WindowStartUs, sum.WindowEndUs); f != nil {
			c["class_shares"] = f
		}
	}
	insts, _ := eng["instances"].(map[string]any)
	for id, l := range each {
		block, _ := insts[id].(map[string]any)
		mw, _ := block["measured_window"].(map[string]any)
		if mw == nil {
			continue
		}
		if f := classFigures([]*sim.ClassLedger{l}, sum.WindowStartUs, sum.WindowEndUs); f != nil {
			mw["class_shares"] = f
		}
	}
}
