package engine

import "fmt"

// DPPricer prices one lock-step iteration of a data-parallel group from its ranks' batches,
// returning each rank's forward pass; the group's step is the slowest. A rank with an empty batch runs
// the engine's idle (dummy) batch, which the pricer may price or leave out.
type DPPricer interface {
	StepTimesAcrossDP(ranks []Batch) []Duration
}

// SplitByRank splits a group iteration's batch into its n ranks' own batches. rankOf names the rank a
// request lives on; a request it does not know is a defect of the group, not a request to run on some
// rank, so it panics. Every rank's batch carries the iteration's SkipDrafts.
func SplitByRank(b Batch, n int, rankOf func(id string) (int, bool)) []Batch {
	per := make([]Batch, n)
	for r := range per {
		per[r].SkipDrafts = b.SkipDrafts
	}
	for _, s := range b.Reqs {
		r, ok := rankOf(s.ID)
		if !ok || r < 0 || r >= n {
			panic(fmt.Sprintf("engine: request %s of a group iteration lives on no rank of %d", s.ID, n))
		}
		per[r].Reqs = append(per[r].Reqs, s)
	}
	return per
}

// Slowest is the rank that sets a lock-step iteration and its time: the first rank of the largest time
// (a tie goes to the lowest rank), and the time is at least one microsecond. Every price of a group step,
// and every report of where its time goes, takes the rank from here. It returns -1 for no ranks.
func Slowest(times []Duration) (Duration, int) {
	rank, worst := -1, Duration(0)
	for i, d := range times {
		if rank < 0 || d > worst {
			rank, worst = i, d
		}
	}
	return max(worst, 1), rank
}

// SlowestRank is the time of a lock-step iteration: the slowest rank's forward pass (Slowest). A
// DPPricer prices the ranks together, with the group's padding; any other pricer prices each rank that
// runs requests alone with single.
func SlowestRank(per []Batch, p any, single func(Batch) Duration) Duration {
	if dp, ok := p.(DPPricer); ok {
		d, _ := Slowest(dp.StepTimesAcrossDP(per))
		return d
	}
	var times []Duration
	for _, rb := range per {
		if len(rb.Reqs) > 0 {
			times = append(times, single(rb))
		}
	}
	d, _ := Slowest(times)
	return d
}
