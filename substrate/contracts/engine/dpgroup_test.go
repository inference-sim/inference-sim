package engine

import "testing"

type dpFake struct{}

func (dpFake) StepTimesAcrossDP(r []Batch) []Duration {
	out := make([]Duration, len(r))
	for i, b := range r {
		out[i] = Duration(10 * len(b.Reqs))
	}
	return out
}

func TestSplitByRankAndTheSlowestRankStep(t *testing.T) {
	b := Batch{SkipDrafts: true, Reqs: []Scheduled{{ID: "a"}, {ID: "b"}, {ID: "c"}}}
	rank := map[string]int{"a": 0, "b": 2, "c": 2}
	per := SplitByRank(b, 3, func(id string) (int, bool) { r, ok := rank[id]; return r, ok })
	if len(per[0].Reqs) != 1 || len(per[1].Reqs) != 0 || len(per[2].Reqs) != 2 || !per[1].SkipDrafts {
		t.Fatalf("split %+v", per)
	}
	if got := SlowestRank(per, dpFake{}, nil); got != 20 {
		t.Errorf("group price %d, want the slowest rank's 20", got)
	}
	if got := SlowestRank(per, struct{}{}, func(b Batch) Duration { return Duration(7 * len(b.Reqs)) }); got != 14 {
		t.Errorf("single-rank pricing %d, want 14", got)
	}
	if got := SlowestRank(nil, struct{}{}, nil); got != 1 {
		t.Errorf("an empty step takes %d, want 1", got)
	}
	defer func() {
		if recover() == nil {
			t.Error("a request on no rank was run on rank 0")
		}
	}()
	SplitByRank(Batch{Reqs: []Scheduled{{ID: "ghost"}}}, 2, func(string) (int, bool) { return 0, false })
}
