package cmd

// NOTE: mutates package-level CLI vars through runAgentXReplay; no t.Parallel().

import (
	"math"
	"testing"
)

// The Result states where the executed steps' time went by kernel class (design section 9.5, VAL-16): for decode, prefill and mixed steps apart, each class's share of the steps' time, summing
// to one; the phases' seconds add up to the time the busy figure says the engine ran (the same steps over the same window); and the uncovered host is a class of its own.
func TestResultStatesClassSharesThatSumToOneAndMatchTheBusyTime(t *testing.T) {
	stdout, _ := runAgentXReplay(t, "--concurrency", "4", "--scenarios", "../examples", "--scenario", "agentx-dsv41-flash-h100-2x-tp8-dspark5.yaml", "--num-instances", "2")
	insts := instanceFigures(t, string(stdout))
	if len(insts) != 2 {
		t.Fatalf("want two instances, got %d", len(insts))
	}
	var window float64
	for id, b := range insts {
		mw := b["measured_window"].(map[string]any)
		cs, ok := mw["class_shares"].(map[string]any)
		if !ok || len(cs) == 0 {
			t.Fatalf("instance %s states no class shares: %v", id, mw)
		}
		var seconds float64
		for ph, v := range cs {
			p := v.(map[string]any)
			sh := p["shares"].(map[string]any)
			var sum float64
			for c, x := range sh {
				if x.(float64) < 0 || x.(float64) > 1 {
					t.Errorf("instance %s %s: class %s share %v is not a fraction", id, ph, c, x)
				}
				sum += x.(float64)
			}
			if math.Abs(sum-1) > 1e-5 {
				t.Errorf("instance %s %s: the shares sum to %v, want 1", id, ph, sum)
			}
			if p["steps"].(float64) <= 0 || p["seconds"].(float64) <= 0 {
				t.Errorf("instance %s %s: no steps or no time: %v", id, ph, p)
			}
			if _, ok := sh["uncovered_host"]; !ok {
				t.Errorf("instance %s %s: the uncovered host is not a class of its own: %v", id, ph, sh)
			}
			seconds += p["seconds"].(float64)
		}
		busy := mw["busy_share"].(float64)
		w := seconds / busy // the window the busy share was taken over
		if window == 0 {
			window = w
		} else if math.Abs(w-window) > 1e-9*window {
			t.Errorf("instance %s: phases' seconds / busy_share = %v, another instance's %v: the steps are not the busy ledger's", id, w, window)
		}
	}
	c, _ := resultValue(resultDoc(t, string(stdout)), "reports.engine.cluster")
	if _, ok := c.(map[string]any)["class_shares"].(map[string]any); !ok {
		t.Errorf("the cluster block states no class shares")
	}
}

// The external-DP production path states a group's class shares (design section 9.5, VAL-16,
// #2827: a data-parallel group reports the slowest rank's classes, per step). A dp=2
// external-balancing run (one instance per rank, the leader driving the shared group) reports
// the cluster's class_shares from the leader's group ledger — the per-step slowest rank's
// classes, not any one instance's own — while each instance's measured window states its own
// steps' classes: both ranks report their own, so per-instance class seconds match busy time
// (TestResultStatesClassSharesThatSumToOneAndMatchTheBusyTime), and a member is no longer
// silent.
func TestResultStatesExternalDPGroupClassSharesAtItsSlowestRank(t *testing.T) {
	stdout, _ := runAgentXReplay(t, "--concurrency", "4", "--scenarios", "testdata/scenarios",
		"--scenario", "agentx-dsv41-flash-h100-2x-tp8-dspark5-dp2-extlb.yaml", "--num-instances", "1")
	insts := instanceFigures(t, string(stdout))
	if len(insts) != 2 {
		t.Fatalf("external dp=2 runs one instance per rank, got %d instances: %v", len(insts), insts)
	}
	var windows []float64
	for _, id := range []string{"instance_0", "instance_1"} {
		b := insts[id]
		mw, ok := b["measured_window"].(map[string]any)
		if !ok {
			t.Fatalf("%s states no measured window: %v", id, b)
		}
		own, ok := mw["class_shares"].(map[string]any)
		if !ok || len(own) == 0 {
			t.Fatalf("%s's own ledger states no class shares; every rank records its own steps now: %v", id, mw)
		}
		// The per-instance invariant: each phase's class seconds, summed, are the busy time
		// the busy figure states over the same window (the same steps, same intervals).
		var seconds float64
		for _, v := range own {
			seconds += v.(map[string]any)["seconds"].(float64)
		}
		busy := mw["busy_share"].(float64)
		if busy <= 0 || seconds <= 0 {
			t.Fatalf("%s: no busy time or no class time: busy %v, seconds %v", id, busy, seconds)
		}
		windows = append(windows, seconds/busy)
	}
	if math.Abs(windows[0]-windows[1]) > 1e-9*windows[0] {
		t.Errorf("the instances' class seconds / busy_share differ (%v vs %v): the steps are not the busy ledger's", windows[0], windows[1])
	}
	c, _ := resultValue(resultDoc(t, string(stdout)), "reports.engine.cluster")
	cluster, ok := c.(map[string]any)["class_shares"].(map[string]any)
	if !ok || len(cluster) == 0 {
		t.Fatalf("the external-DP run's cluster block states no class shares: %v", c)
	}
	// The cluster figure is the group's slowest-rank reduction, which is no longer any one
	// instance's own figures. One replica's group steps cover each rank's steps and fit in
	// the window, so the cluster's class seconds are at least every rank's own and at most
	// the one window: summing the member's own ledger again, or the leader's instead of the
	// group's, moves the sum out of that range.
	var clusterS float64
	for _, v := range cluster {
		clusterS += v.(map[string]any)["seconds"].(float64)
	}
	for _, id := range []string{"instance_0", "instance_1"} {
		var s float64
		for _, v := range insts[id]["measured_window"].(map[string]any)["class_shares"].(map[string]any) {
			s += v.(map[string]any)["seconds"].(float64)
		}
		if clusterS < s*(1-1e-9) {
			t.Errorf("the cluster's %v s are fewer than %s's own %v s", clusterS, id, s)
		}
	}
	if clusterS > windows[0]*(1+1e-9) {
		t.Errorf("the cluster's %v s exceed the one replica's %v s window", clusterS, windows[0])
	}
}
