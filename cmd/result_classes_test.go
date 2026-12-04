package cmd

// NOTE: mutates package-level CLI vars through runAgentXReplay; no t.Parallel().

import (
	"math"
	"testing"

	"github.com/inference-sim/inference-sim/sim"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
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

// decodeBatch is a one-request decode step: four tokens past a fully computed prompt, so the
// ledger files the step as decode (PhaseOf, BusyOf).
func decodeBatch() engine.Batch {
	return engine.Batch{Reqs: []engine.Scheduled{{ID: "r", Tokens: 4, PromptLen: 2, Computed: 2}}}
}

// testLedger records one decode step of classNanos nanoseconds over [startUs, endUs).
func testLedger(startUs, endUs int64, classNanos map[string]int64) *sim.ClassLedger {
	l := &sim.ClassLedger{}
	l.RecordNanos(decodeBatch(), classNanos, startUs, endUs)
	return l
}

// The cluster figure counts each data-parallel lockstep replica at its slowest rank -- the rank
// whose measured class time over the window is the greatest -- and each independent instance on
// its own (design section 9.5, VAL-16: a data-parallel group reports the slowest rank's classes),
// so a replica's lockstep step is counted once, not once per rank (#2758).
func TestClusterClassSharesCountEachDPReplicaAtItsSlowestRank(t *testing.T) {
	// One replica of two ranks: rank 0's step is the slower (2s against 1s), so the replica
	// counts at rank 0; an independent instance counts its own 1s.
	rank0 := testLedger(0, 2_000_000, map[string]int64{"matmul": 1_500_000_000, "nccl": 500_000_000})
	rank1 := testLedger(0, 1_000_000, map[string]int64{"matmul": 800_000_000, "nccl": 200_000_000})
	solo := testLedger(0, 1_000_000, map[string]int64{"matmul": 1_000_000_000})

	picked := slowestRanks([][]*sim.ClassLedger{{rank0, rank1}, {solo}}, 0, 10_000_000)
	if len(picked) != 2 || picked[0] != rank0 || picked[1] != solo {
		t.Fatalf("the cluster counts one engine per group, the slowest rank's: got %d", len(picked))
	}
	fig := classFigures(picked, 0, 10_000_000)
	d, ok := fig[sim.PhaseDecode].(map[string]any)
	if !ok {
		t.Fatalf("the cluster figure states no decode phase: %v", fig)
	}
	if d["steps"].(float64) != 2 || d["seconds"].(float64) != 3 {
		t.Errorf("the cluster's decode phase counts 2 steps and 3s (rank 0's 2s beside the solo's 1s), got %v", d)
	}
	sh := d["shares"].(map[string]float64)
	if math.Abs(sh["matmul"]-2.5/3) > 1e-6 || math.Abs(sh["nccl"]-0.5/3) > 1e-6 {
		t.Errorf("the cluster's decode shares are the slowest rank's beside the solo's: %v", sh)
	}
}

// The slowest rank is measured over the report's window: a rank that ran longer outside it does
// not take the replica's place, and an even race keeps the first rank (rank order is the tiebreak).
func TestSlowestRanksWindowAndTiebreak(t *testing.T) {
	// Rank 0 is the slower inside the window [0, 2s); rank 1 runs only after it.
	rank0 := testLedger(0, 2_000_000, map[string]int64{"matmul": 2_000_000_000})
	rank1 := testLedger(5_000_000, 5_500_000, map[string]int64{"matmul": 1_000_000_000})

	if picked := slowestRanks([][]*sim.ClassLedger{{rank0, rank1}}, 0, 2_000_000); len(picked) != 1 || picked[0] != rank0 {
		t.Fatalf("the window's slowest rank is rank 0, got %v", picked)
	}

	// An even race keeps the first rank.
	even0 := testLedger(0, 1_000_000, map[string]int64{"matmul": 1_000_000_000})
	even1 := testLedger(0, 1_000_000, map[string]int64{"matmul": 1_000_000_000})
	if picked := slowestRanks([][]*sim.ClassLedger{{even0, even1}}, 0, 2_000_000); len(picked) != 1 || picked[0] != even0 {
		t.Fatalf("an even race keeps the first rank, got %v", picked)
	}
}
