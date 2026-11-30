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
