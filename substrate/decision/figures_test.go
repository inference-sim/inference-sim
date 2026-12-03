package decision_test

import (
	"math"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/decision"
	"github.com/inference-sim/inference-sim/substrate/load"
)

func TestParametersOfAGraphReproduceTheTrainingTableForDeepSeekR1(t *testing.T) {
	data, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	g, err := data.Model("deepseek-r1-0528")
	if err != nil {
		t.Fatal(err)
	}
	total, active, err := decision.ParametersOfGraph(g)
	if err != nil {
		t.Fatal(err)
	}
	// 671.03 and 36.63 billion: the figures of the training table (experiments' l2_context.json), counted the same way
	if math.Abs(total-671.03) > 0.01 || math.Abs(active-36.63) > 0.01 {
		t.Errorf("deepseek-r1-0528: %.3f and %.3f billion, want 671.03 and 36.63", total, active)
	}
}
