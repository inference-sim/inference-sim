package decision_test

import (
	"math"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/decision"
	"github.com/inference-sim/inference-sim/substrate/load"
)

// The artifact's case_context is a record of the figures its models were fitted on, and the figures `blis front` derives are the
// function's output for the same model and chip (#2776). So for every model and chip the artifact holds, the record equals what the
// function derives from the catalog now: a table written with other figures than the stage derives would show here.
func TestTheArtifactsCaseContextIsWhatTheFunctionDerivesForEveryModelAndChip(t *testing.T) {
	data, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	_, art, err := decision.LoadShipped(decision.DefaultEpsilon)
	if err != nil {
		t.Fatal(err)
	}
	cc := art.CaseContext
	if cc == nil || len(cc.Models) == 0 || len(cc.Chips) == 0 {
		t.Fatal("the shipped artifact states no case context")
	}
	models, chips := 0, 0
	for key, m := range cc.Models {
		for _, name := range m.Names {
			g, err := data.Model(name)
			if err != nil {
				t.Errorf("model %q (%s): %v", key, name, err)
				continue
			}
			mTot, mAct, err := decision.LogParameters(g)
			if err != nil {
				t.Errorf("model %q (%s): %v", key, name, err)
				continue
			}
			if m.LogTotalB == nil || m.LogActiveB == nil {
				t.Errorf("model %q records no size, and the function derives %.4f, %.4f from %s", key, mTot, mAct, name)
				continue
			}
			if math.Abs(*m.LogTotalB-mTot) > 1e-9 || math.Abs(*m.LogActiveB-mAct) > 1e-9 {
				t.Errorf("model %q (%s): the artifact records m_tot %.9f, m_act %.9f; the function derives %.9f, %.9f", key, name, *m.LogTotalB, *m.LogActiveB, mTot, mAct)
			}
			models++
		}
	}
	for key, c := range cc.Chips {
		for _, name := range append([]string{key}, c.Names...) {
			chip, err := data.Chip(name)
			if err != nil {
				continue // a training name that is not a catalog name carries its catalog names beside it
			}
			f, err := decision.ChipFiguresOf(chip)
			if err != nil {
				t.Errorf("chip %q (%s): %v", key, name, err)
				continue
			}
			if math.Abs(f.HBMGB-c.HBMGB) > 1e-9 || math.Abs(f.BWTBs-c.BWTBs) > 1e-9 || math.Abs(f.FP8PFlops-c.FP8PFlops) > 1e-9 {
				t.Errorf("chip %q (%s): the artifact records %v, %v, %v; the function derives %v, %v, %v", key, name, c.HBMGB, c.BWTBs, c.FP8PFlops, f.HBMGB, f.BWTBs, f.FP8PFlops)
			}
			chips++
		}
	}
	if models < 15 || chips < 6 {
		t.Errorf("the check covered %d models and %d chips; the artifact holds more", models, chips)
	}
}
