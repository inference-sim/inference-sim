package cmd

import (
	"fmt"
	"math"
	"strconv"
	"strings"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/result"
	"github.com/inference-sim/inference-sim/substrate/decision"
)

// The decision stage's models were fitted with seven case figures for every point whose model had them:
// the log total and active parameters of the model, the HBM, bandwidth and FP8 rate of the chip, and the
// log input and output lengths of the workload. `blis front` gives a candidate the same figures, in the
// same units, so that its trees take the branches the training rows took:
//
//   - the model's and the chip's figures come from the artifact's case_context, which is the training
//     data's own table, found by the Result's scenario model and cluster hardware;
//   - the lengths come from the workload the Result states: its --prompt-tokens and --output-tokens, the
//     catalog preset it ran, or the flags' defaults when it ran a distribution without stating them;
//   - --context overrides any of them.
//
// A figure that none of these gives is an error that names it, never a silent NaN. Two cases are
// missing on purpose, because the training rows were missing there too: a model the training data
// holds without a size (its case_context entry has null), and the lengths of a replayed trace or an
// agentic workload, which have no fixed length (the agentic training rows have none).

// caseFigureNames are the figures, in the order errors name them.
var caseFigureNames = []string{"m_tot", "m_act", "c_hbm", "c_bw", "c_fp8", "lisl", "losl"}

func fillCaseFigures(p *decision.Point, name string, in *result.Input, fr *result.Frame, cc *decision.CaseContext, ctx map[string]caseContext) error {
	nan := math.NaN()
	p.MTot, p.MAct, p.CHBM, p.CBW, p.CFP8, p.LISL, p.LOSL = nan, nan, nan, nan, nan, nan, nan
	model, chip := in.Scenario.Model, in.Scenario.Cluster.Hardware
	allowed := map[string]bool{}
	var why []string
	if mf, ok := cc.Model(model); ok {
		if mf.LogTotalB != nil {
			p.MTot = *mf.LogTotalB
		} else {
			allowed["m_tot"] = true
		}
		if mf.LogActiveB != nil {
			p.MAct = *mf.LogActiveB
		} else {
			allowed["m_act"] = true
		}
	} else {
		why = append(why, fmt.Sprintf("model %q is not in the artifact's case context", model))
	}
	if cf, ok := cc.Chip(chip); ok {
		p.CHBM, p.CBW, p.CFP8 = cf.HBMGB, cf.BWTBs, cf.FP8PFlops
	} else {
		why = append(why, fmt.Sprintf("chip %q is not in the artifact's case context", chip))
	}
	isl, osl, fixed, lenWhy := workloadLengths(in, fr)
	switch {
	case fixed:
		p.LISL, p.LOSL = isl, osl
	case lenWhy == "":
		allowed["lisl"], allowed["losl"] = true, true
	default:
		why = append(why, lenWhy)
	}
	for _, key := range []string{"*", name} {
		if x, ok := ctx[key]; ok {
			x.apply(p)
		}
	}
	var missing []string
	for i, v := range []float64{p.MTot, p.MAct, p.CHBM, p.CBW, p.CFP8, p.LISL, p.LOSL} {
		if math.IsNaN(v) && !allowed[caseFigureNames[i]] {
			missing = append(missing, caseFigureNames[i])
		}
	}
	if len(missing) > 0 {
		return fmt.Errorf("the case figures %s cannot be filled for point %q (%s); the stage was fitted with them, so give them with --context "+
			`({"<name or *>": {"m_tot": ..., "c_hbm": ...}}: logs of billions of parameters for the model, GB, TB/s and PFLOP/s for the chip, logs of tokens for the lengths)`,
			strings.Join(missing, ", "), name, strings.Join(why, "; "))
	}
	return nil
}

// workloadLengths is the log input and output length of the workload a Result states. fixed is false
// with an empty reason for a workload that has no fixed length (a replayed trace, an agentic replay),
// and with a reason when the lengths cannot be read from the Result.
func workloadLengths(in *result.Input, fr *result.Frame) (isl, osl float64, fixed bool, why string) {
	opt := func(name string) (float64, bool) {
		for _, o := range in.Options {
			if o.Name == name {
				if v, err := strconv.ParseFloat(o.Value, 64); err == nil && v > 0 {
					return v, true
				}
			}
		}
		return 0, false
	}
	if b := generatorWorkload(fr.Generator); b != nil {
		switch {
		case b.Trace != nil || b.Replay != nil:
			return 0, 0, false, ""
		case b.Shape != "":
			wl, err := loadPresetWorkload(b.Shape)
			if err != nil || wl.PromptTokensMean <= 0 || wl.OutputTokensMean <= 0 {
				return 0, 0, false, fmt.Sprintf("the workload shape %q states no input and output length; run with --prompt-tokens and --output-tokens, or give lisl and losl", b.Shape)
			}
			return math.Log(float64(wl.PromptTokensMean)), math.Log(float64(wl.OutputTokensMean)), true, ""
		}
	}
	for _, o := range in.Options {
		if o.Name == "workload-spec" || o.Name == "trace-data" || o.Name == "agentic-scenario" {
			return 0, 0, false, fmt.Sprintf("the run read its workload from --%s, which states no single input and output length", o.Name)
		}
	}
	// A run that gave no token-length flag used the flags' defaults: those are its stated workload.
	p, ok := opt("prompt-tokens")
	if !ok {
		p = float64(defaultPromptMean)
	}
	o, ok := opt("output-tokens")
	if !ok {
		o = float64(defaultOutputMean)
	}
	return math.Log(p), math.Log(o), true, ""
}
