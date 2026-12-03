package cmd

import (
	"encoding/json"
	"fmt"
	"gopkg.in/yaml.v3"
	"math"
	"os"
	"slices"
	"sort"
	"strconv"
	"strings"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/result"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/trace"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/workload"
	"github.com/inference-sim/inference-sim/substrate/decision"
	"github.com/inference-sim/inference-sim/substrate/load"
)

// The decision stage's models were fitted with seven case figures for every point whose model had them:
// the log total and active parameters of the model, the HBM, bandwidth and FP8 rate of the chip, and the
// log input and output lengths of the workload. Every figure is derived from a document that already states
// it (#2776, design SIM-19), by one function, caseFiguresOf, which `blis front` and the training table's
// writer (`blis front figures`) both call, so training and use cannot diverge:
//
//   - the model's figures are counted from the catalog's graph of the model the Result names, and the
//     chip's are the catalog's chip entry (decision.ParametersOfGraph, decision.ChipFiguresOf);
//   - the lengths come from the Result's workload: the catalog preset it ran, its --prompt-tokens and
//     --output-tokens (or their defaults), or, for a replayed trace, the request records the Result holds, and
//     when it holds none the trace's own records;
//   - nothing overrides them: the artifact's case_context is a record of what the stage was fitted on and never an
//     input, and the former --context flag is refused.
//
// A figure that cannot be derived is an error that names it, never a silent NaN. One case is missing on
// purpose, because the training rows were missing there too: the lengths of an agentic replay, which has no
// fixed length (the agentic training rows have none).

// caseFiguresOf is the one function that computes the seven case figures of a point.
func caseFiguresOf(data *load.Data, in *result.Input, fr *result.Frame, rows []result.RequestRow) (decision.CaseFigures, error) {
	nan := math.NaN()
	f := decision.CaseFigures{MTot: nan, MAct: nan, CHBM: nan, CBW: nan, CFP8: nan, LISL: nan, LOSL: nan}
	modelName, chipName := in.Scenario.Model, in.Scenario.Cluster.Hardware
	var why []string
	if g, err := data.Model(modelName); err != nil {
		why = append(why, fmt.Sprintf("model %q is not in the catalog (%v)", modelName, err))
	} else if f.MTot, f.MAct, err = decision.LogParameters(g); err != nil {
		why = append(why, fmt.Sprintf("model %q: %v", modelName, err))
	}
	if c, err := data.Chip(chipName); err != nil {
		why = append(why, fmt.Sprintf("chip %q is not in the catalog (%v)", chipName, err))
	} else if cf, err := decision.ChipFiguresOf(c); err != nil {
		why = append(why, err.Error())
	} else {
		f.CHBM, f.CBW, f.CFP8 = cf.HBMGB, cf.BWTBs, cf.FP8PFlops
	}
	isl, osl, fixed, lenWhy := workloadLengths(data, in, fr, rows)
	switch {
	case fixed:
		f.LISL, f.LOSL = isl, osl
	case lenWhy != "":
		why = append(why, lenWhy)
	}
	missing := f.Missing()
	if lenWhy == "" && !fixed { // an agentic replay: no fixed length, missing as in the training rows
		missing = slices.DeleteFunc(missing, func(s string) bool { return s == "lisl" || s == "losl" })
	}
	if len(missing) > 0 {
		return f, fmt.Errorf("the case figures %s cannot be derived (%s); they come from the catalog's model and chip and from the Result's workload, and `blis front` takes no --context", strings.Join(missing, ", "), strings.Join(why, "; "))
	}
	return f, nil
}

// workloadLengths is the log input and output length of the workload a Result states. fixed is false
// with an empty reason for a workload that has no fixed length (an agentic replay), and with a reason when the
// lengths cannot be read from the Result.
func workloadLengths(data *load.Data, in *result.Input, fr *result.Frame, rows []result.RequestRow) (isl, osl float64, fixed bool, why string) {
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
		case b.Replay != nil:
			return 0, 0, false, ""
		case b.Trace != nil:
			return lengthsOfTrace(b.Trace, rows)
		case b.Shape != "":
			wl, err := readCatalogPresetWorkload(b.Shape, data)
			if err != nil || wl.PromptTokensMean <= 0 || wl.OutputTokensMean <= 0 {
				return 0, 0, false, fmt.Sprintf("the workload shape %q states no input and output length", b.Shape)
			}
			return math.Log(float64(wl.PromptTokensMean)), math.Log(float64(wl.OutputTokensMean)), true, ""
		}
	}
	for _, o := range in.Options {
		switch o.Name {
		case "agentic-scenario":
			return 0, 0, false, ""
		case "workload-spec", "trace-data":
			if isl, osl, ok := lengthsOfRows(rows); ok {
				return isl, osl, true, ""
			}
			return 0, 0, false, fmt.Sprintf("the run read its workload from --%s, which states no single input and output length, and the Result holds no request records to take them from", o.Name)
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

// lengthsOfRows is the log of the mean prompt length and of the mean output length of the Result's request rows outside the warm-up,
// and false when there are none with both.
func lengthsOfRows(rows []result.RequestRow) (isl, osl float64, ok bool) {
	var p, o float64
	n := 0
	for _, r := range rows {
		if r.Phase == result.PhaseWarmup || r.PromptTokens <= 0 || r.OutputTokens <= 0 {
			continue
		}
		p += float64(r.PromptTokens)
		o += float64(r.OutputTokens)
		n++
	}
	if n == 0 {
		return 0, 0, false
	}
	return math.Log(p / float64(n)), math.Log(o / float64(n)), true
}

// lengthsOfTrace is the lengths of a replayed trace: the request records the Result holds, or, when it holds none, the records of
// the trace file it names. Neither is a guess: when neither is readable the figures are refused by name.
func lengthsOfTrace(ref *workload.TraceRef, rows []result.RequestRow) (isl, osl float64, fixed bool, why string) {
	if isl, osl, ok := lengthsOfRows(rows); ok {
		return isl, osl, true, ""
	}
	f, err := os.Open(ref.Data)
	if err != nil {
		return 0, 0, false, fmt.Sprintf("the workload is the trace %q, whose request records the Result does not hold and the file cannot be read (%v)", ref.Data, err)
	}
	defer func() { _ = f.Close() }()
	recs, err := trace.ReadRecords(f)
	if err != nil {
		return 0, 0, false, fmt.Sprintf("the workload is the trace %q, which cannot be read (%v)", ref.Data, err)
	}
	var p, o float64
	n := 0
	for _, r := range recs {
		if r.Phase == string(result.PhaseWarmup) || r.InputTokens+r.PrefixLength <= 0 || r.OutputTokens <= 0 {
			continue
		}
		p += float64(r.PrefixLength + r.InputTokens)
		o += float64(r.OutputTokens)
		n++
	}
	if n == 0 {
		return 0, 0, false, fmt.Sprintf("the workload is the trace %q, which holds no measured request with an input and an output length", ref.Data)
	}
	return math.Log(p / float64(n)), math.Log(o / float64(n)), true, ""
}

// contextRemoved is the message of the removed --context flag, for one release: where each figure now comes from.
const contextRemoved = "The model's m_tot and m_act are counted from the catalog's graph of the Result's scenario model; the chip's c_hbm, c_bw and " +
	"c_fp8 are the catalog's entry for its cluster hardware; lisl and losl come from the Result's workload (a catalog shape, its " +
	"--prompt-tokens and --output-tokens, or the request records of a replayed trace). A model or chip the catalog does not hold is " +
	"refused by name, as `blis run` does; add it to the catalog, or point --catalog at yours. `blis front figures RESULT...` prints the figures."

// frontCatalog opens the catalog alone, with the flags' path and overlays, once, and parses the graphs of the named models only: `blis front` and `blis front figures` read a model's graph
// and a chip's entry and nothing of the registry.
func frontCatalog(models ...string) (*load.Data, error) {
	o := dataOptions()
	key := fmt.Sprintf("%q", []any{o.Catalog, o.CatalogOverlays, models})
	if frontCatalogData != nil && frontCatalogFor == key {
		return frontCatalogData, nil
	}
	d, err := load.OpenCatalog(o, models...)
	if err != nil {
		return nil, fmt.Errorf("the catalog: %w", err)
	}
	frontCatalogData, frontCatalogFor = d, key
	return d, nil
}

var (
	frontCatalogData *load.Data
	frontCatalogFor  string
)

// modelsOf reads the scenario model each Result or refusal document names, without parsing the rest of it, so the catalog is opened for
// those models' graphs alone. A document it cannot read is left to readFrontPoint, which says why.
func modelsOf(files []string) []string {
	seen := map[string]bool{}
	var out []string
	for _, f := range files {
		raw, err := os.ReadFile(f)
		if err != nil {
			continue
		}
		var doc struct {
			Input struct {
				Scenario struct {
					Model string `yaml:"model" json:"model"`
				} `yaml:"scenario" json:"scenario"`
			} `yaml:"input" json:"input"`
		}
		// JSON first: it skips what it does not read, where YAML parses the whole document, and a Result is JSON unless the run asked for YAML.
		if json.Unmarshal(raw, &doc) != nil {
			doc.Input.Scenario.Model = ""
			if yaml.Unmarshal(raw, &doc) != nil {
				continue
			}
		}
		if doc.Input.Scenario.Model != "" && !seen[doc.Input.Scenario.Model] {
			seen[doc.Input.Scenario.Model] = true
			out = append(out, doc.Input.Scenario.Model)
		}
	}
	sort.Strings(out)
	return out
}
