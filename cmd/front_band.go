package cmd

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"sort"

	"gopkg.in/yaml.v3"

	"github.com/inference-sim/inference-sim/substrate/band"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/result"
	"github.com/inference-sim/inference-sim/substrate/decision"
)

// estimateErrors is the caller's statement of the estimate's error against the detailed simulator, per
// objective, on the log scale (|log estimate - log run|), for a point, for a regime, or for every point ("*").
// blis front never computes it: the search that runs the calibration supplies it.
type estimateErrors map[string]decision.Objectives

func readEstimateErrors(path string) (estimateErrors, error) {
	if path == "" {
		return nil, nil
	}
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var raw map[string]frontObjectives
	dec := json.NewDecoder(bytes.NewReader(b))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&raw); err != nil {
		return nil, fmt.Errorf("--estimate-error %s: %w", path, err)
	}
	out := estimateErrors{}
	for k, v := range raw {
		for _, x := range []float64{v.X, v.I, v.T} {
			if math.IsNaN(x) || math.IsInf(x, 0) || x < 0 {
				return nil, fmt.Errorf("--estimate-error %s: the error for %q has %v, not a finite number of at least 0", path, k, x)
			}
		}
		out[k] = decision.Objectives{X: v.X, I: v.I, T: v.T}
	}
	return out, nil
}

// lookup finds the error of a point: by its name, else by its regime, else "*".
func (e estimateErrors) lookup(name, regime string) (decision.Objectives, bool) {
	for _, k := range []string{name, regime, "*"} {
		if k == "" {
			continue
		}
		if v, ok := e[k]; ok {
			return v, true
		}
	}
	return decision.Objectives{}, false
}

// bandReport is the output of blis front --band. The band is computed by substrate/band from the estimate's values and the
// errors alone: it reads no decision artifact. Front is present when run Results were given: the front read from the merged
// values (a run Result where there is one, the estimate's elsewhere), with every point certified on, off or open.
type bandReport struct {
	Kind          string `json:"kind"`
	SchemaVersion int    `json:"schema_version"`
	// Tolerance is the dominance tolerance, as a factor: log(1 + Tolerance) is the tau of the band.
	Tolerance float64     `json:"epsilon"`
	Points    []bandPoint `json:"points"`
	// RunOrder lists the points of the band of width 1 by increasing entry width: run them in this order and a search stopped
	// early has run the whole band of some width. Pending is RunOrder less the points already run.
	RunOrder []string `json:"run_order"`
	Pending  []string `json:"pending,omitempty"`
	// Excluded are points no band can be computed for: refusal documents.
	Excluded []bandExcluded `json:"excluded,omitempty"`
	Front    *frontReport   `json:"front,omitempty"`
}

type bandExcluded struct {
	Name   string `json:"name"`
	Reason string `json:"reason"`
}

type bandPoint struct {
	Name   string `json:"name"`
	Regime string `json:"regime,omitempty"`
	// EstimateError is the error bound used for the point, on the log scale.
	EstimateError frontObjectives `json:"estimate_error"`
	// EntryWidth is the least lambda at which the point is in the band of width 2*lambda*error: 0 for a point no other point beats
	// by more than the tolerance, and absent when no width admits it. InBand is whether it is in the band of width 1, the
	// theorem's. NoEstimate marks a point the estimate gave no value for: it cannot be ruled out, so it is in the band at width 0.
	EntryWidth *float64 `json:"entry_width"`
	InBand     bool     `json:"in_band"`
	NoEstimate string   `json:"no_estimate,omitempty"`
	// OnEstimateFront: no other point beats it by more than the tolerance in the estimate (entry width 0).
	OnEstimateFront bool `json:"on_estimate_front"`
	// Run is true when a run Result was given for the point.
	Run bool `json:"run,omitempty"`
}

type bandInput struct {
	name, regime, reason string
	value                band.Point
}

// readBandPoint reads a Result of the estimate for the band: its values and regime, nothing of its configuration.
func readBandPoint(path string, errs estimateErrors) (in bandInput, refusedAs string, err error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return in, "", err
	}
	var head refusal
	if err := yaml.Unmarshal(raw, &head); err != nil {
		return in, "", fmt.Errorf("not a Result or a refusal document: %w", err)
	}
	if head.Kind == "Refusal" {
		return bandInput{name: head.Name}, "the simulator refused it: " + head.Reason, nil
	}
	var r result.Result
	if err := result.Unmarshal(raw, &r); err != nil {
		return in, "", fmt.Errorf("not a Result this build reads: %w", err)
	}
	if r.Name == "" {
		return in, "", fmt.Errorf("the Result has no name")
	}
	in.name = r.Name
	if r.Evaluator != nil {
		in.regime = r.Evaluator.Regime
	}
	p, why := frontPointOf(&r)
	in.reason = why
	in.value.Value = band.Value{p.LogX, p.LogI, -p.LogT}
	eps, ok := errs.lookup(in.name, in.regime)
	if !ok {
		return in, "", fmt.Errorf("--estimate-error gives no error for the point %q, its regime %q or \"*\"", in.name, in.regime)
	}
	in.value.Eps = band.Value{eps.X, eps.I, eps.T}
	return in, "", nil
}

func runBand(w io.Writer, o frontOptions) error {
	if len(o.Files) == 0 {
		return fmt.Errorf("front: --band needs at least one Result of blis estimate")
	}
	errs, err := readEstimateErrors(o.EstimateError)
	if err != nil {
		return fmt.Errorf("front: %w", err)
	}
	if errs == nil {
		return fmt.Errorf("front: --band needs --estimate-error, the estimate's error per regime or point")
	}
	var inputs []bandInput
	out := bandReport{Kind: "BandReport", SchemaVersion: 1, Tolerance: o.Epsilon}
	seen := map[string]bool{}
	for _, f := range o.Files {
		in, refused, err := readBandPoint(f, errs)
		if err != nil {
			return fmt.Errorf("front: %s: %w", f, err)
		}
		if seen[in.name] {
			return fmt.Errorf("front: two documents name the point %q", in.name)
		}
		seen[in.name] = true
		if refused != "" {
			out.Excluded = append(out.Excluded, bandExcluded{Name: in.name, Reason: refused})
			continue
		}
		inputs = append(inputs, in)
	}
	pts := make([]band.Point, len(inputs))
	for i, in := range inputs {
		pts[i] = in.value
		if in.reason != "" {
			pts[i].Value = band.Value{math.NaN(), math.NaN(), math.NaN()}
		}
	}
	tau := math.Log(1 + o.Epsilon)
	entry := band.Entry(pts, tau)
	runNames, err := runResultNames(o.Runs)
	if err != nil {
		return fmt.Errorf("front: %w", err)
	}
	for n := range runNames {
		if !seen[n] {
			return fmt.Errorf("front: --runs gives a Result for %q, which is not a point of the case", n)
		}
	}
	for i, in := range inputs {
		bp := bandPoint{Name: in.name, Regime: in.regime, NoEstimate: in.reason, OnEstimateFront: pts[i].HasEstimate() && entry[i] == 0, Run: runNames[in.name],
			EstimateError: frontObjectives{X: in.value.Eps[0], I: in.value.Eps[1], T: in.value.Eps[2]}}
		if !math.IsInf(entry[i], 1) {
			v := entry[i]
			bp.EntryWidth = &v
		}
		bp.InBand = entry[i] <= 1
		out.Points = append(out.Points, bp)
	}
	order := band.Order(entry, 1)
	sort.SliceStable(order, func(a, b int) bool {
		if entry[order[a]] != entry[order[b]] {
			return entry[order[a]] < entry[order[b]]
		}
		return inputs[order[a]].name < inputs[order[b]].name
	})
	for _, i := range order {
		out.RunOrder = append(out.RunOrder, inputs[i].name)
		if !runNames[inputs[i].name] {
			out.Pending = append(out.Pending, inputs[i].name)
		}
	}
	if len(o.Runs) > 0 {
		files := append([]string(nil), o.Runs...)
		for _, f := range o.Files {
			in, refused, _ := readBandPoint(f, errs)
			if refused != "" || !runNames[in.name] {
				files = append(files, f)
			}
		}
		fo := o
		fo.Band, fo.Runs, fo.Files = false, nil, files
		if err := buildFront(fo, func(r frontReport) error { out.Front = &r; return nil }); err != nil {
			return err
		}
	}
	return writeJSON(w, out)
}

// runResultNames reads the names of the run Results given with --runs.
func runResultNames(paths []string) (map[string]bool, error) {
	names := map[string]bool{}
	for _, p := range paths {
		raw, err := os.ReadFile(p)
		if err != nil {
			return nil, err
		}
		var head refusal
		if err := yaml.Unmarshal(raw, &head); err != nil {
			return nil, fmt.Errorf("%s: %w", p, err)
		}
		if head.Name == "" {
			return nil, fmt.Errorf("%s: the Result has no name", p)
		}
		if names[head.Name] {
			return nil, fmt.Errorf("two --runs documents name the point %q", head.Name)
		}
		names[head.Name] = true
	}
	return names, nil
}
