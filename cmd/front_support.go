package cmd

import (
	"fmt"
	"math"
	"sort"
	"strings"

	"gopkg.in/yaml.v3"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/result"
	"github.com/inference-sim/inference-sim/substrate/decision"
)

// Dimension classes of `blis front` (design §15.1, DEC-5). For each dimension along which the points of a
// case differ, the report says whether the stage's training varied it:
//
//	(a) it varied in training: no flag;
//	(b) it did not, but the simulator models it with the upstream's own code (the router configuration and
//	    the scheduler settings): the stage may flatten the differences the simulator carries, so for each pair
//	    that differs only along class (b) dimensions the report gives the simulator's own verdict beside the
//	    stage's and marks the pair where they disagree;
//	(c) neither, as for an instance count training did not vary: the verdicts are marked extrapolated.
//
// The command never refuses on account of a class. The classes need the artifact's training support; an
// artifact that records none is classified nowhere, and the report is what it was.
const (
	classTrained  = "a"
	classUpstream = "b"
	classNeither  = "c"
)

// upstreamModelled are the dimensions the simulator models with the upstream's own code (the simulator's
// surface list, design §7.5), with the words the report uses.
var upstreamModelled = map[string]string{
	"router":    "not varied in training; carried by the simulator's upstream router model",
	"scheduler": "not varied in training; carried by the simulator's upstream scheduler model",
}

const extrapolatedNote = "not varied in training and not modelled by upstream code; the verdicts that rest on it are extrapolated"

// schedulerKeys are the engine settings that choose the scheduler.
var schedulerKeys = []string{"scheduling_policy", "scheduler_cls", "async_scheduling"}

// frontDimension is one dimension along which the points of a case differ.
type frontDimension struct {
	Name         string `json:"name"`
	Class        string `json:"class"`
	Note         string `json:"note,omitempty"`
	Extrapolated bool   `json:"extrapolated,omitempty"`
	// Values are the point's value of the dimension, by point name.
	Values map[string]string `json:"values"`
}

// frontVerdictPair is, for a pair of points that differ only along class (b) dimensions and one front, the
// stage's verdict and the simulator's own, from its predicted objectives and the artifact's epsilon.
type frontVerdictPair struct {
	Front      string   `json:"front"`
	A          string   `json:"a"`
	B          string   `json:"b"`
	Dimensions []string `json:"dimensions"`
	// Stage is the stage's verdict: one point dominates the other with probability above one half, or neither does.
	Stage string `json:"stage_verdict"`
	// Simulator is the verdict of the simulator's predictions alone: a point is better on every objective of the
	// front by more than a factor 1 + epsilon, or neither is.
	Simulator string `json:"simulator_verdict"`
	Disagree  bool   `json:"disagree,omitempty"`
}

const (
	verdictADominates = "a_dominates_b"
	verdictBDominates = "b_dominates_a"
	verdictNeither    = "neither"
)

// frontDimensionValues is the point's value of each dimension, as text. A figure the Result does not state is "-".
func frontDimensionValues(engine result.Engine, in *result.Input, p decision.Point) map[string]string {
	num := func(v float64) string {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return "-"
		}
		return fmt.Sprintf("%.6g", v)
	}
	exp := func(v float64) string {
		if math.IsNaN(v) {
			return "-"
		}
		return num(math.Exp(v))
	}
	flag := func(v float64) string { return num(v) }
	d := map[string]string{
		"engine":                 engine.Kind,
		"layout_kind":            fmt.Sprint(p.Kind),
		"tp":                     exp(p.TP),
		"ep":                     exp(p.EP),
		"dp":                     exp(p.DP),
		"pd":                     flag(p.PD),
		"speculative":            flag(p.Spec),
		"max_num_seqs":           exp(p.Seqs),
		"max_num_batched_tokens": exp(p.Btok),
		"concurrency":            exp(p.LConc),
		"instances":              instanceCounts(in.Options),
		"router":                 routerValue(in),
		"scheduler":              schedulerValue(in),
	}
	return d
}

func instanceCounts(opts []result.Option) string {
	var parts []string
	for _, name := range []string{"num-instances", "prefill-instances", "decode-instances"} {
		for _, o := range opts {
			if o.Name == name {
				parts = append(parts, name+"="+o.Value)
			}
		}
	}
	if len(parts) == 0 {
		return "-"
	}
	return strings.Join(parts, ",")
}

// routerValue names the router configuration by what it is: its effective flags (the flag that names the configuration file is not
// one, its path being where the file lay) and the content hash of the configuration file and of each manifest, as the Result holds
// them. Two configurations with the same content and flags under different paths are the same setting. A file whose content the Result
// does not hold (a Result written before the simulator recorded router files) is known only by its path, and the value says so.
func routerValue(in *result.Input) string {
	r := in.Deployment.Router
	if r == nil {
		return "builtin"
	}
	sha := map[string]string{}
	for _, f := range in.Files {
		sha[f.Path] = f.SHA256
	}
	content := func(path string) string {
		if h, ok := sha[path]; ok {
			return "sha256:" + h
		}
		return "unrecorded:" + path
	}
	var flags, files []string
	cfg := r.EndpointPickerConfig
	for _, fl := range r.EPPFlags {
		if v, ok := strings.CutPrefix(fl, "--config-file="); ok {
			cfg = v
			continue
		}
		flags = append(flags, fl)
	}
	sort.Strings(flags)
	if cfg != "" {
		files = append(files, "config="+content(cfg))
	}
	var man []string
	for _, m := range r.Manifests {
		man = append(man, content(m))
	}
	sort.Strings(man)
	files = append(files, "manifests="+strings.Join(man, ","))
	return "flags=" + strings.Join(flags, " ") + ";" + strings.Join(files, ";")
}

// schedulerValue names the scheduler settings of the main pool's engine.
func schedulerValue(in *result.Input) string {
	var main *deployment.Pool
	for i := range in.Deployment.Pools {
		pl := &in.Deployment.Pools[i]
		if main == nil || pl.Role == deployment.RoleDecode {
			main = pl
		}
	}
	if main == nil {
		return "-"
	}
	n := main.Engine.Node()
	var parts []string
	for _, k := range schedulerKeys {
		if v, ok := engineScalar(n, k); ok {
			parts = append(parts, k+"="+v)
		}
	}
	if len(parts) == 0 {
		return "default"
	}
	return strings.Join(parts, ",")
}

func engineScalar(n *yaml.Node, key string) (string, bool) {
	for i := 0; n != nil && n.Kind == yaml.MappingNode && i+1 < len(n.Content); i += 2 {
		if n.Content[i].Value == key && n.Content[i+1].Kind == yaml.ScalarNode && n.Content[i+1].Tag != "!!null" {
			return n.Content[i+1].Value, true
		}
	}
	return "", false
}

// classOf is the class of a dimension that differs in a case, from the artifact's training support.
func classOf(sup *decision.TrainingSupport, dim string) (class, note string) {
	switch {
	case sup.Varied(dim):
		return classTrained, ""
	case upstreamModelled[dim] != "":
		return classUpstream, upstreamModelled[dim]
	}
	return classNeither, extrapolatedNote
}

// differingDims lists, sorted, the dimensions on which two points' values differ.
func differingDims(a, b map[string]string) []string {
	var out []string
	for _, n := range decision.SupportDimensions {
		if a[n] != b[n] {
			out = append(out, n)
		}
	}
	sort.Strings(out)
	return out
}

// frontSupportReport is the classification of a case, from the values of the points that state a configuration.
type frontSupportReport struct {
	Dimensions   []frontDimension
	Extrapolated bool
	// SimulatorOwn is rule R (design 15.1): every dimension along which the points differ, other than load, is class (b), and at least one
	// does. The case's front and order are then the simulator's own, with the stage's verdicts reported beside them.
	SimulatorOwn bool
	// ClassOf is the class of each dimension that differs between some pair.
	ClassOf map[string]string
	dims    map[string]map[string]string
}

// classifyCase classifies the dimensions along which the case's points differ. Points are those that state a
// configuration, in the order given. A nil support classifies nothing.
func classifyCase(sup *decision.TrainingSupport, names []string, dims map[string]map[string]string) *frontSupportReport {
	if sup == nil || len(names) < 2 {
		return nil
	}
	rep := &frontSupportReport{ClassOf: map[string]string{}, dims: dims}
	differs := map[string]bool{}
	for i := range names {
		for j := i + 1; j < len(names); j++ {
			for _, n := range differingDims(dims[names[i]], dims[names[j]]) {
				differs[n] = true
			}
		}
	}
	notes := map[string]string{}
	for _, n := range decision.SupportDimensions {
		if !differs[n] {
			continue
		}
		c, note := classOf(sup, n)
		rep.ClassOf[n], notes[n] = c, note
		if c == classNeither {
			rep.Extrapolated = true
		}
	}
	flagged, onlyB, anyB := false, true, false
	for n, c := range rep.ClassOf {
		flagged = flagged || c != classTrained
		if n != "concurrency" {
			onlyB = onlyB && c == classUpstream
			anyB = anyB || c == classUpstream
		}
	}
	rep.SimulatorOwn = onlyB && anyB
	if !flagged {
		// A case whose every difference was trained carries no flag, and its report is what it was.
		return nil
	}
	for _, n := range decision.SupportDimensions {
		if !differs[n] {
			continue
		}
		vals := map[string]string{}
		for _, name := range names {
			vals[name] = dims[name][n]
		}
		rep.Dimensions = append(rep.Dimensions, frontDimension{Name: n, Class: rep.ClassOf[n], Note: notes[n],
			Extrapolated: rep.ClassOf[n] == classNeither, Values: vals})
	}
	return rep
}

// pairClass returns the dimensions on which a pair differs, whether all are class (b), and whether any is class (c).
func (r *frontSupportReport) pairClass(a, b string) (dims []string, onlyB, anyC bool) {
	if r == nil {
		return nil, false, false
	}
	dims = differingDims(r.dims[a], r.dims[b])
	onlyB = len(dims) > 0
	for _, n := range dims {
		onlyB = onlyB && r.ClassOf[n] == classUpstream
		anyC = anyC || r.ClassOf[n] == classNeither
	}
	return dims, onlyB, anyC
}

// stageVerdict is the stage's verdict on a pair from its probabilities.
func stageVerdict(pab, pba float64) string {
	switch {
	case pab > 0.5:
		return verdictADominates
	case pba > 0.5:
		return verdictBDominates
	}
	return verdictNeither
}

// simulatorVerdict is the verdict of the simulator's predicted objectives alone, with the artifact's epsilon.
func simulatorVerdict(stage *decision.Stage, f decision.Front, a, b decision.Point) string {
	switch {
	case stage.PredictedDominance(f, a, b):
		return verdictADominates
	case stage.PredictedDominance(f, b, a):
		return verdictBDominates
	}
	return verdictNeither
}
