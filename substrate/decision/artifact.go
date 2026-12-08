package decision

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io/fs"
	"math"
	"os"
	"regexp"
	"sort"
	"strings"
)

// ArtifactKind and the schema versions identify the artifact.json document. Version 1 holds one
// model per front, the simulator model. Version 2 adds a fallback model per front, for the pairs
// the simulator does not answer (DEC-3); it is the version an artifact is written in.
const (
	ArtifactKind            = "DecisionArtifact"
	ArtifactVersion         = 1
	ArtifactVersionFallback = 2
	// ArtifactVersionCertified is version 2 with the certification bounds: for each front, the one bound
	// on the simulator's separating error that a pair's predicted margin must exceed to be certified.
	ArtifactVersionCertified = 3
	// ArtifactVersionObjectiveBounds is version 3 with the bounds of Theorem 1's own form: for each front and
	// workload regime, one bound for each objective of the front (design 15.7). Version 3 is still read, its
	// one bound standing for every objective in every regime.
	ArtifactVersionObjectiveBounds = 4
)

// DefaultEpsilon is the dominance tolerance the dashboard and blis front use unless told another.
// An artifact fitted with a different one is refused (DEC-5).
const DefaultEpsilon = 0.05

// Artifact is artifact.json: what a fit of the stage records beside its models (DEC-5).
type Artifact struct {
	Kind          string `json:"kind"`
	SchemaVersion int    `json:"schema_version"`
	// Evaluator names the evaluator whose values the stage was fitted to (design 15.5): "run" for blis run and blis replay, "estimate" for
	// blis estimate. A Result from another evaluator gets no output from the stage. An artifact that names none was fitted to run's values.
	Evaluator string `json:"evaluator,omitempty"`
	// Epsilon is the dominance tolerance of the training labels.
	Epsilon float64 `json:"epsilon"`
	// TrainingDataHash is the content hash of the training data, "sha256:" and 64 hex digits.
	TrainingDataHash string `json:"training_data_hash"`
	// RoleCounts counts the training units by role (design §10.2): fit, select, validate.
	RoleCounts RoleCounts `json:"role_counts"`
	// WriterCommit is the commit (40 hex digits) of the writer script that produced the models.
	WriterCommit string `json:"writer_commit"`
	// Features are the model inputs, in order. Every name is one of StageFeatureNames.
	Features []string `json:"features"`
	// FallbackMasked names the features the fallback models never read: the simulator's
	// differences. They were missing in every training row of the fallback, and the stage passes
	// them as missing. Version 2 requires it; version 1 has no fallback and must not have it.
	FallbackMasked []string `json:"fallback_masked_features,omitempty"`
	// Certification holds the bounds of each front (versions 3 and 4). A version 1 or 2 artifact has none and certifies nothing.
	Certification *Certification `json:"certification,omitempty"`
	// CaseContext holds, for the models and chips of the training data, the case figures the models were fitted on (m_tot, m_act, c_hbm,
	// c_bw, c_fp8), so that `blis front` gives a candidate exactly the figures its model and chip had in training. Nil in an artifact that
	// does not state them: the figures must then come from --context.
	CaseContext *CaseContext `json:"case_context,omitempty"`
	// TrainingSupport records each configuration dimension that varied within the training cases, with its range (DEC-5). Nil in an
	// artifact that does not record it: `blis front` then classifies no dimension. An empty set is a record that nothing varied.
	TrainingSupport *TrainingSupport `json:"training_support,omitempty"`
	// Chosen records the forms and settings the select units chose; free-form.
	Chosen map[string]any `json:"chosen,omitempty"`
}

// SupportDimensions are the configuration dimensions a training support may name, and that `blis front` compares between the points of
// a case: the engine, the layout kind, the parallel degrees of the main pool, prefill-decode disaggregation, speculative decoding, the
// engine's batch limits, the concurrency, the instance counts, the router configuration and the scheduler settings.
var SupportDimensions = []string{"engine", "layout_kind", "tp", "ep", "dp", "pd", "speculative", "max_num_seqs", "max_num_batched_tokens",
	"concurrency", "instances", "router", "scheduler"}

// TrainingSupport is the set of configuration dimensions that varied within the training cases. A dimension that is a key varied; one that
// is not did not.
type TrainingSupport struct {
	Dimensions map[string]DimSupport `json:"dimensions"`
}

// DimSupport is the range a varied dimension took in training: Min and Max for a numeric one, Values for a categorical one.
type DimSupport struct {
	Min    *float64 `json:"min,omitempty"`
	Max    *float64 `json:"max,omitempty"`
	Values []string `json:"values,omitempty"`
}

// Varied reports whether the dimension varied in training. It is false for every dimension of an artifact that records no support.
func (t *TrainingSupport) Varied(dim string) bool {
	if t == nil {
		return false
	}
	_, ok := t.Dimensions[dim]
	return ok
}

func (t *TrainingSupport) validate() []string {
	if t == nil {
		return nil
	}
	known := map[string]bool{}
	for _, n := range SupportDimensions {
		known[n] = true
	}
	var bad []string
	for k, d := range t.Dimensions {
		switch {
		case !known[k]:
			bad = append(bad, fmt.Sprintf("training_support names %q, which is not a dimension blis front compares", k))
		case d.Min == nil && d.Max == nil && len(d.Values) == 0:
			bad = append(bad, fmt.Sprintf("training_support dimension %q states no range: a dimension that varied has a min and max or its values", k))
		case (d.Min == nil) != (d.Max == nil):
			bad = append(bad, fmt.Sprintf("training_support dimension %q states one end of its range", k))
		case d.Min != nil && (math.IsNaN(*d.Min) || math.IsNaN(*d.Max) || *d.Min > *d.Max):
			bad = append(bad, fmt.Sprintf("training_support dimension %q has the range %v to %v", k, *d.Min, *d.Max))
		}
	}
	return bad
}

// Strata of a pair, the groups a version 4 bound is estimated in: a workload regime and a pair kind, written "regime/kind". The separating error
// of a simulator is an order of magnitude larger on a trace or agentic workload than on a fixed-length one, and larger for pairs that differ in
// several settings than for pairs that differ in one, so a pool of them sets every bound by the worse.
const (
	// RegimeFixedLength: both points of the pair state the input and output lengths of their workload.
	RegimeFixedLength = "fixed_length"
	// RegimeOther: at least one point states no lengths (a replayed trace or an agentic workload).
	RegimeOther = "other"
	// KindOneSetting: the two points have the same engine and differ in at most one setting (layout kind, a parallel degree, disaggregation,
	// speculation, a batch limit or the prefill share).
	KindOneSetting = "one_setting"
	// KindSeveral: any other pair of one case.
	KindSeveral = "several"
)

// Strata are the four strata of a version 4 certification.
var Strata = []string{RegimeFixedLength + "/" + KindOneSetting, RegimeFixedLength + "/" + KindSeveral, RegimeOther + "/" + KindOneSetting, RegimeOther + "/" + KindSeveral}

// Certification is what makes a pair certifiable (design 15.7). Theorem 1 of the paper says a pair's predicted
// relation is the true one when, on every objective, the difference of the two points' separating errors is
// below the predicted margin on that objective. The artifact holds, for each front and stratum, one bound
// for each objective of the front: the (1 - Alpha) quantile of the objective's separating error over the training
// pairs, at one level for all objectives chosen so that at most Alpha of the pairs have an error above its bound
// on some objective. Dominance is certified when every objective's margin exceeds its bound, non-dominance when
// one objective's does. The training pairs are every pair of points of a case with different configurations at
// the same concurrency, from training rows only (DEC-2). A version 3 artifact has the one bound per front instead:
// the quantile of the largest separating error over the objectives, of pairs measured to dominate.
type Certification struct {
	Alpha    float64 `json:"alpha"`
	MinPairs int     `json:"min_pairs"`
	// Fronts is keyed by front name; each of the four is present.
	Fronts map[string]FrontBound `json:"fronts"`
}

// FrontBound is one front's bound. In a version 3 artifact Bound is the one bound, null when fewer than
// MinPairs training pairs were eligible: nothing is certified on that front. In a version 4 artifact Bound is
// absent and Strata holds the bounds of each stratum.
type FrontBound struct {
	Bound  *float64                `json:"bound"`
	Pairs  int                     `json:"pairs"`
	Strata map[string]StratumBound `json:"strata,omitempty"`
}

// StratumBound is the bound of one stratum on one front (version 4): Bounds names each objective of
// the front ("X", "I", "T") and is null when too few training pairs were of the stratum, so that
// nothing of the stratum is certified. Pairs counts the training pairs behind it.
type StratumBound struct {
	Bounds map[string]float64 `json:"bounds"`
	Pairs  int                `json:"pairs"`
}

// CaseContext is the case figures of the training data, by model and by chip, as the training table states them.
type CaseContext struct {
	Models map[string]ModelFigures `json:"models"`
	Chips  map[string]ChipFigures  `json:"chips"`
}

// ModelFigures are a model's log total and log active parameters (billions). A null figure is one the training data did not have for the
// model: the trees were fitted with it missing, so a candidate of this model takes it as missing too. Names are the catalog names of the
// model that this entry stands for (the entry's key is the training data's own name for it).
type ModelFigures struct {
	LogTotalB  *float64 `json:"m_tot"`
	LogActiveB *float64 `json:"m_act"`
	Names      []string `json:"names,omitempty"`
}

// ChipFigures are a chip's HBM (GB), HBM bandwidth (TB/s) and dense FP8 rate (PFLOP/s), as the training data states them (not logs).
type ChipFigures struct {
	HBMGB     float64  `json:"c_hbm"`
	BWTBs     float64  `json:"c_bw"`
	FP8PFlops float64  `json:"c_fp8"`
	Names     []string `json:"names,omitempty"`
}

// Model finds the figures of a model by the training data's name for it or by a catalog name.
func (c *CaseContext) Model(name string) (ModelFigures, bool) {
	if c == nil {
		return ModelFigures{}, false
	}
	if m, ok := c.Models[name]; ok {
		return m, true
	}
	for _, m := range c.Models {
		for _, n := range m.Names {
			if n == name {
				return m, true
			}
		}
	}
	return ModelFigures{}, false
}

// Chip finds the figures of a chip by the training data's name for it or by a catalog name.
func (c *CaseContext) Chip(name string) (ChipFigures, bool) {
	if c == nil {
		return ChipFigures{}, false
	}
	if m, ok := c.Chips[name]; ok {
		return m, true
	}
	for _, m := range c.Chips {
		for _, n := range m.Names {
			if n == name {
				return m, true
			}
		}
	}
	return ChipFigures{}, false
}

func (c *CaseContext) validate() []string {
	if c == nil {
		return nil
	}
	var bad []string
	finite := func(v float64) bool { return !math.IsNaN(v) && !math.IsInf(v, 0) }
	for k, m := range c.Models {
		for _, v := range []*float64{m.LogTotalB, m.LogActiveB} {
			if v != nil && !finite(*v) {
				bad = append(bad, fmt.Sprintf("case_context model %q has a figure that is not finite", k))
			}
		}
	}
	for k, ch := range c.Chips {
		if !(finite(ch.HBMGB) && finite(ch.BWTBs) && finite(ch.FP8PFlops)) || ch.HBMGB <= 0 || ch.BWTBs <= 0 || ch.FP8PFlops <= 0 {
			bad = append(bad, fmt.Sprintf("case_context chip %q needs positive c_hbm, c_bw and c_fp8", k))
		}
	}
	modelNames := make(map[string][]string, len(c.Models))
	for k, m := range c.Models {
		modelNames[k] = m.Names
	}
	chipNames := make(map[string][]string, len(c.Chips))
	for k, ch := range c.Chips {
		chipNames[k] = ch.Names
	}
	bad = append(bad, ambiguousNames("model", modelNames)...)
	bad = append(bad, ambiguousNames("chip", chipNames)...)
	return bad
}

// ambiguousNames lists every name that more than one entry answers to, counting each entry's key and its
// aliases. Model and Chip look an alias up by scanning a map, so a name two entries share would make the
// answer depend on Go's random map order; such an artifact is refused.
func ambiguousNames(kind string, names map[string][]string) []string {
	owners := map[string]map[string]bool{}
	for key, aliases := range names {
		for _, n := range append([]string{key}, aliases...) {
			if owners[n] == nil {
				owners[n] = map[string]bool{}
			}
			owners[n][key] = true
		}
	}
	var bad []string
	for n, keys := range owners {
		if len(keys) > 1 {
			ks := make([]string, 0, len(keys))
			for k := range keys {
				ks = append(ks, k)
			}
			sort.Strings(ks)
			bad = append(bad, fmt.Sprintf("case_context %s name %q belongs to %d entries (%s); every name must name one entry", kind, n, len(ks), strings.Join(ks, ", ")))
		}
	}
	sort.Strings(bad)
	return bad
}

// RoleCounts counts the training units by role.
type RoleCounts struct {
	Fit      int `json:"fit"`
	Select   int `json:"select"`
	Validate int `json:"validate"`
}

var (
	hashRE   = regexp.MustCompile(`^sha256:[0-9a-f]{64}$`)
	commitRE = regexp.MustCompile(`^[0-9a-f]{40}$`)
)

// ModelFile is the name of the simulator model of front f in an artifact directory.
func ModelFile(f Front) string { return "model-" + string(f) + ".json" }

// FallbackFile is the name of the fallback model of front f (schema version 2).
func FallbackFile(f Front) string { return "fallback-" + string(f) + ".json" }

// The evaluators a stage may be fitted to.
const (
	EvaluatorRun      = "run"
	EvaluatorEstimate = "estimate"
)

// EvaluatorName is the evaluator the stage was fitted to; an artifact that names none was fitted to blis run's values.
func (a *Artifact) EvaluatorName() string {
	if a.Evaluator == "" {
		return EvaluatorRun
	}
	return a.Evaluator
}

// Validate checks the document's fields. It does not read the models.
func (a *Artifact) Validate() error {
	var bad []string
	if a.Evaluator != "" && a.Evaluator != EvaluatorRun && a.Evaluator != EvaluatorEstimate {
		bad = append(bad, fmt.Sprintf("evaluator is %q, want %q or %q", a.Evaluator, EvaluatorRun, EvaluatorEstimate))
	}
	if a.Kind != ArtifactKind {
		bad = append(bad, fmt.Sprintf("kind is %q, want %q", a.Kind, ArtifactKind))
	}
	if a.SchemaVersion != ArtifactVersion && a.SchemaVersion != ArtifactVersionFallback && a.SchemaVersion != ArtifactVersionCertified && a.SchemaVersion != ArtifactVersionObjectiveBounds {
		bad = append(bad, fmt.Sprintf("schema_version is %d, want %d, %d, %d or %d", a.SchemaVersion, ArtifactVersion, ArtifactVersionFallback, ArtifactVersionCertified, ArtifactVersionObjectiveBounds))
	}
	if !(a.Epsilon > 0 && a.Epsilon < 1) || math.IsNaN(a.Epsilon) {
		bad = append(bad, fmt.Sprintf("epsilon %v is not in (0, 1)", a.Epsilon))
	}
	if !hashRE.MatchString(a.TrainingDataHash) {
		bad = append(bad, fmt.Sprintf("training_data_hash %q is not sha256: and 64 lower-case hex digits", a.TrainingDataHash))
	}
	if !commitRE.MatchString(a.WriterCommit) {
		bad = append(bad, fmt.Sprintf("writer_commit %q is not 40 lower-case hex digits", a.WriterCommit))
	}
	rc := a.RoleCounts
	if rc.Fit < 1 || rc.Select < 0 || rc.Validate < 0 {
		bad = append(bad, fmt.Sprintf("role_counts %+v: fit must be at least 1 and no count negative", rc))
	}
	known := map[string]bool{}
	for _, n := range StageFeatureNames {
		known[n] = true
	}
	seen := map[string]bool{}
	if len(a.Features) == 0 {
		bad = append(bad, "features is empty")
	}
	for _, n := range a.Features {
		switch {
		case !known[n]:
			bad = append(bad, fmt.Sprintf("feature %q is not one the stage knows", n))
		case seen[n]:
			bad = append(bad, fmt.Sprintf("feature %q is listed twice", n))
		}
		seen[n] = true
	}
	for _, n := range []string{"dX", "dI", "dT"} {
		if !seen[n] {
			bad = append(bad, fmt.Sprintf("feature %q, a simulator difference the stage is monotone in, is missing", n))
		}
	}
	switch {
	case a.SchemaVersion == ArtifactVersion && len(a.FallbackMasked) > 0:
		bad = append(bad, "fallback_masked_features is set, and schema version 1 has no fallback models")
	case a.SchemaVersion >= ArtifactVersionFallback && len(a.FallbackMasked) == 0:
		bad = append(bad, "fallback_masked_features is empty: a version 2 artifact names the simulator differences its fallback models never read")
	}
	bad = append(bad, a.validateCertification()...)
	bad = append(bad, a.CaseContext.validate()...)
	bad = append(bad, a.TrainingSupport.validate()...)
	for _, n := range a.FallbackMasked {
		if !seen[n] {
			bad = append(bad, fmt.Sprintf("fallback_masked_features names %q, which is not a feature", n))
		}
	}
	if len(bad) > 0 {
		sort.Strings(bad)
		return fmt.Errorf("artifact.json: %s", joinProblems(bad))
	}
	return nil
}

func (a *Artifact) validateCertification() []string {
	c := a.Certification
	if a.SchemaVersion != ArtifactVersionCertified && a.SchemaVersion != ArtifactVersionObjectiveBounds {
		if c != nil {
			return []string{fmt.Sprintf("certification is set, and schema version %d has none (versions %d and %d do)", a.SchemaVersion, ArtifactVersionCertified, ArtifactVersionObjectiveBounds)}
		}
		return nil
	}
	if c == nil {
		return []string{fmt.Sprintf("a version %d artifact states its certification", a.SchemaVersion)}
	}
	var bad []string
	if !(c.Alpha > 0 && c.Alpha < 1) {
		bad = append(bad, fmt.Sprintf("certification alpha %v is not in (0, 1)", c.Alpha))
	}
	if c.MinPairs < 1 {
		bad = append(bad, fmt.Sprintf("certification min_pairs %d is below 1", c.MinPairs))
	}
	finite := func(v float64) bool { return !math.IsNaN(v) && !math.IsInf(v, 0) && v >= 0 }
	for _, f := range Fronts {
		b, ok := c.Fronts[string(f)]
		if !ok {
			bad = append(bad, fmt.Sprintf("certification has no entry for front %s", f))
			continue
		}
		if a.SchemaVersion == ArtifactVersionCertified {
			switch {
			case len(b.Strata) > 0:
				bad = append(bad, fmt.Sprintf("certification of front %s names strata, and a version %d artifact has one bound", f, ArtifactVersionCertified))
			case b.Bound != nil && !finite(*b.Bound):
				bad = append(bad, fmt.Sprintf("certification bound of front %s is %v, not a finite number of at least 0", f, *b.Bound))
			case b.Bound != nil && b.Pairs < c.MinPairs:
				bad = append(bad, fmt.Sprintf("certification bound of front %s rests on %d pairs, below min_pairs %d", f, b.Pairs, c.MinPairs))
			}
			continue
		}
		if b.Bound != nil {
			bad = append(bad, fmt.Sprintf("certification of front %s states one bound, and a version %d artifact states a bound for each objective of each stratum", f, ArtifactVersionObjectiveBounds))
		}
		for _, name := range Strata {
			if _, ok := b.Strata[name]; !ok {
				bad = append(bad, fmt.Sprintf("certification of front %s has no entry for the stratum %s", f, name))
			}
		}
		if len(b.Strata) > len(Strata) {
			bad = append(bad, fmt.Sprintf("certification of front %s names a stratum that does not exist", f))
		}
		for name, r := range b.Strata {
			if r.Bounds == nil {
				continue
			}
			if r.Pairs < c.MinPairs {
				bad = append(bad, fmt.Sprintf("certification bounds of front %s, stratum %s, rest on %d pairs, below min_pairs %d", f, name, r.Pairs, c.MinPairs))
			}
			for _, o := range f.objectiveNames() {
				if v, ok := r.Bounds[o]; !ok {
					bad = append(bad, fmt.Sprintf("certification of front %s, stratum %s, has no bound for objective %s", f, name, o))
				} else if !finite(v) {
					bad = append(bad, fmt.Sprintf("certification bound of front %s, stratum %s, objective %s is %v, not a finite number of at least 0", f, name, o, v))
				}
			}
			if len(r.Bounds) != len(f.objectiveNames()) {
				bad = append(bad, fmt.Sprintf("certification of front %s, stratum %s, bounds objectives the front does not have", f, name))
			}
		}
	}
	if len(c.Fronts) > len(Fronts) {
		bad = append(bad, "certification names a front that does not exist")
	}
	return bad
}

func joinProblems(p []string) string {
	var b bytes.Buffer
	for i, s := range p {
		if i > 0 {
			b.WriteString("; ")
		}
		b.WriteString(s)
	}
	return b.String()
}

// LoadStage reads an artifact directory: artifact.json and model-XI.json, model-XT.json,
// model-IT.json and model-XIT.json, and for schema version 2 also fallback-XI.json, fallback-XT.json,
// fallback-IT.json and fallback-XIT.json. It refuses an artifact whose epsilon differs from epsilon
// (DEC-5: the stage, the dashboard and blis front use one tolerance), whose fields are invalid,
// or whose model takes a number of inputs other than the feature list's length.
func LoadStage(dir string, epsilon float64) (*Stage, *Artifact, error) {
	return loadStageFS(os.DirFS(dir), dir, epsilon)
}

func loadStageFS(fsys fs.FS, label string, epsilon float64) (*Stage, *Artifact, error) {
	raw, err := fs.ReadFile(fsys, "artifact.json")
	if err != nil {
		return nil, nil, fmt.Errorf("artifact directory %s: %w", label, err)
	}
	var a Artifact
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&a); err != nil {
		return nil, nil, fmt.Errorf("%s: artifact.json: %w", label, err)
	}
	if err := a.Validate(); err != nil {
		return nil, nil, fmt.Errorf("%s: %w", label, err)
	}
	if a.Epsilon != epsilon {
		return nil, nil, fmt.Errorf("%s: the artifact was fitted with epsilon %v and this command uses %v; "+
			"the stage, the dashboard and blis front must use the artifact's one epsilon (DEC-5)", label, a.Epsilon, epsilon)
	}
	s := &Stage{Epsilon: a.Epsilon, Features: a.Features, Models: map[Front]*Model{}}
	read := func(name string, f Front) (*Model, error) {
		b, err := fs.ReadFile(fsys, name)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", label, err)
		}
		m, err := ParseModel(b)
		if err != nil {
			return nil, fmt.Errorf("%s: %s: %w", label, name, err)
		}
		if m.NumFeatures != len(a.Features) {
			return nil, fmt.Errorf("%s: model of front %s (%s) takes %d inputs and artifact.json lists %d features",
				label, f, name, m.NumFeatures, len(a.Features))
		}
		return m, nil
	}
	for _, f := range Fronts {
		if s.Models[f], err = read(ModelFile(f), f); err != nil {
			return nil, nil, err
		}
	}
	s.Cert = a.Certification
	if a.SchemaVersion >= ArtifactVersionFallback {
		s.Fallback = map[Front]*Model{}
		for _, f := range Fronts {
			if s.Fallback[f], err = read(FallbackFile(f), f); err != nil {
				return nil, nil, err
			}
		}
		s.setMasked(a.FallbackMasked)
	}
	return s, &a, nil
}
