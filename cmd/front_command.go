package cmd

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/spf13/cobra"
	"gopkg.in/yaml.v3"

	"github.com/inference-sim/inference-sim/sim"
	"github.com/inference-sim/inference-sim/substrate/contracts/metrics"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/result"
	"github.com/inference-sim/inference-sim/substrate/decision"
)

// `blis front` (design §15.5) takes the Result documents of the candidates of one decision case
// and the decision stage's artifact directory, and prints, for each point and each of the four
// fronts (XI, XT, IT, XIT), whether the point is predicted to be on the front and its front score (an
// uncalibrated ranking score, not a probability), and, for the pairs asked for, the probability that one
// point dominates the other.
// It reads; it writes no file and changes no Result (DEC-1).

var (
	frontArtifact string
	frontEpsilon  float64
	frontContext  string
	frontPairs    []string
	frontAllPairs bool
	frontFronts   []string
	frontEstErr   string
	frontBand     bool
	frontRuns     []string
)

var frontCmd = &cobra.Command{
	Use:   "front [result-or-refusal-file ...]",
	Short: "Predict which candidates of a decision case are on each Pareto front",
	Long: "Read the Result documents of the candidates of one decision case (one model, workload and chip; " +
		"several configurations, each at several concurrencies) and the decision stage's artifact directory " +
		"(--artifact: artifact.json, model-<front>.json and fallback-<front>.json for XI, XT, IT, XIT; the artifact " +
		"shipped with this build when omitted). " +
		"For each point and front, print whether the point is on the predicted front (no other point dominates " +
		"it with probability above one half, or it is in a cycle of such judgements that nothing outside dominates) " +
		"and its front_score, a ranking score within the report that is not a probability. --pair a:b and --all-pairs add the " +
		"probability that each point of a pair dominates the other. A point's objectives are read from its " +
		"Result: total_tokens_per_second_per_gpu, 1000 over tpot_p90_ms (InferenceX's interactivity: the P90 over requests of each " +
		"request's time per output token), and ttft_p90_ms, at cluster scope. " +
		"A point the simulator did not simulate (a Result with no such figure, or a refusal document " +
		"{kind: Refusal, name, reason}) is estimated by the artifact's fallback model and listed with basis estimated, " +
		"the reason, and estimated: true on each front it was placed on without the simulator. A Result states its " +
		"configuration; a refusal document states it by carrying the engine, input and frame fields of a Result. " +
		"A point that states no configuration cannot be estimated: it is listed with basis not_simulated and the " +
		"reason, and is on no front. " +
		"--epsilon is the dominance tolerance of this command; an artifact fitted with another is refused (DEC-5). " +
		"A point's model and chip figures (m_tot, m_act, c_hbm, c_bw, c_fp8) come from the artifact's case_context, the " +
		"training data's own figures, and its request lengths (lisl, losl) from the Result's workload; a figure that " +
		"cannot be filled is an error naming it. --context names a JSON file that overrides them: " +
		"{\"<result name or *>\": {\"m_tot\", \"m_act\", \"c_hbm\", \"c_bw\", \"c_fp8\", \"lisl\", \"losl\"}}. " +
		"When the artifact records its training support, each dimension along which the points differ is reported in a class: (a) varied in " +
		"training; (b) not varied, but modelled with the upstream's code (router, scheduler), and then every pair that differs only along such " +
		"dimensions carries the simulator's own verdict beside the stage's, disagreements marked (class_b_pairs); (c) neither, marked extrapolated. " +
		"The command never refuses on a class.",
	SilenceUsage: true,
	RunE: func(cmd *cobra.Command, args []string) error {
		return runFront(cmd.OutOrStdout(), frontOptions{
			Artifact: frontArtifact, Epsilon: frontEpsilon, Context: frontContext, Pairs: frontPairs,
			AllPairs: frontAllPairs, Fronts: frontFronts, Files: args,
			EstimateError: frontEstErr, Band: frontBand, Runs: frontRuns,
		})
	},
}

func init() {
	frontCmd.Flags().StringVar(&frontArtifact, "artifact", "", "the decision stage's artifact directory (default: the artifact shipped with this build)")
	frontCmd.Flags().Float64Var(&frontEpsilon, "epsilon", decision.DefaultEpsilon, "dominance tolerance; the artifact must record the same")
	frontCmd.Flags().StringVar(&frontContext, "context", "", "JSON file of case properties a Result does not hold")
	frontCmd.Flags().StringArrayVar(&frontPairs, "pair", nil, "report the probabilities for the pair a:b of point names (repeatable)")
	frontCmd.Flags().BoolVar(&frontAllPairs, "all-pairs", false, "report the probabilities of every pair of simulated points")
	frontCmd.Flags().StringSliceVar(&frontFronts, "front", nil, "limit the output to these fronts of XI, XT, IT, XIT (default all four)")
	frontCmd.Flags().StringVar(&frontEstErr, "estimate-error", "", "JSON file of the estimate's error against the detailed simulator, per objective on the log scale: "+
		`{"<point name | regime | *>": {"x", "i", "t"}}; lets Results of blis estimate take part, and widens each pair they enter by their error (design 15.5)`)
	frontCmd.Flags().BoolVar(&frontBand, "band", false, "write the band of the estimate's front (the points within twice the estimate's error), each with the width at which it enters; needs --estimate-error and no artifact")
	frontCmd.Flags().StringSliceVar(&frontRuns, "runs", nil, "with --band: Results of blis run or replay on band points; the front is read from the merged values and each point is certified on, off or open")
	rootCmd.AddCommand(frontCmd)
}

type frontOptions struct {
	Artifact string
	Epsilon  float64
	Context  string
	Pairs    []string
	AllPairs bool
	Fronts   []string
	Files    []string
	// EstimateError is the file of the estimate's error per regime or point (log scale, per objective). With it, a Result of
	// blis estimate may be given to a stage fitted to blis run's values: each pair it enters must clear the stage's bound plus
	// its error. Band and Runs are the band mode (front_band.go).
	EstimateError string
	Band          bool
	Runs          []string
}

// The metrics a point's objectives are read from.
const (
	frontMetricX = "total_tokens_per_second_per_gpu"
	// frontMetricI is the figure interactivity is 1000 over: the P90 over requests of each request's
	// time per output token, InferenceX's interactivity and the statistic the stage is trained on. The
	// P90 inter-token latency is not it: tokens of one step reach the client together, so under
	// speculative decoding most gaps are zero and its P90 can be zero.
	frontMetricI = "tpot_p90_ms"
	frontMetricT = "ttft_p90_ms"
)

// frontReport is the output of blis front.
type frontReport struct {
	Kind          string            `json:"kind"`
	SchemaVersion int               `json:"schema_version"`
	Artifact      frontArtifactInfo `json:"artifact"`
	Epsilon       float64           `json:"epsilon"`
	Points        []frontPoint      `json:"points"`
	Pairs         []frontPairProb   `json:"pairs,omitempty"`
	// Certification says whether the artifact can certify pairs, with what bound, and how many pairs it did.
	Certification frontCertification `json:"certification"`
	// Dimensions are the dimensions along which the case's points differ, each in a class (design §15.1), when the artifact records its
	// training support and some dimension is not one that training varied. Extrapolated is true when one is class (c).
	Dimensions   []frontDimension `json:"dimensions,omitempty"`
	Extrapolated bool             `json:"extrapolated,omitempty"`
	// FrontBasis is "simulator" when rule R applied (design 15.1): every dimension along which the points differ, other than load, is class
	// (b), so the fronts, front scores and pair probabilities above are the simulator's own (1, 0 or 0.5 from its predicted values and the
	// artifact's epsilon), and the stage's are beside them (stage_fronts of each point, stage_p_* of each pair). Absent otherwise.
	FrontBasis string `json:"front_basis,omitempty"`
	// ClassBPairs gives, for each front and each pair of points that differ only along class (b) dimensions, the stage's verdict and the
	// simulator's own, and marks the pair where they disagree.
	ClassBPairs []frontVerdictPair `json:"class_b_pairs,omitempty"`
}

// frontCertification is the certification of the report's pairs. A pair is certified when the margins of
// the relation the simulator's differences predict exceed, objective by objective, the bounds of the pair's
// stratum, estimated by the artifact from its training rows at level 1 - Alpha (design 15.7); the relation (one point dominates, the other does, or neither)
// is then the measured one, with the frequency the artifact's grades state. A pair with an estimated
// point is never certified. Without a bound nothing is.
type frontCertification struct {
	Available bool                         `json:"available"`
	Alpha     float64                      `json:"alpha,omitempty"`
	MinPairs  int                          `json:"min_pairs,omitempty"`
	Fronts    map[string]frontCertCoverage `json:"fronts,omitempty"`
}

// frontCertCoverage counts, for one front, the unordered pairs of the points the report places.
type frontCertCoverage struct {
	// Bound is the one bound of a version 3 artifact; null for a version 4 artifact, whose bounds are Strata.
	Bound *float64 `json:"bound"`
	// Strata holds, for a version 4 artifact, the bound on each objective of the front in each stratum (workload regime and pair kind)
	// (null where the stratum had too few training pairs, so that its pairs are not certified) and the pairs behind it.
	Strata        map[string]decision.StratumBound `json:"strata,omitempty"`
	TrainingPairs int                              `json:"training_pairs"`
	Pairs         int                              `json:"pairs"`
	Certified     int                              `json:"certified"`
	// Coverage is Certified over Pairs.
	Coverage float64 `json:"coverage"`
	// DominancePairs are the pairs in which the simulator predicts one point to dominate the other, and
	// CertifiedDominance those of them that are certified: the decisions that name a winner.
	DominancePairs     int `json:"dominance_pairs"`
	CertifiedDominance int `json:"certified_dominance"`
	// PointsOn, PointsOff and PointsOpen count the points the report places by their status on the front (frontMembership.Status).
	PointsOn   int `json:"points_certified_on"`
	PointsOff  int `json:"points_certified_off"`
	PointsOpen int `json:"points_open"`
}

// frontObjectives is one number for each objective: x throughput per GPU, i interactivity, t P90 TTFT.
type frontObjectives struct {
	X float64 `json:"x"`
	I float64 `json:"i"`
	T float64 `json:"t"`
}

// frontDecider is one pair that decides a point's status on a front. With is the other point. Relation is "dominates" (With is
// certified to dominate this point), "not_dominating" (certified not to) or "undecided". Margin is how far the pair's predicted
// margin stands beyond what it must clear: the front's bound plus the estimate's error of each estimated member; it is above zero
// exactly when the pair decides, and at most zero when the pair is undecided.
type frontDecider struct {
	With     string   `json:"with"`
	Relation string   `json:"relation"`
	Margin   *float64 `json:"margin,omitempty"` // absent when the pair cannot decide because a member has no value
}

type frontArtifactInfo struct {
	Dir              string              `json:"dir"`
	TrainingDataHash string              `json:"training_data_hash"`
	RoleCounts       decision.RoleCounts `json:"role_counts"`
	WriterCommit     string              `json:"writer_commit"`
	Features         int                 `json:"features"`
}

// Basis says where a point's answers come from. A point the simulator simulated is "simulated". A
// point it did not simulate is "estimated" when the artifact has a fallback and the point states its
// configuration: the fallback places it and every answer for it is labelled estimated (DEC-3). Otherwise it is
// "not_simulated", listed with the reason, and on no front.
const (
	basisSimulated    = "simulated"
	basisEstimated    = "estimated"
	basisNotSimulated = "not_simulated"
)

type frontPoint struct {
	Name  string `json:"name"`
	Basis string `json:"basis"`
	// Evaluator is the evaluator that made the Result: "run" (blis run and blis replay) or "estimate", from its evaluator section.
	// Absent for a refusal document.
	Evaluator string `json:"evaluator,omitempty"`
	// EstimateError is the estimate's error given by --estimate-error for this point, on the log scale, when it is read as an estimate.
	EstimateError *frontObjectives `json:"estimate_error,omitempty"`
	// EstimatedBecause is why the simulator's figures are not used, for an estimated point.
	EstimatedBecause string `json:"estimated_because,omitempty"`
	Excluded         string `json:"excluded,omitempty"`
	// Predicted log objectives: throughput per GPU, interactivity, P90 TTFT in ms.
	LogX *float64 `json:"log_throughput_per_gpu,omitempty"`
	LogI *float64 `json:"log_interactivity,omitempty"`
	LogT *float64 `json:"log_p90_ttft_ms,omitempty"`
	// Fronts is keyed by front name.
	Fronts map[string]frontMembership `json:"fronts,omitempty"`
	// StageFronts is the stage's own membership, given beside Fronts when the simulator's own front is reported (rule R).
	StageFronts map[string]frontMembership `json:"stage_fronts,omitempty"`
}

type frontMembership struct {
	// Answered is false when the simulator gave no value for an objective of the front.
	Answered bool `json:"answered"`
	// Estimated is true when the fallback placed the point on this front, because the simulator gave
	// no value for an objective of it (DEC-3).
	Estimated bool `json:"estimated,omitempty"`
	OnFront   bool `json:"on_front"`
	// Status is the point's place on the front as far as its certified pairs decide it (design 15.7 certifies pairs; the status is read
	// from them and the stage states nothing more): "certified_on" (every other point is certified not to
	// dominate it), "certified_off" (a certified pair dominates it) or "open". Absent when the artifact has no bound for the front.
	// The rule is in substrate/decision (certify_points.go). DecidingPairs are the pairs that decide it: every pair of a point
	// certified on, every certified dominating pair of one certified off, every undecided pair of an open one. CertifiedMargin is
	// the smallest margin among them for a point certified on, the largest for one certified off, and absent when open.
	Status          string         `json:"status,omitempty"`
	CertifiedMargin *float64       `json:"certified_margin,omitempty"`
	DecidingPairs   []frontDecider `json:"deciding_pairs,omitempty"`
	// FrontScore ranks the points of one case on this front: the product over the other points of one minus the probability
	// that the other point dominates this one. It is an uncalibrated score, not a probability: the events are not independent,
	// and it falls as candidates are added. Compare it between the points of one report only.
	FrontScore float64 `json:"front_score"`
}

type frontPairProb struct {
	Front       string  `json:"front"`
	A           string  `json:"a"`
	B           string  `json:"b"`
	ADominatesB float64 `json:"p_a_dominates_b"`
	BDominatesA float64 `json:"p_b_dominates_a"`
	// Basis is the model that answered: "simulator" when the simulator answered both points on the
	// front, "fallback" otherwise, and then the pair's probabilities are estimates.
	Basis     string `json:"basis"`
	Estimated bool   `json:"estimated,omitempty"`
	// Certified: the artifact's bound is exceeded by the margin of the predicted relation, and both points are simulated.
	Certified bool `json:"certified"`
	// Extrapolated: the pair differs along a class (c) dimension, one that training did not vary and the simulator does not model with
	// upstream code.
	Extrapolated bool `json:"extrapolated,omitempty"`
	// StageADominatesB and StageBDominatesA are the stage's probabilities, given beside the simulator's own when rule R applies.
	StageADominatesB *float64 `json:"stage_p_a_dominates_b,omitempty"`
	StageBDominatesA *float64 `json:"stage_p_b_dominates_a,omitempty"`
}

// refusal is the document of a point the simulator refused to simulate.
type refusal struct {
	Kind   string `yaml:"kind"`
	Name   string `yaml:"name"`
	Reason string `yaml:"reason"`
}

// caseContext holds case properties, as logs, for one point; a nil value is missing.
type caseContext struct {
	MTot *float64 `json:"m_tot"`
	MAct *float64 `json:"m_act"`
	CHBM *float64 `json:"c_hbm"`
	CBW  *float64 `json:"c_bw"`
	CFP8 *float64 `json:"c_fp8"`
	LISL *float64 `json:"lisl"`
	LOSL *float64 `json:"losl"`
}

func readContext(path string) (map[string]caseContext, error) {
	if path == "" {
		return nil, nil
	}
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var m map[string]caseContext
	dec := json.NewDecoder(bytes.NewReader(b))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&m); err != nil {
		return nil, fmt.Errorf("--context %s: %w", path, err)
	}
	return m, nil
}

func (c caseContext) apply(p *decision.Point) {
	set := func(dst *float64, v *float64) {
		if v != nil {
			*dst = *v
		}
	}
	set(&p.MTot, c.MTot)
	set(&p.MAct, c.MAct)
	set(&p.CHBM, c.CHBM)
	set(&p.CBW, c.CBW)
	set(&p.CFP8, c.CFP8)
	set(&p.LISL, c.LISL)
	set(&p.LOSL, c.LOSL)
}

func runFront(w io.Writer, o frontOptions) error {
	if o.Band {
		return runBand(w, o)
	}
	if len(o.Runs) > 0 {
		return fmt.Errorf("front: --runs is given with --band")
	}
	return buildFront(o, func(r frontReport) error { return writeJSON(w, r) })
}

// buildFront reads the case and hands the finished report to emit.
func buildFront(o frontOptions, emit func(frontReport) error) error {
	if len(o.Files) == 0 {
		return fmt.Errorf("front: give at least one Result file")
	}
	fronts := decision.Fronts
	if len(o.Fronts) > 0 {
		fronts = nil
		for _, n := range o.Fronts {
			f := decision.Front(strings.ToUpper(n))
			if !validFront(f) {
				return fmt.Errorf("front: --front %q is not one of XI, XT, IT, XIT", n)
			}
			fronts = append(fronts, f)
		}
	}
	var stage *decision.Stage
	var art *decision.Artifact
	var err error
	artifactName := "the shipped artifact"
	if o.Artifact == "" {
		stage, art, err = decision.LoadShipped(o.Epsilon)
	} else {
		stage, art, err = decision.LoadStage(o.Artifact, o.Epsilon)
		artifactName = filepath.Clean(o.Artifact)
	}
	if err != nil {
		return fmt.Errorf("front: %w", err)
	}
	ctx, err := readContext(o.Context)
	if err != nil {
		return fmt.Errorf("front: %w", err)
	}
	estErr, err := readEstimateErrors(o.EstimateError)
	if err != nil {
		return fmt.Errorf("front: %w", err)
	}
	// With the file, a Result of blis estimate may be read against a stage fitted to blis run's values: its pairs then
	// carry the estimate's own error. A stage fitted to blis estimate's values already has that error inside its bound.
	mixed := estErr != nil && art.EvaluatorName() == decision.EvaluatorRun

	var points []decision.Point
	var evidence []decision.Evidence // parallel to points
	var report []frontPoint
	var placed []int // index into report of each point the stage places, parallel to points
	byName := map[string]int{}
	var configured []string
	dims := map[string]map[string]string{}
	for _, file := range o.Files {
		c, err := readFrontPoint(file, ctx, art.CaseContext)
		if err != nil {
			return fmt.Errorf("front: %s: %w", file, err)
		}
		if c.Evaluator != "" && c.Evaluator != art.EvaluatorName() && (!mixed || c.Evaluator != decision.EvaluatorEstimate) {
			return fmt.Errorf("front: %s: the Result %q was made by blis %s, and the stage in %s was fitted to the values of blis %s (design 15.5); "+
				"a stage gives no output for another evaluator's Result: fit one to blis %s's values (blis front fit) or give it Results of blis %s",
				file, c.Name, c.Evaluator, artifactName, art.EvaluatorName(), c.Evaluator, art.EvaluatorName())
		}
		if _, dup := byName[c.Name]; dup {
			return fmt.Errorf("front: two documents name the point %q", c.Name)
		}
		byName[c.Name] = len(report)
		if c.Dims != nil {
			configured = append(configured, c.Name)
			dims[c.Name] = c.Dims
		}
		row := frontPoint{Name: c.Name, Basis: basisSimulated, Evaluator: c.Evaluator}
		ev := decision.Evidence{}
		if mixed && c.Evaluator == decision.EvaluatorEstimate {
			eps, ok := estErr.lookup(c.Name, c.Regime)
			if !ok {
				return fmt.Errorf("front: %s: the Result %q was made by blis estimate (regime %q) and --estimate-error gives no error for its name, its regime or \"*\"", file, c.Name, c.Regime)
			}
			ev = decision.Evidence{Estimated: true, Eps: eps}
			row.EstimateError = &frontObjectives{X: eps.X, I: eps.I, T: eps.T}
		}
		switch {
		case c.Simulated:
		case stage.HasFallback() && c.Configured:
			row.Basis, row.EstimatedBecause = basisEstimated, c.Reason
		default:
			row.Basis, row.Excluded = basisNotSimulated, c.Reason
			if stage.HasFallback() {
				row.Excluded += "; it states no configuration, so the stage cannot estimate it"
			}
		}
		if row.Basis != basisNotSimulated {
			c.Point.ID = c.Name
			placed = append(placed, len(report))
			points = append(points, c.Point)
			ev.Withheld = row.Basis != basisSimulated // a point the simulator did not value certifies no pair
			evidence = append(evidence, ev)
			finite := func(v float64) *float64 {
				if math.IsNaN(v) || math.IsInf(v, 0) {
					return nil
				}
				return &v
			}
			row.LogX, row.LogI, row.LogT = finite(c.Point.LogX), finite(c.Point.LogI), finite(c.Point.LogT)
			row.Fronts = map[string]frontMembership{}
		}
		report = append(report, row)
	}

	pairs, err := requestedPairs(o, byName, report)
	if err != nil {
		return fmt.Errorf("front: %w", err)
	}
	out := frontReport{Kind: "FrontReport", SchemaVersion: 2, Epsilon: stage.Epsilon, Points: report,
		Artifact: frontArtifactInfo{Dir: artifactName, TrainingDataHash: art.TrainingDataHash,
			RoleCounts: art.RoleCounts, WriterCommit: art.WriterCommit, Features: len(art.Features)}}
	support := classifyCase(art.TrainingSupport, configured, dims)
	if support != nil {
		out.Dimensions, out.Extrapolated = support.Dimensions, support.Extrapolated
	}
	certs := map[decision.Front]*decision.FrontCertificate{}
	local := map[string]int{} // point name -> index in points
	for k, ri := range placed {
		local[report[ri].Name] = k
	}
	for _, f := range fronts {
		mem, pi, err := stage.Front(f, points)
		if err != nil {
			return fmt.Errorf("front: %w", err)
		}
		stageMem, stagePi := mem, pi
		cert, _, err := stage.CertifyFront(f, points, evidence)
		if err != nil {
			return fmt.Errorf("front: %w", err)
		}
		certs[f] = cert
		simOwn := false
		if support != nil && support.SimulatorOwn && allSimulated(report, placed) {
			if sm, sp, ok := stage.SimulatorFront(f, points); ok {
				mem, pi, simOwn = sm, sp, true
				out.FrontBasis = "simulator"
			}
		}
		for k, ri := range placed {
			if !mem[k].Answered && !mem[k].Estimated {
				report[ri].Fronts[string(f)] = withCertificate(frontMembership{}, cert, k, report, placed) // placed on no front: the stage has no fallback for it
				continue
			}
			report[ri].Fronts[string(f)] = withCertificate(frontMembership{Answered: mem[k].Answered, Estimated: mem[k].Estimated, OnFront: mem[k].OnFront, FrontScore: mem[k].FrontScore},
				cert, k, report, placed)
			if simOwn {
				if report[ri].StageFronts == nil {
					report[ri].StageFronts = map[string]frontMembership{}
				}
				sm := stageMem[k]
				report[ri].StageFronts[string(f)] = frontMembership{Answered: sm.Answered, Estimated: sm.Estimated, OnFront: sm.OnFront, FrontScore: sm.FrontScore}
			}
		}
		for _, pr := range pairs {
			a, b := local[pr[0]], local[pr[1]]
			if (!mem[a].Answered && !mem[a].Estimated) || (!mem[b].Answered && !mem[b].Estimated) {
				continue
			}
			basis := stage.PairBasis(f, points[a], points[b])
			_, _, anyC := support.pairClass(pr[0], pr[1])
			pp := frontPairProb{Front: string(f), A: pr[0], B: pr[1], ADominatesB: pi[a][b], BDominatesA: pi[b][a],
				Basis: string(basis), Estimated: basis == decision.BasisFallback, Extrapolated: anyC,
				Certified: cert != nil && cert.PairCertified(a, b)}
			if simOwn {
				sab, sba := stagePi[a][b], stagePi[b][a]
				pp.StageADominatesB, pp.StageBDominatesA = &sab, &sba
			}
			out.Pairs = append(out.Pairs, pp)
		}
		if support != nil {
			out.ClassBPairs = append(out.ClassBPairs, classBPairs(stage, f, support, report, placed, points, stageMem, stagePi)...)
		}
	}
	out.Certification = certificationReport(stage, art, fronts, certs, points)
	out.Points = report
	return emit(out)
}

// withCertificate adds point k's certification on the front to its membership: the status, the pairs that decide it
// and the margin by which it was certified. A front the artifact has no bound for certifies nothing and adds nothing.
func withCertificate(m frontMembership, cert *decision.FrontCertificate, k int, report []frontPoint, placed []int) frontMembership {
	if cert == nil {
		return m
	}
	pc := cert.Points[k]
	m.Status = string(pc.Status)
	if !math.IsNaN(pc.Margin) {
		v := pc.Margin
		m.CertifiedMargin = &v
	}
	for _, d := range pc.Deciders {
		m.DecidingPairs = append(m.DecidingPairs, frontDecider{With: report[placed[d.Other]].Name, Relation: d.Relation, Margin: finitePtr(d.Excess)})
	}
	sort.SliceStable(m.DecidingPairs, func(a, b int) bool { return m.DecidingPairs[a].With < m.DecidingPairs[b].With })
	return m
}

func certificationReport(stage *decision.Stage, art *decision.Artifact, fronts []decision.Front, certs map[decision.Front]*decision.FrontCertificate, points []decision.Point) frontCertification {
	if art.Certification == nil {
		return frontCertification{}
	}
	out := frontCertification{Available: true, Alpha: art.Certification.Alpha, MinPairs: art.Certification.MinPairs, Fronts: map[string]frontCertCoverage{}}
	for _, f := range fronts {
		fb := art.Certification.Fronts[string(f)]
		c := frontCertCoverage{Bound: fb.Bound, Strata: fb.Strata, TrainingPairs: fb.Pairs}
		for _, r := range fb.Strata {
			c.TrainingPairs += r.Pairs
		}
		cert := certs[f]
		if cert != nil {
			for _, pc := range cert.Points {
				switch pc.Status {
				case decision.StatusOn:
					c.PointsOn++
				case decision.StatusOff:
					c.PointsOff++
				default:
					c.PointsOpen++
				}
			}
		}
		for i := range points {
			for j := i + 1; j < len(points); j++ {
				c.Pairs++
				dom := stage.PredictedDominance(f, points[i], points[j]) || stage.PredictedDominance(f, points[j], points[i])
				if dom {
					c.DominancePairs++
				}
				if cert != nil && cert.PairCertified(i, j) {
					c.Certified++
					if dom {
						c.CertifiedDominance++
					}
				}
			}
		}
		if c.Pairs > 0 {
			c.Coverage = float64(c.Certified) / float64(c.Pairs)
		}
		out.Fronts[string(f)] = c
	}
	return out
}

func validFront(f decision.Front) bool {
	for _, g := range decision.Fronts {
		if f == g {
			return true
		}
	}
	return false
}

// requestedPairs resolves --pair and --all-pairs to pairs of the points the stage places: simulated or estimated.
func requestedPairs(o frontOptions, byName map[string]int, report []frontPoint) ([][2]string, error) {
	var out [][2]string
	for _, s := range o.Pairs {
		a, b, ok := strings.Cut(s, ":")
		if !ok || a == "" || b == "" || a == b {
			return nil, fmt.Errorf("--pair %q is not two different point names a:b", s)
		}
		for _, n := range []string{a, b} {
			i, known := byName[n]
			switch {
			case !known:
				return nil, fmt.Errorf("--pair %q: no point is named %q", s, n)
			case report[i].Basis == basisNotSimulated:
				return nil, fmt.Errorf("--pair %q: point %q was not simulated (%s)", s, n, report[i].Excluded)
			}
		}
		out = append(out, [2]string{a, b})
	}
	if o.AllPairs {
		var names []string
		for _, r := range report {
			if r.Basis != basisNotSimulated {
				names = append(names, r.Name)
			}
		}
		sort.Strings(names)
		for i := range names {
			for j := i + 1; j < len(names); j++ {
				out = append(out, [2]string{names[i], names[j]})
			}
		}
	}
	return out, nil
}

// frontCandidate is one document of the case: a point the simulator simulated, or one it did not.
type frontCandidate struct {
	Name  string
	Point decision.Point
	// Simulated: the document gives all three objectives. Otherwise Reason says why not.
	Simulated bool
	Reason    string
	// Configured: the document states the deployment, so the stage can estimate the point from its configuration.
	Configured bool
	// Evaluator is the evaluator that made the Result: "run" (blis run and blis replay) or "estimate". Empty for a refusal document, which
	// carries no values. Regime is the estimate's regime of the point (Result.Evaluator.Regime), for the lookup of its error.
	Evaluator string
	Regime    string
	// Dims is the point's value of each dimension that `blis front` compares, when it states a configuration.
	Dims map[string]string
}

// refusalConfiguration is what a refusal document may carry beyond its name and reason: the
// engine, input and frame of the Result that the run would have produced, which state the
// candidate's configuration.
type refusalConfiguration struct {
	Engine result.Engine `yaml:"engine"`
	Input  result.Input  `yaml:"input"`
	Frame  result.Frame  `yaml:"frame"`
}

// readFrontPoint reads one candidate: a Result, or a refusal document.
func readFrontPoint(path string, ctx map[string]caseContext, cc *decision.CaseContext) (frontCandidate, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return frontCandidate{}, err
	}
	var head refusal
	if err := yaml.Unmarshal(raw, &head); err != nil {
		return frontCandidate{}, fmt.Errorf("not a Result or a refusal document: %w", err)
	}
	var c frontCandidate
	var in *result.Input
	var fr *result.Frame
	var engine result.Engine
	if head.Kind == "Refusal" {
		if head.Name == "" || head.Reason == "" {
			return c, fmt.Errorf("a refusal document states the point's name and the reason")
		}
		c.Name, c.Reason = head.Name, "the simulator refused it: "+head.Reason
		var cfg refusalConfiguration
		if err := yaml.Unmarshal(raw, &cfg); err != nil {
			return c, fmt.Errorf("the refusal document's configuration: %w", err)
		}
		r := result.Result{Engine: cfg.Engine, Input: cfg.Input, Frame: cfg.Frame}
		c.Point, _ = frontPointOf(&r)
		c.Configured = len(cfg.Input.Deployment.Pools) > 0
		in, fr = &cfg.Input, &cfg.Frame
		engine = cfg.Engine
	} else {
		var r result.Result
		if err := result.Unmarshal(raw, &r); err != nil {
			return c, fmt.Errorf("not a Result this build reads: %w", err)
		}
		if r.Name == "" {
			return c, fmt.Errorf("the Result has no name")
		}
		c.Name = r.Name
		c.Evaluator = decision.EvaluatorRun
		if r.Evaluator != nil && r.Evaluator.Command == decision.EvaluatorEstimate {
			c.Evaluator = decision.EvaluatorEstimate
			c.Regime = r.Evaluator.Regime
		}
		c.Point, c.Reason = frontPointOf(&r)
		c.Simulated = c.Reason == ""
		c.Configured = len(r.Input.Deployment.Pools) > 0
		in, fr = &r.Input, &r.Frame
		engine = r.Engine
	}
	if c.Configured {
		if err := fillCaseFigures(&c.Point, c.Name, in, fr, cc, ctx); err != nil {
			return c, err
		}
		c.Dims = frontDimensionValues(engine, in, c.Point)
	}
	return c, nil
}

func logOrNaN(x float64) float64 {
	if x > 0 && !math.IsInf(x, 0) {
		return math.Log(x)
	}
	return math.NaN()
}

// frontPointOf builds the decision stage's point from a Result: the configuration always, the
// objectives where the Result gives them. The reason is non-empty when the Result lacks an
// objective, which the point then holds as NaN: a run that failed an acceptance condition of its
// frame reports no figures (DEV-7).
func frontPointOf(r *result.Result) (decision.Point, string) {
	figure := func(id string) (float64, string) {
		f, ok := r.Metrics[id]
		switch {
		case !ok:
			return math.NaN(), fmt.Sprintf("the Result has no %s figure", id)
		case f.Scope != metrics.ScopeCluster:
			return math.NaN(), fmt.Sprintf("%s is at scope %q; the cluster figure is needed", id, f.Scope)
		case !(f.Value > 0) || math.IsInf(f.Value, 0):
			return math.NaN(), fmt.Sprintf("%s is %v; a positive figure is needed", id, f.Value)
		}
		return f.Value, ""
	}
	var reason string
	get := func(id string) float64 {
		v, why := figure(id)
		if why != "" && reason == "" {
			reason = why
		}
		return v
	}
	x, tpot, ttft := get(frontMetricX), get(frontMetricI), get(frontMetricT)
	p := decision.Point{LogX: math.Log(x), LogI: math.Log(1000 / tpot), LogT: math.Log(ttft)}
	nan := math.NaN()
	p.Engine = 0
	if r.Engine.Kind == "sglang" {
		p.Engine = 1
	}
	if c := r.Frame.Generator.Load.Concurrency; c > 0 {
		p.LConc = math.Log(float64(c))
	} else {
		p.LConc = nan
	}
	configure(&p, r)
	return p, reason
}

// configure sets the configuration features from the Result's deployment. The layout kind is
// pd when the deployment has prefill and decode pools; else dpa for data-parallel attention
// (dp above 1 with expert parallelism), ep for expert parallelism, tp otherwise. For a pd
// layout the parallel degrees are the decode pool's, and the GPU counts are those of all the pools'
// workers (frontPoolGPUs), as the stage's training data states them.
func configure(p *decision.Point, r *result.Result) {
	nan := math.NaN()
	gpn := r.Input.Scenario.Cluster.GPUsPerNode
	if r.Input.Packaging != nil && r.Input.Packaging.GPUsPerNode > 0 {
		gpn = r.Input.Packaging.GPUsPerNode
	}
	pools := r.Input.Deployment.Pools
	var main *deployment.Pool
	prefill, total := 0, 0
	for i := range pools {
		pl := &pools[i]
		g := frontPoolGPUs(pl, gpn, r.Input.Options)
		total += g
		if pl.Role == deployment.RolePrefill {
			prefill += g
		}
		if main == nil || pl.Role == deployment.RoleDecode {
			main = pl
		}
	}
	p.TP, p.EP, p.DP, p.GPUs = nan, nan, nan, nan
	p.Seqs, p.Btok = nan, nan
	if main == nil {
		return
	}
	par := main.Parallel
	ep := 1
	if par.EnableExpertParallel {
		ep = par.TP * max(par.DP, 1)
	}
	p.TP, p.EP, p.DP = logOrNaN(float64(max(par.TP, 1))), logOrNaN(float64(ep)), logOrNaN(float64(max(par.DP, 1)))
	if total > 0 {
		p.GPUs = math.Log(float64(total))
	}
	switch {
	case hasRoles(pools, deployment.RolePrefill, deployment.RoleDecode):
		p.Kind, p.PD = decision.KindPD, 1
		if total > 0 {
			p.PDFrac = float64(prefill) / float64(total)
		}
	case par.EnableExpertParallel && par.DP > 1:
		p.Kind = decision.KindDPA
	case par.EnableExpertParallel:
		p.Kind = decision.KindEP
	default:
		p.Kind = decision.KindTP
	}
	if n := main.Engine.Node(); n != nil {
		if v, ok := engineInt(n, "max_num_seqs"); ok {
			p.Seqs = math.Log(float64(max(v, 1)))
		}
		if v, ok := engineInt(n, "max_num_batched_tokens"); ok {
			p.Btok = math.Log(float64(max(v, 1)))
		}
		if hasKey(n, "speculative_config") {
			p.Spec = 1
		}
	}
	for _, wp := range r.Input.WorkloadProperties {
		if wp.Name == result.SpeculativeAcceptance {
			p.Spec = 1
		}
	}
}

// instanceOption is the option that states how many instances (replicas) a pool runs.
var instanceOption = map[deployment.Role]string{
	deployment.RoleColocated: "num-instances",
	deployment.RolePrefill:   "prefill-instances",
	deployment.RoleDecode:    "decode-instances",
}

// frontPoolGPUs is the GPUs a pool occupies, as the stage's training data counts them: all the pool's
// workers, each tp x pp x dp. The instance count is a command-line option, not a pool field, so it
// is read from the Result's options; a pool whose count is not stated is counted by the nodes it
// holds. Two deployments that differ only in their instance count therefore differ in GPUs, as the
// training points do (the prefill and decode worker counts of a PD point are in its GPU count).
func frontPoolGPUs(pl *deployment.Pool, gpn int, opts []result.Option) int {
	name := instanceOption[pl.Role]
	for _, o := range opts {
		if o.Name != name {
			continue
		}
		var n int
		if _, err := fmt.Sscanf(o.Value, "%d", &n); err == nil && n > 0 {
			par := pl.Parallel
			return n * sim.GPUsPerInstance(par.TP, par.PP, par.PCP, par.DP)
		}
	}
	return pl.Nodes * gpn
}

func hasRoles(pools []deployment.Pool, roles ...deployment.Role) bool {
	for _, want := range roles {
		found := false
		for _, pl := range pools {
			found = found || pl.Role == want
		}
		if !found {
			return false
		}
	}
	return true
}

func hasKey(n *yaml.Node, key string) bool {
	for i := 0; n.Kind == yaml.MappingNode && i+1 < len(n.Content); i += 2 {
		if n.Content[i].Value == key && n.Content[i+1].Tag != "!!null" {
			return true
		}
	}
	return false
}

func engineInt(n *yaml.Node, key string) (int, bool) {
	for i := 0; n.Kind == yaml.MappingNode && i+1 < len(n.Content); i += 2 {
		if n.Content[i].Value == key {
			var v int
			if n.Content[i+1].Decode(&v) == nil {
				return v, true
			}
		}
	}
	return 0, false
}

// classBPairs gives, on front f, the stage's verdict and the simulator's own for every pair of simulated points that differ only along
// class (b) dimensions. Every such pair is given, whether or not --pair or --all-pairs asked for it. A pair with a point the simulator
// did not simulate has no verdict of the simulator's to give, and is left out.
func classBPairs(stage *decision.Stage, f decision.Front, support *frontSupportReport, report []frontPoint, placed []int,
	points []decision.Point, mem []decision.Membership, pi [][]float64) []frontVerdictPair {
	var ks []int
	for k, ri := range placed {
		if report[ri].Basis == basisSimulated && mem[k].Answered {
			ks = append(ks, k)
		}
	}
	sort.Slice(ks, func(x, y int) bool { return report[placed[ks[x]]].Name < report[placed[ks[y]]].Name })
	var out []frontVerdictPair
	for x := range ks {
		for y := x + 1; y < len(ks); y++ {
			a, b := ks[x], ks[y]
			na, nb := report[placed[a]].Name, report[placed[b]].Name
			dims, onlyB, _ := support.pairClass(na, nb)
			if !onlyB {
				continue
			}
			v := frontVerdictPair{Front: string(f), A: na, B: nb, Dimensions: dims,
				Stage: stageVerdict(pi[a][b], pi[b][a]), Simulator: simulatorVerdict(stage, f, points[a], points[b])}
			v.Disagree = v.Stage != v.Simulator
			out = append(out, v)
		}
	}
	return out
}

// allSimulated reports whether the simulator simulated every point the stage places: rule R needs its verdict on each.
func allSimulated(report []frontPoint, placed []int) bool {
	for _, ri := range placed {
		if report[ri].Basis != basisSimulated {
			return false
		}
	}
	return true
}

// finitePtr is v, or nil when v is not a finite number, which JSON cannot carry.
func finitePtr(v float64) *float64 {
	if math.IsNaN(v) || math.IsInf(v, 0) {
		return nil
	}
	return &v
}
