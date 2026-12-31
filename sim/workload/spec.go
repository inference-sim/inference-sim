package workload

import (
	"bytes"
	"fmt"
	"math"
	"math/rand"
	"os"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/homes"
	tracespec "github.com/inference-sim/inference-sim/substrate/contracts/spec/trace"
	"gopkg.in/yaml.v3"

	"github.com/inference-sim/inference-sim/sim/check"
)

// UpgradeV1ToV2 sets an empty or "1" version to "2", in place. Version 1 differed from
// version 2 only in its SLO class names (realtime, interactive), which v0.15.0 deprecated and
// v0.16.0 removed: Validate refuses them as unknown classes. Idempotent; nil is a no-op.
func UpgradeV1ToV2(spec *WorkloadSpec) {
	if spec == nil {
		return
	}
	if spec.Version == "" || spec.Version == "1" {
		spec.Version = "2"
	}
}

// WorkloadSpec is the top-level workload configuration.
// Loaded from YAML via LoadWorkloadSpec(path).
type WorkloadSpec struct {
	Version       string             `yaml:"version"`
	Seed          int64              `yaml:"seed"`
	Category      string             `yaml:"category"`
	Clients       []ClientSpec       `yaml:"clients"`
	Cohorts       []CohortSpec       `yaml:"cohorts,omitempty"`
	AggregateRate float64            `yaml:"aggregate_rate"`
	Horizon       int64              `yaml:"horizon,omitempty"`
	NumRequests   int64              `yaml:"num_requests,omitempty"` // 0 = unlimited (use horizon only)
	ServeGenData  *ServeGenDataSpec  `yaml:"servegen_data,omitempty"`
	InferencePerf *InferencePerfSpec `yaml:"inference_perf,omitempty"`
	// GoodputSLOTargets: per-SLO-class TTFT/ITL/E2E thresholds for goodput
	// measurement (issue #1409). Consumed by cmd/-side goodput wiring with
	// CLI > trace header > workload spec precedence. Distinct from the
	// dispatch-ordering --slo-targets flag.
	GoodputSLOTargets map[string]SLODimTargets `yaml:"goodput_slo_targets,omitempty"`
	// Phases runs the workload in drain-gated stages (inference-sim#1926, blis-substrate#156): a
	// warm-up, then the measured phase, with the engine, KV and prefix-cache state carried across.
	// Each client names its phase; see PhaseSpec. Empty runs the workload as one stage.
	Phases []PhaseSpec `yaml:"phases,omitempty"`

	// Protocol names a catalog protocol (workloads/<name>.yaml with a protocol: body), a benchmark
	// client's rules; cmd resolves it. DurationUs, WarmupUs, WarmupRequests and each concurrency
	// client's RampUpUs are the run's values for it; the protocol refuses one it does not take.
	Protocol string `yaml:"protocol,omitempty"`
	// DurationUs ends a closed-loop run at this simulated time: no request starts after it, and a
	// request in flight at it is not completed. Zero leaves the end to num_requests or horizon.
	DurationUs int64 `yaml:"duration_us,omitempty"`
	// WarmupUs leaves the first WarmupUs of the run out of the measured window; WarmupRequests leaves
	// it out until the request after that many starts. A request counts when it completes inside
	// the window. At most one is set.
	WarmupUs       int64 `yaml:"warmup_us,omitempty"`
	WarmupRequests int   `yaml:"warmup_requests,omitempty"`
	// RandomRangeRatio is the benchmark client's length range, in [0, 1]: its draw of each request's
	// lengths around the clients' constant nominal lengths (a protocol states the rule, see
	// ProtocolDefinition.LengthDraw). Zero takes the protocol's default.
	RandomRangeRatio float64 `yaml:"random_range_ratio,omitempty"`
}

// PhaseSpec is one stage of a phased workload. The trace header's phase fields (name, start,
// offset_us, concurrency) mean here what they mean there (the substrate trace.Phase), and the
// run writes them to the exported trace's header. A phase sends NumRequests requests drawn from
// its own clients. Each later phase starts at a stated clock or after all the previous
// phase's requests have ended for the client, plus the configured offset.
type PhaseSpec struct {
	Name string `yaml:"name"`
	// NumRequests is the number of requests the phase sends. Required: a phase is a count of
	// requests, as a benchmark's warm-up and measured stages are.
	NumRequests int64 `yaml:"num_requests"`
	// AggregateRate is the phase's request rate, split among its clients by rate_fraction.
	// Zero takes the workload's aggregate_rate. Unused when the phase has a concurrency limit,
	// which sends each request when a slot frees.
	AggregateRate float64              `yaml:"aggregate_rate,omitempty"`
	Start         tracespec.PhaseStart `yaml:"start,omitempty"`
	OffsetUs      int64                `yaml:"offset_us,omitempty"`
	Concurrency   int                  `yaml:"concurrency,omitempty"`
}

// CohortSpec describes a population of clients that share arrival behavior
// and token distributions. Expanded into explicit ClientSpecs before generation.
// It carries all ClientSpec fields except two: ID (generated per member by
// ExpandCohorts) and Lifecycle (synthesized from Diurnal/Spike/Drain — exposing
// Lifecycle directly would create two conflicting paths to the same effect).
type CohortSpec struct {
	ID            string          `yaml:"id"`
	Population    int             `yaml:"population"`
	TenantID      string          `yaml:"tenant_id,omitempty"`
	SLOClass      string          `yaml:"slo_class,omitempty"`
	Model         string          `yaml:"model,omitempty"`
	Adapter       string          `yaml:"adapter,omitempty"` // LoRA adapter id (registry key; #1464). omitempty => base-model-only (no-op).
	Arrival       ArrivalSpec     `yaml:"arrival"`
	InputDist     DistSpec        `yaml:"input_distribution"`
	OutputDist    DistSpec        `yaml:"output_distribution"`
	PrefixGroup   string          `yaml:"prefix_group,omitempty"`
	PrefixSharing string          `yaml:"prefix_sharing,omitempty"` // "shared" (default) or "per_member"
	Streaming     bool            `yaml:"streaming,omitempty"`
	RateFraction  float64         `yaml:"rate_fraction"`
	Diurnal       *DiurnalSpec    `yaml:"diurnal,omitempty"`
	Spike         *SpikeSpec      `yaml:"spike,omitempty"`
	Drain         *DrainSpec      `yaml:"drain,omitempty"`
	PrefixLength  int             `yaml:"prefix_length,omitempty"`
	Reasoning     *ReasoningSpec  `yaml:"reasoning,omitempty"`
	ClosedLoop    *bool           `yaml:"closed_loop,omitempty"`
	Timeout       *int64          `yaml:"timeout,omitempty"`
	SLOTargetUs   *int64          `yaml:"slo_target_us,omitempty"` // Per-request SLO TTFT target in µs. nil/0 = no target. (R9: pointer)
	Network       *NetworkSpec    `yaml:"network,omitempty"`
	Multimodal    *MultimodalSpec `yaml:"multimodal,omitempty"`
	Phase         string          `yaml:"phase,omitempty"` // the workload phase the members send in (WorkloadSpec.Phases)
}

// DiurnalSpec configures sinusoidal rate modulation over a 24-hour cycle.
// Trough is placed at PeakHour ± 12 by the cosine formula.
type DiurnalSpec struct {
	PeakHour          int     `yaml:"peak_hour"`            // 0-23
	PeakToTroughRatio float64 `yaml:"peak_to_trough_ratio"` // >= 1.0
}

// SpikeSpec configures a traffic spike as a lifecycle window.
// Clients are active during [StartTimeUs, StartTimeUs+DurationUs).
type SpikeSpec struct {
	StartTimeUs int64    `yaml:"start_time_us"`
	DurationUs  int64    `yaml:"duration_us"`
	TraceRate   *float64 `yaml:"trace_rate,omitempty"` // Cohort-level rate for absolute mode
}

// DrainSpec configures a linear ramp-down to zero rate.
type DrainSpec struct {
	StartTimeUs    int64 `yaml:"start_time_us"`
	RampDurationUs int64 `yaml:"ramp_duration_us"`
}

// ClientSpec defines a single client's workload behavior.
type ClientSpec struct {
	ID           string          `yaml:"id"`
	TenantID     string          `yaml:"tenant_id"`
	SLOClass     string          `yaml:"slo_class"`
	Model        string          `yaml:"model,omitempty"`
	Adapter      string          `yaml:"adapter,omitempty"` // LoRA adapter id (registry key; #1464). omitempty => base-model-only (no-op).
	RateFraction float64         `yaml:"rate_fraction"`
	Concurrency  int             `yaml:"concurrency,omitempty"`
	ThinkTimeUs  int64           `yaml:"think_time_us,omitempty"`
	RampUpUs     int64           `yaml:"ramp_up_us,omitempty"` // concurrency clients: user k of C starts at k*RampUpUs/C (GuideLLM concurrent ramp-up); 0 = as before
	Arrival      ArrivalSpec     `yaml:"arrival"`
	InputDist    DistSpec        `yaml:"input_distribution"`
	OutputDist   DistSpec        `yaml:"output_distribution"`
	PrefixGroup  string          `yaml:"prefix_group,omitempty"`
	PrefixLength int             `yaml:"prefix_length,omitempty"` // shared prefix token count (default 50)
	Streaming    bool            `yaml:"streaming"`
	Network      *NetworkSpec    `yaml:"network,omitempty"`
	Lifecycle    *LifecycleSpec  `yaml:"lifecycle,omitempty"`
	Multimodal   *MultimodalSpec `yaml:"multimodal,omitempty"`
	Reasoning    *ReasoningSpec  `yaml:"reasoning,omitempty"`
	Timeout      *int64          `yaml:"timeout,omitempty"`       // Per-request timeout in µs. nil = default (300s). 0 = no timeout. (R9: pointer for zero-value)
	SLOTargetUs  *int64          `yaml:"slo_target_us,omitempty"` // Per-request SLO TTFT target in µs. nil/0 = no target. (R9: pointer)
	Phase        string          `yaml:"phase,omitempty"`         // the workload phase the client sends in (WorkloadSpec.Phases); required when the workload has phases
	ClosedLoop   *bool           `yaml:"closed_loop,omitempty"`   // nil = default (true for reasoning/multi-turn). false = open-loop (all rounds pre-generated).
	// CustomSamplerFactory allows programmatic injection of arrival sampler factories,
	// bypassing the factory-based construction from Arrival.Process.
	//
	// Use cases:
	// - inference-perf expansion: NormalizedExponentialSampler for exact count control
	// - Programmatic workload generation with custom distributions
	//
	// The factory receives a sub-RNG derived from clientRNG with a single entropy draw,
	// isolating the sampler's RNG consumption from downstream content sampling.
	// This ensures input/output token distributions remain stable regardless of request count.
	//
	// When CustomSamplerFactory is set, Arrival.Process validation is skipped.
	// The factory is called once per generation run, ensuring workload reusability.
	// Callers MUST handle zero-IAT as exhaustion signal if the sampler is stateful.
	// Not exposed in YAML (yaml:"-" tag).
	CustomSamplerFactory func(*rand.Rand) ArrivalSampler `yaml:"-"`
}

// ArrivalSpec configures the inter-arrival time process.
type ArrivalSpec struct {
	Process string   `yaml:"process"`
	CV      *float64 `yaml:"cv,omitempty"`

	// Optional MLE-fitted distribution parameters (ServeGen compatibility).
	// When present, these override CV-based derivation in NewArrivalSampler.
	// Populated by `blis convert servegen` (trace columns 5-6) or set directly in YAML for manual calibration.
	Shape *float64 `yaml:"shape,omitempty"` // Gamma α or Weibull k
	Scale *float64 `yaml:"scale,omitempty"` // Gamma θ or Weibull λ (in microseconds)
}

// DistSpec parameterizes a token length distribution.
type DistSpec struct {
	Type   string             `yaml:"type"`
	Params map[string]float64 `yaml:"params,omitempty"`
	File   string             `yaml:"file,omitempty"`
}

// NetworkSpec defines client-side network characteristics.
type NetworkSpec struct {
	RTTMs         float64 `yaml:"rtt_ms"`
	BandwidthMbps float64 `yaml:"bandwidth_mbps,omitempty"`
}

// LifecycleSpec defines client activity windows.
type LifecycleSpec struct {
	Windows []ActiveWindow `yaml:"windows"`
}

// ActiveWindow represents a period when a client is active.
type ActiveWindow struct {
	StartUs int64 `yaml:"start_us"`
	EndUs   int64 `yaml:"end_us"`

	// Per-window parameters for time-varying workloads (ServeGen compatibility).
	// When set, these override the client-level parameters during this window.
	// TraceRate semantic depends on context:
	//   - Rate-mode clients (aggregate_rate > 0): weight for proportional rate allocation
	//   - Cohort spikes (aggregate_rate = 0): absolute per-client rate in requests/second
	TraceRate  *float64     `yaml:"trace_rate,omitempty"`
	Arrival    *ArrivalSpec `yaml:"arrival,omitempty"`             // Arrival pattern (shape/scale for CV)
	InputDist  *DistSpec    `yaml:"input_distribution,omitempty"`  // Input token distribution
	OutputDist *DistSpec    `yaml:"output_distribution,omitempty"` // Output token distribution
}

// MultimodalSpec configures multimodal request generation.
type MultimodalSpec struct {
	TextDist       DistSpec `yaml:"text_distribution"`
	ImageDist      DistSpec `yaml:"image_distribution"`
	ImageCountDist DistSpec `yaml:"image_count_distribution"`
	AudioDist      DistSpec `yaml:"audio_distribution"`
	AudioCountDist DistSpec `yaml:"audio_count_distribution"`
	VideoDist      DistSpec `yaml:"video_distribution"`
	VideoCountDist DistSpec `yaml:"video_count_distribution"`
}

// ReasoningSpec configures reasoning model workload generation.
type ReasoningSpec struct {
	ReasonRatioDist DistSpec       `yaml:"reason_ratio_distribution"`
	MultiTurn       *MultiTurnSpec `yaml:"multi_turn,omitempty"`
}

// MultiTurnSpec configures multi-turn conversation behavior.
type MultiTurnSpec struct {
	MaxRounds     int    `yaml:"max_rounds"`
	ThinkTimeUs   int64  `yaml:"think_time_us"`
	ContextGrowth string `yaml:"context_growth"`
	SingleSession bool   `yaml:"single_session,omitempty"`
	// FollowUpInputDist (yaml follow_up_input_distribution) is the length of the NEW prompt
	// tokens of every round after the first: under context_growth accumulate, round k's prompt is
	// round k-1's prompt, round k-1's output and this many new tokens (a document then short
	// questions about it). Round 0 keeps the client's input_distribution. Unset, every round
	// draws its new tokens from input_distribution, as before the field existed. It draws from
	// the same per-round stream (DEV-6) input_distribution would, so setting it changes those
	// lengths and tokens only. It is validated as input_distribution is.
	FollowUpInputDist *DistSpec `yaml:"follow_up_input_distribution,omitempty"`
}

// followUpInputSampler returns the sampler of the new prompt tokens of a session's rounds after
// the first: mt's follow_up_input_distribution when set, else input, the client's
// input_distribution sampler.
func followUpInputSampler(mt *MultiTurnSpec, input LengthSampler) (LengthSampler, error) {
	if mt == nil || mt.FollowUpInputDist == nil {
		return input, nil
	}
	s, err := NewLengthSampler(*mt.FollowUpInputDist)
	if err != nil {
		return nil, fmt.Errorf("follow_up_input_distribution: %w", err)
	}
	return s, nil
}

// validateMultiTurn checks a client's or cohort's multi_turn block: max_rounds of at least 1
// (NewSessionManager panics otherwise) and a follow_up_input_distribution generation can build,
// checked as a window's input_distribution is (validateDistSpec, then NewLengthSampler).
func validateMultiTurn(prefix string, r *ReasoningSpec) error {
	if r == nil || r.MultiTurn == nil {
		return nil
	}
	mt := r.MultiTurn
	if mt.MaxRounds < 1 {
		return fmt.Errorf("%s: reasoning.multi_turn.max_rounds must be >= 1, got %d", prefix, mt.MaxRounds)
	}
	if mt.FollowUpInputDist != nil {
		name := prefix + ".reasoning.multi_turn.follow_up_input_distribution"
		if err := validateDistSpec(name, mt.FollowUpInputDist); err != nil {
			return err
		}
		if _, err := NewLengthSampler(*mt.FollowUpInputDist); err != nil {
			return fmt.Errorf("%s: %w", name, err)
		}
	}
	return nil
}

// ServeGenDataSpec configures native ServeGen data file loading.
// Used during conversion; not persisted in output YAML.
type ServeGenDataSpec struct {
	Path               string `yaml:"path,omitempty"`
	WindowDurationSecs int    `yaml:"window_duration_secs,omitempty"` // Multi-period: duration of each period
	DrainTimeoutSecs   int    `yaml:"drain_timeout_secs,omitempty"`   // Multi-period: gap between periods
}

// Valid value registries.
var (
	validArrivalProcesses = map[string]bool{
		"poisson": true, "gamma": true, "weibull": true, "constant": true,
	}
	validDistTypes = map[string]bool{
		"gaussian": true, "exponential": true, "pareto_lognormal": true, "lognormal": true, "empirical": true, "constant": true, "uniform": true,
	}
	validCategories = map[string]bool{
		"": true, "language": true, "multimodal": true, "reasoning": true,
	}
	validSLOClasses = map[string]bool{
		"": true, "critical": true, "standard": true, "sheddable": true, "batch": true, "background": true,
	}
)

// LoadWorkloadSpec reads and parses a YAML workload specification file.
// Uses strict parsing: unrecognized keys (typos) are rejected.
func LoadWorkloadSpec(path string) (*WorkloadSpec, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("reading workload spec: %w", err)
	}
	var spec WorkloadSpec
	decoder := yaml.NewDecoder(bytes.NewReader(data))
	decoder.KnownFields(true)
	if err := decoder.Decode(&spec); err != nil {
		return nil, fmt.Errorf("parsing workload spec: %w", homes.Annotate(err, homes.Workload))
	}
	UpgradeV1ToV2(&spec)
	return &spec, nil
}

// Validate checks that all fields in the spec are valid.
func (s *WorkloadSpec) Validate() error {
	if err := s.validateProtocolValues(); err != nil {
		return err
	}
	if !validCategories[s.Category] {
		return fmt.Errorf("unknown category %q; valid: language, multimodal, reasoning", s.Category)
	}
	// Only require aggregate_rate > 0 when at least one client is rate-based
	// (Concurrency == 0). All-concurrency workloads don't need aggregate_rate.
	hasRateBasedClient := false
	for _, c := range s.Clients {
		if c.Concurrency == 0 {
			hasRateBasedClient = true
			break
		}
	}
	// Cohorts are always rate-based (no concurrency field).
	if len(s.Cohorts) > 0 {
		hasRateBasedClient = true
	}
	if hasRateBasedClient {
		// aggregate_rate can be 0 in absolute rate mode. In this mode, each window
		// must have an explicit trace_rate that is used directly instead of being
		// scaled by aggregate_rate. Useful for time-varying workloads.
		if s.AggregateRate == 0 {
			// Verify all rate-based clients have windows with trace_rate
			for i, c := range s.Clients {
				if c.Concurrency == 0 { // rate-based
					if c.Lifecycle == nil || len(c.Lifecycle.Windows) == 0 {
						return fmt.Errorf("aggregate_rate is 0 (absolute rate mode) but client %d has no lifecycle windows with trace_rate", i)
					}
					for j, w := range c.Lifecycle.Windows {
						if w.TraceRate == nil {
							return fmt.Errorf("aggregate_rate is 0 (absolute rate mode) but client %d window %d has no trace_rate", i, j)
						}
					}
				}
			}
			// Cohorts in absolute mode require spike.trace_rate
			if len(s.Cohorts) > 0 {
				for i, cohort := range s.Cohorts {
					// Diurnal/Drain patterns in absolute mode: not yet supported
					if cohort.Diurnal != nil {
						return fmt.Errorf("aggregate_rate is 0 (absolute rate mode) but cohort %d has diurnal pattern (not yet supported; use spike with trace_rate)", i)
					}
					if cohort.Drain != nil {
						return fmt.Errorf("aggregate_rate is 0 (absolute rate mode) but cohort %d has drain pattern (not yet supported; use spike with trace_rate)", i)
					}
					if cohort.Spike != nil {
						if cohort.Spike.TraceRate == nil {
							return fmt.Errorf("aggregate_rate is 0 (absolute rate mode) but cohort %d has spike without trace_rate", i)
						}
						// Validate TraceRate value (R11: prevent NaN/Inf/negative)
						if err := validateFinitePositive(fmt.Sprintf("cohort %d spike.trace_rate", i), *cohort.Spike.TraceRate); err != nil {
							return err
						}
					} else {
						// No temporal pattern at all - would silently generate 0 requests (R1)
						return fmt.Errorf("aggregate_rate is 0 (absolute rate mode) but cohort %d has no spike pattern with trace_rate", i)
					}
				}
			}
		} else {
			// Normal proportional mode: aggregate_rate must be positive
			if err := validateFinitePositive("aggregate_rate", s.AggregateRate); err != nil {
				return err
			}
		}
	}
	if err := validateGoodputTargets(s.GoodputSLOTargets); err != nil {
		return err
	}
	if len(s.Clients) == 0 && s.ServeGenData == nil && len(s.Cohorts) == 0 {
		return fmt.Errorf("at least one client, cohort, or servegen_data path required")
	}
	for i, c := range s.Clients {
		if err := validateClient(&c, i); err != nil {
			return err
		}
	}
	// Mixed concurrency + multi-turn clients: the follow-up budget for
	// concurrency sessions does not account for closed-loop multi-turn
	// follow-ups, which could cause total requests to exceed num_requests.
	hasConcurrency := false
	hasMultiTurn := false
	for _, c := range s.Clients {
		if c.Concurrency > 0 {
			hasConcurrency = true
		}
		if c.Reasoning != nil && c.Reasoning.MultiTurn != nil {
			hasMultiTurn = true
		}
	}
	for _, c := range s.Cohorts {
		if c.Reasoning != nil && c.Reasoning.MultiTurn != nil {
			hasMultiTurn = true
		}
	}
	if hasConcurrency && hasMultiTurn {
		return fmt.Errorf("concurrency clients and multi-turn clients cannot be mixed in the same spec: follow-up budget accounting does not support this combination")
	}
	for i, c := range s.Cohorts {
		if err := validateCohort(&c, i); err != nil {
			return err
		}
	}

	if err := s.validatePhases(); err != nil {
		return err
	}

	// Empty slo_class normalizes to "standard" in metrics; mixed specs corrupt per-tier capacity planning signals.
	hasExplicitSLO := false
	hasEmptySLO := false
	var explicitIDs []string
	var emptyIDs []string

	if s.InferencePerf == nil && s.ServeGenData == nil {
		for i, c := range s.Clients {
			if c.SLOClass != "" {
				hasExplicitSLO = true
				explicitIDs = append(explicitIDs, fmt.Sprintf("clients[%d]", i))
			} else {
				hasEmptySLO = true
				emptyIDs = append(emptyIDs, fmt.Sprintf("clients[%d]", i))
			}
		}
	}

	for i, c := range s.Cohorts {
		if c.SLOClass != "" {
			hasExplicitSLO = true
			explicitIDs = append(explicitIDs, fmt.Sprintf("cohorts[%d]", i))
		} else {
			hasEmptySLO = true
			emptyIDs = append(emptyIDs, fmt.Sprintf("cohorts[%d]", i))
		}
	}

	if hasExplicitSLO && hasEmptySLO {
		explicitSample := explicitIDs
		if len(explicitSample) > 3 {
			explicitSample = explicitSample[:3]
		}
		emptySample := emptyIDs
		if len(emptySample) > 3 {
			emptySample = emptySample[:3]
		}
		return fmt.Errorf(
			"mixed slo_class specification: if any client/cohort specifies slo_class, all must specify it; "+
				"%d have explicit values %v, %d are empty %v",
			len(explicitIDs), explicitSample,
			len(emptyIDs), emptySample,
		)
	}

	return nil
}

func validateClient(c *ClientSpec, idx int) error {
	prefix := fmt.Sprintf("client[%d]", idx)
	if !validSLOClasses[c.SLOClass] {
		return fmt.Errorf("%s: unknown slo_class %q; valid: critical, standard, sheddable, batch, background, or empty", prefix, c.SLOClass)
	}
	// R3: Validate concurrency and think_time_us
	if c.Concurrency < 0 {
		return fmt.Errorf("%s: concurrency must be non-negative, got %d", prefix, c.Concurrency)
	}
	if err := check.DurationUs(prefix+".think_time_us", c.ThinkTimeUs); err != nil {
		return err
	}
	if err := check.DurationUs(prefix+".ramp_up_us", c.RampUpUs); err != nil {
		return err
	}
	if c.RampUpUs > 0 && c.Concurrency == 0 {
		return fmt.Errorf("%s: ramp_up_us applies to a concurrency client; this client states no concurrency", prefix)
	}
	// Mutual exclusion: concurrency and rate_fraction cannot both be set
	if c.Concurrency > 0 && c.RateFraction > 0 {
		return fmt.Errorf("%s: concurrency and rate_fraction are mutually exclusive", prefix)
	}
	// Only require rate_fraction when not using concurrency mode
	if c.Concurrency == 0 {
		if err := validateFinitePositive(prefix+".rate_fraction", c.RateFraction); err != nil {
			return err
		}
	}
	// Arrival process and CV only apply to rate-based clients. Concurrency clients
	// use staggered fixed seed times and never construct an arrival sampler.
	// CustomSamplerFactory also bypasses arrival process validation (programmatic injection).
	if c.Concurrency == 0 && c.CustomSamplerFactory == nil {
		if !validArrivalProcesses[c.Arrival.Process] {
			return fmt.Errorf("%s: unknown arrival process %q; valid: poisson, gamma, weibull, constant", prefix, c.Arrival.Process)
		}
		if c.Arrival.Process == "weibull" && c.Arrival.CV != nil {
			// Skip CV bounds check when explicit MLE-fitted shape/scale are
			// provided. In that case CV is informational metadata from the
			// ServeGen trace and is not used for distribution derivation.
			hasExplicitParams := c.Arrival.Shape != nil && c.Arrival.Scale != nil &&
				*c.Arrival.Shape > 0 && *c.Arrival.Scale > 0
			if !hasExplicitParams {
				cv := *c.Arrival.CV
				if cv < 0.01 || cv > 10.4 {
					return fmt.Errorf("%s: weibull CV must be in [0.01, 10.4], got %f", prefix, cv)
				}
			}
		}
	}
	if c.Concurrency == 0 && c.Arrival.CV != nil {
		if err := validateFinitePositive(prefix+".cv", *c.Arrival.CV); err != nil {
			return err
		}
	}
	// Validate explicit shape/scale parameters if provided (ServeGen MLE-fitted params)
	if c.Arrival.Shape != nil {
		if err := validateFinitePositive(prefix+".arrival.shape", *c.Arrival.Shape); err != nil {
			return err
		}
	}
	if c.Arrival.Scale != nil {
		if err := validateFinitePositive(prefix+".arrival.scale", *c.Arrival.Scale); err != nil {
			return err
		}
	}
	if err := check.TokenCount(prefix+".prefix_length", int64(c.PrefixLength)); err != nil {
		return err
	}
	if err := validateDistSpec(prefix+".input_distribution", &c.InputDist); err != nil {
		return err
	}
	if err := validateDistSpec(prefix+".output_distribution", &c.OutputDist); err != nil {
		return err
	}
	// R3: Validate timeout if specified (negative values are invalid)
	if c.Timeout != nil {
		if err := check.DurationUs(prefix+".timeout", *c.Timeout); err != nil {
			return err
		}
	}
	if c.SLOTargetUs != nil {
		if err := check.DurationUs(prefix+".slo_target_us", *c.SLOTargetUs); err != nil {
			return err
		}
	}
	// Validate MaxRounds for reasoning/multi-turn (prevents panic in NewSessionManager)
	if err := validateMultiTurn(prefix, c.Reasoning); err != nil {
		return err
	}
	// Validate lifecycle windows (#1131): empty or degenerate windows would cause
	// the generator to loop indefinitely against a MaxInt64 horizon.
	if c.Lifecycle != nil {
		if len(c.Lifecycle.Windows) == 0 {
			return fmt.Errorf("%s: lifecycle specified with no windows", prefix)
		}
		for j, w := range c.Lifecycle.Windows {
			if w.StartUs < 0 {
				return fmt.Errorf("%s: lifecycle.windows[%d] has negative start_us (%d)", prefix, j, w.StartUs)
			}
			if w.EndUs <= w.StartUs {
				return fmt.Errorf("%s: lifecycle.windows[%d] has end_us (%d) <= start_us (%d)", prefix, j, w.EndUs, w.StartUs)
			}
			// Validate per-window distribution overrides up front (#1460). These
			// are consumed by generateRequestsForWindow only when a window is built,
			// so an invalid override would otherwise surface as a generation-time
			// error — and with a binding maxRequests cap the streaming source may
			// never build a late malformed window, so the run would silently
			// complete on an invalid spec. Validating here rejects a malformed
			// spec at the same point, independent of cap or horizon.
			//
			// We attempt NewLengthSampler (the exact constructor
			// generateRequestsForWindow calls) rather than the weaker
			// validateDistSpec, so Validate rejects precisely what generation would:
			// unknown type AND missing required params AND min>max. NewLengthSampler
			// is a pure, side-effect-free constructor; the sampler is discarded.
			if w.InputDist != nil {
				if err := validateDistSpec(fmt.Sprintf("%s.lifecycle.windows[%d].input_distribution", prefix, j), w.InputDist); err != nil {
					return err
				}
				if _, err := NewLengthSampler(*w.InputDist); err != nil {
					return fmt.Errorf("%s.lifecycle.windows[%d].input_distribution: %w", prefix, j, err)
				}
			}
			if w.OutputDist != nil {
				if err := validateDistSpec(fmt.Sprintf("%s.lifecycle.windows[%d].output_distribution", prefix, j), w.OutputDist); err != nil {
					return err
				}
				if _, err := NewLengthSampler(*w.OutputDist); err != nil {
					return fmt.Errorf("%s.lifecycle.windows[%d].output_distribution: %w", prefix, j, err)
				}
			}
		}
	}
	return nil
}

func validateDistSpec(prefix string, d *DistSpec) error {
	if !validDistTypes[d.Type] {
		return fmt.Errorf("%s: unknown distribution type %q; valid: gaussian, exponential, pareto_lognormal, empirical, constant, lognormal, uniform", prefix, d.Type)
	}
	for name, val := range d.Params {
		if math.IsNaN(val) || math.IsInf(val, 0) {
			return fmt.Errorf("%s.params.%s must be a finite number, got %f", prefix, name, val)
		}
	}
	return nil
}

// maxCohortPopulation caps per-cohort population to prevent OOM from YAML input.
const maxCohortPopulation = 100_000

func validateCohort(c *CohortSpec, idx int) error {
	prefix := fmt.Sprintf("cohort[%d]", idx)
	if c.Population <= 0 {
		return fmt.Errorf("%s: population must be positive, got %d", prefix, c.Population)
	}
	if c.Population > maxCohortPopulation {
		return fmt.Errorf("%s: population %d exceeds maximum %d", prefix, c.Population, maxCohortPopulation)
	}
	if err := validateFinitePositive(prefix+".rate_fraction", c.RateFraction); err != nil {
		return err
	}
	if !validSLOClasses[c.SLOClass] {
		return fmt.Errorf("%s: unknown slo_class %q; valid: critical, standard, sheddable, batch, background, or empty", prefix, c.SLOClass)
	}
	if !validArrivalProcesses[c.Arrival.Process] {
		return fmt.Errorf("%s: unknown arrival process %q; valid: poisson, gamma, weibull, constant", prefix, c.Arrival.Process)
	}
	if c.Arrival.Process == "weibull" && c.Arrival.CV != nil {
		// Skip CV bounds check when explicit MLE-fitted shape/scale are
		// provided (same logic as validateClient).
		hasExplicitParams := c.Arrival.Shape != nil && c.Arrival.Scale != nil &&
			*c.Arrival.Shape > 0 && *c.Arrival.Scale > 0
		if !hasExplicitParams {
			cv := *c.Arrival.CV
			if cv < 0.01 || cv > 10.4 {
				return fmt.Errorf("%s: weibull CV must be in [0.01, 10.4], got %f", prefix, cv)
			}
		}
	}
	if c.Arrival.CV != nil {
		if err := validateFinitePositive(prefix+".cv", *c.Arrival.CV); err != nil {
			return err
		}
	}
	// Validate explicit shape/scale parameters if provided (ServeGen MLE-fitted params)
	if c.Arrival.Shape != nil {
		if err := validateFinitePositive(prefix+".arrival.shape", *c.Arrival.Shape); err != nil {
			return err
		}
	}
	if c.Arrival.Scale != nil {
		if err := validateFinitePositive(prefix+".arrival.scale", *c.Arrival.Scale); err != nil {
			return err
		}
	}
	if err := validateDistSpec(prefix+".input_distribution", &c.InputDist); err != nil {
		return err
	}
	if err := validateDistSpec(prefix+".output_distribution", &c.OutputDist); err != nil {
		return err
	}
	if c.Diurnal != nil {
		if math.IsNaN(c.Diurnal.PeakToTroughRatio) || math.IsInf(c.Diurnal.PeakToTroughRatio, 0) || c.Diurnal.PeakToTroughRatio < 1.0 {
			return fmt.Errorf("%s: diurnal peak_to_trough_ratio must be a finite number >= 1.0, got %f", prefix, c.Diurnal.PeakToTroughRatio)
		}
		if c.Diurnal.PeakHour < 0 || c.Diurnal.PeakHour > 23 {
			return fmt.Errorf("%s: diurnal peak_hour must be 0-23, got %d", prefix, c.Diurnal.PeakHour)
		}
	}
	if c.Spike != nil {
		if c.Spike.StartTimeUs < 0 {
			return fmt.Errorf("%s: spike start_time_us must be non-negative, got %d", prefix, c.Spike.StartTimeUs)
		}
		if c.Spike.DurationUs <= 0 {
			return fmt.Errorf("%s: spike duration_us must be > 0, got %d", prefix, c.Spike.DurationUs)
		}
	}
	if c.Drain != nil {
		if c.Drain.StartTimeUs < 0 {
			return fmt.Errorf("%s: drain start_time_us must be non-negative, got %d", prefix, c.Drain.StartTimeUs)
		}
		if c.Drain.RampDurationUs <= 0 {
			return fmt.Errorf("%s: drain ramp_duration_us must be > 0, got %d", prefix, c.Drain.RampDurationUs)
		}
	}
	if err := check.TokenCount(prefix+".prefix_length", int64(c.PrefixLength)); err != nil {
		return err
	}
	if c.PrefixSharing != "" && c.PrefixSharing != "shared" && c.PrefixSharing != "per_member" {
		return fmt.Errorf("%s: prefix_sharing must be \"shared\" or \"per_member\", got %q", prefix, c.PrefixSharing)
	}
	if c.PrefixSharing == "per_member" && c.PrefixGroup == "" {
		return fmt.Errorf("%s: prefix_sharing \"per_member\" requires prefix_group to be set", prefix)
	}
	if c.Timeout != nil {
		if err := check.DurationUs(prefix+".timeout", *c.Timeout); err != nil {
			return err
		}
	}
	if c.SLOTargetUs != nil {
		if err := check.DurationUs(prefix+".slo_target_us", *c.SLOTargetUs); err != nil {
			return err
		}
	}
	if err := validateMultiTurn(prefix, c.Reasoning); err != nil {
		return err
	}
	return nil
}

// IsValidSLOClass reports whether name is a valid v2 SLO class.
// Valid classes: "", "critical", "standard", "sheddable", "batch", "background".
func IsValidSLOClass(name string) bool {
	return validSLOClasses[name]
}

// validateFinitePositive is the one validator for a positive rate or parameter (check.PositiveFinite),
// which --rate meets too (SIM-11).
func validateFinitePositive(name string, val float64) error {
	return check.PositiveFinite(name, val)
}

// validateProtocolValues checks the run's protocol values the way DrainSpec's are checked: stated
// in units, not negative, consistent with each other, and for a closed-loop run.
func (s *WorkloadSpec) validateProtocolValues() error {
	if err := check.DurationUs("duration_us", s.DurationUs); err != nil {
		return err
	}
	if err := check.DurationUs("warmup_us", s.WarmupUs); err != nil {
		return err
	}
	if s.WarmupRequests < 0 {
		return fmt.Errorf("warmup_requests must be non-negative, got %d", s.WarmupRequests)
	}
	if math.IsNaN(s.RandomRangeRatio) || s.RandomRangeRatio < 0 || s.RandomRangeRatio > 1 {
		return fmt.Errorf("random_range_ratio must be in [0, 1], got %v", s.RandomRangeRatio)
	}
	if s.WarmupUs > 0 && s.WarmupRequests > 0 {
		return fmt.Errorf("warmup_us and warmup_requests are exclusive: a warm-up is a time or a request count")
	}
	if s.DurationUs > 0 && s.WarmupUs >= s.DurationUs {
		return fmt.Errorf("warmup_us (%d) is not shorter than duration_us (%d): nothing would be measured", s.WarmupUs, s.DurationUs)
	}
	if s.DurationUs > 0 && s.Horizon > 0 {
		return fmt.Errorf("duration_us and horizon both end the run; state one")
	}
	if s.RandomRangeRatio > 0 && s.Protocol == "" {
		return fmt.Errorf("random_range_ratio is a protocol's value: name the protocol, or state each client's distribution")
	}
	if s.Protocol != "" || s.DurationUs > 0 || s.WarmupUs > 0 || s.WarmupRequests > 0 {
		if !s.ClosedLoop() {
			return fmt.Errorf("protocol, duration_us and the warm-up apply to a closed-loop run; no client states a concurrency")
		}
	}
	return nil
}

// ClosedLoop reports whether the specification has a concurrency client, the closed-loop users
// a protocol's ramp-up, duration and warm-up apply to.
func (s *WorkloadSpec) ClosedLoop() bool {
	for i := range s.Clients {
		if s.Clients[i].Concurrency > 0 {
			return true
		}
	}
	return false
}
