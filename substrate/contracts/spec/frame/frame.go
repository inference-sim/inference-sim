// Package frame describes the frame document: the document that states how a run is
// measured (design §8.6, SIM-19). A run's scenario states what serves and its workload
// states what arrives; the frame document states everything else about the run: the seed
// every random draw derives from, the stop rule, the warm-up rule, the metric definitions
// (the goodput targets of each service-level class), the replications and the rule for
// their intervals, what the run records beyond its reported values, and the data it reads
// (the catalog, the coefficient registry and the overlays applied to them, SIM-6).
//
// A frame field may have a default, which this schema names (Defaults). The stop rule has
// none: a document that states no stop rule is refused, so a reader of a Result never has
// to guess when the run ended (SIM-20). Warm-up has one home: a client that warms up before
// it measures states its warm-up in the workload, and a frame document that also states
// one is refused (§8.6).
//
// The Result records the frame document whole, as the run resolved it (Resolve), so that a
// run is reproduced by taking its documents out of its Result (SIM-19).
package frame

// Kind is the value of Document.Kind.
const Kind = "Frame"

// SchemaVersion is the frame schema this package reads and writes.
const SchemaVersion = 1

// The schema's defaults. A field the document leaves out takes the value here, and the
// Result records the field's source as the schema's default (SIM-20).
const (
	// DefaultSeed is the seed of a document that states none.
	DefaultSeed int64 = 42
	// DefaultReplications is one replication: point estimates that state they carry no
	// interval (design §8.8).
	DefaultReplications = 1
	// DefaultMaxReplications and DefaultIntervalWidth apply when replications ask for an
	// interval and the document states neither.
	DefaultMaxReplications = 30
	DefaultIntervalWidth   = 0.10
	// DefaultTraceLevel records no decision trace.
	DefaultTraceLevel = TraceNone
)

// StopRule names when a run ends.
type StopRule string

const (
	// StopWorkloadEnd: the run ends when every request the workload generates has a fate.
	StopWorkloadEnd StopRule = "workload_end"
	// StopHorizon: the run ends at a simulated time, or when the workload ends if that comes
	// first (an idle simulator has nothing left to run).
	StopHorizon StopRule = "horizon"
)

// TraceLevel is how much of the router's decisions a run records.
type TraceLevel string

const (
	TraceNone      TraceLevel = "none"
	TraceDecisions TraceLevel = "decisions"
)

// Document is the frame document.
type Document struct {
	Kind          string `yaml:"kind"`
	SchemaVersion int    `yaml:"schema_version"`
	// Seed is the seed every random substream derives from (§8.4). Absent: DefaultSeed.
	Seed *int64 `yaml:"seed,omitempty"`
	// Stop is the stop rule. Required: it has no default.
	Stop *Stop `yaml:"stop,omitempty"`
	// Warmup leaves the start of the run out of the measured window. Absent: none. It is
	// refused when the workload states a warm-up (§8.6).
	Warmup *Warmup `yaml:"warmup,omitempty"`
	// Metrics are the metric definitions the run states beyond the registry's (§8.7).
	Metrics *Metrics `yaml:"metrics,omitempty"`
	// Replications states how many replications the figures come from. Absent: one.
	Replications *Replications `yaml:"replications,omitempty"`
	// Observations are what the run records beyond its reported values, none of which
	// changes what is simulated (SIM-10).
	Observations *Observations `yaml:"observations,omitempty"`
	// Data names the catalog and the coefficient registry (SIM-6). Absent: the embedded
	// copies.
	Data *Data `yaml:"data,omitempty"`
}

// Stop is the stop rule.
type Stop struct {
	Rule StopRule `yaml:"rule"`
	// HorizonS is the simulated time, in seconds, at which a horizon rule stops the run.
	HorizonS *float64 `yaml:"horizon_s,omitempty"`
}

// Warmup is the warm-up rule: a number of leading requests or a duration, not both.
type Warmup struct {
	Requests  *int     `yaml:"requests,omitempty"`
	DurationS *float64 `yaml:"duration_s,omitempty"`
}

// Metrics are the metric definitions a frame states.
type Metrics struct {
	// Goodput holds the targets of each service-level class, by dimension.
	Goodput *Goodput `yaml:"goodput,omitempty"`
}

// Goodput is the goodput targets: for each dimension, the target in seconds of each
// service-level class. A request meets its class's targets on every dimension stated.
type Goodput struct {
	TTFTS map[string]float64 `yaml:"ttft_s,omitempty"`
	ITLS  map[string]float64 `yaml:"itl_s,omitempty"`
	E2ES  map[string]float64 `yaml:"e2e_s,omitempty"`
}

// Replications states the replications and the rule for their intervals (§8.8).
type Replications struct {
	// Count is 1 (point estimates) or at least MinIntervalReplications (an interval).
	Count *int `yaml:"count,omitempty"`
	// Max and IntervalWidth are the stopping rule of an interval: replications continue
	// until every figure's interval is no wider than IntervalWidth of the figure, or Max
	// ran. They need a Count that asks for an interval.
	Max           *int     `yaml:"max,omitempty"`
	IntervalWidth *float64 `yaml:"interval_width,omitempty"`
}

// MinIntervalReplications is the fewest replications an interval is computed from.
const MinIntervalReplications = 5

// Observations are what a run records beyond its reported values.
type Observations struct {
	// TraceLevel selects the router decision trace. Absent: DefaultTraceLevel.
	TraceLevel *TraceLevel `yaml:"trace_level,omitempty"`
	// CounterfactualK records the k best endpoints the router scored per decision.
	CounterfactualK *int `yaml:"counterfactual_k,omitempty"`
	// SummarizeTrace prints the decision trace's summary.
	SummarizeTrace *bool `yaml:"summarize_trace,omitempty"`
	// ServerSeriesIntervalS is the bin width, in seconds, of the per-engine metrics series;
	// 0 or absent records none.
	ServerSeriesIntervalS *float64 `yaml:"server_series_interval_s,omitempty"`
	// Detectors names the steady-state detector, "settle", or none.
	Detectors *string `yaml:"detectors,omitempty"`
}

// Data names the data a run reads (SIM-6). A directory named replaces the embedded copy
// whole; the overlays are applied to the copy in use, in order. A named directory never
// overlays.
type Data struct {
	Catalog          string   `yaml:"catalog,omitempty"`
	Registry         string   `yaml:"registry,omitempty"`
	CatalogOverlays  []string `yaml:"catalog_overlays,omitempty"`
	RegistryOverlays []string `yaml:"registry_overlays,omitempty"`
}
