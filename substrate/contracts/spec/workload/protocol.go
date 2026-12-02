package workload

import (
	"fmt"
	"math"
	"sort"
	"strings"

	validate "github.com/inference-sim/inference-sim/substrate/contracts/check"
)

// ProtocolDefinition is a benchmark client's protocol as the catalog states it, in a
// workloads/<name>.yaml whose top-level key is protocol:. A protocol is the client's rules: how
// its closed-loop users start, whether a run ends at a time or at a request count, whether it
// cuts a warm-up from its measured window, and what it does with requests in flight at the end.
// The values (the ramp-up, the duration, the warm-up) belong to a run, which states them in its
// workload specification (Spec.Protocol names the preset; RampUpUs, DurationUs, WarmupUs and
// WarmupRequests are the values). Defaults are the values a run that states none takes.
type ProtocolDefinition struct {
	// Client names the benchmark client and its release or commit.
	Client string `yaml:"client"`
	// Source cites where the rules are read from: files of the client at that release.
	Source string `yaml:"source"`
	// Takes lists the values the client has. A specification that states a value the protocol
	// does not take is refused by name.
	Takes []ProtocolValue `yaml:"takes,omitempty"`
	// By is how the client ends a run.
	By ProtocolEnd `yaml:"by"`
	// InFlightAtEnd is what the client does with requests in flight when the run ends.
	InFlightAtEnd InFlightRule `yaml:"in_flight_at_end"`
	// Statistics names the statistic family the client reports.
	Statistics string `yaml:"statistics"`
	// Unmodelled lists rules of the client that a run of the simulator does not carry out.
	Unmodelled []string `yaml:"unmodelled,omitempty"`
	// LengthDraw is how the client draws each request's lengths around the nominal length n, given
	// the range ratio r; required when the protocol takes random_range_ratio.
	LengthDraw LengthDraw `yaml:"length_draw,omitempty"`
	// Defaults are the values a specification that names the protocol takes when it states none.
	Defaults ProtocolValues `yaml:"defaults,omitempty"`
}

// ProtocolValues are the values a run gives a protocol, in the units of their names.
type ProtocolValues struct {
	RampUpUs       int64 `yaml:"ramp_up_us,omitempty"`
	DurationUs     int64 `yaml:"duration_us,omitempty"`
	WarmupUs       int64 `yaml:"warmup_us,omitempty"`
	WarmupRequests int   `yaml:"warmup_requests,omitempty"`
	// RandomRangeRatio is the client's range ratio for its random lengths (see LengthDraw).
	RandomRangeRatio float64 `yaml:"random_range_ratio,omitempty"`
}

// ProtocolValue names one value a protocol can take.
type ProtocolValue string

const (
	ValueRampUp         ProtocolValue = "ramp_up_us"
	ValueDuration       ProtocolValue = "duration_us"
	ValueWarmupDuration ProtocolValue = "warmup_us"
	ValueWarmupRequests ProtocolValue = "warmup_requests"
	ValueRangeRatio     ProtocolValue = "random_range_ratio"
)

var allProtocolValues = []ProtocolValue{ValueRampUp, ValueDuration, ValueWarmupDuration, ValueWarmupRequests, ValueRangeRatio}

// ProtocolEnd is how a client ends a run.
type ProtocolEnd string

const (
	// EndByDuration: at a time. EndByRequests: after a given number of requests (num_requests).
	// EndByEither: whichever of the two the run states first reached.
	EndByDuration ProtocolEnd = "duration"
	EndByRequests ProtocolEnd = "requests"
	EndByEither   ProtocolEnd = "either"
)

// InFlightRule is what a client does with requests in flight at the end of a run.
type InFlightRule string

const (
	// InFlightCancelled: the client cancels them; a cancelled request is not a success.
	InFlightCancelled InFlightRule = "cancelled"
	// InFlightAwaited: the client waits for every request.
	InFlightAwaited InFlightRule = "awaited"
)

// LengthDraw is a client's rule for drawing request lengths from a range ratio r around a
// nominal length n; the draw is an integer uniform over the range, both ends included.
type LengthDraw string

const (
	// DrawLowerFraction: [floor(r*n), n] (InferenceX's benchmark_serving.py).
	DrawLowerFraction LengthDraw = "lower_fraction"
	// DrawSymmetric: [floor(n*(1-r)), ceil(n*(1+r))] (vLLM's random dataset).
	DrawSymmetric LengthDraw = "symmetric"
)

// Range is the inclusive range the draw covers for nominal length n at ratio r, at least 1.
func (d LengthDraw) Range(n int, r float64) (lo, hi int) {
	switch d {
	case DrawLowerFraction:
		lo, hi = int(math.Floor(float64(n)*r)), n
	case DrawSymmetric:
		lo, hi = int(math.Floor(float64(n)*(1-r))), int(math.Ceil(float64(n)*(1+r)))
	default:
		lo, hi = n, n
	}
	return max(lo, 1), max(hi, 1)
}

// Takes reports whether the protocol has the value.
func (d *ProtocolDefinition) TakesValue(v ProtocolValue) bool {
	for _, t := range d.Takes {
		if t == v {
			return true
		}
	}
	return false
}

// Validate checks the definition: it cites its source, takes only known values, and its
// defaults are values it takes.
func (d *ProtocolDefinition) Validate() *validate.Problems {
	p := &validate.Problems{}
	if strings.TrimSpace(d.Client) == "" {
		p.Field("client", "required: the benchmark client and its release")
	}
	if strings.TrimSpace(d.Source) == "" {
		p.Field("source", "required: the files of the client the rules are read from")
	}
	if strings.TrimSpace(d.Statistics) == "" {
		p.Field("statistics", "required: the statistic family the client reports")
	}
	seen := map[ProtocolValue]bool{}
	for i, t := range d.Takes {
		known := false
		for _, k := range allProtocolValues {
			known = known || t == k
		}
		switch {
		case !known:
			p.Field(fmt.Sprintf("takes[%d]", i), "%q is not one of %v", t, allProtocolValues)
		case seen[t]:
			p.Field(fmt.Sprintf("takes[%d]", i), "%q is listed twice", t)
		}
		seen[t] = true
	}
	switch d.By {
	case EndByDuration:
		if !seen[ValueDuration] {
			p.Field("by", "a client that ends at a time takes %s", ValueDuration)
		}
	case EndByRequests:
		if seen[ValueDuration] {
			p.Field("takes", "a client that ends by request count takes no %s", ValueDuration)
		}
	case EndByEither:
		if !seen[ValueDuration] {
			p.Field("by", "%q means a duration or a count; the client takes no %s", d.By, ValueDuration)
		}
	default:
		p.Field("by", "%q is not duration, requests or either", d.By)
	}
	if seen[ValueRangeRatio] {
		switch d.LengthDraw {
		case DrawLowerFraction, DrawSymmetric:
		default:
			p.Field("length_draw", "%q is not %s or %s; a protocol that takes %s states how it draws lengths", d.LengthDraw, DrawLowerFraction, DrawSymmetric, ValueRangeRatio)
		}
	} else if d.LengthDraw != "" {
		p.Field("length_draw", "a protocol that takes no %s states no length draw", ValueRangeRatio)
	}
	switch d.InFlightAtEnd {
	case InFlightCancelled, InFlightAwaited:
	default:
		p.Field("in_flight_at_end", "%q is not %s or %s", d.InFlightAtEnd, InFlightCancelled, InFlightAwaited)
	}
	v := d.Defaults
	for name, set := range map[ProtocolValue]bool{ValueRampUp: v.RampUpUs != 0, ValueDuration: v.DurationUs != 0,
		ValueWarmupDuration: v.WarmupUs != 0, ValueWarmupRequests: v.WarmupRequests != 0, ValueRangeRatio: v.RandomRangeRatio != 0} {
		if set && !seen[name] {
			p.Field("defaults."+string(name), "the protocol does not take this value")
		}
	}
	p.Merge("defaults", v.validate())
	if v.RandomRangeRatio != 0 && d.LengthDraw == DrawSymmetric && v.RandomRangeRatio >= 1 {
		p.Field("defaults.random_range_ratio", "a symmetric draw needs a ratio below 1")
	}
	return p
}

func (v ProtocolValues) validate() *validate.Problems {
	p := &validate.Problems{}
	if v.RampUpUs < 0 {
		p.Field("ramp_up_us", "must not be negative")
	}
	if v.DurationUs < 0 {
		p.Field("duration_us", "must not be negative")
	}
	if v.WarmupUs < 0 {
		p.Field("warmup_us", "must not be negative")
	}
	if v.WarmupRequests < 0 {
		p.Field("warmup_requests", "must not be negative")
	}
	if math.IsNaN(v.RandomRangeRatio) || v.RandomRangeRatio < 0 || v.RandomRangeRatio > 1 {
		p.Field("random_range_ratio", "must lie in [0, 1]")
	}
	if v.WarmupUs > 0 && v.WarmupRequests > 0 {
		p.Field("warmup_us", "a warm-up is a time or a request count, not both")
	}
	if v.DurationUs > 0 && v.WarmupUs >= v.DurationUs {
		p.Field("warmup_us", "is not shorter than duration_us: nothing would be measured")
	}
	return p
}

// CatalogProtocol is one catalog workloads/<name>.yaml of the protocol form.
type CatalogProtocol struct {
	// Name is the entry's name, its file stem.
	Name string
	ProtocolDefinition
}

// Validate checks the protocol and its name.
func (c *CatalogProtocol) Validate() *validate.Problems {
	p := c.ProtocolDefinition.Validate()
	if c.Name == "" {
		p.Errorf("a catalog protocol has no name")
	}
	return p
}

// ProtocolNames lists the names, sorted, for a message.
func ProtocolNames(m map[string]*CatalogWorkload) []string {
	var out []string
	for k, w := range m {
		if w.Protocol != nil {
			out = append(out, k)
		}
	}
	sort.Strings(out)
	return out
}

// ValuesFrom reads the values a specification states.
func (s *Spec) ProtocolValues() ProtocolValues {
	v := ProtocolValues{DurationUs: s.DurationUs, WarmupUs: s.WarmupUs, WarmupRequests: s.WarmupRequests, RandomRangeRatio: s.RandomRangeRatio}
	for _, c := range s.Clients {
		if c.RampUpUs > v.RampUpUs {
			v.RampUpUs = c.RampUpUs
		}
	}
	return v
}
