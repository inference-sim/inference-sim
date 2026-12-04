package frame

import (
	"fmt"
	"math"

	"github.com/inference-sim/inference-sim/substrate/contracts/check"
)

// Parse reads a frame document strictly: an unknown key, a repeated key or a number that
// does not convert exactly is an error naming path (SUB-12). It does not validate.
func Parse(path string, data []byte) (*Document, error) {
	var d Document
	if err := validate.DecodeStrict(path, data, &d); err != nil {
		return nil, err
	}
	return &d, nil
}

// Validate is the field-level validation of a frame document.
func (d *Document) Validate() *validate.Problems {
	p := &validate.Problems{}
	if d.Kind != Kind {
		p.Field("kind", "must be %q, got %q", Kind, d.Kind)
	}
	if d.SchemaVersion != SchemaVersion {
		p.Field("schema_version", "must be %d, got %d", SchemaVersion, d.SchemaVersion)
	}
	d.validateStop(p)
	if d.Warmup != nil {
		w := d.Warmup
		switch {
		case w.Requests != nil && w.DurationS != nil:
			p.Field("warmup", "states both requests and duration_s: a warm-up is one rule")
		case w.Requests == nil && w.DurationS == nil:
			p.Field("warmup", "states no rule: give requests or duration_s, or leave warmup out for none")
		case w.Requests != nil && *w.Requests <= 0:
			p.Field("warmup.requests", "must be positive, got %d", *w.Requests)
		case w.DurationS != nil && p.FiniteField("warmup.duration_s", *w.DurationS) && *w.DurationS <= 0:
			p.Field("warmup.duration_s", "must be positive, got %v", *w.DurationS)
		}
	}
	if d.Metrics != nil && d.Metrics.Goodput != nil {
		g := d.Metrics.Goodput
		for dim, m := range map[string]map[string]float64{"ttft_s": g.TTFTS, "itl_s": g.ITLS, "e2e_s": g.E2ES} {
			for class, v := range m {
				at := fmt.Sprintf("metrics.goodput.%s.%s", dim, class)
				if class == "" {
					p.Field("metrics.goodput."+dim, "a target names its service-level class")
				}
				if p.FiniteField(at, v) && v <= 0 {
					p.Field(at, "must be positive, got %v", v)
				}
			}
		}
	}
	d.validateReplications(p)
	if o := d.Observations; o != nil {
		if o.TraceLevel != nil && *o.TraceLevel != TraceNone && *o.TraceLevel != TraceDecisions {
			p.Field("observations.trace_level", "must be %q or %q, got %q", TraceNone, TraceDecisions, *o.TraceLevel)
		}
		if o.CounterfactualK != nil && *o.CounterfactualK < 0 {
			p.Field("observations.counterfactual_k", "must not be negative, got %d", *o.CounterfactualK)
		}
		if o.ServerSeriesIntervalS != nil && p.FiniteField("observations.server_series_interval_s", *o.ServerSeriesIntervalS) &&
			*o.ServerSeriesIntervalS < 0 {
			p.Field("observations.server_series_interval_s", "must not be negative, got %v", *o.ServerSeriesIntervalS)
		}
	}
	return p
}

func (d *Document) validateStop(p *validate.Problems) {
	if d.Stop == nil {
		p.Field("stop", "required: the frame always states when the run ends (the end of the workload, or a horizon); it has no default")
		return
	}
	s := d.Stop
	switch s.Rule {
	case StopWorkloadEnd:
		if s.HorizonS != nil {
			p.Field("stop.horizon_s", "a %q rule has no horizon; use rule %q to stop at one", StopWorkloadEnd, StopHorizon)
		}
	case StopHorizon:
		switch {
		case s.HorizonS == nil:
			p.Field("stop.horizon_s", "required by the %q rule", StopHorizon)
		case p.FiniteField("stop.horizon_s", *s.HorizonS) && *s.HorizonS <= 0:
			p.Field("stop.horizon_s", "must be positive, got %v", *s.HorizonS)
		}
	case "":
		p.Field("stop.rule", "required: %q or %q", StopWorkloadEnd, StopHorizon)
	default:
		p.Field("stop.rule", "must be %q or %q, got %q", StopWorkloadEnd, StopHorizon, s.Rule)
	}
}

func (d *Document) validateReplications(p *validate.Problems) {
	r := d.Replications
	if r == nil {
		return
	}
	n := DefaultReplications
	if r.Count != nil {
		n = *r.Count
		if n != 1 && n < MinIntervalReplications {
			p.Field("replications.count", "an interval is computed from at least %d replications; use 1 for a point estimate, got %d",
				MinIntervalReplications, n)
		}
	}
	if n == 1 && (r.Max != nil || r.IntervalWidth != nil) {
		p.Field("replications", "max and interval_width need a count of %d or more: one replication reports a point estimate with no interval",
			MinIntervalReplications)
	}
	if r.Max != nil && n > 1 && *r.Max < n {
		p.Field("replications.max", "%d is below the count %d", *r.Max, n)
	}
	if r.IntervalWidth != nil && (!(*r.IntervalWidth > 0) || math.IsInf(*r.IntervalWidth, 0)) {
		p.Field("replications.interval_width", "a positive fraction of the figure, got %v", *r.IntervalWidth)
	}
}
