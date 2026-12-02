package cmd

// The closed-loop measurement protocol of `blis run`: a staggered start (ramp_up_us), a run that
// ends at a time (duration_us) and a measured window that leaves out a warm-up (warmup_us or
// warmup_requests). They follow the benchmark client GuideLLM, whose concurrent profile the measured runs of the
// configiq scorecard used (GuideLLM 0.8.1):
//
//   - ramp-up: the first request of stream i of N starts at start + ramp_up * i / N, and every
//     later request of a stream starts when the stream's previous one completes
//     (scheduler/strategies.py ConcurrentStrategy.next_request_time).
//   - duration: at max_seconds after the first request starts, the client stops sending and
//     cancels the requests in flight (scheduler/constraints/request.py MaxDurationConstraint:
//     request_queuing "stop", request_processing "stop_local"; worker.py cancels what is in
//     flight and reports it "cancelled"). A cancelled request is not a successful one.
//   - warm-up: a duration, or a request count (schemas/benchmark/transient.py
//     TransientPhaseConfig). The window opens at start + duration, or at the start of the
//     request after the count. A request counts when it overlaps the window
//     (benchmark/schemas/accumulator.py get_within_range): it ends at or after the window's
//     start and starts at or before its end. A request still in flight at the end is cancelled,
//     so what counts is the requests that completed in [window start, window end].
//
// The values are fields of the workload specification (`blis run --workload-spec`), stated in
// units like the specification's other times: a concurrency client's ramp_up_us, and the
// specification's duration_us, warmup_us (or warmup_requests). A specification may name a catalog
// protocol (protocol: <name>, workloads/<name>.yaml) that holds a client's rules and refuses a
// value the client does not take. With no protocol and none of the fields, a run is
// byte-identical to one before they existed.

import (
	"fmt"
	"sort"

	"github.com/sirupsen/logrus"

	"github.com/inference-sim/inference-sim/sim"
	"github.com/inference-sim/inference-sim/sim/cluster"
	"github.com/inference-sim/inference-sim/sim/workload"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/result"
	schemaworkload "github.com/inference-sim/inference-sim/substrate/contracts/spec/workload"
)

// runProtocol is the resolved protocol of the run in progress. The zero value is no protocol.
type runProtocol struct {
	// rampUpUs is the longest ramp-up of the closed-loop clients; 0 starts the users together.
	rampUpUs int64
	// durationUs ends the run at this simulated time; 0 for none.
	durationUs int64
	// warmupUs and warmupRequests leave out the start of the window: at most one is positive.
	warmupUs       int64
	warmupRequests int
	// rangeRatio is the range ratio the request lengths were drawn with; 0 for the nominal lengths.
	rangeRatio float64
	// name and def are the catalog protocol the specification named, "" and nil for none.
	name string
	def  *schemaworkload.ProtocolDefinition
}

// windowed reports whether the protocol states a measured window (a duration or a warm-up).
func (p runProtocol) windowed() bool {
	return p.durationUs > 0 || p.warmupUs > 0 || p.warmupRequests > 0
}

// frameRecord is the protocol as the Result's frame states it, nil for a run that names none.
func (p runProtocol) frameRecord() *result.Protocol {
	if p.def == nil {
		return nil
	}
	r := &result.Protocol{Name: p.name, Source: p.def.Client + ": " + p.def.Source, InFlightAtEnd: string(p.def.InFlightAtEnd),
		Statistics: p.def.Statistics, Unmodelled: p.def.Unmodelled}
	if p.rampUpUs > 0 {
		v := float64(p.rampUpUs) / 1e6
		r.RampUpS = &v
	}
	if p.durationUs > 0 {
		v := float64(p.durationUs) / 1e6
		r.DurationS = &v
	}
	if p.rangeRatio > 0 {
		v := p.rangeRatio
		r.RandomRangeRatio, r.LengthDraw = &v, string(p.def.LengthDraw)
	}
	return r
}

// protocolLookup reads the catalog protocol called name.
type protocolLookup func(name string) (*schemaworkload.CatalogProtocol, error)

// catalogProtocol is the protocolLookup over the run's catalog.
func catalogProtocol(name string) (*schemaworkload.CatalogProtocol, error) {
	data, err := runData()
	if err != nil {
		return nil, err
	}
	entry, err := data.Workload(name)
	if err != nil {
		return nil, err
	}
	if entry.Protocol == nil {
		return nil, fmt.Errorf("catalog workload %q is not a protocol; a specification's protocol: names a workloads/<name>.yaml with a protocol: body", name)
	}
	return entry.Protocol, nil
}

// resolveProtocol reads the protocol the workload specification states: its values, and the
// catalog protocol it names, if any. A protocol refuses, by name, a value its client does not
// take, supplies its defaults for the values left unstated, and says how the run ends. The
// ramp-up and defaults are written into the specification's concurrency clients, and a duration
// replaces the run's horizon, which is returned. horizonGiven says the command line gave
// --horizon; numRequestsGiven says it gave --num-requests.
func resolveProtocol(spec *workload.WorkloadSpec, lookup protocolLookup, horizon int64, horizonGiven, numRequestsGiven bool) (runProtocol, int64, error) {
	var p runProtocol
	p.durationUs, p.warmupUs, p.warmupRequests = spec.DurationUs, spec.WarmupUs, spec.WarmupRequests
	for i := range spec.Clients {
		c := &spec.Clients[i]
		if c.RampUpUs > p.rampUpUs {
			p.rampUpUs = c.RampUpUs
		}
	}
	if spec.Protocol != "" {
		entry, err := lookup(spec.Protocol)
		if err != nil {
			return p, horizon, fmt.Errorf("workload spec protocol %q: %w", spec.Protocol, err)
		}
		p.name, p.def = spec.Protocol, &entry.ProtocolDefinition
		if !spec.ClosedLoop() {
			return p, horizon, fmt.Errorf("protocol %s drives closed-loop users; the workload spec has no client with a concurrency", p.name)
		}
		for _, v := range []struct {
			field schemaworkload.ProtocolValue
			set   bool
		}{{schemaworkload.ValueRampUp, p.rampUpUs > 0}, {schemaworkload.ValueDuration, p.durationUs > 0},
			{schemaworkload.ValueWarmupDuration, p.warmupUs > 0}, {schemaworkload.ValueWarmupRequests, p.warmupRequests > 0},
			{schemaworkload.ValueRangeRatio, spec.RandomRangeRatio > 0}} {
			if v.set && !p.def.TakesValue(v.field) {
				return p, horizon, fmt.Errorf("workload spec states %s, which protocol %s (%s) does not take; it takes %v", v.field, p.name, p.def.Client, p.def.Takes)
			}
		}
		d := p.def.Defaults
		if p.rampUpUs == 0 && d.RampUpUs > 0 {
			p.rampUpUs = d.RampUpUs
			for i := range spec.Clients {
				if spec.Clients[i].Concurrency > 0 {
					spec.Clients[i].RampUpUs = d.RampUpUs
				}
			}
		}
		if p.durationUs == 0 {
			p.durationUs = d.DurationUs
		}
		if p.warmupUs == 0 && p.warmupRequests == 0 {
			p.warmupUs, p.warmupRequests = d.WarmupUs, d.WarmupRequests
		}
		p.rangeRatio = spec.RandomRangeRatio
		if p.rangeRatio == 0 {
			p.rangeRatio = d.RandomRangeRatio
		}
		if p.rangeRatio > 0 {
			if p.def.LengthDraw == schemaworkload.DrawSymmetric && p.rangeRatio >= 1 {
				return p, horizon, fmt.Errorf("protocol %s draws lengths symmetrically and needs a random_range_ratio below 1, got %v", p.name, p.rangeRatio)
			}
			if err := drawLengths(spec, p.def.LengthDraw, p.rangeRatio, p.name); err != nil {
				return p, horizon, err
			}
		}
		switch p.def.By {
		case schemaworkload.EndByRequests:
			if !numRequestsGiven && spec.NumRequests <= 0 {
				return p, horizon, fmt.Errorf("protocol %s runs a given number of requests: state num_requests in the workload spec, or pass --num-requests", p.name)
			}
		case schemaworkload.EndByDuration:
			if p.durationUs == 0 {
				return p, horizon, fmt.Errorf("protocol %s ends a run at a time: state duration_us", p.name)
			}
		}
		if p.def.InFlightAtEnd == schemaworkload.InFlightAwaited && (horizonGiven || spec.Horizon > 0) {
			return p, horizon, fmt.Errorf("a horizon cuts the run, and protocol %s waits for every request; drop the horizon", p.name)
		}
		for _, u := range p.def.Unmodelled {
			logrus.Warnf("protocol %s: not simulated: %s", p.name, u)
		}
	}
	if p.durationUs > 0 {
		if horizonGiven {
			return p, horizon, fmt.Errorf("duration_us and --horizon both end the run; give one")
		}
		horizon = p.durationUs
	}
	if p.warmupUs > 0 && p.durationUs > 0 && p.warmupUs >= p.durationUs {
		return p, horizon, fmt.Errorf("warmup_us (%d) is not shorter than duration_us (%d): nothing would be measured", p.warmupUs, p.durationUs)
	}
	return p, horizon, nil
}

// drawLengths gives each concurrency client the length draw of the benchmark client: a client whose
// input and output lengths are constant (its nominal lengths n) draws each request's lengths
// uniformly over the range the protocol's rule states for n and the ratio r. A ratio that leaves
// the range at n (a lower-fraction draw at 1) changes nothing. A client whose lengths are not
// constant has no nominal length to draw around, and is refused.
func drawLengths(spec *workload.WorkloadSpec, draw schemaworkload.LengthDraw, r float64, name string) error {
	if draw == schemaworkload.DrawLowerFraction && r >= 1 {
		return nil
	}
	for i := range spec.Clients {
		c := &spec.Clients[i]
		if c.Concurrency <= 0 {
			continue
		}
		for _, d := range []struct {
			what string
			dist *workload.DistSpec
		}{{"input_distribution", &c.InputDist}, {"output_distribution", &c.OutputDist}} {
			if d.dist.Type != "constant" {
				return fmt.Errorf("protocol %s draws each request's lengths around a nominal length with random_range_ratio %v; client %s states a %s %s, not a constant one (state the nominal length, or random_range_ratio: 1)",
					name, r, c.ID, d.dist.Type, d.what)
			}
			n := int(d.dist.Params["value"])
			lo, hi := draw.Range(n, r)
			if lo == hi {
				continue
			}
			*d.dist = workload.DistSpec{Type: "uniform", Params: map[string]float64{"min": float64(lo), "max": float64(hi)}}
		}
	}
	return nil
}

// applyMeasurementWindow sets the measured window the protocol states on the run's aggregate
// metrics, before the Result is built from them. The window opens at the warm-up's end and, for
// a run the duration cut off, closes at the duration: a request that completed before the
// opening is the warm-up's and is left out, and one still in flight at the closing is cancelled.
// A run that finished before its duration closes its window at its last completion.
func applyMeasurementWindow(cs *cluster.ClusterSimulator, p runProtocol) {
	if !p.windowed() {
		return
	}
	m := cs.AggregatedMetrics()
	w := sim.MeasuredWindow{CompletedFromStart: true}
	switch {
	case p.warmupUs > 0:
		w.StartUs = p.warmupUs
	case p.warmupRequests > 0:
		arrivals := arrivalTimes(m)
		sort.Slice(arrivals, func(i, j int) bool { return arrivals[i] < arrivals[j] })
		if len(arrivals) <= p.warmupRequests {
			logrus.Fatalf("warmup_requests %d: the run issued %d requests, so none is left after the warm-up", p.warmupRequests, len(arrivals))
		}
		// The window opens when the first request after the warm-up's count starts, as GuideLLM's
		// request-count warm-up does (TransientPhaseConfig.compute_transition_time).
		w.StartUs = arrivals[p.warmupRequests]
	}
	if p.durationUs > 0 && cs.Clock() > cs.Horizon() {
		w.EndUs = p.durationUs
	}
	if w.EndUs > 0 && w.StartUs >= w.EndUs {
		logrus.Fatalf("the warm-up ends at %.3f s, which is not before the window's close at %.3f s: nothing is measured",
			float64(w.StartUs)/1e6, float64(w.EndUs)/1e6)
	}
	m.MeasuredWindow = &w
}
