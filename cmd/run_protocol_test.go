package cmd

import (
	"fmt"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/sim/workload"
	schemaworkload "github.com/inference-sim/inference-sim/substrate/contracts/spec/workload"
)

func testProtocols() protocolLookup {
	defs := map[string]schemaworkload.ProtocolDefinition{
		"timed": {Client: "c1", Source: "s", Statistics: "x", By: schemaworkload.EndByEither, InFlightAtEnd: schemaworkload.InFlightCancelled,
			Takes:    []schemaworkload.ProtocolValue{schemaworkload.ValueRampUp, schemaworkload.ValueDuration, schemaworkload.ValueWarmupDuration},
			Defaults: schemaworkload.ProtocolValues{RampUpUs: 35_000_000, DurationUs: 275_000_000, WarmupUs: 75_000_000}},
		"counted": {Client: "c2", Source: "s", Statistics: "x", By: schemaworkload.EndByRequests, InFlightAtEnd: schemaworkload.InFlightAwaited},
	}
	return func(name string) (*schemaworkload.CatalogProtocol, error) {
		d, ok := defs[name]
		if !ok {
			return nil, fmt.Errorf("no protocol %q", name)
		}
		return &schemaworkload.CatalogProtocol{Name: name, ProtocolDefinition: d}, nil
	}
}

func closedLoopSpec(protocol string) *workload.WorkloadSpec {
	return &workload.WorkloadSpec{Protocol: protocol, Clients: []workload.ClientSpec{{ID: "u", Concurrency: 4}, {ID: "v", Concurrency: 2}}}
}

// A protocol's defaults fill the values a specification leaves unstated, and a stated value
// overrides them.
func TestResolveProtocol_DefaultsFillAndStatedValuesOverride(t *testing.T) {
	spec := closedLoopSpec("timed")
	p, horizon, err := resolveProtocol(spec, testProtocols(), 1<<62, false, false)
	if err != nil {
		t.Fatal(err)
	}
	if p.rampUpUs != 35_000_000 || p.durationUs != 275_000_000 || p.warmupUs != 75_000_000 || horizon != 275_000_000 {
		t.Errorf("defaults resolved to %+v, horizon %d", p, horizon)
	}
	for _, c := range spec.Clients {
		if c.RampUpUs != 35_000_000 {
			t.Errorf("client %s ramp-up %d, want the default 35 s", c.ID, c.RampUpUs)
		}
	}
	spec = closedLoopSpec("timed")
	spec.DurationUs, spec.WarmupRequests = 450_000_000, 100
	spec.Clients[0].RampUpUs = 10_000_000
	p, horizon, err = resolveProtocol(spec, testProtocols(), 1<<62, false, false)
	if err == nil {
		t.Fatalf("a warm-up by request count was accepted by a protocol that takes only a warm-up duration: %+v", p)
	}
	if !strings.Contains(err.Error(), "warmup_requests, which protocol timed (c1) does not take") {
		t.Errorf("refusal %q does not name the protocol and the value", err)
	}
	spec.WarmupRequests, spec.WarmupUs = 0, 60_000_000
	p, horizon, err = resolveProtocol(spec, testProtocols(), 1<<62, false, false)
	if err != nil {
		t.Fatal(err)
	}
	if p.durationUs != 450_000_000 || p.warmupUs != 60_000_000 || p.rampUpUs != 10_000_000 || horizon != 450_000_000 {
		t.Errorf("stated values resolved to %+v, horizon %d; want the specification's, not the defaults", p, horizon)
	}
	if rec := p.frameRecord(); rec == nil || rec.Name != "timed" || *rec.DurationS != 450 || *rec.RampUpS != 10 {
		t.Errorf("frame record %+v", rec)
	}
}

func TestResolveProtocol_ARunByCountNeedsACountAndRefusesAHorizon(t *testing.T) {
	spec := closedLoopSpec("counted")
	if _, _, err := resolveProtocol(spec, testProtocols(), 1<<62, false, false); err == nil || !strings.Contains(err.Error(), "num_requests") {
		t.Errorf("no count: %v", err)
	}
	if _, _, err := resolveProtocol(spec, testProtocols(), 1<<62, true, true); err == nil || !strings.Contains(err.Error(), "waits for every request") {
		t.Errorf("horizon: %v", err)
	}
	spec.NumRequests = 10
	if p, h, err := resolveProtocol(spec, testProtocols(), 1<<62, false, false); err != nil || p.windowed() || h != 1<<62 {
		t.Errorf("count given: %+v %d %v", p, h, err)
	}
	spec.DurationUs = 5_000_000
	if _, _, err := resolveProtocol(spec, testProtocols(), 1<<62, false, true); err == nil || !strings.Contains(err.Error(), "duration_us, which protocol counted") {
		t.Errorf("duration on a count protocol: %v", err)
	}
}

// With no protocol and no field, nothing changes: no protocol, no window, the horizon as given.
func TestResolveProtocol_NothingStatedChangesNothing(t *testing.T) {
	p, h, err := resolveProtocol(closedLoopSpec(""), testProtocols(), 1<<62, false, true)
	if err != nil || p != (runProtocol{}) || h != 1<<62 || p.frameRecord() != nil {
		t.Errorf("resolved to %+v horizon %d err %v; want the zero protocol", p, h, err)
	}
}
