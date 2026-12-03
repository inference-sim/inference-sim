package workload

import (
	"strings"
	"testing"
)

func protocolDef() ProtocolDefinition {
	return ProtocolDefinition{Client: "c 1.0", Source: "a.py", Statistics: "x", By: EndByEither, InFlightAtEnd: InFlightCancelled,
		Takes: []ProtocolValue{ValueRampUp, ValueDuration, ValueWarmupDuration}}
}

func TestProtocolDefinitionRefusals(t *testing.T) {
	fixture := protocolDef()
	if p := fixture.Validate(); !p.OK() {
		t.Fatalf("the fixture must validate:\n%s", p.Error())
	}
	for name, c := range map[string]struct {
		break_ func(*ProtocolDefinition)
		msg    string
	}{
		"no source":             {func(d *ProtocolDefinition) { d.Source = "" }, "source"},
		"unknown value":         {func(d *ProtocolDefinition) { d.Takes = append(d.Takes, "ramp_up") }, `"ramp_up" is not one of`},
		"value twice":           {func(d *ProtocolDefinition) { d.Takes = append(d.Takes, ValueRampUp) }, "listed twice"},
		"time without takes":    {func(d *ProtocolDefinition) { d.Takes = []ProtocolValue{ValueRampUp} }, "takes no duration_us"},
		"count with a duration": {func(d *ProtocolDefinition) { d.By = EndByRequests }, "ends by request count"},
		"unknown end":           {func(d *ProtocolDefinition) { d.By = "never" }, "not duration, requests or either"},
		"unknown in flight":     {func(d *ProtocolDefinition) { d.InFlightAtEnd = "dropped" }, "in_flight_at_end"},
		"default not taken":     {func(d *ProtocolDefinition) { d.Defaults.WarmupRequests = 5 }, "does not take this value"},
		"warm-up past the end":  {func(d *ProtocolDefinition) { d.Defaults = ProtocolValues{DurationUs: 5, WarmupUs: 6} }, "nothing would be measured"},
	} {
		d := protocolDef()
		c.break_(&d)
		p := d.Validate()
		if p.OK() || !strings.Contains(p.Error(), c.msg) {
			t.Errorf("%s: want a refusal saying %q, got %v", name, c.msg, p.Error())
		}
	}
}

func TestSpecProtocolFieldsRefusals(t *testing.T) {
	cl := func(s *Spec) {
		s.Clients = []ClientSpec{{ID: "u", TenantID: "t", SLOClass: SLOBatch, Concurrency: 4,
			Arrival:    ArrivalSpec{Process: ArrivalPoisson},
			InputDist:  DistSpec{Type: DistConstant, Params: map[string]float64{"value": 8}},
			OutputDist: DistSpec{Type: DistConstant, Params: map[string]float64{"value": 8}}}}
		s.Cohorts, s.AggregateRate = nil, 0
	}
	ok := spec()
	cl(ok)
	ok.Protocol, ok.DurationUs, ok.WarmupUs = "guidellm-concurrent", 10, 5
	if p := ok.Validate(); !p.OK() {
		t.Fatalf("a closed-loop spec with the protocol's fields must validate:\n%s", p.Error())
	}
	for name, c := range map[string]struct {
		break_ func(*Spec)
		msg    string
	}{
		"negative duration":    {func(s *Spec) { s.DurationUs = -1 }, "duration_us"},
		"two warm-ups":         {func(s *Spec) { s.WarmupRequests = 3 }, "time or a request count"},
		"warm-up past end":     {func(s *Spec) { s.WarmupUs = 10 }, "nothing would be measured"},
		"duration and horizon": {func(s *Spec) { s.Horizon = 5 }, "state one"},
		"no users":             {func(s *Spec) { cl(s); s.Clients[0].Concurrency = 0; s.Clients[0].RateFraction = 1; s.AggregateRate = 1 }, "closed-loop"},
	} {
		s := spec()
		cl(s)
		s.DurationUs, s.WarmupUs = 10, 5
		c.break_(s)
		p := s.Validate()
		if p.OK() || !strings.Contains(p.Error(), c.msg) {
			t.Errorf("%s: want a refusal saying %q, got %v", name, c.msg, p.Error())
		}
	}
}

func TestLengthDrawRanges(t *testing.T) {
	for _, c := range []struct {
		draw   LengthDraw
		n      int
		r      float64
		lo, hi int
	}{
		{DrawLowerFraction, 512, 0.8, 409, 512}, {DrawLowerFraction, 64, 0.8, 51, 64}, {DrawLowerFraction, 100, 1, 100, 100},
		{DrawSymmetric, 512, 0, 512, 512}, {DrawSymmetric, 512, 0.5, 256, 768}, {DrawSymmetric, 10, 0.95, 1, 20},
	} {
		if lo, hi := c.draw.Range(c.n, c.r); lo != c.lo || hi != c.hi {
			t.Errorf("%s n=%d r=%v: [%d, %d], want [%d, %d]", c.draw, c.n, c.r, lo, hi, c.lo, c.hi)
		}
	}
}

func TestProtocolLengthDrawRefusals(t *testing.T) {
	d := protocolDef()
	d.Takes = append(d.Takes, ValueRangeRatio)
	if p := d.Validate(); p.OK() || !strings.Contains(p.Error(), "length_draw") {
		t.Errorf("a protocol that takes a range ratio and states no draw: %v", p.Error())
	}
	d.LengthDraw = DrawLowerFraction
	d.Defaults.RandomRangeRatio = 0.8
	if p := d.Validate(); !p.OK() {
		t.Errorf("lower-fraction protocol with a default ratio:\n%s", p.Error())
	}
	d.LengthDraw = DrawSymmetric
	d.Defaults.RandomRangeRatio = 1
	if p := d.Validate(); p.OK() || !strings.Contains(p.Error(), "below 1") {
		t.Errorf("a symmetric draw at ratio 1: %v", p.Error())
	}
	e := protocolDef()
	e.LengthDraw = DrawSymmetric
	if p := e.Validate(); p.OK() || !strings.Contains(p.Error(), "no random_range_ratio") {
		t.Errorf("a draw without the value: %v", p.Error())
	}
}
