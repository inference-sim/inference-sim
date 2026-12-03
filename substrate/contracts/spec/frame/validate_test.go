package frame

import (
	"strings"
	"testing"
)

const minimal = "kind: Frame\nschema_version: 1\nstop:\n  rule: workload_end\n"

func parse(t *testing.T, doc string) *Document {
	t.Helper()
	d, err := Parse("frame.yaml", []byte(doc))
	if err != nil {
		t.Fatalf("a well-formed frame was refused: %v", err)
	}
	return d
}

// SIM-20, design §8.6: the stop rule is always stated. A document that states none is
// refused, and the message says so.
func TestFrameWithNoStopRuleIsRefused(t *testing.T) {
	d := parse(t, "kind: Frame\nschema_version: 1\nseed: 7\n")
	p := d.Validate()
	if p.OK() {
		t.Fatal("a frame with no stop rule was accepted")
	}
	if !strings.Contains(p.Error(), "stop") || !strings.Contains(p.Error(), "no default") {
		t.Errorf("the refusal does not name the stop rule and say it has no default: %v", p)
	}
	if !parse(t, minimal).Validate().OK() {
		t.Errorf("the smallest valid frame was refused: %v", parse(t, minimal).Validate())
	}
}

func TestStopRuleShapes(t *testing.T) {
	for name, c := range map[string]struct {
		doc  string
		want string // "" = accepted
	}{
		"horizon needs its time":      {"stop:\n  rule: horizon\n", "horizon_s"},
		"workload_end has no horizon": {"stop:\n  rule: workload_end\n  horizon_s: 5\n", "no horizon"},
		"horizon accepted":            {"stop:\n  rule: horizon\n  horizon_s: 5\n", ""},
		"unknown rule":                {"stop:\n  rule: never\n", "never"},
		"no rule":                     {"stop: {}\n", "stop.rule"},
		"negative horizon":            {"stop:\n  rule: horizon\n  horizon_s: -1\n", "positive"},
	} {
		d := parse(t, "kind: Frame\nschema_version: 1\n"+c.doc)
		p := d.Validate()
		switch {
		case c.want == "" && !p.OK():
			t.Errorf("%s: refused: %v", name, p)
		case c.want != "" && (p.OK() || !strings.Contains(p.Error(), c.want)):
			t.Errorf("%s: want a refusal naming %q, got %v", name, c.want, p)
		}
	}
}

// SUB-12: a key no field declares is an error, so a misspelled field never validates while
// leaving out the setting its author meant.
func TestFrameRefusesAnUnknownKey(t *testing.T) {
	if _, err := Parse("frame.yaml", []byte(minimal+"sede: 3\n")); err == nil || !strings.Contains(err.Error(), "sede") {
		t.Errorf("a misspelled key was accepted or not named: %v", err)
	}
}

func TestFrameFieldRules(t *testing.T) {
	for name, c := range map[string]struct{ doc, want string }{
		"warmup both":          {"warmup:\n  requests: 5\n  duration_s: 3\n", "one rule"},
		"warmup empty":         {"warmup: {}\n", "no rule"},
		"warmup zero":          {"warmup:\n  requests: 0\n", "positive"},
		"replications 3":       {"replications:\n  count: 3\n", "at least 5"},
		"width without count":  {"replications:\n  interval_width: 0.2\n", "point estimate"},
		"max below count":      {"replications:\n  count: 8\n  max: 6\n", "below"},
		"interval ok":          {"replications:\n  count: 5\n  max: 9\n  interval_width: 0.2\n", ""},
		"trace level":          {"observations:\n  trace_level: all\n", "trace_level"},
		"negative k":           {"observations:\n  counterfactual_k: -1\n", "counterfactual_k"},
		"goodput target zero":  {"metrics:\n  goodput:\n    ttft_s:\n      critical: 0\n", "positive"},
		"goodput ok":           {"metrics:\n  goodput:\n    ttft_s:\n      critical: 0.1\n", ""},
		"wrong schema version": {"schema_version: 2\n", "schema_version"},
	} {
		doc := "kind: Frame\nschema_version: 1\nstop:\n  rule: workload_end\n" + c.doc
		if strings.HasPrefix(c.doc, "schema_version") {
			doc = "kind: Frame\n" + c.doc + "stop:\n  rule: workload_end\n"
		}
		p := parse(t, doc).Validate()
		switch {
		case c.want == "" && !p.OK():
			t.Errorf("%s: refused: %v", name, p)
		case c.want != "" && (p.OK() || !strings.Contains(p.Error(), c.want)):
			t.Errorf("%s: want a refusal naming %q, got %v", name, c.want, p)
		}
	}
}
