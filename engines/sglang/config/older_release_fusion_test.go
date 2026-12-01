// Original to blis-sglang.

package config

import (
	"errors"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/fields"
)

func fusionEntry(t *testing.T) fields.Field {
	t.Helper()
	l, err := fields.Load("../fields.json")
	if err != nil {
		t.Fatal(err)
	}
	for _, f := range l.Fields {
		if f.Source == fields.SourceConfig && f.Name == "enable_flashinfer_allreduce_fusion" {
			return f
		}
	}
	t.Fatal("fields.json has no config:enable_flashinfer_allreduce_fusion: a run of an earlier release that set it is refused as a field the release does not list")
	return fields.Field{}
}

// A run of an SGLang release before 1.0 that set --enable-flashinfer-allreduce-fusion is not refused as a field this release
// lacks. The field list states what the dashboard does with it: the run is priced with the backend SGLang 1.0 tells a
// caller of the old flag to pass (auto), and the point names the substitution. Where the fusion does not exist (a part
// below SM90, or none with a CUDA capability) and where the flag was not set, the list covers nothing.
func TestAnEarlierReleasesFusionFlagIsPricedAsTheBackendAutoAndTheSubstitutionIsNamed(t *testing.T) {
	f := fusionEntry(t)
	est := f.Estimation
	one, two := 1, 2
	for _, tc := range []struct {
		name  string
		facts fields.Facts
		want  bool
	}{
		{"H100 or H200 on one node", fields.Facts{Value: "true", TPGroupNodes: &one, ComputeCapability: "9.0"}, true},
		{"the flag as a log prints it", fields.Facts{Value: "True", TPGroupNodes: &one, ComputeCapability: "9.0"}, true},
		{"B200 on one node", fields.Facts{Value: "true", TPGroupNodes: &one, ComputeCapability: "10.0"}, true},
		{"B300 across two nodes (auto is mnnvl there)", fields.Facts{Value: "true", TPGroupNodes: &two, ComputeCapability: "10.3"}, true},
		{"Hopper with the node count unknown (the scorer cannot state it for an SGLang point)", fields.Facts{Value: "true", ComputeCapability: "9.0"}, true},
		{"Ampere: the fusion needs SM90 or SM10x", fields.Facts{Value: "true", TPGroupNodes: &one, ComputeCapability: "8.0"}, false},
		{"a part with no CUDA capability", fields.Facts{Value: "true", TPGroupNodes: &one}, false},
		{"the flag set to false", fields.Facts{Value: "false", TPGroupNodes: &one, ComputeCapability: "9.0"}, false},
	} {
		a, ok := fields.Approximate(est, tc.facts)
		if ok != tc.want {
			t.Errorf("%s: the approximation covers it: %v, want %v", tc.name, ok, tc.want)
			continue
		}
		if !ok {
			continue
		}
		if a.Mode["flashinfer_allreduce_fusion_backend"] != "auto" || len(a.Mode) != 1 {
			t.Errorf("%s: the mode is %v, want only flashinfer_allreduce_fusion_backend=auto", tc.name, a.Mode)
		}
		if a.Evidence == "" || a.Differs == "" {
			t.Errorf("%s: the substitution does not say what prices it and what differs", tc.name)
		}
	}
	// It is a named approximation, never an exact stand-in: the backend differs on Blackwell.
	if fields.Exact(est, fields.Facts{Value: "true", ComputeCapability: "9.0"}) {
		t.Error("the entry states an exact stand-in; on Blackwell auto is mnnvl, not the backend the run used")
	}
	if f.Status != fields.StatusNotModelled {
		t.Errorf("status %s: the removed flag is not a field of this release, so it is not modelled", f.Status)
	}
}

// What the substitution states is the nearest accepted input: the engine resolves the mode, with the backend decided
// by the argument and not by SGLang's own auto-enable, and the removed flag itself is still refused by SGLang's own message.
func TestTheSubstitutedBackendResolvesAndTheRemovedFlagItselfIsRefusedByName(t *testing.T) {
	a, ok := fields.Approximate(fusionEntry(t).Estimation, fields.Facts{Value: "true", TPGroupNodes: new(int), ComputeCapability: "9.0"})
	if !ok {
		t.Fatal("the approximation does not cover a Hopper run")
	}
	in := caseInput(t, "glm5-h200-tp8-recipe", nil, nil)
	delete(in.Args, "flashinfer_allreduce_fusion_backend")
	for k, v := range a.Mode {
		if !AcceptsValue(k, v) {
			t.Fatalf("the engine does not accept %s=%v", k, v)
		}
		in.Args[k] = v
	}
	got := resolveOK(t, in)
	if b := orUnset(got.Args.FlashinferAllreduceFusionBackend); b != "auto" {
		t.Errorf("the substituted run resolves backend %s, want auto", b)
	}

	old := caseInput(t, "glm5-h200-tp8-recipe", map[string]any{"enable_flashinfer_allreduce_fusion": true}, nil)
	delete(old.Args, "flashinfer_allreduce_fusion_backend")
	_, err := Resolve(old)
	var u *UpstreamRefusal
	if !errors.As(err, &u) || !strings.Contains(err.Error(), "enable_flashinfer_allreduce_fusion was removed in SGLang 1.0") ||
		!strings.Contains(err.Error(), "--flashinfer-allreduce-fusion-backend auto") {
		t.Errorf("the removed flag: got %v, want SGLang's own refusal naming what to use", err)
	}
}
