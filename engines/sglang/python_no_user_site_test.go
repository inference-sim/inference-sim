// Original to blis-sglang.

package blissglang

import (
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/fields"
)

// InferenceX recipes export PYTHONNOUSERSITE=1 in the serving container. CPython reads it at start-up to leave the
// user's site-packages directory off sys.path; no code of SGLang's serving process names it. A run that records it is
// therefore not refused as a field the engine does not model: the field list calls it proven inert, with a proof that
// is a scan of SGLang's source, and a recorded value of 1 lies in a class the proof covers.
func TestARunThatRecordsPythonNoUserSiteResolvesAsInert(t *testing.T) {
	l, err := fields.Load("fields.json")
	if err != nil {
		t.Fatal(err)
	}
	var f *fields.Field
	for i := range l.Fields {
		if l.Fields[i].Source == fields.SourceEnv && l.Fields[i].Name == "PYTHONNOUSERSITE" {
			f = &l.Fields[i]
		}
	}
	if f == nil {
		t.Fatal("fields.json does not list PYTHONNOUSERSITE")
	}
	if f.Status != fields.StatusProvenInert {
		t.Fatalf("PYTHONNOUSERSITE is %s; a run that exports it is then refused as a field not modelled", f.Status)
	}
	for _, v := range []any{"1", 1} {
		if ok, err := f.ValueClasses.Covers(v); err != nil || !ok {
			t.Errorf("the value %v is outside the classes the proof covers: %v, %v", v, ok, err)
		}
	}
	p := readObservedProof(t, f.Evidence.Proof)
	if got := proofProblems(f.Name, p); len(got) != 0 {
		t.Errorf("the proof does not hold: %v", got)
	}
}

// An unread proof is a scan of the serving process's source for the variable's name. It stops being one when the scan
// finds the name in code, finds nothing to scan, or the verdict is not inert.
func TestAnUnreadProofThatIsNotOneIsRefused(t *testing.T) {
	good := func() observedProof { return readObservedProof(t, "oracle/inertness/PYTHONNOUSERSITE.json") }
	if got := proofProblems("PYTHONNOUSERSITE", good()); len(got) != 0 {
		t.Fatalf("the committed proof has problems: %v", got)
	}
	for name, change := range map[string]func(p *observedProof){
		"the scan finds the name in code": func(p *observedProof) {
			p.Result.Verdict = "not_inert"
			p.Result.Problems = []string{"PYTHONNOUSERSITE is named in python/sglang/srt/server_args.py, which the proof does not list as data"}
		},
		"the scan read too few files":    func(p *observedProof) { p.Result.FilesScanned = 12 },
		"the proof is for another field": func(p *observedProof) { p.Field = "NO_COLOR" },
	} {
		p := good()
		change(&p)
		if got := proofProblems("PYTHONNOUSERSITE", p); len(got) == 0 {
			t.Errorf("%s: the proof still passes", name)
		} else if name == "the scan finds the name in code" && !strings.Contains(strings.Join(got, " "), "server_args.py") {
			t.Errorf("%s: the problems do not name the file: %v", name, got)
		}
	}
}
