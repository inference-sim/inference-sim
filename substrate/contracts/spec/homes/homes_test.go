package homes

import (
	"strings"
	"testing"
)

// SIM-19, generated from the schemas: every top-level field of the four documents has one home.
// A key two documents both own is a field with two homes; this fails when one is added.
func TestEveryFieldHasOneHome(t *testing.T) {
	if c := Collisions(); len(c) > 0 {
		t.Errorf("fields with two homes (SIM-19): %v", c)
	}
	for _, d := range Documents {
		if len(Fields(d)) < 3 {
			t.Errorf("non-vacuity: %s has %d fields", d, len(Fields(d)))
		}
		for _, k := range Fields(d) {
			if Shared[k] {
				continue
			}
			owner, ok := Owner(k)
			if !ok {
				t.Errorf("%s.%s has no single owner", d, k)
			}
			if to, tr := Transitional[d][k]; tr {
				if owner != to || owner.Document == d {
					t.Errorf("transitional %s.%s names owner %+v, but %+v owns it", d, k, to, owner)
				}
				// The owner's field exists: a transitional key points at a real home.
				if top, _, _ := strings.Cut(to.Field, "."); !has(Fields(to.Document), top) {
					t.Errorf("transitional %s.%s names %s.%s, which the %s schema does not have", d, k, to.Document, to.Field, to.Document)
				}
			} else if owner.Document != d {
				t.Errorf("%s.%s is owned by %+v", d, k, owner)
			}
		}
	}
}

// The transitional list is the known places the rule is not yet kept; it is meant to shrink.
func TestTheTransitionalListDoesNotGrow(t *testing.T) {
	n := 0
	for _, m := range Transitional {
		n += len(m)
	}
	if n > 3 {
		t.Errorf("%d transitional fields; a new field that two documents carry is a field with two homes", n)
	}
}

func TestAnnotateNamesTheDocumentAKeyBelongsIn(t *testing.T) {
	base := errString("x.yaml: yaml: unmarshal errors:\n  line 3: field warmup not found in type frame.Document\n  line 4: field clients not found in type frame.Document")
	got := Annotate(base, Frame).Error()
	if !strings.Contains(got, "clients belongs in the workload document") {
		t.Errorf("clients was not sent to the workload: %s", got)
	}
	if strings.Contains(got, "warmup belongs") {
		t.Errorf("warmup is the frame's own and was not an unknown key of anything else: %s", got)
	}
	// A nested key is the decoder's to report.
	nested := errString("line 9: field clients not found in type workload.ClientSpec")
	if Annotate(nested, Frame).Error() != nested.Error() {
		t.Error("a nested key was annotated")
	}
	if Annotate(nil, Frame) != nil {
		t.Error("nil became an error")
	}
}

type errString string

func (e errString) Error() string { return string(e) }
