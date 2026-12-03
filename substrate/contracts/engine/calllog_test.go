package engine

import (
	"errors"
	"testing"
)

type stubFactory struct{ kind string }

func (s stubFactory) Kind() string             { return s.kind }
func (s stubFactory) New(Spec) (Engine, error) { return nil, errors.New("stub builds nothing") }

// Every build through a handle is attributed to the handle's kind, in order, even when the build
// fails (a refused engine has still run its rules), and a spec of another kind never reaches it.
func TestAHandleAttributesEveryCallToItsOwnKind(t *testing.T) {
	var log CallLog
	a, b := Recording(stubFactory{"alpha"}, &log), Recording(stubFactory{"beta"}, &log)
	_, _ = a.New(Spec{Kind: "alpha", Pool: 0, Roots: map[string]string{"scenario": "x.yaml"}})
	_, _ = b.New(Spec{Kind: "beta", Pool: 1})
	_, _ = a.New(Spec{Kind: "alpha", Pool: 2})
	want := []Call{{"alpha", 0, "x.yaml"}, {"beta", 1, ""}, {"alpha", 2, ""}}
	got := log.Calls()
	if len(got) != len(want) {
		t.Fatalf("calls %v, want %v", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("call %d: %+v, want %+v", i, got[i], want[i])
		}
	}
	if k := log.Kinds(); len(k) != 2 || k[0] != "alpha" || k[1] != "beta" {
		t.Errorf("kinds %v", k)
	}
}

func TestAHandleRefusesASpecOfAnotherKindAndRecordsNothingForIt(t *testing.T) {
	var log CallLog
	_, err := Recording(stubFactory{"alpha"}, &log).New(Spec{Kind: "beta"})
	var ke *KindError
	if !errors.As(err, &ke) || ke.Handle != "alpha" || ke.Spec != "beta" {
		t.Fatalf("got %v, want a KindError naming both kinds", err)
	}
	if len(log.Calls()) != 0 {
		t.Errorf("a refused call was attributed: %v", log.Calls())
	}
}
