package scenario

import (
	"strings"
	"testing"
)

// A scenario states how its client reaches the server, or states nothing and is on the API path. A path other than the two is refused by name.
func TestAScenarioStatesItsClientPathOrIsOnTheAPIPath(t *testing.T) {
	s := singleNode()
	if got := s.ClientPath(); got != "" {
		t.Errorf("a scenario that states no client has path %q, want none (the API path)", got)
	}
	for _, path := range []string{PathAPI, PathBatch} {
		s.Client = &Client{Path: path}
		if p := s.Validate(); !p.OK() {
			t.Errorf("client path %q refused:\n%s", path, p.Error())
		}
		if got := s.ClientPath(); got != path {
			t.Errorf("client path %q reads back as %q", path, got)
		}
	}
	s.Client = &Client{Path: "stream"}
	p := s.Validate()
	if p.OK() || !strings.Contains(p.Error(), "client.path") {
		t.Errorf("an unknown client path was accepted or refused without naming the field: %v", p.Error())
	}
}
