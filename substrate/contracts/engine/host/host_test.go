package host

import (
	"testing"
	"time"
)

func TestHostCostsAreValidatedByTheirParts(t *testing.T) {
	ok := HostCosts{PerRequest: time.Millisecond, PerToken: 50 * time.Microsecond, Lands: LandsFrontend,
		Workers: Workers{Frontend: 1, Tokenizer: 1, Detokenizer: 1}}
	if err := ok.Validate(); err != nil {
		t.Fatal(err)
	}
	for name, c := range map[string]HostCosts{
		"negative time":      {PerRequest: -1, Lands: LandsFrontend, Workers: ok.Workers},
		"no landing":         {Lands: "", Workers: ok.Workers},
		"a zero detokenizer": {Lands: LandsOverlapped, Workers: Workers{Frontend: 1, Tokenizer: 1}},
	} {
		if c.Validate() == nil {
			t.Errorf("%s was accepted", name)
		}
	}
}
