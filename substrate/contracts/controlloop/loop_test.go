package controlloop

import (
	"fmt"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/plugin"
)

// The contract declares its seam, under its name, so a binary that carries it lists it
// (#2888 H5); this package registers no loop of its own.
func TestTheSeamIsDeclaredUnderItsName(t *testing.T) {
	if Seam.Name() != SeamName || SeamName != "control_loops" {
		t.Errorf("seam %q, SeamName %q", Seam.Name(), SeamName)
	}
	found := false
	for _, s := range plugin.Declared() {
		if s.Name() == SeamName {
			found = s == plugin.Carried(Seam)
		}
	}
	if !found {
		t.Error("the control-loop seam is not declared")
	}
	if n := Seam.Names(); len(n) != 0 {
		t.Errorf("the contract registers loops %v; it registers none", n)
	}
}

// A loop names the upstream controller it models and its version at registration (SIM-14,
// #2826 H4): the seam refuses a registration with either missing or padded with white space,
// and takes one with both.
func TestARegistrationNamesItsUpstream(t *testing.T) {
	for name, up := range map[string]Upstream{
		"no controller": {Version: "v1.32.0"}, "no version": {Controller: "Kubernetes HorizontalPodAutoscaler"},
		"blank": {Controller: " ", Version: "\t"},
	} {
		t.Run(name, func(t *testing.T) {
			defer func() {
				if p := recover(); p == nil || !strings.Contains(fmt.Sprint(p), "names the upstream controller it models and its version") {
					t.Errorf("registration %+v: panic %v, want a refusal naming the upstream", up, p)
				}
			}()
			Seam.Register("refused", func(plugin.Build[Host]) (Loop, error) { return nil, nil }, Registration{Upstream: up})
		})
	}
	for _, up := range []Upstream{{Controller: "Kubernetes HorizontalPodAutoscaler", Version: " v1.32.0 "}, {Controller: "Kubernetes HorizontalPodAutoscaler ", Version: "v1.32.0"}} {
		func() {
			defer func() {
				if p := recover(); p == nil || !strings.Contains(fmt.Sprint(p), "starts or ends with white space") {
					t.Errorf("registration %+v: panic %v, want a refusal of the white space", up, p)
				}
			}()
			Seam.Register("refused", func(plugin.Build[Host]) (Loop, error) { return nil, nil }, Registration{Upstream: up})
		}()
	}
	s := plugin.NewSeam[Loop, Report, Registration, Host]("accepts", checkRegistration)
	s.Register("hpa", func(plugin.Build[Host]) (Loop, error) { return nil, nil },
		Registration{Upstream: Upstream{Controller: "Kubernetes HorizontalPodAutoscaler", Version: "v1.32.0"}})
	if d, ok := s.Data("hpa"); !ok || d.Upstream.Version != "v1.32.0" {
		t.Errorf("a registration naming its upstream is kept as %+v, %v", d, ok)
	}
}
