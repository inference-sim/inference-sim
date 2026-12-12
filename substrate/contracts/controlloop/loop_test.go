package controlloop

import (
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
