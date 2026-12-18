package fpmath

import (
	"math"
	"testing"
)

// The portable functions agree with the standard library to within a few units in the last place,
// so replacing math.Exp, math.Log and math.Erfc changes no statistic by more than rounding.
func TestAgreesWithStandardLibrary(t *testing.T) {
	near := func(name string, x, got, want float64) {
		t.Helper()
		if d := math.Abs(got - want); d > 8*math.Abs(want)*0x1p-52 && d > 1e-300 {
			t.Errorf("%s(%v) = %v, the standard library gives %v", name, x, got, want)
		}
	}
	for x := -40.0; x < 40; x += 0.173 {
		near("Exp", x, Exp(x), math.Exp(x))
		near("Erfc", x, Erfc(x), math.Erfc(x))
	}
	for x := 1e-6; x < 1e9; x *= 1.37 {
		near("Log", x, Log(x), math.Log(x))
	}
	if !math.IsNaN(Log(-1)) || !math.IsInf(Log(0), -1) || Exp(1000) != math.Inf(1) || Erfc(math.Inf(1)) != 0 || Erfc(math.Inf(-1)) != 2 {
		t.Error("special cases differ from the standard library's")
	}
}
