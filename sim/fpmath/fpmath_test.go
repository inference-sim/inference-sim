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

// Log1p and Pow agree with the standard library to within a few units in the last place, over the
// arguments the estimate presents (the tiny, the small, the near-one and the large) and the special cases.
func TestLog1pAndPowAgreeWithStandardLibrary(t *testing.T) {
	near := func(name string, x, got, want float64) {
		t.Helper()
		if d := math.Abs(got - want); d > 8*math.Abs(want)*0x1p-52 && d > 1e-300 {
			t.Errorf("%s(%v) = %v, the standard library gives %v", name, x, got, want)
		}
	}
	for _, x := range []float64{-0.999, -0.9, -0.5, -0.1, -0.01} {
		near("Log1p", x, Log1p(x), math.Log1p(x))
	}
	for x := 0.0; x < 1e12; x = x*1.31 + 0.0137 {
		near("Log1p", x, Log1p(x), math.Log1p(x))
	}
	for _, x := range []float64{1e-300, 1e-20, -1e-20, 1e-9, -1e-9, 3e-17, 0.41, -0.29, 0.5, 1e17, 1e300} {
		near("Log1p", x, Log1p(x), math.Log1p(x))
	}
	for _, x := range []float64{0.001, 0.3, 0.7, 0.95, 1.5, 2, 3.7, 10, 1e3} {
		for _, y := range []float64{-7, -2.5, -1, 0.25, 1 / 3.0, 0.9, 1.5, 2, 3, 5, 17, 40.5} {
			if got, want := Pow(x, y), math.Pow(x, y); !math.IsInf(want, 0) && want != 0 {
				near("Pow", x, got, want)
			}
		}
	}
	for step := 1.0; step <= 64; step *= 2 {
		near("Pow(2, 1/n)", step, Pow(2, 1/step), math.Pow(2, 1/step))
	}
	if !math.IsNaN(Log1p(-2)) || !math.IsInf(Log1p(-1), -1) || !math.IsInf(Log1p(math.Inf(1)), 1) || Log1p(0) != 0 {
		t.Error("Log1p's special cases differ from the standard library's")
	}
	if Pow(0, 3) != 0 || !math.IsInf(Pow(0, -1), 1) || Pow(5, 0) != 1 || Pow(1, math.NaN()) != 1 || !math.IsNaN(Pow(-2, 0.5)) || Pow(-2, 3) != -8 || Pow(2, 1100) != math.Inf(1) {
		t.Error("Pow's special cases differ from the standard library's")
	}
}
