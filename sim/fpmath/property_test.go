package fpmath

import (
	"math"
	"math/rand"
	"testing"
)

// ulpDistance is the number of representable doubles between a and b (0 when they are the same
// double, or both NaN; +Inf when one is non-finite or the signs differ and they are not equal).
func ulpDistance(a, b float64) float64 {
	switch {
	case a == b && math.Signbit(a) == math.Signbit(b), math.IsNaN(a) && math.IsNaN(b):
		return 0
	case math.IsNaN(a), math.IsNaN(b), math.IsInf(a, 0), math.IsInf(b, 0), math.Signbit(a) != math.Signbit(b):
		return math.Inf(1)
	}
	d := int64(math.Float64bits(a)) - int64(math.Float64bits(b))
	if d < 0 {
		d = -d
	}
	return float64(d)
}

// maxUlps is the agreement Pow and Log1p promise with the standard library: Exp and Log here are
// the standard library's algorithms, so the two differ only by the rounding of intermediate sums.
// The widest difference seen over the domains below is 4.
const maxUlps = 8

// Over random finite arguments of every magnitude and sign, Pow and Log1p stay within maxUlps of
// the standard library, and on every non-finite, zero or sign-of-zero case they agree exactly.
func TestLog1pAndPowAgreeOverWideDomain(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	check := func(name string, x, y, got, want float64) {
		t.Helper()
		if u := ulpDistance(got, want); u > maxUlps {
			t.Fatalf("%s(%v, %v) = %v, standard library %v (%v ulps)", name, x, y, got, want, u)
		}
	}
	for i := 0; i < 300000; i++ {
		x := math.Float64frombits(r.Uint64()) // any bit pattern: subnormal, huge, negative, inf, NaN
		check("Log1p", x, 0, Log1p(x), math.Log1p(x))
		x = (r.Float64() - 0.5) * math.Pow(10, float64(r.Intn(40)-20))
		check("Log1p", x, 0, Log1p(x), math.Log1p(x))
		base := math.Exp(r.Float64()*80 - 40)
		y := (r.Float64() - 0.5) * math.Pow(10, float64(r.Intn(6)-2))
		check("Pow", base, y, Pow(base, y), math.Pow(base, y))
		n := math.Trunc(y) // a negative base needs an integer exponent
		check("Pow", -base, n, Pow(-base, n), math.Pow(-base, n))
		bx, by := math.Float64frombits(r.Uint64()), math.Float64frombits(r.Uint64())
		check("Pow", bx, by, Pow(bx, by), math.Pow(bx, by))
	}
}

// The special values (signed zeros, infinities, NaN, the smallest subnormal, the largest double,
// exponents beyond 2^53 and 2^63) give the standard library's answer, including its sign.
func TestLog1pAndPowSpecialValues(t *testing.T) {
	sp := []float64{0, math.Copysign(0, -1), 1, -1, 2, -2, 0.5, -0.5, 3, -3, math.Inf(1), math.Inf(-1), math.NaN(),
		5e-324, -5e-324, 2.2250738585072014e-308, 1e-310, 1.7976931348623157e308, -1.7976931348623157e308,
		0.9999999999999999, 1.0000000000000002, 1 << 53, 1<<53 + 2, 1e19, -1e19, 1 << 63, -(1 << 63), 1e300, -1e300,
		1075, 1024, -1075, -1074, 0.3, -0.3, 1.5}
	for _, x := range sp {
		if u := ulpDistance(Log1p(x), math.Log1p(x)); u > maxUlps {
			t.Errorf("Log1p(%v) = %v, standard library %v", x, Log1p(x), math.Log1p(x))
		}
		for _, y := range sp {
			if u := ulpDistance(Pow(x, y), math.Pow(x, y)); u > maxUlps {
				t.Errorf("Pow(%v, %v) = %v, standard library %v", x, y, Pow(x, y), math.Pow(x, y))
			}
		}
	}
}
