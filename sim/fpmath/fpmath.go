// Package fpmath is erfc, exp, log, log1p and pow that give the same bits on every architecture.
//
// math.Erfc, math.Exp, math.Log, math.Log1p and math.Pow are pure Go on some architectures and assembly on others, and the
// Go compiler fuses x*y+z into one fused multiply-add on arm64 but not on amd64, so the standard
// library's answer can differ in its last bits between the two. The estimate's reported statistics
// are compared byte for byte across architectures (internal/bytegate), so what they read through
// these functions is computed from the same algorithms (FreeBSD's msun, as in Go's math package) with
// every product rounded by an explicit float64() conversion, which the Go specification says prevents
// fusion. The results are the same IEEE doubles on every architecture. Only the finite arguments the
// estimate presents are handled with care.
package fpmath

import "math"

// horner evaluates c[0] + x*(c[1] + x*(c[2] + ...)) with each product rounded before its sum.
func horner(x float64, c ...float64) float64 {
	r := c[len(c)-1]
	for i := len(c) - 2; i >= 0; i-- {
		r = c[i] + float64(x*r)
	}
	return r
}

// Exp is e**x (Go's math.exp with rounded products).
func Exp(x float64) float64 {
	const (
		ln2Hi     = 6.93147180369123816490e-01
		ln2Lo     = 1.90821492927058770002e-10
		log2e     = 1.44269504088896338700e+00
		overflow  = 7.09782712893383973096e+02
		underflow = -7.45133219101941108420e+02
		nearZero  = 1.0 / (1 << 28)
		p1        = 1.66666666666666657415e-01
		p2        = -2.77777777770155933842e-03
		p3        = 6.61375632143793436117e-05
		p4        = -1.65339022054652515390e-06
		p5        = 4.13813679705723846039e-08
	)
	switch {
	case math.IsNaN(x):
		return x
	case x > overflow:
		return math.Inf(1)
	case x < underflow:
		return 0
	case -nearZero < x && x < nearZero:
		return 1 + x
	}
	var k int
	switch {
	case x < 0:
		k = int(float64(log2e*x) - 0.5)
	case x > 0:
		k = int(float64(log2e*x) + 0.5)
	}
	hi := x - float64(float64(k)*ln2Hi)
	lo := float64(float64(k) * ln2Lo)
	r := hi - lo
	t := float64(r * r)
	c := r - float64(t*horner(t, p1, p2, p3, p4, p5))
	y := 1 - ((lo - float64(float64(r*c)/(2-c))) - hi)
	return math.Ldexp(y, k)
}

// Log is the natural logarithm of x > 0 (Go's math.log with rounded products).
func Log(x float64) float64 {
	const (
		ln2Hi = 6.93147180369123816490e-01
		ln2Lo = 1.90821492927058770002e-10
		l1    = 6.666666666666735130e-01
		l2    = 3.999999999940941908e-01
		l3    = 2.857142874366239149e-01
		l4    = 2.222219843214978396e-01
		l5    = 1.818357216161805012e-01
		l6    = 1.531383769920937332e-01
		l7    = 1.479819860511658591e-01
	)
	switch {
	case math.IsNaN(x) || math.IsInf(x, 1):
		return x
	case x < 0:
		return math.NaN()
	case x == 0:
		return math.Inf(-1)
	}
	f1, ki := math.Frexp(x)
	if f1 < math.Sqrt2/2 {
		f1 *= 2
		ki--
	}
	f := f1 - 1
	k := float64(ki)
	s := f / (2 + f)
	s2 := float64(s * s)
	s4 := float64(s2 * s2)
	t1 := float64(s2 * horner(s4, l1, l3, l5, l7))
	t2 := float64(s4 * horner(s4, l2, l4, l6))
	hfsq := float64(float64(0.5*f) * f)
	return float64(k*ln2Hi) - ((hfsq - (float64(s*(hfsq+(t1+t2))) + float64(k*ln2Lo))) - f)
}

// Erfc is the complementary error function (Go's math.erfc with rounded products).
func Erfc(x float64) float64 {
	const (
		tiny = 1.0 / (1 << 56)
		erx  = 8.45062911510467529297e-01
		pp0  = 1.28379167095512558561e-01
		pp1  = -3.25042107247001499370e-01
		pp2  = -2.84817495755985104766e-02
		pp3  = -5.77027029648944159157e-03
		pp4  = -2.37630166566501626084e-05
		qq1  = 3.97917223959155352819e-01
		qq2  = 6.50222499887672944485e-02
		qq3  = 5.08130628187576562776e-03
		qq4  = 1.32494738004321644526e-04
		qq5  = -3.96022827877536812320e-06
		pa0  = -2.36211856075265944077e-03
		pa1  = 4.14856118683748331666e-01
		pa2  = -3.72207876035701323847e-01
		pa3  = 3.18346619901161753674e-01
		pa4  = -1.10894694282396677476e-01
		pa5  = 3.54783043256182359371e-02
		pa6  = -2.16637559486879084300e-03
		qa1  = 1.06420880400844228286e-01
		qa2  = 5.40397917702171048937e-01
		qa3  = 7.18286544141962662868e-02
		qa4  = 1.26171219808761642112e-01
		qa5  = 1.36370839120290507362e-02
		qa6  = 1.19844998467991074170e-02
		ra0  = -9.86494403484714822705e-03
		ra1  = -6.93858572707181764372e-01
		ra2  = -1.05586262253232909814e+01
		ra3  = -6.23753324503260060396e+01
		ra4  = -1.62396669462573470355e+02
		ra5  = -1.84605092906711035994e+02
		ra6  = -8.12874355063065934246e+01
		ra7  = -9.81432934416914548592e+00
		sa1  = 1.96512716674392571292e+01
		sa2  = 1.37657754143519042600e+02
		sa3  = 4.34565877475229228821e+02
		sa4  = 6.45387271733267880336e+02
		sa5  = 4.29008140027567833386e+02
		sa6  = 1.08635005541779435134e+02
		sa7  = 6.57024977031928170135e+00
		sa8  = -6.04244152148580987438e-02
		rb0  = -9.86494292470009928597e-03
		rb1  = -7.99283237680523006574e-01
		rb2  = -1.77579549177547519889e+01
		rb3  = -1.60636384855821916062e+02
		rb4  = -6.37566443368389627722e+02
		rb5  = -1.02509513161107724954e+03
		rb6  = -4.83519191608651397019e+02
		sb1  = 3.03380607434824582924e+01
		sb2  = 3.25792512996573918826e+02
		sb3  = 1.53672958608443695994e+03
		sb4  = 3.19985821950859553908e+03
		sb5  = 2.55305040643316442583e+03
		sb6  = 4.74528541206955367215e+02
		sb7  = -2.24409524465858183362e+01
	)
	switch {
	case math.IsNaN(x):
		return math.NaN()
	case math.IsInf(x, 1):
		return 0
	case math.IsInf(x, -1):
		return 2
	}
	sign := false
	if x < 0 {
		x = -x
		sign = true
	}
	if x < 0.84375 {
		var temp float64
		if x < tiny {
			temp = x
		} else {
			z := float64(x * x)
			r := horner(z, pp0, pp1, pp2, pp3, pp4)
			s := horner(z, 1, qq1, qq2, qq3, qq4, qq5)
			y := r / s
			if x < 0.25 {
				temp = x + float64(x*y)
			} else {
				temp = 0.5 + (float64(x*y) + (x - 0.5))
			}
		}
		if sign {
			return 1 + temp
		}
		return 1 - temp
	}
	if x < 1.25 {
		s := x - 1
		p := horner(s, pa0, pa1, pa2, pa3, pa4, pa5, pa6)
		q := horner(s, 1, qa1, qa2, qa3, qa4, qa5, qa6)
		if sign {
			return 1 + erx + p/q
		}
		return 1 - erx - p/q
	}
	if x < 28 {
		s := 1 / float64(x*x)
		var r, ss float64
		if x < 1/0.35 {
			r = horner(s, ra0, ra1, ra2, ra3, ra4, ra5, ra6, ra7)
			ss = horner(s, 1, sa1, sa2, sa3, sa4, sa5, sa6, sa7, sa8)
		} else {
			if sign && x > 6 {
				return 2
			}
			r = horner(s, rb0, rb1, rb2, rb3, rb4, rb5, rb6)
			ss = horner(s, 1, sb1, sb2, sb3, sb4, sb5, sb6, sb7)
		}
		z := math.Float64frombits(math.Float64bits(x) & 0xffffffff00000000)
		v := Exp(-float64(z*z)-0.5625) * Exp(float64((z-x)*(z+x))+r/ss)
		if sign {
			return 2 - v/x
		}
		return v / x
	}
	if sign {
		return 2
	}
	return 0
}

// Log1p is log(1+x) (Go's math.log1p with rounded products).
func Log1p(x float64) float64 {
	const (
		sqrt2M1     = 4.142135623730950488017e-01
		sqrt2HalfM1 = -2.928932188134524755992e-01
		small       = 1.0 / (1 << 29)
		tiny        = 1.0 / (1 << 54)
		two53       = 1 << 53
		ln2Hi       = 6.93147180369123816490e-01
		ln2Lo       = 1.90821492927058770002e-10
		lp1         = 6.666666666666735130e-01
		lp2         = 3.999999999940941908e-01
		lp3         = 2.857142874366239149e-01
		lp4         = 2.222219843214978396e-01
		lp5         = 1.818357216161805012e-01
		lp6         = 1.531383769920937332e-01
		lp7         = 1.479819860511658591e-01
	)
	switch {
	case x < -1 || math.IsNaN(x):
		return math.NaN()
	case x == -1:
		return math.Inf(-1)
	case math.IsInf(x, 1):
		return math.Inf(1)
	}
	absx := math.Abs(x)
	var f float64
	var iu uint64
	k := 1
	if absx < sqrt2M1 {
		if absx < small {
			if absx < tiny {
				return x
			}
			return x - float64(float64(x*x)*0.5)
		}
		if x > sqrt2HalfM1 {
			k = 0
			f = x
			iu = 1
		}
	}
	var c float64
	if k != 0 {
		var u float64
		if absx < two53 {
			u = 1.0 + x
			iu = math.Float64bits(u)
			k = int((iu >> 52) - 1023)
			if k > 0 {
				c = 1.0 - (u - x)
			} else {
				c = x - (u - 1.0)
			}
			c /= u
		} else {
			u = x
			iu = math.Float64bits(u)
			k = int((iu >> 52) - 1023)
			c = 0
		}
		iu &= 0x000fffffffffffff
		if iu < 0x0006a09e667f3bcd {
			u = math.Float64frombits(iu | 0x3ff0000000000000)
		} else {
			k++
			u = math.Float64frombits(iu | 0x3fe0000000000000)
			iu = (0x0010000000000000 - iu) >> 2
		}
		f = u - 1.0
	}
	hfsq := float64(float64(0.5*f) * f)
	kf := float64(k)
	if iu == 0 {
		if f == 0 {
			if k == 0 {
				return 0
			}
			c += float64(kf * ln2Lo)
			return float64(kf*ln2Hi) + c
		}
		r := float64(hfsq * (1.0 - float64(0.66666666666666666*f)))
		if k == 0 {
			return f - r
		}
		return float64(kf*ln2Hi) - ((r - (float64(kf*ln2Lo) + c)) - f)
	}
	s := f / (2.0 + f)
	z := float64(s * s)
	r := float64(z * horner(z, lp1, lp2, lp3, lp4, lp5, lp6, lp7))
	if k == 0 {
		return f - (hfsq - float64(s*(hfsq+r)))
	}
	return float64(kf*ln2Hi) - ((hfsq - (float64(s*(hfsq+r)) + (float64(kf*ln2Lo) + c))) - f)
}

// isOddInt says x is an odd integer.
func isOddInt(x float64) bool {
	if math.Abs(x) >= 1<<53 {
		return false
	}
	xi, xf := math.Modf(x)
	return xf == 0 && int64(xi)&1 == 1
}

// Pow is x**y (Go's math.pow, built on this package's Exp and Log, with rounded products).
func Pow(x, y float64) float64 {
	switch {
	case y == 0 || x == 1:
		return 1
	case y == 1:
		return x
	case math.IsNaN(x) || math.IsNaN(y):
		return math.NaN()
	case x == 0:
		switch {
		case y < 0:
			if math.Signbit(x) && isOddInt(y) {
				return math.Inf(-1)
			}
			return math.Inf(1)
		case y > 0:
			if math.Signbit(x) && isOddInt(y) {
				return x
			}
			return 0
		}
	case math.IsInf(y, 0):
		switch {
		case x == -1:
			return 1
		case (math.Abs(x) < 1) == math.IsInf(y, 1):
			return 0
		default:
			return math.Inf(1)
		}
	case math.IsInf(x, 0):
		if math.IsInf(x, -1) {
			return Pow(1/x, -y)
		}
		switch {
		case y < 0:
			return 0
		case y > 0:
			return math.Inf(1)
		}
	case y == 0.5:
		return math.Sqrt(x)
	case y == -0.5:
		return 1 / math.Sqrt(x)
	}
	yi, yf := math.Modf(math.Abs(y))
	if yf != 0 && x < 0 {
		return math.NaN()
	}
	if yi >= 1<<63 {
		switch {
		case x == -1:
			return 1
		case (math.Abs(x) < 1) == (y > 0):
			return 0
		default:
			return math.Inf(1)
		}
	}
	a1 := 1.0
	ae := 0
	if yf != 0 {
		if yf > 0.5 {
			yf--
			yi++
		}
		a1 = Exp(float64(yf * Log(x)))
	}
	x1, xe := math.Frexp(x)
	for i := int64(yi); i != 0; i >>= 1 {
		if xe < -1<<12 || 1<<12 < xe {
			ae += xe
			break
		}
		if i&1 == 1 {
			a1 = float64(a1 * x1)
			ae += xe
		}
		x1 = float64(x1 * x1)
		xe <<= 1
		if x1 < .5 {
			x1 += x1
			xe--
		}
	}
	if y < 0 {
		a1 = 1 / a1
		ae = -ae
	}
	return math.Ldexp(a1, ae)
}
