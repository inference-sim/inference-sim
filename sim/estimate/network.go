package estimate

import (
	"math"

	"github.com/inference-sim/inference-sim/sim/fpmath"
)

// The client cycle as a closed queueing network with a product-form solution: the C clients go
// round three stations.
//
//   - a delay station, Z seconds per visit: the time outside the engine that holds no server
//     (the host's delay, its work per token and at completion, half a step of alignment);
//   - the admission queue the engine's plan states: c servers, each request holding one for
//     the admission service s (rate min(k, c) / s with k requests there);
//   - the engine: the requests it holds, waiting, prefilling and decoding, served at a rate that
//     grows with them up to the running set's bound (engineRate in at).
//
// A closed network of a delay station and queues whose service rate depends only on their own
// population has the product form: P(k_1, .., k_n) is proportional to the product over stations
// of f_i(k_i), with f(k) = Z^k / k! for the delay and f(k) = 1 / (mu(1) ... mu(k)) for a queue,
// over the populations that sum to C. The throughput is G(C-1) / G(C), G the convolution of the
// f_i, and every station's mean population follows; they sum to C by construction, so Little's
// law holds for the cycle and the latencies the form reports are inside it. The throughput does
// not fall when a client is added or a rate rises, and does not rise when Z grows, which is
// what the monotone properties ask of the reduced form (Shanthikumar and Yao's monotonicity of
// closed networks with non-decreasing rates).

// network is one closed network: the delay, the admission queue and the prefill path.
type network struct {
	clients int
	z       float64             // the delay station's time per visit
	servers int                 // admission servers; zero means no admission queue
	service float64             // admission service time
	prefill func(k int) float64 // the prefill path's rate with k there
}

// netResult is a network's solution.
type netResult struct {
	lambda   float64 // completions per second
	lDelay   float64 // mean clients at the delay station
	lAdmit   float64 // mean clients at the admission queue, waiting or served
	lPrefill float64 // mean clients at the prefill path, waiting or served
	// engineMean is E g(k) over the engine station's population k, for the g the caller gives.
	engineMean func(g func(k int) float64) float64
}

// logf returns log f(k), k = 0..n, of a queue whose rate with k there is rate(k).
func logQueue(n int, rate func(int) float64) []float64 {
	out := make([]float64, n+1)
	for k := 1; k <= n; k++ {
		out[k] = out[k-1] - fpmath.Log(rate(k))
	}
	return out
}

// logDelay returns log(Z^k / k!), k = 0..n.
func logDelay(n int, z float64) []float64 {
	out := make([]float64, n+1)
	lz := fpmath.Log(math.Max(z, 1e-300))
	for k := 1; k <= n; k++ {
		out[k] = out[k-1] + lz - fpmath.Log(float64(k))
	}
	return out
}

// logConv is the convolution of two sequences given as logs: log sum_j exp(a[j] + b[k-j]).
func logConv(a, b []float64) []float64 {
	n := len(a) - 1
	out := make([]float64, n+1)
	terms := make([]float64, n+1)
	for k := 0; k <= n; k++ {
		mx := math.Inf(-1)
		for j := 0; j <= k; j++ {
			terms[j] = a[j] + b[k-j]
			mx = math.Max(mx, terms[j])
		}
		s := 0.0
		for j := 0; j <= k; j++ {
			s += fpmath.Exp(terms[j] - mx)
		}
		out[k] = mx + fpmath.Log(s)
	}
	return out
}

// logConvTail is logConv(a, q) for a queue q whose rate is constant from population flat on, so
// that q(k) = q(flat) r^(k - flat) for k >= flat: the tail of the sum follows the recurrence
// T(n) = a(n - flat) q(flat) + r T(n - 1), and the convolution costs O(n flat) instead of O(n^2).
// It equals logConv up to the rounding of the sums' order.
func logConvTail(a, q []float64, flat int) []float64 {
	n := len(a) - 1
	if flat <= 0 || flat >= n {
		return logConv(a, q)
	}
	logR := q[flat+1] - q[flat] // log of the ratio of successive terms in the tail
	out := make([]float64, n+1)
	tail := math.Inf(-1)
	for k := 0; k <= n; k++ {
		head := math.Inf(-1)
		for j := 0; j < flat && j <= k; j++ {
			head = logAdd(head, a[k-j]+q[j])
		}
		if k >= flat {
			tail = logAdd(a[k-flat]+q[flat], logR+tail)
		}
		out[k] = logAdd(head, tail)
	}
	return out
}

// logAdd is log(exp(x) + exp(y)).
func logAdd(x, y float64) float64 {
	if math.IsInf(x, -1) {
		return y
	}
	if math.IsInf(y, -1) {
		return x
	}
	if x < y {
		x, y = y, x
	}
	return x + fpmath.Log1p(fpmath.Exp(y-x))
}

// meanAt is a station's mean population: sum_k k f(k) G_rest(C-k) / G(C), with the logs given.
func meanAt(f, rest []float64, logG float64) float64 {
	n := len(f) - 1
	m := 0.0
	for k := 1; k <= n; k++ {
		m += float64(float64(k) * fpmath.Exp(f[k]+rest[n-k]-logG))
	}
	return m
}

// solve returns the network's solution.
func (nw network) solve() netResult {
	n := nw.clients
	delay := logDelay(n, nw.z)
	pre := logQueue(n, nw.prefill)
	adm := make([]float64, n+1) // log f of no admission queue: one state, k = 0
	for k := 1; k <= n; k++ {
		adm[k] = math.Inf(-1)
	}
	if nw.servers > 0 && nw.service > 0 {
		c := nw.servers
		adm = logQueue(n, func(k int) float64 { return float64(min(k, c)) / nw.service })
	}
	var da []float64
	if nw.servers > 0 && nw.service > 0 {
		da = logConvTail(delay, adm, nw.servers)
	} else {
		da = delay // no admission queue: the delay alone
	}
	// Only G(n) and G(n-1) of the whole network are needed, each one sum over the engine's
	// population: O(n). The engine's mean population is a sum of the same terms; the delay's
	// is Little's lambda Z; the admission queue holds the rest.
	logGat := func(m int) float64 {
		s := math.Inf(-1)
		for k := 0; k <= m; k++ {
			s = logAdd(s, pre[k]+da[m-k])
		}
		return s
	}
	logG := logGat(n)
	r := netResult{lambda: fpmath.Exp(logGat(n-1) - logG)}
	r.lPrefill = meanAt(pre, da, logG)
	r.lDelay = float64(r.lambda * nw.z)
	r.lAdmit = math.Max(float64(n)-r.lDelay-r.lPrefill, 0)
	r.engineMean = func(g func(int) float64) float64 {
		s := 0.0
		for k := 1; k <= n; k++ {
			s += float64(g(k) * fpmath.Exp(pre[k]+da[n-k]-logG))
		}
		return s
	}
	return r
}
