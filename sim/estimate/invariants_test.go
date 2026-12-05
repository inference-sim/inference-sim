package estimate

import (
	"math"
	"testing"
)

// The properties of the reduced form's aggregates (lane INV's E1 to E5), over a grid of closed
// loops: plain, with speculation, with a host path, with a tight request bound, and KV-tight
// with the engine's preemptions.
type invCase struct {
	name string
	l    Load
	s    Summary
}

func invCases() []invCase {
	var out []invCase
	for _, c := range []float64{1, 4, 16, 64, 256, 1024} {
		base := baseLoad()
		base.Clients, base.Requests = c, 10*c
		spec := base
		spec.DraftTokens, spec.AcceptLen = 3, 2.4
		host := base
		host.PreEngine, host.AdmissionServers, host.AdmissionService, host.TokenHost, host.CompletionHost = 0.02, 1, 0.002, 2e-5, 1e-3
		tight := base
		tight.MaxSeqs = 32
		kv := base
		kv.KVTokens, kv.PromptSD, kv.OutputSD = 64*1536, 100, 100
		out = append(out, invCase{"plain", base, Summary{}}, invCase{"spec", spec, Summary{}}, invCase{"host", host, Summary{}},
			invCase{"tight", tight, Summary{}}, invCase{"kv", kv, Summary{Running: math.Min(c, 60), PreemptionsPer: 0.1 * math.Max(c-60, 0) / c, Given: c > 60}})
	}
	return out
}

var invPricer = linearPricer{0.004, 2e-5, 1e-6}

// E1: the clients are busy at most all the time: completions per second times a request's latency
// (TTFT and its decode) is at most the clients, and for a closed loop with no host delay close to it.
func TestE1OccupancyIsAtMostOne(t *testing.T) {
	for _, k := range invCases() {
		r, err := Solve(k.l, invPricer, k.s)
		if err != nil {
			t.Fatal(err)
		}
		lam := r.Throughput / (k.l.PromptMean + k.l.OutputMean)
		rho := lam * (r.TTFTMean + (k.l.OutputMean-1)*r.TPOTMean) / k.l.Clients
		if rho > 1+1e-6 || (k.name == "plain" && rho < 0.85) {
			t.Errorf("%s C=%g: occupancy %.4f", k.name, k.l.Clients, rho)
		}
	}
}

// E2: the time per output token is the step over the acceptance length, never less than the step
// over the tokens a step can emit.
func TestE2TPOTIsTheStepOverTheAcceptance(t *testing.T) {
	for _, k := range invCases() {
		r, _ := Solve(k.l, invPricer, k.s)
		if math.Abs(r.TPOTMean*k.l.AcceptLen-r.State.Step) > 1e-12 || r.TPOTMean < r.State.Step/(k.l.DraftTokens+1)-1e-12 {
			t.Errorf("%s C=%g: TPOT %g, step %g", k.name, k.l.Clients, r.TPOTMean, r.State.Step)
		}
	}
}

// E3: the running set stays within the clients and the request bound, and the completion rate
// within the admission queue's capacity.
func TestE3ThroughputWithinCapacity(t *testing.T) {
	for _, k := range invCases() {
		r, _ := Solve(k.l, invPricer, k.s)
		st := r.State
		if run := st.M + st.U; run > math.Min(k.l.Clients, k.l.MaxSeqs)*(1+1e-6) {
			t.Errorf("%s C=%g: running %g", k.name, k.l.Clients, run)
		}
		if k.l.AdmissionServers > 0 && st.Lambda > float64(k.l.AdmissionServers)/k.l.AdmissionService*(1+1e-6) {
			t.Errorf("%s C=%g: rate %g above admission capacity", k.name, k.l.Clients, st.Lambda)
		}
	}
}

// E4: with no preemption, more clients never lower the throughput and never shorten TTFT or TPOT.
func TestE4MonotoneInClients(t *testing.T) {
	for _, name := range []string{"plain", "spec", "host", "tight"} {
		var prev *Result
		for _, k := range invCases() {
			if k.name != name {
				continue
			}
			r, _ := Solve(k.l, invPricer, k.s)
			if prev != nil && (r.Throughput < prev.Throughput*(1-1e-9) || r.TTFTMean < prev.TTFTMean*(1-1e-9) || r.TPOTMean < prev.TPOTMean*(1-1e-9)) {
				t.Errorf("%s C=%g: tput %g<-%g ttft %g<-%g tpot %g<-%g", name, k.l.Clients, r.Throughput, prev.Throughput, r.TTFTMean, prev.TTFTMean, r.TPOTMean, prev.TPOTMean)
			}
			rr := r
			prev = &rr
		}
	}
}

// E5: a larger request bound or KV pool never lowers the throughput.
func TestE5MonotoneInResources(t *testing.T) {
	for _, c := range []float64{16, 128, 1024} {
		l := baseLoad()
		l.Clients, l.Requests, l.KVTokens = c, 10*c, 64*2048
		prev := 0.0
		for _, n := range []float64{8, 32, 128, 512} {
			l.MaxSeqs = n
			r, _ := Solve(l, invPricer, Summary{})
			if r.Throughput < prev*(1-1e-9) {
				t.Errorf("C=%g N=%g: throughput %g below %g", c, n, r.Throughput, prev)
			}
			prev = r.Throughput
		}
		prev = 0
		l.MaxSeqs = 256
		for _, kv := range []float64{16, 64, 256, 1e6} {
			l.KVTokens = kv * 2048
			r, _ := Solve(l, invPricer, Summary{})
			if r.Throughput < prev*(1-1e-9) {
				t.Errorf("C=%g KV=%g: throughput %g below %g", c, kv, r.Throughput, prev)
			}
			prev = r.Throughput
		}
	}
}
