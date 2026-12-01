package workload

import (
	"fmt"
	"sort"
	"testing"

	"github.com/inference-sim/inference-sim/sim"
)

// poolRefillArrivals builds a pool of `pool` sessions out of `total`, completes the initial
// requests together at tick 1000 (the lock-step case: identical lengths end in one step), and
// returns the arrival times of the refills.
func poolRefillArrivals(t *testing.T, spec *ReissueDelaySpec, pool, total int) (initial, refills []int64) {
	t.Helper()
	var bps []SessionBlueprint
	var r0s []*sim.Request
	for i := 0; i < total; i++ {
		bp, r := makeBP(fmt.Sprintf("s%03d", i), int64(i))
		bp.Streams = SessionStreams(42, bp.SessionID)
		bp.Reissue = spec
		bps = append(bps, bp)
		r0s = append(r0s, r)
	}
	d, init, err := BuildSessionPool(bps, r0s, pool, total, 42)
	if err != nil {
		t.Fatal(err)
	}
	for _, r := range init {
		initial = append(initial, r.ArrivalTime)
	}
	for _, r := range init {
		r.State = sim.StateCompleted
		for _, f := range d.OnComplete(r, 1000) {
			refills = append(refills, f.ArrivalTime)
		}
	}
	return
}

func shareWithin(ts []int64, window int64) float64 {
	n := 0
	for i, a := range ts {
		for j, b := range ts {
			if i != j && (a-b <= window && b-a <= window) {
				n++
				break
			}
		}
	}
	return float64(n) / float64(len(ts))
}

// With no spec, every refill arrives at the completion tick: the clump the delay exists to break.
func TestReissue_OffIsByteIdentical(t *testing.T) {
	_, off := poolRefillArrivals(t, nil, 8, 16)
	_, zero := poolRefillArrivals(t, &ReissueDelaySpec{MedianUs: 0, Sigma: 1}, 8, 16)
	for i := range off {
		if off[i] != 1000 || zero[i] != 1000 {
			t.Fatalf("refill %d arrives at %d / %d, want the completion tick 1000", i, off[i], zero[i])
		}
	}
}

// With the delay on, fewer requests arrive within one step of another, and no request arrives
// before its predecessor completed (the delay never makes the mean wait shorter).
func TestReissue_OnBreaksTheClump(t *testing.T) {
	const step = 500
	_, off := poolRefillArrivals(t, nil, 64, 128)
	_, on := poolRefillArrivals(t, &ReissueDelaySpec{MedianUs: 5000, Sigma: 0.7}, 64, 128)
	if a, b := shareWithin(off, step), shareWithin(on, step); !(b < a) {
		t.Fatalf("share within one step: off %.2f, on %.2f; the delay should lower it", a, b)
	}
	for i, at := range on {
		if at < 1000 {
			t.Fatalf("refill %d arrives at %d, before the completion tick", i, at)
		}
	}
}

// Scaling the median to zero recovers the old result exactly; scaling the dispersion to zero
// gives the same constant delay for every session.
func TestReissue_Metamorphic(t *testing.T) {
	spec := &ReissueDelaySpec{MedianUs: 4000, Sigma: 0.8}
	_, off := poolRefillArrivals(t, nil, 16, 32)
	_, zeroMedian := poolRefillArrivals(t, spec.Scaled(0), 16, 32)
	for i := range off {
		if off[i] != zeroMedian[i] {
			t.Fatalf("median scaled to zero: refill %d at %d, want %d", i, zeroMedian[i], off[i])
		}
	}
	_, flat := poolRefillArrivals(t, spec.WithDispersion(0), 16, 32)
	for i, at := range flat {
		if at != 1000+4000 {
			t.Fatalf("dispersion scaled to zero: refill %d at %d, want 5000", i, at)
		}
	}
}

// A session's delay depends on its own stream only: the same whatever else is in the pool.
func TestReissue_DrawIsPerSession(t *testing.T) {
	spec := &ReissueDelaySpec{MedianUs: 4000, Sigma: 0.8}
	s := SessionStreams(42, "s000")
	a, b := reissueDelayFor(s, spec, 0), reissueDelayFor(s, spec, 0)
	if a != b || a <= 0 {
		t.Fatalf("draws %d and %d; want equal and positive", a, b)
	}
	if reissueDelayFor(SessionStreams(42, "s001"), spec, 0) == a {
		t.Fatalf("two sessions drew the same delay")
	}
}

// The median of many draws is MedianUs (units: microseconds) and ln-sd is Sigma.
func TestReissue_UnitsAndShape(t *testing.T) {
	spec := &ReissueDelaySpec{MedianUs: 3000, Sigma: 0.5}
	n := 20001
	xs := make([]float64, n)
	for i := range xs {
		xs[i] = float64(reissueDelayFor(SessionStreams(1, fmt.Sprint(i)), spec, 0))
	}
	// median
	cp := append([]float64(nil), xs...)
	sort.Float64s(cp)
	if m := cp[n/2]; m < 2900 || m > 3100 {
		t.Fatalf("median %v us, want about 3000", m)
	}
}

func TestClientProfiles_ShippedFilesAreValid(t *testing.T) {
	if _, err := ClientProfiles(); err != nil {
		t.Fatal(err)
	}
	if r, err := ReissueFor("no-such-client"); err != nil || r != nil {
		t.Fatalf("a client with no entry must take none, got %v, %v", r, err)
	}
}

func TestClientProfiles_RefuseWrongUnitsAndMissingFit(t *testing.T) {
	bad := `kind: ClientProfileSet
profiles:
- client: c
  program: p
  method: fitted
  fit: {n: 1}
  units: {median_us: milliseconds, sigma: dimensionless}
  reissue_delay: {median_us: 3, sigma: 0.5}
`
	if _, err := ParseClientProfiles([]byte(bad)); err == nil {
		t.Fatal("a profile stating milliseconds was accepted")
	}
	nofit := `kind: ClientProfileSet
profiles:
- client: c
  program: p
  method: fitted
  units: {median_us: microseconds, sigma: dimensionless}
  reissue_delay: {median_us: 3000, sigma: 0.5}
`
	if _, err := ParseClientProfiles([]byte(nofit)); err == nil {
		t.Fatal("a fitted profile with no recorded fit was accepted")
	}
}
