package workload

import (
	"fmt"
	"math"
	"math/rand"

	"github.com/inference-sim/inference-sim/sim"
)

// ReissueDelaySpec is the time a closed-loop client takes between a response's last chunk and
// the next request's first byte: the client's own event loop reading the last server-sent
// event, releasing its slot, building the request and opening the connection. It is
// log-normal: MedianUs microseconds at the median, and the natural logarithm of the delay has
// standard deviation Sigma (dimensionless).
//
// The term models what a deterministic simulator lacks. Every client of a run whose requests
// have identical lengths sees its responses end in the same engine step, and with no jitter it
// sends its next requests in that step too, so each request queues behind a clump of
// simultaneous arrivals that a real client, with a jitter of its own, does not produce. The
// delay adds to the client's think time. It is not drawn from the engine's state: round r of a
// session draws it from the session's own stream (purposeReissueDelay), so it is the same
// whatever the server did with the earlier rounds (DEV-6).
//
// A nil spec, or one with MedianUs zero, is no delay: the client reissues at the completion
// tick plus its think time, and the run is byte-identical to one without the field (SIM-4).
type ReissueDelaySpec struct {
	MedianUs float64 `yaml:"median_us"` // microseconds; the median of the delay
	Sigma    float64 `yaml:"sigma"`     // dimensionless; the standard deviation of ln(delay)
}

// Validate refuses a value no client has: negative or non-finite.
func (s *ReissueDelaySpec) Validate(prefix string) error {
	if s == nil {
		return nil
	}
	if math.IsNaN(s.MedianUs) || math.IsInf(s.MedianUs, 0) || s.MedianUs < 0 {
		return fmt.Errorf("%s.median_us must be a finite non-negative number of microseconds, got %v", prefix, s.MedianUs)
	}
	if math.IsNaN(s.Sigma) || math.IsInf(s.Sigma, 0) || s.Sigma < 0 {
		return fmt.Errorf("%s.sigma must be a finite non-negative number (the standard deviation of ln(delay)), got %v", prefix, s.Sigma)
	}
	if s.MedianUs > 0 && s.Sigma > 5 {
		return fmt.Errorf("%s.sigma %v is beyond 5: the delay's mean would exceed its median %.0f-fold", prefix, s.Sigma, math.Exp(s.Sigma*s.Sigma/2))
	}
	return nil
}

// Active reports whether the spec delays anything.
func (s *ReissueDelaySpec) Active() bool { return s != nil && s.MedianUs > 0 }

// Scaled returns the spec with its median scaled by f, the dispersion unchanged. f = 0 is no
// delay at all.
func (s *ReissueDelaySpec) Scaled(f float64) *ReissueDelaySpec {
	if s == nil {
		return nil
	}
	return &ReissueDelaySpec{MedianUs: s.MedianUs * f, Sigma: s.Sigma}
}

// WithDispersion returns the spec with its dispersion scaled by f and the median kept: f = 0
// is the same constant delay every round.
func (s *ReissueDelaySpec) WithDispersion(f float64) *ReissueDelaySpec {
	if s == nil {
		return nil
	}
	return &ReissueDelaySpec{MedianUs: s.MedianUs, Sigma: s.Sigma * f}
}

// SampleUs draws one delay in whole microseconds from rng. A spec with no delay draws nothing.
func (s *ReissueDelaySpec) SampleUs(rng *rand.Rand) int64 {
	if !s.Active() {
		return 0
	}
	d := s.MedianUs
	if s.Sigma > 0 {
		d *= math.Exp(s.Sigma * rng.NormFloat64())
	}
	return int64(math.Round(d))
}

// reissueDelayUs is the delay before round r of the session, drawn from the round's own stream.
func (bp *SessionBlueprint) reissueDelayUs(r int) int64 {
	if !bp.Reissue.Active() {
		return 0
	}
	return bp.Reissue.SampleUs(roundStreams(bp.Streams, r).Stream(purposeReissueDelay))
}

// reissueDelayFor is the delay of round r of the session whose streams are given: the pool
// driver draws a refilled session's round 0 from the same stream a follow-up round would use.
func reissueDelayFor(streams sim.Streams, spec *ReissueDelaySpec, r int) int64 {
	if !spec.Active() {
		return 0
	}
	return spec.SampleUs(roundStreams(streams, r).Stream(purposeReissueDelay))
}
