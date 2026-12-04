// Package host holds what only the simulator implements and no engine may import: the pricing of
// the host work around a request (design §6.3). The engine states the identity of the code that
// does the work in its plan (plan.HostPlan.CodeID); the simulator prices it through the substrate.
package host

import (
	"errors"
	"fmt"
	"time"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
)

// Lands is where the host time of a request falls.
type Lands string

const (
	LandsFrontend      Lands = "frontend"
	LandsSchedulerPath Lands = "scheduler_path"
	LandsOverlapped    Lands = "overlapped"
)

// Workers are the separate worker counts of the API frontend. A saturated frontend is a queue in
// it, not a fixed delay.
type Workers struct{ Frontend, Tokenizer, Detokenizer int }

// HostCosts is the host time of a request and of each token, where it lands and who does it.
type HostCosts struct {
	PerRequest, PerToken time.Duration
	Lands                Lands
	Workers              Workers
}

// Validate refuses costs that cannot exist.
func (c HostCosts) Validate() error {
	var errs []error
	if c.PerRequest < 0 || c.PerToken < 0 {
		errs = append(errs, fmt.Errorf("host: negative host time (per request %v, per token %v)", c.PerRequest, c.PerToken))
	}
	if c.Lands != LandsFrontend && c.Lands != LandsSchedulerPath && c.Lands != LandsOverlapped {
		errs = append(errs, fmt.Errorf("host: Lands is %q", c.Lands))
	}
	if c.Workers.Frontend < 1 || c.Workers.Tokenizer < 1 || c.Workers.Detokenizer < 1 {
		errs = append(errs, fmt.Errorf("host: every worker count is at least 1, got %+v", c.Workers))
	}
	return errors.Join(errs...)
}

// HostPricer is implemented by the simulator only, from the substrate's coefficients keyed by the
// plan's HostPlan.CodeID. No engine module holds or imports it.
type HostPricer interface {
	HostCosts(p plan.PoolPlan) (HostCosts, error)
}
