package sim

import (
	"fmt"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/env"
	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
)

// TransferDemandOf is what a transfer an engine started demands of the fabric, priced as the
// driver prices the transfers a run's batches report: a peer WRITE by the bytes the engine states
// (PeerWriteBytes) and the Environment's PeerWritePricer, any other transfer by env.DemandFor from
// the Move the engine states. It is the one pricing path of a run's transfers, shared with an
// evaluator that prices a handoff without running it (engine.PairNode.HandoffMoves).
func TransferDemandOf(eng engine.Engine, environment env.Environment, t engine.Transfer) (kernel.TransferDemand, error) {
	p, ok := eng.(engine.Planned)
	if !ok {
		return kernel.TransferDemand{}, fmt.Errorf("the engine started a %s transfer for %q and states no plan "+
			"(engine.Planned), so the cost model cannot price it", t.Kind, t.Request)
	}
	if environment == nil {
		return kernel.TransferDemand{}, fmt.Errorf("the engine started a %s transfer for %q, and the driver has no "+
			"Environment to price it", t.Kind, t.Request)
	}
	if !isPeerWrite(t) {
		return env.DemandFor(environment, p.Plan(), t)
	}
	b, ok := eng.(peerWriteBytes)
	if !ok {
		return kernel.TransferDemand{}, fmt.Errorf("the engine started a peer WRITE %d for %q and cannot state its bytes "+
			"(PeerWriteBytes), so the cost model cannot price it", t.ID, t.Request)
	}
	bytes, ok := b.PeerWriteBytes(t)
	if !ok {
		return kernel.TransferDemand{}, fmt.Errorf("the engine states no bytes for its peer WRITE %d of %q", t.ID, t.Request)
	}
	w, ok := environment.(PeerWritePricer)
	if !ok {
		return kernel.TransferDemand{}, fmt.Errorf("peer WRITE %d of %q: the driver's Environment (%T) cannot price a "+
			"peer WRITE (PeerWriteDemand)", t.ID, t.Request, environment)
	}
	if err := t.Validate(); err != nil {
		return kernel.TransferDemand{}, fmt.Errorf("peer WRITE %d of %q: %w", t.ID, t.Request, err)
	}
	if err := p.Plan().CheckTransfer(t.Move); err != nil {
		return kernel.TransferDemand{}, fmt.Errorf("peer WRITE %d of %q: %w", t.ID, t.Request, err)
	}
	demand, err := w.PeerWriteDemand(p.Plan(), t, bytes)
	if err != nil {
		return kernel.TransferDemand{}, fmt.Errorf("peer WRITE %d of %q: %w", t.ID, t.Request, err)
	}
	return demand, nil
}
