// Original to blis-vllm.

package vllm

import (
	"fmt"
	"sort"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/units"

	"github.com/inference-sim/inference-sim/engines/vllm/core/connector/simplecpu"
)

// The SimpleCPUOffloadConnector's worker side through engine.Engine, the sibling of *offload for the
// OffloadingConnector (offload.go). It turns the connector's per-step SimpleCPUOffloadMetadata
// (core/connector/simplecpu.Meta: one load event, one store event, and a preemption flush flag) into
// engine.Transfer jobs the simulator prices from their Move, and feeds the completions back to the
// scheduler-side model as the worker metadata update_connector_output expects (finished_recving by
// request id, and completed store events as a map[event]->count). This one worker-side object stands
// in for all world_size workers, so a completed store reports the whole world_size count at once;
// update_connector_output accumulates per-worker counts until they reach world_size
// (manager.py:1068-1092@3b3ffc97). The oracle run_simplecpu.py drives the same contract by a
// different route — one {event:1} per rank across steps, which the scheduler accumulates to the same
// total — so the oracle's arrival order differs from this at-once report while the total agrees.
//
// Scope, matching core/connector/simplecpu: one full-attention KV cache group, synchronous
// scheduling, no drafter. The connector runs alone (never a MultiConnector child), so its transfer
// IDs are its own sequence. Design §6.1-6.2 prices each Move; vLLM's connector API names these
// started/done/take, and this models the behavior, not the names.
//
// The move is priced from Move.Tier, a catalog device: the cpu backend's host DRAM copy is cpu_dram,
// and the disk backend's CPU-mediated local write/read is the disk device class (nvme_gen4_local),
// its sourced coefficient in registry cost-model-offload-tiers. Both ends sit on the pool's node
// (one logical hop at the medium's rate, as a secondary fs tier is priced, offloadtiers.go).
type simpleOffload struct {
	// blockSize is the GPU block size in tokens; world the engine's world size (the store-completion
	// count reported to update_connector_output). at is the node the host pool sits on, both ends of
	// every move. device is the Move.Tier catalog device (cpu_dram or the disk class); label the
	// engine.Transfer.Tier medium ("cpu" or "storage").
	blockSize int
	world     int
	at        plan.Endpoint
	device    string
	label     string
	// next is the last transfer ID issued. stride and lane make a data-parallel group's ranks'
	// IDs distinct, as the OffloadingConnector's do (offload.go): rank r of n issues IDs r+1,
	// r+1+n, ... A zero stride is an engine alone, whose IDs are 1, 2, 3 ...
	next         engine.TransferID
	stride, lane int
	// inflight are the transfers in flight, by ID, with what each is.
	inflight map[engine.TransferID]*simpleXfer
	// early are transfers reported complete by a preemption flush, whose later TransferDone is
	// accepted and changes nothing (the OffloadingConnector's early set, offload.go).
	early map[engine.TransferID]bool
	// flush are, by the core batch whose metadata set NeedFlush, the in-flight transfer IDs that
	// batch's applied output drains (handle_preemptions -> _flush_and_sync_all, run_simplecpu.py).
	flush map[int][]engine.TransferID
	// completedStores are store events completed since the last applied output, event -> count
	// (world_size), and recv the requests whose load completed (finished_recving).
	completedStores map[int]int
	recv            []string
}

// simpleXfer is one transfer in flight: whether it loads or stores, its connector event index, and,
// for a load, the event's request ids (reported in finished_recving when it lands).
type simpleXfer struct {
	kind  engine.TransferKind
	event int
	reqs  []string
}

// newSimpleOffload builds the worker side over an installed connector's medium and node.
func newSimpleOffload(blockSize, world int, at plan.Endpoint, device, label string) *simpleOffload {
	return &simpleOffload{
		blockSize: blockSize, world: max(world, 1), at: at, device: device, label: label,
		inflight: map[engine.TransferID]*simpleXfer{}, early: map[engine.TransferID]bool{},
		flush: map[int][]engine.TransferID{}, completedStores: map[int]int{},
	}
}

// started reports the transfers a schedule's metadata lists: the step's load event, then its store
// event (the order run_simplecpu.py's worker submits them). A NeedFlush step (a preemption) drains
// every transfer in flight before it runs, reported with its own applied output (take).
func (o *simpleOffload) started(batch int, cb any) []engine.Transfer {
	if o == nil {
		return nil
	}
	m, ok := cb.(simplecpu.Meta)
	if !ok {
		return nil
	}
	if m.NeedFlush && len(o.inflight) > 0 {
		ids := make([]engine.TransferID, 0, len(o.inflight))
		for id := range o.inflight {
			ids = append(ids, id)
		}
		sort.Slice(ids, func(i, j int) bool { return ids[i] < ids[j] })
		o.flush[batch] = ids
	}
	var out []engine.Transfer
	if m.LoadEvent != simplecpu.InvalidJob && len(m.LoadGPU) > 0 {
		reqs := append([]string(nil), m.LoadEventToReqs[m.LoadEvent]...)
		req := fmt.Sprintf("simplecpu-load-%d", m.LoadEvent)
		if len(reqs) > 0 {
			req = reqs[0]
		}
		id := o.newID()
		o.inflight[id] = &simpleXfer{kind: engine.TransferLoad, event: m.LoadEvent, reqs: reqs}
		out = append(out, o.transfer(id, req, engine.TransferLoad, len(m.LoadGPU)))
	}
	if m.StoreEvent != simplecpu.InvalidJob && len(m.StoreGPU) > 0 {
		id := o.newID()
		o.inflight[id] = &simpleXfer{kind: engine.TransferStore, event: m.StoreEvent}
		out = append(out, o.transfer(id, fmt.Sprintf("simplecpu-store-%d", m.StoreEvent), engine.TransferStore, len(m.StoreGPU)))
	}
	return out
}

// transfer builds one engine.Transfer and its Move. A load reads from the tier (from_tier), a store
// writes to it (to_tier); both ends sit on the pool's node, priced at the tier device's rate.
func (o *simpleOffload) transfer(id engine.TransferID, req string, kind engine.TransferKind, blocks int) engine.Transfer {
	tokens := blocks * o.blockSize
	moveKind := plan.TransferToTier
	if kind == engine.TransferLoad {
		moveKind = plan.TransferFromTier
	}
	return engine.Transfer{ID: id, Request: req, Kind: kind, Tier: o.label, Tokens: tokens, Blocks: blocks,
		Move: plan.Transfer{Tokens: units.Tokens(tokens), From: o.at, To: o.at, Tier: o.device, Kind: moveKind}}
}

// newID is the next transfer's ID, distinct across a data-parallel group's ranks (stride, lane),
// as the OffloadingConnector's are: rank lane of stride issues lane+1, lane+1+stride, ...
func (o *simpleOffload) newID() engine.TransferID {
	o.next++
	return (o.next-1)*engine.TransferID(max(o.stride, 1)) + engine.TransferID(o.lane) + 1
}

// done records a transfer's end for the next applied output. A failed transfer is refused as not
// modelled, as the OffloadingConnector's is (offload.go): vLLM's simple worker has no failure path
// this engine runs.
func (o *simpleOffload) done(id engine.TransferID, ok bool) error {
	if o == nil {
		return engine.ErrUnknownTransfer
	}
	if o.early[id] {
		delete(o.early, id)
		return nil
	}
	x, known := o.inflight[id]
	if !known {
		return engine.ErrUnknownTransfer
	}
	if !ok {
		return fmt.Errorf("vllm: simplecpu offload transfer %d failed, which is not modelled", id)
	}
	o.complete(id, x)
	return nil
}

// complete records a finished transfer: a store event reaches its world_size count at once (the mock
// worker stands in for every worker), and a load's requests enter finished_recving.
func (o *simpleOffload) complete(id engine.TransferID, x *simpleXfer) {
	delete(o.inflight, id)
	if x.kind == engine.TransferStore {
		o.completedStores[x.event] = o.world
		return
	}
	o.recv = append(o.recv, x.reqs...)
}

// take is the outcome the workers report with batch's applied output: this batch's flushed transfers
// (drained now, their later TransferDone a no-op), the store events completed since the last output
// as the worker metadata map update_connector_output reads (event -> count), and the requests whose
// load completed, by request id. Returns nil worker metadata when no store completed, so the outcome
// carries none.
func (o *simpleOffload) take(batch int) (worker map[int]int, recv []string) {
	if o == nil {
		return nil, nil
	}
	for _, id := range o.flush[batch] {
		if x, inFlight := o.inflight[id]; inFlight {
			o.early[id] = true
			o.complete(id, x)
		}
	}
	delete(o.flush, batch)
	if len(o.completedStores) > 0 {
		worker = o.completedStores
	}
	recv = o.recv
	sort.Strings(recv)
	o.completedStores, o.recv = map[int]int{}, nil
	return worker, recv
}
