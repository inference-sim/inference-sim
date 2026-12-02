package latencykernel

import (
	"fmt"
)

// liftWeightOffload turns the plan's weight offload into which layers are in host memory. The
// engine's UVA offloader takes the parameters of its modules in model order, whole parameters,
// until the byte budget is reached (UVAOffloader._maybe_offload_to_cpu,
// vllm/model_executor/offloader/uva.py at 0fda86a35419), so the budget fills the first layers: a
// layer kind is offloaded whole while the budget lasts and in part where it runs out, taking the
// plan's layer kinds in model order (the order a stack names them, a prologue first). A kind that
// a stack interleaves is taken in the order it first appears, which the plan does not refine.
//
// The budget is capped at the layers' own weights: a budget beyond them offloads all of them, and
// the engine's embedding, head and drafter stay in HBM.
func (k *Kernel) liftWeightOffload() error {
	w := k.low.WeightOffload
	if err := w.Valid(); err != nil {
		return err
	}
	if w.Bytes <= 0 {
		return nil
	}
	if len(k.stages) > 0 {
		return fmt.Errorf("weight offload beside pipeline parallelism is not modelled: each stage offloads its own modules")
	}
	if k.hostBytesPerSecond <= 0 {
		return fmt.Errorf("weights are offloaded to host memory and the scenario's sets carry no host_link_bandwidth for %s, so "+
			"their per-step read has no rate to cross the host link at", k.chip.Name)
	}
	left := float64(w.Bytes)
	k.offloadFrac = make([]float64, len(k.plan.Layers))
	for i, l := range k.plan.Layers {
		total := float64(l.Count) * k.residentBytes(l)
		if total <= 0 || left <= 0 {
			continue
		}
		take := min(left, total)
		k.offloadFrac[i] = take / total
		k.offloadedBytes += take
		left -= take
	}
	return nil
}

// offloadShare is the share of plan layer i's layers whose weights are in host memory.
func (k *Kernel) offloadShare(i int) float64 {
	if i < len(k.offloadFrac) {
		return k.offloadFrac[i]
	}
	return 0
}

// OffloadedBytes is the weights, in bytes a rank, the engine keeps in host memory.
func (k *Kernel) OffloadedBytes() int64 { return int64(k.offloadedBytes) }
