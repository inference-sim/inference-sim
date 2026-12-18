package vllm

import (
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
)

// vLLM 9fe4317d5d polls the connector for finished transfers while a step's GPU work runs and
// hands what it holds to that step's output once the work is done (ActiveKVConnector.poll and
// _take_transfer_results, vllm/v1/worker/gpu/kv_connector.py:243-263, 308-361@3b3ffc97; AsyncOutput.
// get_output, vllm/v1/worker/gpu/async_utils.py:200-207@3b3ffc97). A pull that lands while step N runs is
// therefore in step N's finished_recving, and the scheduler runs the request at step N+1. Before
// it, get_transfer_results ran in post_forward, after the launch and before the GPU finished, so
// such a pull waited for step N+1's output and ran at step N+2. The engine reports every
// transfer that ended before the output it applies (Transfers), which is the polled order.
func TestAPullThatLandsMidStepRunsAtTheNextStep(t *testing.T) {
	d := mustEngine(t, consumer)
	if err := d.Add(req("b", 64, 16), 0); err != nil {
		t.Fatal(err)
	}
	r := req("a", 80, 4)
	r.RemotePrefill, r.Peer = true, peer
	if err := d.Add(r, 0); err != nil {
		t.Fatal(err)
	}
	now := engine.Time(0)
	var pull engine.TransferID
	for step := 0; pull == 0; step++ {
		if step > 50 {
			t.Fatal("no pull started")
		}
		bt, err := d.Schedule(now)
		if err != nil {
			t.Fatal(err)
		}
		for _, tr := range bt.TransfersStarted {
			if tr.Request == "a" && tr.Kind == engine.TransferLoad {
				pull = tr.ID
			}
		}
		if bt.Empty() {
			t.Fatalf("step %d runs nothing; b should be running", step)
		}
		end := now + d.StepTime(bt)
		if pull != 0 {
			// The pull lands halfway through a step that runs b.
			if err := d.TransferDone(pull, true, now+(end-now)/2); err != nil {
				t.Fatal(err)
			}
		}
		if _, err := d.Complete(bt.ID, engine.Outcome{}, end); err != nil {
			t.Fatal(err)
		}
		now = end
	}
	end := now
	b2, err := d.Schedule(end)
	if err != nil {
		t.Fatal(err)
	}
	runs := false
	for _, s := range b2.Reqs {
		runs = runs || s.ID == "a"
	}
	if !runs {
		t.Errorf("the step after the pull landed runs %+v, want a in it: the step it landed in reports it", b2.Reqs)
	}
}
