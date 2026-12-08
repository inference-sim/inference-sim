package engine

import (
	"fmt"
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/core/sched"
)

// max_concurrent_batches. At the pin it is pp + async_scheduling_depth - 1 with async
// scheduling, else pp (vllm/config/vllm.py:659-666@3b3ffc97), and the depth defaults to 2
// (vllm/config/scheduler.py:304@3b3ffc97): the V2 rows. The pin has no V1 model runner; its rows
// are kept for the callers that still pass v2Runner false (core/engine dp tests).
func TestMaxConcurrentBatches(t *testing.T) {
	for _, c := range []struct {
		pp        int
		async, v2 bool
		want      int
	}{
		{1, false, false, 1}, {1, false, true, 1}, {2, false, false, 2}, {4, false, true, 4},
		{1, true, false, 2}, {1, true, true, 2}, {2, true, true, 3}, {4, true, true, 5},
	} {
		if got := MaxConcurrentBatches(c.pp, c.async, c.v2); got != c.want {
			t.Errorf("pp %d async %v v2 %v: %d, want %d", c.pp, c.async, c.v2, got, c.want)
		}
	}
}

// The V1 model runner refuses async scheduling with PP; everything else starts.
func TestCheckConfigRefusesWhatVLLMRefuses(t *testing.T) {
	if err := CheckConfig(2, true, false); err == nil {
		t.Error("PP 2 with async scheduling on the V1 runner was accepted")
	}
	for _, c := range []struct {
		pp        int
		async, v2 bool
	}{{1, true, false}, {2, true, true}, {2, false, false}, {1, false, false}} {
		if err := CheckConfig(c.pp, c.async, c.v2); err != nil {
			t.Errorf("pp %d async %v v2 %v refused: %v", c.pp, c.async, c.v2, err)
		}
	}
}

// transferGPU samples each request's next token and reports a scripted transfer outcome with
// the batch it is asked for, recording the order in which Core applied the two.
type transferGPU struct {
	outcome sched.TransferOutcome
	asked   int
}

func (g *transferGPU) Output(b Batch) map[string][]int64 {
	out := map[string][]int64{}
	for _, id := range b.Samples {
		out[id] = []int64{eosToken}
	}
	return out
}

func (g *transferGPU) Transfers(Batch) sched.TransferOutcome {
	g.asked++
	o := g.outcome
	g.outcome = sched.TransferOutcome{}
	return o
}

// recvConnector parks every request with a remote prefill in WAITING_FOR_REMOTE_KVS.
type recvConnector struct{}

func (recvConnector) OnNewRequest(*sched.Request) {}
func (recvConnector) MatchedTokens(r *sched.Request, local int) (int, bool) {
	if r.Transfer != nil && r.Transfer.DoRemotePrefill {
		return len(r.Prompt) - local, true
	}
	return 0, false
}
func (recvConnector) AfterAlloc(r *sched.Request, _ sched.AllocatedBlocks, _ int) {
	if r.Transfer != nil {
		r.Transfer.DoRemotePrefill = false
	}
}
func (recvConnector) Finished(*sched.Request, []int) bool { return false }
func (recvConnector) AfterOutput(sched.TransferOutcome)   {}

// A GPU that is a TransferGPU hands the worker's finished transfers to update_from_output with
// the batch's output (ModelRunnerOutput.kv_connector_output, vllm/v1/outputs.py:246-268@3b3ffc97),
// and Core.Abort's ids are finished before that output is applied, as EngineCore drains its
// aborts queue after the output and before update_from_output (vllm/v1/engine/core.py:866-869,
// 905-913@3b3ffc97).
func TestCoreAppliesTransfersAndQueuedAborts(t *testing.T) {
	s, err := sched.New(sched.Config{KVTransfer: true, MaxNumSeqs: 4, MaxNumBatchedTokens: 64, BlockSize: 4, NumBlocks: 40,
		MaxModelLen: 128, EnableChunkedPrefill: true, Policy: sched.FCFS, EnablePrefixCaching: true,
		ReserveFullSequence: true})
	if err != nil {
		t.Fatal(err)
	}
	if err := s.SetConnector(recvConnector{}, sched.ConnectorConfig{}); err != nil {
		t.Fatal(err)
	}
	prompt := []int64{1, 2, 3, 4, 5, 6, 7, 8}
	for _, id := range []string{"pulled", "local"} {
		r := &sched.Request{ID: id, Prompt: prompt, MaxTokens: 4, EOS: eosToken}
		if id == "pulled" {
			r.Transfer = &sched.TransferParams{DoRemotePrefill: true, HasRemote: true, RemoteBlocks: 2}
			r.Prompt = []int64{11, 12, 13, 14, 15, 16, 17, 18}
		}
		if err := s.Add(r); err != nil {
			t.Fatal(err)
		}
	}
	gpu := &transferGPU{}
	c := &Core{Sched: s, QueueSize: 1, GPU: gpu}
	c.Step()
	if got := s.WaitingForRemoteKV(); len(got) != 1 || got[0] != "pulled" {
		t.Fatalf("setup: waiting for remote KV %v, want [pulled]", got)
	}
	gpu.outcome = sched.TransferOutcome{FinishedRecving: []string{"pulled"}}
	c.Step()
	if gpu.asked != 2 {
		t.Errorf("Transfers asked %d times in two steps, want 2", gpu.asked)
	}
	if got := s.RecvLanded(); len(got) != 1 || got[0] != "pulled" {
		t.Errorf("landed pulls %v, want [pulled]: the transfer outcome was not applied", got)
	}
	c.Abort([]string{"pulled"})
	if s.Request("pulled").Status >= sched.FinishedStopped {
		t.Fatal("Abort finished the request at once; EngineCore queues it for the next output")
	}
	c.Step()
	if r := s.Request("pulled"); r != nil && r.Status < sched.FinishedStopped {
		t.Errorf("the queued abort was not applied with the next output: %v", r.Status)
	}
}

// Without data parallelism EngineCore itself throttles prefills to every prefill_schedule_interval-th
// executed step (_should_throttle_prefills, vllm/v1/engine/core.py:706-710@3b3ffc97), counting only
// steps that scheduled tokens (num_executed_steps, core.py:280-283, 722-724@3b3ffc97), as vLLM's
// test_prefill_interval_counts_only_executed_steps (tests/v1/engine/test_engine_core.py@3b3ffc97)
// checks. Two empty steps (a request parked for its remote KV) come first and do not advance the
// count; then a decoding request holds a new prefill until the count is a multiple of the interval.
func TestPrefillIntervalCountsOnlyExecutedSteps(t *testing.T) {
	s, err := sched.New(sched.Config{KVTransfer: true, MaxNumSeqs: 4, MaxNumBatchedTokens: 64, BlockSize: 4, NumBlocks: 40,
		MaxModelLen: 128, EnableChunkedPrefill: true, Policy: sched.FCFS, ReserveFullSequence: true})
	if err != nil {
		t.Fatal(err)
	}
	if err := s.SetConnector(recvConnector{}, sched.ConnectorConfig{}); err != nil {
		t.Fatal(err)
	}
	add := func(id string, prompt []int64, remote bool) {
		r := &sched.Request{ID: id, Prompt: prompt, MaxTokens: 64, EOS: eosToken}
		if remote {
			r.Transfer = &sched.TransferParams{DoRemotePrefill: true, HasRemote: true, RemoteBlocks: 2}
		}
		if err := s.Add(r); err != nil {
			t.Fatal(err)
		}
	}
	c := &Core{Sched: s, QueueSize: 1, GPU: decodeGPU{}, PrefillScheduleInterval: 3}
	add("parked", []int64{11, 12, 13, 14, 15, 16, 17, 18}, true)
	first := map[string]int{}
	for step := 1; step <= 8; step++ {
		switch step {
		case 3:
			add("a", []int64{1, 2, 3, 4, 5, 6, 7, 8}, false)
		case 4:
			add("b", []int64{21, 22, 23, 24, 25, 26, 27, 28}, false)
		}
		for id, n := range c.Step().Scheduled.Out.Scheduled {
			if _, ok := first[id]; !ok && n > 0 {
				first[id] = step
			}
		}
	}
	// Steps 1-2 run nothing; a prefills at step 3 (executed step 1); b waits through executed
	// steps 2 and 3 and prefills at step 6, when the count before it is 3.
	if first["a"] != 3 || first["b"] != 6 {
		t.Errorf("first scheduled a at step %d, b at step %d; want 3 and 6", first["a"], first["b"])
	}
	if _, ok := first["parked"]; ok {
		t.Error("the parked request ran tokens")
	}
}

// With a batch queue (step_with_batch_queue, core.py:801-809@3b3ffc97) the same law holds: a
// prefill held behind a decode runs only in a batch before which the executed batches number a
// multiple of the interval, and a batch that scheduled nothing is not counted.
func TestPrefillIntervalWithABatchQueue(t *testing.T) {
	const interval = 3
	s, err := sched.New(sched.Config{MaxNumSeqs: 4, MaxNumBatchedTokens: 64, BlockSize: 4, NumBlocks: 40,
		MaxModelLen: 128, EnableChunkedPrefill: true, Policy: sched.FCFS, ReserveFullSequence: true,
		MaxConcurrentBatches: 2, DecodeStagger: 2})
	if err != nil {
		t.Fatal(err)
	}
	c := &Core{Sched: s, QueueSize: 2, GPU: decodeGPU{}, PrefillScheduleInterval: interval}
	executed, empty := 0, 0
	seen := map[string]bool{}
	for step := 1; step <= 20; step++ {
		if step == 1 || step == 4 || step == 9 {
			id := fmt.Sprint("r", step)
			if err := s.Add(&sched.Request{ID: id, Prompt: []int64{1, 2, 3, int64(step)}, MaxTokens: 32, EOS: eosToken}); err != nil {
				t.Fatal(err)
			}
		}
		res := c.Step()
		if res.Scheduled == nil {
			continue
		}
		for id, n := range res.Scheduled.Out.Scheduled {
			if n > 0 && !seen[id] {
				seen[id] = true
				if id != "r1" && executed%interval != 0 {
					t.Errorf("%s first prefilled after %d executed batches, not a multiple of %d", id, executed, interval)
				}
			}
		}
		if Executed(*res.Scheduled) {
			executed++
		} else {
			empty++
		}
	}
	if len(seen) != 3 || empty == 0 {
		t.Fatalf("setup: %d requests ran, %d empty batches; want 3 and at least one", len(seen), empty)
	}
}

// decodeGPU samples one non-EOS token for every request that samples.
type decodeGPU struct{}

func (decodeGPU) Output(b Batch) map[string][]int64 {
	out := map[string][]int64{}
	for _, id := range b.Samples {
		out[id] = []int64{7}
	}
	return out
}
