// Original to blis-vllm.

package offloading

import (
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/core/kv"
	"github.com/inference-sim/inference-sim/engines/vllm/core/sched"
)

// checkpointRecorder is the connector, recording the checkpoint blocks each step hands it.
type checkpointRecorder struct {
	*Scheduler
	seen [][]int
}

func (c *checkpointRecorder) BuildMeta(step sched.StepOutput) any {
	c.seen = append(c.seen, step.Checkpoints)
	return c.Scheduler.BuildMeta(step)
}

// The detached Mamba prefill checkpoint blocks a step writes are write candidates of the
// connector (_update_req_states, offloading/scheduler.py:1489-1491@3b3ffc97): schedule() takes them
// before build_connector_meta and its SchedulerOutput carries them (mamba_prefill_checkpoints,
// vllm/v1/core/sched/scheduler.py:1843-1856, 1889, 1900@3b3ffc97). No request's block table holds
// one, so without them a pending store over a reused block is not flushed (local oracle at the pin,
// gen_offloading_mamba_fuzz.py seed 70327: vLLM flushed job 6 at step 8, BLIS did not).
func TestAMambaPrefillCheckpointBlockIsAWriteCandidate(t *testing.T) {
	layers := []kv.Group{{Kind: kv.Mamba, MambaCacheMode: "align", MambaCheckpointBlocks: 1, MambaCheckpointAlignment: 16},
		{Kind: kv.FullAttention}}
	zero := 0
	s, err := sched.New(sched.Config{RetentionInterval: &zero, KVTransfer: true, MaxNumSeqs: 3, MaxNumBatchedTokens: 256,
		BlockSize: 32, NumBlocks: 60, MaxModelLen: 1024, EnableChunkedPrefill: true, EnablePrefixCaching: true,
		ReserveFullSequence: true, KVGroups: layers, MaxConcurrentBatches: 1})
	if err != nil {
		t.Fatal(err)
	}
	conn, err := New(Config{RetentionInterval: &zero, Groups: []Group{{BlockSize: 32, Mamba: true}, {BlockSize: 32}},
		TokensPerHash: s.KV.HashBlockSize(), NumChunks: 64, OffloadPromptOnly: true, PrefixCaching: true, Workers: 1})
	if err != nil {
		t.Fatal(err)
	}
	rec := &checkpointRecorder{Scheduler: conn}
	if err := s.SetConnector(rec, sched.ConnectorConfig{Consumer: true, Producer: true}); err != nil {
		t.Fatal(err)
	}
	if err := s.Add(&sched.Request{ID: "a", Prompt: prompt(170, 1), MaxTokens: 2, EOS: -1}); err != nil {
		t.Fatal(err)
	}
	stepOnce(t, s, newWorker(), 0)
	if len(rec.seen) != 1 || len(rec.seen[0]) != 1 {
		t.Fatalf("the prefill's step handed the connector checkpoint blocks %v, want its one detached checkpoint", rec.seen)
	}

	// The connector counts each checkpoint block as written this step.
	c2, _ := New(Config{Groups: []Group{{BlockSize: 16}}, TokensPerHash: 16, NumChunks: 8, Workers: 1})
	c2.updateReqStates(sched.StepOutput{Checkpoints: []int{7, 0}}, nil)
	if !c2.allocated[7] || c2.allocated[0] {
		t.Errorf("write candidates %v, want the checkpoint block 7 and not the null block", c2.allocated)
	}
}
