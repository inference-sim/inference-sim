package latencykernel

import (
	"fmt"
	"time"

	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
)

// schedulerHost is the engine-core CPU work one step carries for its requests --
// Scheduler.schedule(), the SchedulerOutput send and update_from_output, which loop over
// the scheduled requests -- and how much of it the step exposes.
//
// Without async scheduling EngineCore.step runs schedule, execute and update_from_output
// in series (vllm/v1/engine/core.py:712-742@3b3ffc97), so all of it adds to the step. With it,
// step_with_batch_queue schedules the next batch and issues it with non_block=True while
// the current one runs on the device (engine/core.py:774-903@3b3ffc97), so the host work hides behind the
// device and only the part longer than the step shows: max(host, device). The one-step
// admission and release lag async scheduling also brings is the simulator's to price; the
// kernel reports the resolved mode (Resolved().AsyncScheduling) for it.
func (k *Kernel) schedulerHost(b kernel.Batch, device time.Duration) time.Duration {
	host := time.Duration(float64(k.schedPerRequest) * float64(len(b.Reqs)))
	if !k.asyncScheduling {
		return host
	}
	if host > device {
		return host - device
	}
	return 0
}

// deviceSeconds is the device seconds a step's accounts hold so far: every resource but the host,
// summed as the no-overlap edge sums them (summarize).
func deviceSeconds(totals *acct) float64 {
	var s float64
	for i, elapsed := range totals[:numResources] {
		if i != idxHost && elapsed > 0 {
			s += elapsed
		}
	}
	return s
}

// hostAwaited is the device time of step b that the scheduler host cannot overlap under async
// scheduling, given sampling, the no-overlap seconds of the step's head and drafter passes: all of
// it where the engine samples only after the host has processed the previous step's output
// (plan.SamplingPlan.AwaitsHost) and b decodes a request, whose previous step's tokens are then
// still pending; none otherwise. The host then works beside the step's forward pass alone: vLLM
// defers a step in which a structured-output request still has output placeholders
// (AsyncScheduler._update_after_schedule, vllm/v1/core/sched/async_scheduler.py:23-61@3b3ffc97),
// issues its forward pass, and calls sample_tokens (which runs the head, the sampler and the
// drafter) only once update_from_output and the grammar bitmask are done
// (vllm/v1/engine/core.py:798-833,875-901 and vllm/v1/worker/gpu/model_runner.py:1741-1801,
// 2288-2481@3b3ffc97). A step of new prompts alone has none pending. Without async scheduling the
// host is added in full and this is not read.
func (k *Kernel) hostAwaited(b kernel.Batch, sampling float64) time.Duration {
	if !k.low.Sampling.AwaitsHost || sampling <= 0 {
		return 0
	}
	for _, r := range b.Reqs {
		if r.Computed >= r.PromptLen {
			return seconds(sampling)
		}
	}
	return 0
}

// refuseAwaitedSamplingPipelined refuses a sampler that awaits the host (plan.SamplingPlan.AwaitsHost)
// under pipeline parallelism: the pipelined step books the scheduler host on its first stage and
// samples on its last (stagedStepTime), and which stages the host can then overlap while a step's
// sampling waits for it is not priced (AwaitedSamplingIssue).
func (k *Kernel) refuseAwaitedSamplingPipelined() error {
	if k.low.Sampling.AwaitsHost && k.layout.PP > 1 {
		return fmt.Errorf("the engine samples each step only after the host has processed the previous step's "+
			"output (a grammar-constrained sampler), with pipeline_parallel_size %d: the kernel does not price "+
			"which pipeline stages the host overlaps then (%s)", k.layout.PP, AwaitedSamplingIssue)
	}
	return nil
}

// AwaitedSamplingIssue is the open issue about pricing grammar-constrained decoding, whose step
// boundary plan.SamplingPlan.AwaitsHost states (ISSUE-TBD-1: to be filed; its title and body are
// drafted for the maintainer).
const AwaitedSamplingIssue = "ISSUE-TBD-1"
