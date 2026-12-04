package latencykernel

import (
	"testing"
	"time"

	"github.com/inference-sim/inference-sim/substrate/contracts/enginefacts"
	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
	"github.com/inference-sim/inference-sim/substrate/load"
)

// A step's time by kernel class (design section 9.5, VAL-16): the classes sum to the step's NoOverlap price (to the nanosecond each entry is rounded to), none is negative, the
// uncovered host is the host resource, and the class an attention kind, a grouped expert or a collective is priced in is the one its model has.
func TestAStepsClassTimesSumToItsPriceAndNameTheRightClass(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	cases := []struct {
		model, chip, parallel string
		want                  []kernel.Class
	}{
		{"llama-3.1-70b-instruct", "h200", "tp: 4, pp: 1, dp: 1", []kernel.Class{kernel.ClassDenseGEMM, kernel.ClassOtherAttention, kernel.ClassCollectives, kernel.ClassElementwise, kernel.ClassUncoveredHost}},
		{"kimi-k2.5", "b200", "tp: 8, pp: 1, dp: 1", []kernel.Class{kernel.ClassMLAAttention, kernel.ClassGroupedMoE, kernel.ClassDenseGEMM, kernel.ClassCollectives}},
	}
	batches := map[string]kernel.Batch{
		"decode":  {DecodeThreshold: 1, Reqs: []kernel.ReqShape{{Scheduled: 1, Computed: 4096, PromptLen: 4096}, {Scheduled: 1, Computed: 900, PromptLen: 900}}},
		"prefill": {DecodeThreshold: 1, Reqs: []kernel.ReqShape{{Scheduled: 4096, Computed: 0, PromptLen: 4096}}},
		"mixed":   {DecodeThreshold: 1, Reqs: []kernel.ReqShape{{Scheduled: 512, Computed: 1024, PromptLen: 2048}, {Scheduled: 1, Computed: 2000, PromptLen: 2000}, {Scheduled: 1, Computed: 700, PromptLen: 700}}},
	}
	for _, c := range cases {
		k := mustKernel(t, planCase(t, d, c.model, c.chip, 1, c.parallel, nil))
		for name, b := range batches {
			e := k.StepTime(b)
			var sum time.Duration
			for cl, v := range e.PerClass {
				if v < 0 {
					t.Errorf("%s %s %s: class %s has negative time %v", c.model, c.parallel, name, cl, v)
				}
				sum += v
			}
			if diff := sum - e.NoOverlap; diff < -10*time.Nanosecond || diff > 10*time.Nanosecond {
				t.Errorf("%s %s %s: the classes sum to %v, the step is %v", c.model, c.parallel, name, sum, e.NoOverlap)
			}
			if got, want := e.PerClass[kernel.ClassUncoveredHost], e.PerResource[kernel.ResourceHost]; got != want {
				t.Errorf("%s %s %s: uncovered host class %v, host resource %v", c.model, c.parallel, name, got, want)
			}
			if name == "decode" {
				for _, cl := range c.want {
					if e.PerClass[cl] <= 0 {
						t.Errorf("%s %s decode: class %s has no time, want some", c.model, c.parallel, cl)
					}
				}
			}
			if e.PerClass[kernel.ClassKVTransfer] != 0 {
				t.Errorf("%s: a step priced no KV transfer, got %v", c.model, e.PerClass[kernel.ClassKVTransfer])
			}
		}
	}
	// the MLA model has no other attention, the dense one has no MLA and no grouped experts
	k := mustKernel(t, planCase(t, d, "kimi-k2.5", "b200", 1, "tp: 8, pp: 1, dp: 1", nil))
	if e := k.StepTime(batches["decode"]); e.PerClass[kernel.ClassOtherAttention] != 0 {
		t.Errorf("an MLA model priced other attention: %v", e.PerClass[kernel.ClassOtherAttention])
	}
	k = mustKernel(t, planCase(t, d, "llama-3.1-70b-instruct", "h200", 1, "tp: 4, pp: 1, dp: 1", nil))
	if e := k.StepTime(batches["decode"]); e.PerClass[kernel.ClassMLAAttention] != 0 || e.PerClass[kernel.ClassGroupedMoE] != 0 {
		t.Errorf("a dense GQA model priced MLA or MoE time: %v", e.PerClass)
	}
}

// The same under pipeline parallelism, where each stage prices its own layers, its boundary send and its host: the classes still sum to the step.
func TestAPipelineStepsClassTimesSumToItsPrice(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	const body = `kind: Scenario
name: pp2
model: llama-3.1-8b-instruct
coefficients: [cost-model-primitives, cost-model-collectives, cost-model-host-overheads, cost-model-attention, cost-model-memory, cost-model-fabric]
engine: {kind: vllm}
cluster:
  hardware: h100
  fabric: ib-400g
  nodes: 1
  gpus_per_node: 8
---
kind: Deployment
name: pp2
pools:
  - role: colocated
    nodes: 1
    parallel: {tp: 2, pp: 2, dp: 1}
`
	r, name := openRepos(t, d, body)
	r.Rules = func(string) enginefacts.EngineRules { return inertRules{} }
	r.DraftModel, r.Lower = noDrafter, lowerTo(8192, 16, 0.92)
	in, err := OpenInputs(name, r, 0)
	if err != nil {
		t.Fatal(err)
	}
	k, err := New(in)
	if err != nil {
		t.Fatal(err)
	}
	for _, b := range []kernel.Batch{
		{DecodeThreshold: 1, Reqs: []kernel.ReqShape{{Scheduled: 1, Computed: 3000, PromptLen: 3000}, {Scheduled: 1, Computed: 800, PromptLen: 800}}},
		{DecodeThreshold: 1, Reqs: []kernel.ReqShape{{Scheduled: 2048, Computed: 0, PromptLen: 2048}, {Scheduled: 1, Computed: 800, PromptLen: 800}}},
	} {
		e := k.StepTime(b)
		if len(e.Stages) != 2 {
			t.Fatalf("want two stages, got %d", len(e.Stages))
		}
		var sum time.Duration
		for _, v := range e.PerClass {
			if v < 0 {
				t.Errorf("negative class time %v", e.PerClass)
			}
			sum += v
		}
		if diff := sum - e.NoOverlap; diff < -20*time.Nanosecond || diff > 20*time.Nanosecond {
			t.Errorf("the classes sum to %v, the pipeline step is %v", sum, e.NoOverlap)
		}
		if e.PerClass[kernel.ClassCollectives] <= 0 {
			t.Errorf("a two-stage tp 2 step has collectives and a boundary send, got %v", e.PerClass)
		}
	}
}
