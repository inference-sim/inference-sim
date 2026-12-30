// Original to blis-vllm.

package metrics

import "testing"

func TestLoRAActivityFollowsOutputOrder(t *testing.T) {
	m := New(nil)
	m.WithLoRA(2)
	if _, _, ok := m.PublishedLoRA(); ok {
		t.Fatal("published before first step")
	}
	check := func(at int64, want string, outputs ...LoRAOutput) {
		t.Helper()
		m.Step(Step{At: at, Scheduled: map[string]int{}, LoRAOutputs: outputs})
		got, stamp, ok := m.PublishedLoRA()
		if !ok || got != want || stamp != at {
			t.Fatalf("got %q at %d, published %v, want %q at %d", got, stamp, ok, want, at)
		}
		key := "vllm:lora_requests_info{max_lora=2,running_lora_adapters=" + want + ",waiting_lora_adapters=" + want + "}"
		if value, present := m.Series()[key]; !present || value != float64(at)/1e6 {
			t.Fatalf("missing or wrong %s: %v", key, value)
		}
	}
	z := LoRAOutput{ID: "z0", Name: "z"}
	a := LoRAOutput{ID: "a0", Name: "a"}
	check(0, "")
	check(10, "z,a", z, a, LoRAOutput{ID: "z1", Name: "z"})
	z.Finished = true
	check(20, "z,a", z)
	// Retiring the last z and starting a new z in the same step moves z after a.
	check(30, "a,z", LoRAOutput{ID: "z1", Name: "z", Finished: true}, LoRAOutput{ID: "z2", Name: "z"})
	check(30, "a", LoRAOutput{ID: "z2", Name: "z", Finished: true})
	a.Finished = true
	check(40, "", a)
}

// The engine reports an abort before the rest of a step. A new request
// using the same adapter therefore reintroduces its name after b.
func TestLoRAEngineAbortBeforeNextOutput(t *testing.T) {
	m := New(nil)
	m.WithLoRA(2)
	m.Step(Step{At: 1, Scheduled: map[string]int{"first": 1, "second": 1}, LoRAOutputs: []LoRAOutput{{ID: "first", Name: "a"}, {ID: "second", Name: "b"}}})
	m.Step(Step{At: 2, Scheduled: map[string]int{"third": 1}, EngineAborts: 1, Finished: []Finish{{ID: "first", Reason: "abort"}}, LoRAOutputs: []LoRAOutput{{ID: "third", Name: "a"}}})
	if names, _, _ := m.PublishedLoRA(); names != "b,a" {
		t.Fatalf("got %q, want b,a", names)
	}
}
