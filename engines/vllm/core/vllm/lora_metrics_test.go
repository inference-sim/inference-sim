// Original to blis-vllm.

package vllm

import (
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
)

func TestEngineLoRAActivity(t *testing.T) {
	e, err := build(t, "max_loras: 2\nmax_cpu_loras: 16\n")()
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := e.Metrics(0).Family("vllm:lora_requests_info"); ok {
		t.Fatal("published before the first step")
	}
	for _, name := range []string{"z", "a"} {
		r := req(name, 16, 3)
		r.Adapter = name
		if err := e.Add(r, 0); err != nil {
			t.Fatal(err)
		}
	}
	b, err := e.Schedule(0)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := e.Complete(b.ID, engine.Outcome{}, 500); err != nil {
		t.Fatal(err)
	}
	f, ok := e.Metrics(900).Family("vllm:lora_requests_info")
	if !ok || len(f.Samples) != 1 {
		t.Fatalf("want one LoRA sample, got %v", f)
	}
	s := f.Samples[0]
	if s.Value != 0.0005 || s.Labels["max_lora"] != "2" || s.Labels["running_lora_adapters"] != "z,a" || s.Labels["waiting_lora_adapters"] != "z,a" {
		t.Errorf("unexpected LoRA publication: %v", s)
	}
}

// A late batch result cannot make a cancelled adapter active again.
func TestLoRAActivityAfterAbort(t *testing.T) {
	eng, err := build(t, "max_loras: 1\n")()
	if err != nil {
		t.Fatal(err)
	}
	e := eng.(*Engine)
	r := req("r", 16, 10)
	r.Adapter = "a"
	if err := e.Add(r, 0); err != nil {
		t.Fatal(err)
	}
	first, err := e.Schedule(0)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := e.Complete(first.ID, engine.Outcome{}, 10); err != nil {
		t.Fatal(err)
	}
	next, err := e.Schedule(10)
	if err != nil {
		t.Fatal(err)
	}
	if err := e.Finish(r.ID, engine.FinishAbort, 11); err != nil {
		t.Fatal(err)
	}
	if names, at, ok := e.PublishedLoRA(); !ok || names != "a" || at != 10 {
		t.Fatalf("before next report: %q at %d, published=%v", names, at, ok)
	}
	if _, err := e.Complete(next.ID, engine.Outcome{}, 20); err != nil {
		t.Fatal(err)
	}
	if names, at, ok := e.PublishedLoRA(); !ok || names != "" || at != 20 {
		t.Fatalf("after late result: %q at %d, published=%v", names, at, ok)
	}
}

// One frontend receives both ranks' outputs. An adapter appears only after
// its first token and stays visible until its last request finishes.
func TestDPGroupLoRAActivity(t *testing.T) {
	for _, tc := range []struct {
		name, adapter string
		cancel        bool
		want          []string
	}{
		{"different", "b", false, []string{"a", "a,b", "b", ""}},
		{"shared", "a", false, []string{"a", "a", "a", ""}},
		{"cancel", "b", true, []string{"a", "b", "b", ""}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			eng, err := build(t, "data_parallel_size: 2\nmax_loras: 1\nmax_cpu_loras: 8\nmax_num_batched_tokens: 32\n")()
			if err != nil {
				t.Fatal(err)
			}
			g := eng.(*DPGroup)
			if got := g.AdapterBatchLimit(); got != 1 {
				t.Fatalf("batch limit = %d, want 1", got)
			}
			// The second prompt needs two chunks before it emits a token.
			a, b := req("first", 16, 3), req("second", 64, 3)
			a.Adapter, b.Adapter = "a", tc.adapter
			for _, r := range []engine.Request{a, b} {
				if err := g.Add(r, 0); err != nil {
					t.Fatal(err)
				}
			}
			if g.rankOf[a.ID] == g.rankOf[b.ID] {
				t.Fatal("expected work on both ranks")
			}
			for i, want := range tc.want {
				step(t, g, engine.Time(i*100))
				if i == 0 && tc.cancel {
					if err := g.Finish(a.ID, engine.FinishAbort, 101); err != nil {
						t.Fatal(err)
					}
				}
				if names, at, ok := g.PublishedLoRA(); !ok || names != want || at != int64((i+1)*100) {
					t.Fatalf("step %d: got %q at %d, published=%v, want %q", i+1, names, at, ok, want)
				}
			}
		})
	}
}

func TestDPGroupLoRAWithTwoAPIServers(t *testing.T) {
	eng, err := build(t, "data_parallel_size: 2\nmax_loras: 1\n")()
	if err != nil {
		t.Fatal(err)
	}
	g := eng.(*DPGroup)
	if err := g.SetFrontend(Frontend{APIServerCount: 2}); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"a", "b"} {
		r := req(name, 16, 3)
		r.Adapter = name
		if err := g.Add(r, 0); err != nil {
			t.Fatal(err)
		}
	}
	step(t, g, 0)
	if names, _, ok := g.PublishedLoRA(); ok {
		t.Errorf("two API servers reported one shared adapter list %q", names)
	}
}
