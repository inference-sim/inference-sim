package latencykernel

import (
	"fmt"
	"reflect"
	"strings"
	"sync"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/scenario"
	"github.com/inference-sim/inference-sim/substrate/load"
	"gopkg.in/yaml.v3"
)

// Contracts X2, X7, SUB-11 and SUB-20 (design §2.2, §4, §9): the cost model prices the plan, and
// nothing else an engine says. Engine behaviour reaches it only as a resolved PoolPlan, StepShape
// or Transfer; a coefficient is keyed by the kernel implementation that runs, or for an engine-path
// cost by the identity of the code that does the work and the host CPU, never by an engine's name or
// a model's.
//
// Each test below prices one scenario of each catalog model (the first catalog chip that builds it)
// and compares what a caller can observe of the kernel: every price pricesOf asks for, and the
// registry entries the prices came from (Provenance).

// contractCases is one buildable perturbation case per catalog model.
func contractCases(t *testing.T) (*load.Data, []perturbationCase) {
	t.Helper()
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	offload, sets := perturbationTexts(d)
	models := d.Models()
	first := make([]*perturbationCase, len(models))
	errs := make([]error, len(models))
	var wg sync.WaitGroup
	next := make(chan int)
	for w, workers := 0, perturbationWorkers(t); w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := range next {
				for _, c := range d.Chips() {
					cases, err := perturbationScenariosFor(t, d, models[i], c, offload, sets)
					if err != nil {
						errs[i] = err
						break
					}
					if len(cases) > 0 {
						first[i] = &cases[0]
						break
					}
				}
			}
		}()
	}
	for i := range models {
		next <- i
	}
	close(next)
	wg.Wait()
	var out []perturbationCase
	for i := range models {
		if errs[i] != nil {
			t.Fatal(errs[i])
		}
		if first[i] != nil {
			out = append(out, *first[i])
		}
	}
	if len(out) == 0 {
		t.Fatal("no catalog model builds a kernel")
	}
	return d, out
}

// observed is what a caller sees of a kernel built from in: every price, and the registry entries
// they came from. A build that fails is observed as its error.
func observed(in Inputs) string {
	k, err := New(in)
	if err != nil {
		return "refused: " + err.Error()
	}
	var b strings.Builder
	b.WriteString(pricesOf(k))
	for _, o := range k.Provenance() {
		fmt.Fprintf(&b, "|%s/%s %s %s %s", o.Set, o.Name, o.Method, o.Scope, o.KernelMatch)
	}
	return b.String()
}

// pricesObserved is every price of a kernel built from in, or its refusal.
func pricesObserved(in Inputs) string {
	k, err := New(in)
	if err != nil {
		return "refused: " + err.Error()
	}
	return pricesOf(k)
}

// withScenario is in with a copy of its scenario changed by edit, so cases share nothing.
func withScenario(in Inputs, edit func(*scenario.Scenario)) Inputs {
	sc := *in.Scenario
	if sc.Engine != nil {
		e := *sc.Engine
		sc.Engine = &e
	}
	edit(&sc)
	in.Scenario = &sc
	return in
}

// withLowered is in with a deep copy of its plan changed by edit.
func withLowered(in Inputs, edit func(*plan.Lowered)) Inputs {
	l := cloneLowered(*in.Lowered)
	edit(&l)
	in.Lowered = &l
	return in
}

// eachCase runs check on every case on the perturbation workers and reports the failures in the
// order of the cases.
func eachCase(t *testing.T, cases []perturbationCase, check func(c perturbationCase) []string) {
	t.Helper()
	failed := make([][]string, len(cases))
	var wg sync.WaitGroup
	next := make(chan int)
	for w, workers := 0, perturbationWorkers(t); w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := range next {
				failed[i] = check(cases[i])
			}
		}()
	}
	for i := range cases {
		next <- i
	}
	close(next)
	wg.Wait()
	for _, f := range failed {
		for _, msg := range f {
			t.Error(msg)
		}
	}
}

// firstDiff is the first price or entry on which two observations differ, for a reader.
func firstDiff(a, b string) string {
	as, bs := strings.Split(a, "|"), strings.Split(b, "|")
	for i := 0; i < len(as) && i < len(bs); i++ {
		if as[i] != bs[i] {
			return fmt.Sprintf("%q, then %q", as[i], bs[i])
		}
	}
	return fmt.Sprintf("%d and %d prices and entries", len(as), len(bs))
}

// The engine kinds a scenario may name, and names no engine module has: the plan alone is priced,
// so the kernel cannot tell them apart.
var contractEngineKinds = []string{"vllm", "sglang", "an-engine-no-module-names"}

// Tests 1, 2 and 4: changing only the engine's name or release on the scenario, or replacing the
// engine with one no module names (a stub that hands the same plan), prices the same plan the same,
// byte for byte, with the same registry entries.
func TestContract_TheEngineThatBuiltAPlanChangesNoPrice(t *testing.T) {
	if testing.Short() {
		t.Skip("prices every catalog model under each engine name")
	}
	_, cases := contractCases(t)
	eachCase(t, cases, func(c perturbationCase) []string {
		base := observed(c.in)
		var out []string
		for _, kind := range contractEngineKinds {
			for _, version := range []string{"", "0.0.0-another-release"} {
				got := observed(withScenario(c.in, func(sc *scenario.Scenario) {
					if sc.Engine == nil {
						sc.Engine = &scenario.Engine{}
					}
					sc.Engine.Kind = kind
					if version != "" {
						sc.Engine.Version = version
					}
				}))
				if got != base {
					out = append(out, fmt.Sprintf("%s: the same plan, handed over by engine %q (release %q), prices differently: %s",
						c.label, kind, version, firstDiff(base, got)))
				}
			}
		}
		return out
	})
}

// contractEngineBlocks are engine blocks in each engine's vocabulary, which the plan already
// resolved: the kernel must not read them again.
var contractEngineBlocks = []string{
	"{block_size: 64, max_num_seqs: 8, gpu_memory_utilization: 0.5, enforce_eager: true}",
	"{mem_fraction_static: 0.5, chunked_prefill_size: 1024, attention_backend: triton, disable_cuda_graph: true}",
}

// Test 1: the pool's engine block is the engine's own vocabulary, held unopened for the engine
// module; replacing it changes no price, because the cost model reads the plan the block was
// lowered to, not the block.
func TestContract_ThePoolsEngineSettingsReachThePriceOnlyThroughThePlan(t *testing.T) {
	if testing.Short() {
		t.Skip("prices every catalog model twice")
	}
	_, cases := contractCases(t)
	eachCase(t, cases, func(c perturbationCase) []string {
		base := observed(c.in)
		var out []string
		for _, text := range contractEngineBlocks {
			var n yaml.Node
			if err := yaml.Unmarshal([]byte(text), &n); err != nil {
				return []string{err.Error()}
			}
			dep := *c.in.Deployment
			dep.Pools = append([]deployment.Pool(nil), dep.Pools...)
			for i := range dep.Pools {
				dep.Pools[i].Engine = deployment.NewEngineBlock(n.Content[0])
			}
			in := c.in
			in.Deployment = &dep
			if got := observed(in); got != base {
				out = append(out, fmt.Sprintf("%s: the pool's engine block %q (an engine's own settings, not lowered again) changes a price: %s",
					c.label, text, firstDiff(base, got)))
			}
		}
		return out
	})
}

// Test 3: what the plan records for people to read (the overrides and notes of how each setting
// was resolved, in the engine's words) changes no price, and neither does the engine's report of its
// own settings for the Result. A plan differing only in such a value prices the same.
func TestContract_APlansRecordForReadersChangesNoPrice(t *testing.T) {
	if testing.Short() {
		t.Skip("prices every catalog model twice")
	}
	_, cases := contractCases(t)
	eachCase(t, cases, func(c perturbationCase) []string {
		// Prices only: the kernel hands the plan's notes on to the Result's provenance for readers,
		// so the record itself is expected there.
		base := pricesObserved(c.in)
		got := pricesObserved(withLowered(c.in, func(l *plan.Lowered) {
			l.Overrides = append(l.Overrides, plan.Override{Field: "max_num_seqs", Requested: "8", Resolved: "256", Reason: "an engine's reason"})
			l.Notes = append(l.Notes, plan.Note{Name: "attention_backend", Value: "triton", Reason: "an engine's default"})
			relabelStrings(reflect.ValueOf(&l.Overrides).Elem())
			relabelStrings(reflect.ValueOf(&l.Notes).Elem())
			relabelStrings(reflect.ValueOf(&l.Reported).Elem())
		}))
		if got != base {
			return []string{fmt.Sprintf("%s: the plan's record for readers (overrides, notes, reported settings) changes a price: %s",
				c.label, firstDiff(base, got))}
		}
		return nil
	})
}

// relabelStrings rewrites every string reachable from v, so a value that is only read by people
// reads differently.
func relabelStrings(v reflect.Value) {
	switch v.Kind() {
	case reflect.String:
		if v.CanSet() && v.String() != "" {
			v.SetString("relabelled-" + v.String())
		}
	case reflect.Struct:
		for i := 0; i < v.NumField(); i++ {
			relabelStrings(v.Field(i))
		}
	case reflect.Pointer:
		if !v.IsNil() {
			relabelStrings(v.Elem())
		}
	case reflect.Slice, reflect.Array:
		for i := 0; i < v.Len(); i++ {
			relabelStrings(v.Index(i))
		}
	}
}

// Test 3: every field of the plan may be left at its zero value, which means absent or the
// field's documented neutral value: the kernel prices the plan, or refuses it naming what the plan
// lacks. It never fails without a reason, and never panics.
func TestContract_AZeroPlanFieldIsAbsentOrNeutralNeverACrash(t *testing.T) {
	if testing.Short() {
		t.Skip("prices every catalog model once per plan field")
	}
	_, cases := contractCases(t)
	fields := reflect.TypeOf(plan.PoolPlan{}).NumField()
	eachCase(t, cases, func(c perturbationCase) []string {
		var out []string
		for f := 0; f < fields; f++ {
			name := reflect.TypeOf(plan.PoolPlan{}).Field(f).Name
			func() {
				defer func() {
					if r := recover(); r != nil {
						out = append(out, fmt.Sprintf("%s: PoolPlan.%s at its zero value panics the cost model: %v", c.label, name, r))
					}
				}()
				in := withLowered(c.in, func(l *plan.Lowered) {
					fv := reflect.ValueOf(&l.Plan).Elem().Field(f)
					fv.Set(reflect.Zero(fv.Type()))
				})
				if _, err := New(in); err != nil && strings.TrimSpace(err.Error()) == "" {
					out = append(out, fmt.Sprintf("%s: PoolPlan.%s at its zero value is refused without a reason", c.label, name))
				}
			}()
		}
		return out
	})
}
