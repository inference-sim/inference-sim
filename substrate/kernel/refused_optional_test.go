package latencykernel

import (
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/coefficient"
	"github.com/inference-sim/inference-sim/substrate/load"
)

// An optional coefficient the scenario's sets carry for the deployment, and the lookup refuses
// for the kernel implementation that runs (VAL-8), is recorded as refused, naming the set, the
// build the entry lists and the build that runs; only one the sets do not carry is recorded as
// absent.
func TestARefusedOptionalCoefficientIsRecordedAsRefusedNotAbsent(t *testing.T) {
	if testing.Short() {
		t.Skip("builds a catalog scenario")
	}
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	const name = "attention_decode_rate"
	var in Inputs
	set := ""
	for _, c := range perturbationScenarios(t, d, d.Models()[0]) {
		k, err := New(c.in)
		if err != nil {
			continue
		}
		var candidate Inputs
		candidateSet := ""
		unkeyable := false
		for _, sel := range k.selected {
			if sel.Entry.Name != name {
				continue
			}
			if !coefficient.MayStateKernelImpls(sel.Entry.Method) {
				unkeyable = true
				break
			}
			candidate, candidateSet = c.in, sel.Set
		}
		if candidateSet != "" && !unkeyable {
			in, set = candidate, candidateSet
			break
		}
	}
	if set == "" {
		t.Fatalf("no scenario of %s reads %s", d.Models()[0], name)
	}
	assumption := func(k *Kernel) string {
		for _, o := range k.Provenance() {
			if o.Name == name && o.Set == KernelAssumptionSet {
				return o.Scope
			}
		}
		return ""
	}

	// Every entry of the name keyed to build X, while the pool runs build Z for the primitive.
	implX := coefficient.KernelImpl{Library: buildX.Library, Variant: buildX.Variant, CodeHash: buildX.CodeHash}
	keyed := in
	keyed.Coefficients = withEntries(in.Coefficients, name, func(e coefficient.Entry) []coefficient.Entry {
		if !coefficient.MayStateKernelImpls(e.Method) {
			return []coefficient.Entry{e}
		}
		e.KernelImpls = []coefficient.KernelImpl{implX}
		return []coefficient.Entry{e}
	})
	keyed.Implementations = map[plan.Primitive][]plan.KernelImpl{plan.PrimAttentionDecode: {buildZ}}
	k, err := New(keyed)
	if err != nil {
		t.Fatal(err)
	}
	got := assumption(k)
	for _, want := range []string{set + "'s entry is valid for nccl/ncclAllReduce/aaaaaaaaaaaa",
		string(plan.PrimAttentionDecode) + " runs nccl/ncclAllReduce/bbbbbbbbbbbb"} {
		if !strings.Contains(got, want) {
			t.Errorf("refused %s is recorded as %q, want it to contain %q", name, got, want)
		}
	}
	if !strings.HasPrefix(got, "refused: ") {
		t.Errorf("refused %s is recorded as %q, want the value refused", name, got)
	}

	// With the entries dropped, the sets do not carry it: absent.
	dropped := in
	dropped.Coefficients = withEntries(in.Coefficients, name, func(coefficient.Entry) []coefficient.Entry { return nil })
	if k, err = New(dropped); err != nil {
		t.Fatal(err)
	}
	if got := assumption(k); !strings.HasPrefix(got, "absent: not in the scenario's coefficient sets") {
		t.Errorf("dropped %s is recorded as %q, want absent", name, got)
	}
}

// An optional engine-path coefficient the sets carry for the deployment, and the lookup refuses
// for the CodeID the engine states for its path, is recorded as refused, naming the set, the
// CodeID the entry lists and the CodeID that runs. The Rust frontend's admission rate, read
// outside optional, is recorded the same way.
func TestACodeRefusedOptionalCoefficientIsRecordedAsRefusedNotAbsent(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	const (
		name = "host_admission_per_token"
		rust = "host_admission_per_token_rust_frontend"
	)
	at := func(host string) *Kernel {
		in := planCase(t, d, "llama-3.1-70b-instruct", "h100", 1, "tp: 4, pp: 1, dp: 1",
			func(l *plan.Lowered) { l.Plan.Host.CodeID, l.Plan.Host.NativeFrontend = host, true })
		in.Coefficients = withEntries(in.Coefficients, name, func(e coefficient.Entry) []coefficient.Entry {
			if len(e.Scope.Model) > 0 {
				return []coefficient.Entry{e}
			}
			r := e
			r.Name, r.CI95 = rust, nil
			return []coefficient.Entry{e, r}
		})
		return mustKernel(t, keyedByCode(in))
	}
	set := ""
	for _, sel := range at(testHostCode).selected {
		if sel.Entry.Name == name {
			set = sel.Set
		}
	}
	if set == "" {
		t.Fatalf("no set prices %s under the CodeID its entries list", name)
	}
	k := at(otherCode)
	for _, n := range []string{name, rust} {
		got := ""
		for _, o := range k.Provenance() {
			if o.Name == n && o.Set == KernelAssumptionSet {
				got = o.Scope
			}
		}
		if !strings.HasPrefix(got, "refused: ") {
			t.Errorf("%s under a different host CodeID is recorded as %q, want the value refused", n, got)
		}
		for _, want := range []string{set + "'s entry is valid for CodeID " + testHostCode,
			"the host path runs CodeID " + otherCode} {
			if !strings.Contains(got, want) {
				t.Errorf("refused %s is recorded as %q, want it to contain %q", n, got, want)
			}
		}
	}
}

// withEntries returns copies of the sets with every entry of the name replaced by what edit
// returns for it.
func withEntries(sets []*coefficient.Set, name string, edit func(coefficient.Entry) []coefficient.Entry) []*coefficient.Set {
	out := make([]*coefficient.Set, len(sets))
	for i, s := range sets {
		c := *s
		c.Coefficients = nil
		for _, e := range s.Coefficients {
			if e.Name == name {
				c.Coefficients = append(c.Coefficients, edit(e)...)
				continue
			}
			c.Coefficients = append(c.Coefficients, e)
		}
		out[i] = &c
	}
	return out
}
