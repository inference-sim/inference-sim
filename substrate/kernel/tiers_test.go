package latencykernel

import (
	"math"
	"strings"
	"testing"
	"time"

	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/coefficient"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
	"github.com/inference-sim/inference-sim/substrate/contracts/vocab"
	"github.com/inference-sim/inference-sim/substrate/kernel/internal/resolve"
	"github.com/inference-sim/inference-sim/substrate/load"
)

// tierBefore is what the catalog's devices/storage.yaml stated for each tier before the terms
// moved to the registry (SUB-18): read MB/s, write MB/s, base latency us. The registry entries
// must carry exactly these on every CUDA chip, so no offload price moves; a deliberate change to one
// edits this table and says why.
var tierBefore = map[string][3]float64{
	"nvme_gen4":          {7000, 5000, 80},
	"nvme_gen3":          {3500, 3000, 100},
	"sata_ssd":           {550, 500, 150},
	"cpu_dram":           {27058, 46089, 19.3},
	"s3":                 {1000, 1000, 30000},
	"nvme_gen4_raid0_8x": {50000, 30000, 100},
	"nvme_gen4_local":    {6900, 4100, 100},
}

// tierCases builds a small model on every CUDA chip with the deployment offloading to every
// tier, so each kernel reads (and reports) the tier entries.
func tierCases(t *testing.T, d *load.Data, offload bool) []perturbationCase {
	t.Helper()
	cases := perturbationScenarios(t, d, "llama-3.1-8b-instruct")
	if n := len(offloadFixtureChips(t, d)); len(cases) < n {
		t.Fatalf("%d offload cases for %d CUDA chips", len(cases), n)
	}
	seen := map[string]bool{}
	var out []perturbationCase
	for _, c := range cases {
		chip := c.in.Chip.Name
		if seen[chip] {
			continue
		}
		seen[chip] = true
		if !offload {
			dep := *c.in.Deployment
			dep.Offload = nil
			c.in.Deployment = &dep
		}
		out = append(out, c)
	}
	return out
}

// hostCap is the chip's registry host_link_bandwidth, bytes per microsecond, from the sets the
// case lists.
func hostCap(t *testing.T, c perturbationCase) float64 {
	t.Helper()
	for _, s := range c.in.Coefficients {
		for _, e := range s.Coefficients {
			if e.Name == "host_link_bandwidth" && e.Scope.Admits(coefficient.Point{Hardware: c.in.Chip.Name}) {
				return e.Value
			}
		}
	}
	t.Fatalf("no host_link_bandwidth for %s", c.in.Chip.Name)
	return 0
}

// SUB-18: a tier's terms are the registry's, and TierTime prices a transfer from them as it
// priced it from the catalog's figures: max(floor, bytes / rate) per direction, the rate capped
// at the chip's host link and divided by the queue depth. Every tier on every CUDA chip is priced at
// the figures the catalog held (tierBefore), so no offload price moved when they moved.
func TestTierTimeReadsTheRegistryAndPricesAsTheCatalogDid(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	checked := 0
	for _, c := range tierCases(t, d, true) {
		k, err := New(c.in)
		if err != nil {
			t.Fatalf("%s: %v", c.label, err)
		}
		cap := hostCap(t, c)
		for tier, f := range tierBefore {
			for _, dir := range []kernel.Direction{kernel.DirectionFromTier, kernel.DirectionToTier} {
				rate := f[0]
				if dir == kernel.DirectionToTier {
					rate = f[1]
				}
				for _, bytes := range []int64{0, 4096, 1 << 20, 1 << 30} {
					for _, qd := range []int{0, 1, 3} {
						r := math.Min(rate, cap) * 1e6
						if qd > 1 {
							r /= float64(qd)
						}
						want := seconds(math.Max(f[2]*1e-6, float64(bytes)/r))
						if bytes <= 0 {
							want = seconds(f[2] * 1e-6)
						}
						if got := k.TierTime(tier, dir, bytes, qd); got != want {
							t.Errorf("%s %s %s %d bytes qd %d: %v, want %v", c.in.Chip.Name, tier, dir, bytes, qd, got, want)
						}
						checked++
					}
				}
			}
		}
	}
	if checked < 9*6*2*4*3 {
		t.Errorf("%d prices checked; every tier, direction, size and depth on every chip is expected", checked)
	}
}

// A tier the registry has no terms for is not a free transfer, and a deployment that offloads to
// it is refused with the entries and the sets named. Removing the terms is what the test does;
// the same kernel with them prices the tier.
func TestATierWithNoTermsIsRefusedWhereTheDeploymentUsesIt(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	c := tierCases(t, d, true)[0]
	without := func(drop string) []*coefficient.Set {
		var sets []*coefficient.Set
		for _, s := range c.in.Coefficients {
			cp := *s
			cp.Coefficients = nil
			for _, e := range s.Coefficients {
				if e.Name != drop {
					cp.Coefficients = append(cp.Coefficients, e)
				}
			}
			sets = append(sets, &cp)
		}
		return sets
	}
	name := coefficient.OffloadTierWriteRate("s3")
	in := c.in
	in.Coefficients = without(name)
	if _, err := New(in); err == nil {
		t.Fatal("a deployment offloading to a tier with no write rate was built")
	} else if !strings.Contains(err.Error(), name) || !strings.Contains(err.Error(), "s3") {
		t.Errorf("the refusal does not name the tier and the entry: %v", err)
	}
	// Not named by the deployment: the kernel builds, and the tier is unknown to TierTime.
	dep := *c.in.Deployment
	dep.Offload = &deployment.Offload{Tiers: []deployment.Tier{{Device: "cpu_dram", Bytes: 1 << 30}}}
	in.Deployment = &dep
	k, err := New(in)
	if err != nil {
		t.Fatalf("a tier the deployment does not use was refused: %v", err)
	}
	if got := k.TierTime("s3", kernel.DirectionToTier, 4096, 1); got != time.Duration(math.MaxInt64) {
		t.Errorf("a tier with no terms priced at %v; an unpriced tier is not a free transfer", got)
	}
	if got := k.TierTime("cpu_dram", kernel.DirectionToTier, 4096, 1); got <= 0 || got == time.Duration(math.MaxInt64) {
		t.Errorf("the tier that kept its terms priced at %v", got)
	}
}

// A pool's own offload decides which tiers its kernel must price: a tier with no terms is refused
// where the pool states it, and not where the pool states no offload, even when the deployment's
// default names the tier.
func TestAPoolsOwnOffloadDecidesWhichTiersItsKernelPrices(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	c := tierCases(t, d, true)[0]
	in := c.in
	var sets []*coefficient.Set
	drop := coefficient.OffloadTierWriteRate("s3")
	for _, s := range c.in.Coefficients {
		cp := *s
		cp.Coefficients = nil
		for _, e := range s.Coefficients {
			if e.Name != drop {
				cp.Coefficients = append(cp.Coefficients, e)
			}
		}
		sets = append(sets, &cp)
	}
	in.Coefficients = sets
	s3 := &deployment.Offload{Tiers: []deployment.Tier{{Device: "s3", Bytes: 1 << 30}}}

	own := *c.in.Deployment
	own.Offload = nil
	own.Pools = append([]deployment.Pool(nil), own.Pools...)
	own.Pools[in.PoolIndex].Offload = s3
	in.Deployment = &own
	if _, err := New(in); err == nil || !strings.Contains(err.Error(), "s3") {
		t.Errorf("a pool offloading to a tier with no write rate was built: %v", err)
	}

	optOut := own
	optOut.Offload = s3
	optOut.Pools = append([]deployment.Pool(nil), own.Pools...)
	optOut.Pools[in.PoolIndex].Offload = &deployment.Offload{Tiers: []deployment.Tier{}}
	in.Deployment = &optOut
	if _, err := New(in); err != nil {
		t.Errorf("a pool that states no offload was refused for the deployment default's tier: %v", err)
	}
}

// The value TierTime prices is the registry's: scaling the entry scales the price. This fails
// if the kernel kept reading the catalog's figure, which no longer exists, or a constant.
func TestTierTimeFollowsTheRegistryEntry(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	c := tierCases(t, d, true)[0]
	base, err := New(c.in)
	if err != nil {
		t.Fatal(err)
	}
	in := c.in
	in.Coefficients = perturbed(c.in.Coefficients, coefficient.OffloadTierReadRate("sata_ssd"))
	scaled, err := New(in)
	if err != nil {
		t.Fatal(err)
	}
	const big = 1 << 30
	a := base.TierTime("sata_ssd", kernel.DirectionFromTier, big, 1)
	b := scaled.TierTime("sata_ssd", kernel.DirectionFromTier, big, 1)
	if r := float64(b) / float64(a); math.Abs(r-1/0.8) > 1e-6 {
		t.Errorf("a read rate scaled by 0.8 changed the price by %v, want %v", r, 1/0.8)
	}
	if base.TierTime("sata_ssd", kernel.DirectionToTier, big, 1) != scaled.TierTime("sata_ssd", kernel.DirectionToTier, big, 1) {
		t.Error("the read rate moved the write price")
	}
}

// pageCacheCopyRate is the chip's registry host_page_cache_copy_rate, bytes per microsecond.
func pageCacheCopyRate(t *testing.T, c perturbationCase) float64 {
	t.Helper()
	for _, s := range c.in.Coefficients {
		for _, e := range s.Coefficients {
			if e.Name == coefficient.HostPageCacheCopyRate && e.Scope.Admits(coefficient.Point{Hardware: c.in.Chip.Name}) {
				return e.Value
			}
		}
	}
	t.Fatalf("no host_page_cache_copy_rate for %s", c.in.Chip.Name)
	return 0
}

// dropCoefficient returns the sets with every entry named dropped removed.
func dropCoefficient(sets []*coefficient.Set, drop string) []*coefficient.Set {
	var out []*coefficient.Set
	for _, s := range sets {
		cp := *s
		cp.Coefficients = nil
		for _, e := range s.Coefficients {
			if e.Name != drop {
				cp.Coefficients = append(cp.Coefficients, e)
			}
		}
		out = append(out, &cp)
	}
	return out
}

// TierTimeBuffered prices a tier that fell back to buffered (page-cache) I/O where O_DIRECT is
// unsupported (#2462): the device transfer composed IN SERIES with a single host page-cache copy
// (copy_to_user / copy_from_user, host_page_cache_copy_rate). It is TierTime's formula with the
// device rate replaced by the harmonic series of itself and the copy rate, so it is never faster
// than O_DIRECT and is strictly slower whenever the rate, not the floor, binds.
func TestTierTimeBufferedPricesTheDeviceInSeriesWithThePageCacheCopy(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	checked := 0
	for _, c := range tierCases(t, d, true) {
		k, err := New(c.in)
		if err != nil {
			t.Fatalf("%s: %v", c.label, err)
		}
		cap := hostCap(t, c)
		pc := pageCacheCopyRate(t, c) * 1e6
		for _, tier := range []string{"nvme_gen4", "sata_ssd", "s3"} {
			f := tierBefore[tier]
			for _, dir := range []kernel.Direction{kernel.DirectionFromTier, kernel.DirectionToTier} {
				rate := f[0]
				if dir == kernel.DirectionToTier {
					rate = f[1]
				}
				for _, bytes := range []int64{0, 4096, 1 << 20, 1 << 30} {
					for _, qd := range []int{1, 3} {
						r := math.Min(rate, cap) * 1e6
						r = 1 / (1/r + 1/pc) // the page-cache copy, in series with the device
						if qd > 1 {
							r /= float64(qd)
						}
						want := seconds(math.Max(f[2]*1e-6, float64(bytes)/r))
						if bytes <= 0 {
							want = seconds(f[2] * 1e-6)
						}
						got := k.TierTimeBuffered(tier, dir, bytes, qd)
						if got != want {
							t.Errorf("%s %s %s %d bytes qd %d: buffered %v, want %v", c.in.Chip.Name, tier, dir, bytes, qd, got, want)
						}
						// Never cheaper than O_DIRECT, and strictly slower where the rate binds (1 GiB).
						direct := k.TierTime(tier, dir, bytes, qd)
						if got < direct {
							t.Errorf("%s %s %s %d bytes qd %d: buffered %v cheaper than O_DIRECT %v", c.in.Chip.Name, tier, dir, bytes, qd, got, direct)
						}
						if bytes == 1<<30 && got <= direct {
							t.Errorf("%s %s %s %d bytes qd %d: buffered %v not slower than O_DIRECT %v, but the extra copy must cost", c.in.Chip.Name, tier, dir, bytes, qd, got, direct)
						}
						checked++
					}
				}
			}
		}
	}
	if checked == 0 {
		t.Fatal("no buffered prices checked")
	}
}

// An unknown tier, and a tier whose scenario carries no host_page_cache_copy_rate, are both
// unpriceable buffered: TierTimeBuffered returns the unknown-tier sentinel rather than silently
// pricing the transfer as O_DIRECT. The same tier still prices O_DIRECT without the copy rate.
func TestTierTimeBufferedRefusesWithoutThePageCacheRate(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	c := tierCases(t, d, true)[0]
	k, err := New(c.in)
	if err != nil {
		t.Fatal(err)
	}
	if got := k.TierTimeBuffered("no-such-tier", kernel.DirectionFromTier, 4096, 1); got != time.Duration(math.MaxInt64) {
		t.Errorf("an unknown tier priced buffered at %v; it is not a free transfer", got)
	}
	in := c.in
	in.Coefficients = dropCoefficient(c.in.Coefficients, coefficient.HostPageCacheCopyRate)
	k2, err := New(in)
	if err != nil {
		t.Fatalf("dropping the page-cache copy rate broke the build: %v", err)
	}
	if got := k2.TierTime("nvme_gen4", kernel.DirectionFromTier, 1<<20, 1); got <= 0 || got == time.Duration(math.MaxInt64) {
		t.Errorf("O_DIRECT pricing must not need the page-cache rate; got %v", got)
	}
	if got := k2.TierTimeBuffered("nvme_gen4", kernel.DirectionFromTier, 1<<20, 1); got != time.Duration(math.MaxInt64) {
		t.Errorf("buffered priced at %v with no page-cache rate; it must refuse rather than price as O_DIRECT", got)
	}
}

// A kernel reports the tier entries its deployment offloads to, and no others: a scenario that
// offloads nowhere lists none of them in Provenance, so they do not dilute its evidence summary,
// and no tier entry enters the trust of a step price, which no tier term prices.
func TestOnlyTheTiersADeploymentUsesAreReported(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	count := func(k *Kernel) (origins, selected int) {
		for _, o := range k.Provenance() {
			if strings.HasPrefix(o.Name, coefficient.OffloadTierPrefix) {
				origins++
			}
		}
		for _, r := range k.selected {
			if strings.HasPrefix(r.Entry.Name, coefficient.OffloadTierPrefix) {
				selected++
			}
		}
		return
	}
	for _, c := range tierCases(t, d, false) {
		k, err := New(c.in)
		if err != nil {
			t.Fatal(err)
		}
		if o, s := count(k); o != 0 || s != 0 {
			t.Errorf("%s: a deployment that offloads nowhere reports %d tier origins and %d selected", c.in.Chip.Name, o, s)
		}
	}
	for _, c := range tierCases(t, d, true) {
		k, err := New(c.in)
		if err != nil {
			t.Fatal(err)
		}
		want := len(tierBefore) * len([3]float64{}) // one origin per term of every catalog tier
		if o, s := count(k); o != want || s != want {
			t.Errorf("%s: %d tiers named, %d tier origins and %d selected, want %d of each", c.in.Chip.Name, len(tierBefore), o, s, want)
		}
		step := k.StepTime(kernel.Batch{DecodeThreshold: 1, Reqs: []kernel.ReqShape{{Scheduled: 1, Computed: 100, PromptLen: 101}}})
		if strings.HasPrefix(step.Trust.Entry, coefficient.OffloadTierPrefix) {
			t.Errorf("%s: a step price's trust is set by a tier entry %s", c.in.Chip.Name, step.Trust.Entry)
		}
	}
}

// VAL-2 for the tiers: every catalog tier has all three terms on every catalog chip, in the
// offload-tiers set, as a method that ranks and a unit the formula needs. A chip added to the
// catalog, or a tier, fails here until the writer (registry/scripts/emit_offload_tiers.py) has
// run for it.
func TestEveryTierHasItsTermsOnEveryChip(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	set, err := d.CoefficientSet("cost-model-offload-tiers")
	if err != nil {
		t.Fatal(err)
	}
	devices := d.StorageDevices()
	if len(devices) != len(tierBefore) {
		t.Fatalf("the catalog has %d tiers; this test's table has %d", len(devices), len(tierBefore))
	}
	for _, chip := range d.Chips() {
		spec, err := d.Chip(chip)
		if err != nil {
			t.Fatal(err)
		}
		for _, dev := range devices {
			for i, name := range []string{coefficient.OffloadTierReadRate(dev.Name),
				coefficient.OffloadTierWriteRate(dev.Name), coefficient.OffloadTierBaseLatency(dev.Name)} {
				var hits []coefficient.Entry
				for _, e := range set.Coefficients {
					if e.Name == name && e.Scope.Admits(coefficient.Point{Hardware: chip}) {
						hits = append(hits, e)
					}
				}
				if spec.EffectivePlatform() != "cuda" {
					if len(hits) != 0 {
						t.Errorf("%s on %s: offload is unsupported, but %d entries admit it", name, chip, len(hits))
					}
					continue
				}
				if len(hits) != 1 {
					t.Errorf("%s on %s: %d entries admit it, want exactly one", name, chip, len(hits))
					continue
				}
				e := hits[0]
				if want := tierBefore[dev.Name][i]; e.Value != want {
					t.Errorf("%s on %s is %v; the catalog held %v", name, chip, e.Value, want)
				}
				if _, ranked := e.Method.Rank(); !ranked {
					t.Errorf("%s on %s has method %q, which ranks nowhere", name, chip, e.Method)
				}
				// A fitted or assumed value says so, and a tier's figures are neither datasheet
				// facts nor measured on the engine they price (SUB-18, D5).
				if e.Method == vocab.MethodMeasured || e.Method == vocab.MethodVendorSpec {
					t.Errorf("%s on %s is %s; no tier figure is measured on the path priced or a datasheet's", name, chip, e.Method)
				}
			}
		}
	}
}

// A tier's terms price a transfer, not a step, so they are not among the entries a step price's
// trust is the least of (VAL-3). An assumed tier rate beside measured step terms leaves the step
// price measured; with the tier term counted, a step would read as assumed because a drive was.
func TestATierTermDoesNotSetAStepsTrust(t *testing.T) {
	terms := buildTrust([]resolve.Resolved{
		res("gemm_eps_max_bf16", vocab.MethodMeasured, 0.9, nil),
		res(coefficient.OffloadTierReadRate("s3"), vocab.MethodAssumed, 1000, nil),
		res(coefficient.OffloadTierBaseLatency("cpu_dram"), vocab.MethodAssumed, 19.3, nil),
	})
	got := trustOf(terms, map[string]float64{"tokens": 1, "requests": 1, "context_tokens": 1})
	if got.Rank != 1 || got.Entry != "gemm_eps_max_bf16" {
		t.Errorf("a step's trust is %+v; the tier terms are assumed and must not set it", got)
	}
}
