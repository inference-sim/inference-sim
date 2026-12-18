package vllmengine

import (
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
)

// registryWithoutPageCacheRate copies the on-disk substrate registry to a temporary directory,
// dropping the host_page_cache_copy_rate coefficient from cost-model-offload-tiers, and returns the
// directory, for a RootRegistry that replaces the embedded copy whole. Every other coefficient
// (the nvme rates included) is kept, so an O_DIRECT tier still prices and only the buffered regime
// is left unpriceable.
func registryWithoutPageCacheRate(t *testing.T) string {
	t.Helper()
	src, err := filepath.Abs(filepath.Join("..", "..", "..", "substrate", "registry"))
	if err != nil {
		t.Fatal(err)
	}
	dst := t.TempDir()
	target := filepath.Join("coefficients", "cost-model-offload-tiers.yaml")
	if err := filepath.WalkDir(src, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		rel, err := filepath.Rel(src, p)
		if err != nil {
			return err
		}
		out := filepath.Join(dst, rel)
		if d.IsDir() {
			return os.MkdirAll(out, 0o755)
		}
		b, err := os.ReadFile(p)
		if err != nil {
			return err
		}
		if rel == target {
			b = []byte(dropPageCacheRate(string(b)))
		}
		return os.WriteFile(out, b, 0o644)
	}); err != nil {
		t.Fatal(err)
	}
	return dst
}

// dropPageCacheRate removes the host_page_cache_copy_rate list entry (its line and the indented
// lines under it, up to the next "  - " list item or the end) from the offload-tiers set's text.
func dropPageCacheRate(s string) string {
	lines := strings.Split(s, "\n")
	out := make([]string, 0, len(lines))
	skip := false
	for _, ln := range lines {
		if strings.HasPrefix(ln, "  - host_page_cache_copy_rate:") {
			skip = true
			continue
		}
		if skip && strings.HasPrefix(ln, "  - ") {
			skip = false
		}
		if skip {
			continue
		}
		out = append(out, ln)
	}
	return strings.Join(out, "\n")
}

// tieredScenario is Muse Spark's arm D PP1 sync scenario with TieringOffloadingSpec and tier, a
// tier below the CPU tier, written to a temporary file; its roots.
func tieredScenario(t *testing.T, tier string) map[string]string {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join("testdata", "muse-h200-roce-armD-pp1-sync.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	const cpu = "    - {tier: cpu_dram, bytes: 549755813888}\n"
	s := string(raw)
	if !strings.Contains(s, cpu) || !strings.Contains(s, "  connector: OffloadingConnector\n") {
		t.Fatal("the fixture's offload block changed")
	}
	s = strings.Replace(s, cpu, cpu+tier, 1)
	s = strings.Replace(s, "  connector: OffloadingConnector\n", "  connector: OffloadingConnector\n  spec: TieringOffloadingSpec\n", 1)
	path := filepath.Join(t.TempDir(), "s.yaml")
	if err := os.WriteFile(path, []byte(s), 0o644); err != nil {
		t.Fatal(err)
	}
	r := roots(t, "muse-h200-roce-armD-pp1-sync.yaml")
	r[RootScenario] = path
	return r
}

// A deployment's tier below the CPU tier, under TieringOffloadingSpec, is the fs tier on that
// catalog device, and the engine prices its jobs on the device: a store of n bytes is the kernel's
// TierTime to nvme_gen4 for n bytes.
func TestATierBelowTheCPUTierIsAnFSTierPricedOnItsDevice(t *testing.T) {
	Register()
	spec := engine.Spec{Kind: "vllm", UpstreamVersion: "0.35.0+3b3ffc977c2a", Roots: tieredScenario(t, "    - {tier: nvme_gen4, bytes: 1099511627776}\n")}
	done, err := prepare(spec, nil)
	if err != nil {
		t.Fatal(err)
	}
	var b struct {
		O struct {
			Spec  string           `yaml:"spec"`
			Tiers []map[string]any `yaml:"secondary_tiers"`
		} `yaml:"kv_offload"`
	}
	if err := done.Config.Decode(&b); err != nil {
		t.Fatal(err)
	}
	if b.O.Spec != "TieringOffloadingSpec" || len(b.O.Tiers) != 1 || b.O.Tiers[0]["type"] != "fs" ||
		b.O.Tiers[0]["device_class"] != "nvme_gen4" {
		t.Fatalf("kv_offload spec %q, secondary_tiers %v: want one fs tier on nvme_gen4", b.O.Spec, b.O.Tiers)
	}
	p, err := pricerFor(spec, nil)
	if err != nil {
		t.Fatal(err)
	}
	k := p.(kernelPricer)
	for _, store := range []bool{true, false} {
		kind := engine.TransferLoad
		if store {
			kind = engine.TransferStore
		}
		tr := engine.Transfer{Kind: kind, Tier: "1:fs", Blocks: 4}
		tr.Move.Tier = "nvme_gen4"
		got := k.TierTransferTime(tr, 1<<24)
		want := engine.Duration(k.m.TierTransferTicksOf("nvme_gen4", store, 1<<24, 4))
		cpu := engine.Duration(k.m.TierTransferTicksOf("cpu_dram", store, 1<<24, 4))
		if got != want || got < 1 || got == cpu {
			t.Fatalf("a 16 MiB tier job (store %v) priced %d, want the kernel's nvme_gen4 price %d (cpu_dram's is %d)", store, got, want, cpu)
		}
	}
}

// A secondary tier's I/O regime is its direct_io (inference-sim#2462): absent or true is O_DIRECT,
// priced on the device's rates (TierTransferTicksOf); false is the buffered (page-cache) fallback,
// priced through TierTimeBuffered (TierTransferTicksOfBuffered), which is strictly slower because
// of the host page-cache copy in series. The pricer learns which tiers are buffered from the
// deployment (pool.bufferedTiers), not from the engine config, so direct_io changes only the
// price, not vLLM's own secondary_tiers keys.
func TestASecondaryTiersDirectIOSelectsTheKernelPricingRegime(t *testing.T) {
	Register()
	for name, c := range map[string]struct {
		tier         string
		wantBuffered bool
	}{
		"direct_io absent": {"    - {tier: nvme_gen4, bytes: 1099511627776}\n", false},
		"direct_io true":   {"    - {tier: nvme_gen4, bytes: 1099511627776, direct_io: true}\n", false},
		"direct_io false":  {"    - {tier: nvme_gen4, bytes: 1099511627776, direct_io: false}\n", true},
	} {
		t.Run(name, func(t *testing.T) {
			spec := engine.Spec{Kind: "vllm", UpstreamVersion: "0.35.0+3b3ffc977c2a", Roots: tieredScenario(t, c.tier)}
			p, err := pricerFor(spec, nil)
			if err != nil {
				t.Fatal(err)
			}
			k := p.(kernelPricer)
			if got := k.bufferedTiers["nvme_gen4"]; got != c.wantBuffered {
				t.Fatalf("bufferedTiers[nvme_gen4] = %v, want %v", got, c.wantBuffered)
			}
			for _, store := range []bool{true, false} {
				kind := engine.TransferLoad
				if store {
					kind = engine.TransferStore
				}
				tr := engine.Transfer{Kind: kind, Tier: "1:fs", Blocks: 4}
				tr.Move.Tier = "nvme_gen4"
				got := k.TierTransferTime(tr, 1<<24)
				direct := engine.Duration(k.m.TierTransferTicksOf("nvme_gen4", store, 1<<24, 4))
				buffered := engine.Duration(k.m.TierTransferTicksOfBuffered("nvme_gen4", store, 1<<24, 4))
				if buffered <= direct {
					t.Fatalf("store %v: buffered price %d not slower than O_DIRECT %d; the page-cache copy must cost", store, buffered, direct)
				}
				want := direct
				if c.wantBuffered {
					want = buffered
				}
				if got != want {
					t.Fatalf("store %v: TierTransferTime priced %d, want %d (direct %d, buffered %d)", store, got, want, direct, buffered)
				}
			}
		})
	}
}

// A buffered secondary tier (direct_io: false) whose scenario carries no host_page_cache_copy_rate
// cannot be priced in the page-cache regime, so it is refused up front rather than silently priced
// as O_DIRECT: the kernel's TierTimeBuffered returns its unknown-tier sentinel, which deviceTierOf's
// up-front probe turns into a refusal naming the coefficient (inference-sim#2462).
func TestABufferedTierWithoutThePageCacheRateIsRefused(t *testing.T) {
	Register()
	// The fixture's coefficient set carries host_page_cache_copy_rate; drop it from a copy and point
	// the run at that registry, so the buffered regime has no rate to price with.
	r := tieredScenario(t, "    - {tier: nvme_gen4, bytes: 1099511627776, direct_io: false}\n")
	r[RootRegistry] = registryWithoutPageCacheRate(t)
	_, err := prepare(engine.Spec{Kind: "vllm", UpstreamVersion: "0.35.0+3b3ffc977c2a", Roots: r}, nil)
	if err == nil || !strings.Contains(err.Error(), "host_page_cache_copy_rate") ||
		!strings.Contains(err.Error(), "direct_io: false") || !strings.Contains(err.Error(), "offload.tiers[1]") {
		t.Fatalf("err %v, want a refusal of offload.tiers[1] (direct_io: false) naming host_page_cache_copy_rate", err)
	}
	// With direct_io true the same registry prices fine: only the buffered regime needs the rate.
	rOK := tieredScenario(t, "    - {tier: nvme_gen4, bytes: 1099511627776, direct_io: true}\n")
	rOK[RootRegistry] = r[RootRegistry]
	if _, err := prepare(engine.Spec{Kind: "vllm", UpstreamVersion: "0.35.0+3b3ffc977c2a", Roots: rOK}, nil); err != nil {
		t.Fatalf("an O_DIRECT tier was refused without the page-cache rate, which only the buffered regime needs: %v", err)
	}
}

// A tier on a device the kernel has no coefficients for is refused, naming the tier, the
// coefficients and the issue.
func TestATierBelowTheCPUTierItCannotRunIsRefused(t *testing.T) {
	Register()
	for name, c := range map[string]struct{ tier, want string }{
		"unpriced device": {"    - {tier: tape_drive_x, bytes: 1099511627776}\n", "offload_tier_tape_drive_x_"},
	} {
		t.Run(name, func(t *testing.T) {
			_, err := prepare(engine.Spec{Kind: "vllm", UpstreamVersion: "0.35.0+3b3ffc977c2a", Roots: tieredScenario(t, c.tier)}, nil)
			if err == nil || !strings.Contains(err.Error(), c.want) || !strings.Contains(err.Error(), "offload.tiers[1]") ||
				!strings.Contains(err.Error(), "issues/2621") {
				t.Fatalf("err %v, want a refusal of offload.tiers[1] naming %q and issues/2621", err, c.want)
			}
		})
	}
}
