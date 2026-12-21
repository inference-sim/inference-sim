// Original to blis-vllm.

package lowering

import (
	"slices"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/core/vllmsettings"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
)

// Add lookups to a copy of a dense graph so the hash-head counts can vary
// independently of attention heads and of the catalog's model names.
func withEngramHeads(t *testing.T, arch string, heads ...int) *model.Graph {
	t.Helper()
	base, err := data.Model(dense.model)
	if err != nil {
		t.Fatal(err)
	}
	g := *base
	g.Global.Architecture = arch
	g.Head = slices.Clone(g.Head)
	for _, n := range heads {
		g.Head = append(g.Head, model.Node{
			Op: model.OpGather, Role: "engram_lookup", Rows: 1024, RowBytes: 128,
			RowsPerToken: n, OutBytesPerToken: n * 128, Shard: model.ShardHeads,
			Residency: model.ResidencyHost, ResidencyControl: model.ResidencyEngramCPUOffload,
		})
	}
	return &g
}

// head_range requires a whole head per TP rank for every lookup, even without
// an engram_config. It permits uneven splits (vllm/models/hy_v4_flash/common/engram.py:92-102@3b3ffc97).
func TestFlashEngramNeedsOneHashHeadPerTPRank(t *testing.T) {
	for _, heads := range []int{3, 4, 5} {
		g := withEngramHeads(t, "HYV4FlashForConditionalGeneration", 16, heads)
		_, err := tryLower(t, dense, vllmsettings.Settings{}, g) // TP 4
		if heads < 4 {
			if err == nil || !strings.Contains(err.Error(), "at least one complete hash head per TP rank") {
				t.Errorf("TP 4 with %d heads: got %v, want a hash-head refusal", heads, err)
			}
		} else if err != nil {
			t.Errorf("TP 4 with %d heads: %v", heads, err)
		}
	}
}

func TestFlashEngramIsPrivateAndSplitOnlyOverTP(t *testing.T) {
	const parallel = "tp: 4, pp: 1, dp: 2, dp_local: 2"
	at := dense
	at.parallel = parallel
	for _, arch := range []string{"HYV4FlashForCausalLM", "HYV4FlashVLForConditionalGeneration", "HYV4FlashForConditionalGeneration"} {
		t.Run(arch, func(t *testing.T) {
			g := withEngramHeads(t, arch, 16)
			for _, c := range []struct {
				name   string
				config *vllmsettings.EngramConfig
				host   bool
			}{
				{"default", nil, true},
				{"explicitly private", &vllmsettings.EngramConfig{DPSharedMemory: ptr(false)}, true},
				{"HBM", &vllmsettings.EngramConfig{CPUOffload: ptr(false)}, false},
			} {
				l := lowered(t, at, vllmsettings.Settings{EngramConfig: c.config}, g)
				if got := l.Plan.Engram; got.Host != c.host || got.Shards != 4 {
					t.Errorf("%s: got %+v, want host=%v and 4 shards", c.name, got, c.host)
				}
				if c.config == nil || c.config.DPSharedMemory == nil {
					if got, ok := noted(l, "engram_dp_shared_memory"); !ok || got != "false" {
						t.Errorf("%s: sharing default = %q, want false", c.name, got)
					}
				}
			}
			s := vllmsettings.Settings{EngramConfig: &vllmsettings.EngramConfig{DPSharedMemory: ptr(true)}}
			if _, err := tryLower(t, at, s, g); err == nil || !strings.Contains(err.Error(), "Flash Engram does not support dp_shared_memory") {
				t.Errorf("shared: got %v, want the Flash Engram refusal", err)
			}
		})
	}
	// A regular Engram table still splits over local DP when sharing is off.
	at = v41
	at.parallel = parallel
	s := vllmsettings.Settings{CacheDType: "fp8", EngramConfig: &vllmsettings.EngramConfig{DPSharedMemory: ptr(false)}}
	if got := lowered(t, at, s).Plan.Engram.Shards; got != 8 {
		t.Errorf("unshared DeepSeek-V4.1 table: got %d shards, want 8", got)
	}
}
