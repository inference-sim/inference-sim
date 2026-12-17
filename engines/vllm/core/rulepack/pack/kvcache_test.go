// Moved from inference-sim/blis-schemas/rules/kvcache_test.go at 70246460a379f8b1898fbf6c36a3091364118950.

package pack_test

import (
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"strconv"
	"strings"
	"testing"

	blisschemas "github.com/inference-sim/inference-sim/substrate/contracts"
	"github.com/inference-sim/inference-sim/substrate/contracts/enginefacts"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"

	"github.com/inference-sim/inference-sim/engines/vllm/core/rulepack/pack"
	"github.com/inference-sim/inference-sim/engines/vllm/core/rulepack/v0_35"
)

const kvDir = "testdata/kvgroups"

// loadLayers reads a *.layers.json file, the form golden.py reads too.
func loadLayers(t *testing.T, name string) []enginefacts.KVCacheLayer {
	t.Helper()
	b, err := os.ReadFile(filepath.Join(kvDir, name+".layers.json"))
	if err != nil {
		t.Fatal(err)
	}
	var raw []struct {
		Name                                      string
		Kind                                      string
		Bytes, TPE, Window, Entries, Block, Align int
	}
	if err := json.Unmarshal(b, &raw); err != nil {
		t.Fatal(err)
	}
	out := make([]enginefacts.KVCacheLayer, len(raw))
	for i, r := range raw {
		out[i] = enginefacts.KVCacheLayer{Name: r.Name, Cache: model.Cache{
			Name: r.Name, Kind: model.CacheKind(r.Kind), Owned: true, BytesPerEntry: r.Bytes,
			TokensPerEntry: r.TPE, Window: r.Window, Entries: r.Entries, BlockSize: r.Block,
			PageAlignment: r.Align}}
	}
	return out
}

type golden struct {
	Bytes  int     `json:"bytes"`
	Groups [][]any `json:"groups"`
}

// TestKVCacheGroupsMatchEngineGoldens compares the grouping with what vLLM's own
// _get_packed_kv_cache_groups and _get_kv_cache_bytes_per_block return for the same layers
// (testdata/kvgroups/golden.py ran them), group by group and layer by layer.
func TestKVCacheGroupsMatchEngineGoldens(t *testing.T) {
	for _, c := range []struct {
		layers string
		pack   *pack.Pack
		block  int
		align  int
		k      int // speculative K for the ring; 0: the graph's stated ring
	}{
		{"synth-nostate", v0_35.Pack(), 64, 0, 0},
		{"synth-state", v0_35.Pack(), 64, 0, 0},
		{"synth-state", v0_35.Pack(), 64, 1024, 0},
		{"deepseek-v4.1-example", v0_35.Pack(), 64, 0, 0},
		{"deepseek-v4.1-example", v0_35.Pack(), 256, 0, 0},
		{"deepseek-v4.1-example", v0_35.Pack(), 64, 0, 7},
	} {
		// The golden files are named for the pack's directory when they were recorded (v0_33), not
		// for the release it describes, so moving the pin or renaming the package does not rename them.
		name := c.layers + ".v0_33.block" + strconv.Itoa(c.block) + ".align" + strconv.Itoa(c.align)
		var k *int
		if c.k > 0 {
			name += ".k" + strconv.Itoa(c.k)
			k = &c.k
		}
		t.Run(name, func(t *testing.T) {
			b, err := os.ReadFile(filepath.Join(kvDir, name+".json"))
			if err != nil {
				t.Fatal(err)
			}
			var want golden
			if err := json.Unmarshal(b, &want); err != nil {
				t.Fatal(err)
			}
			got, err := c.pack.KVCacheGroups(enginefacts.KVCacheGroupsInput{
				Layers: loadLayers(t, c.layers), EngineBlockSize: c.block,
				CacheDType: "fp8_ds_mla", BlockStrideAlignment: c.align, NumSpecTokens: k})
			if err != nil {
				t.Fatal(err)
			}
			if !got.Packed || got.BytesPerBlock != want.Bytes || len(got.Groups) != len(want.Groups) {
				t.Fatalf("packed %v, %d B per block in %d groups; engine: %d B in %d groups",
					got.Packed, got.BytesPerBlock, len(got.Groups), want.Bytes, len(want.Groups))
			}
			for i, wg := range want.Groups {
				var names []string
				for _, n := range wg[2].([]any) {
					names = append(names, n.(string))
				}
				g := got.Groups[i]
				if g.BlockSize != int(wg[0].(float64)) || g.PageBytes != int(wg[1].(float64)) ||
					!reflect.DeepEqual(g.Layers, names) {
					t.Errorf("group %d = %+v, engine %v", i, g, wg)
				}
			}
		})
	}
}

// OwnedKVCacheLayers walks the target stack, then the speculator's, keeping owned caches.
func TestOwnedKVCacheLayersWalkTheStacks(t *testing.T) {
	g := &model.Graph{
		LayerKinds: []model.LayerKind{
			{ID: "src", Nodes: []model.Node{{Caches: []model.Cache{
				{Name: "kv", Kind: model.CacheKV, Owned: true, BytesPerEntry: 10},
				{Name: "ring", Kind: model.CacheState, Owned: true, BytesPerEntry: 4, Entries: 8}}}}},
			{ID: "reader", Nodes: []model.Node{{Caches: []model.Cache{
				{Name: "kv", Kind: model.CacheKV, Owned: false, BytesPerEntry: 10}}}}},
		},
		Stack:      model.Stack{Prologue: []string{"src"}, Pattern: []string{"reader"}, Repeat: 2},
		Speculator: &model.Speculator{Stack: model.Stack{Pattern: []string{"src"}, Repeat: 1}},
	}
	var names []string
	for _, l := range enginefacts.OwnedKVCacheLayers(g) {
		names = append(names, l.Name)
	}
	want := []string{"layers.0.kv", "layers.0.ring", "speculator.layers.0.kv", "speculator.layers.0.ring"}
	if !reflect.DeepEqual(names, want) {
		t.Errorf("OwnedKVCacheLayers = %v, want %v", names, want)
	}
}

func kv(name string, block, bytes int) enginefacts.KVCacheLayer {
	return enginefacts.KVCacheLayer{Name: name, Cache: model.Cache{Name: name, Kind: model.CacheKV,
		Owned: true, BytesPerEntry: bytes, BlockSize: block}}
}

// One uniform type is one group, and the block is every layer's page.
func TestKVCacheGroupsUniformType(t *testing.T) {
	p := v0_35.Pack()
	got, err := p.KVCacheGroups(enginefacts.KVCacheGroupsInput{
		Layers:          []enginefacts.KVCacheLayer{kv("a", 0, 100), kv("b", 0, 300)},
		EngineBlockSize: 16, BlockStrideAlignment: 1000})
	if err != nil {
		t.Fatal(err)
	}
	if got.Packed || len(got.Groups) != 1 || got.Groups[0].PageBytes != 6400 || got.BytesPerBlock != 7000 {
		t.Errorf("got %+v", got)
	}
	if got.GroupOf("b") != 0 || got.GroupOf("missing") != -1 || got.PageBytes["a"] != 1600 {
		t.Errorf("lookups wrong: %+v", got)
	}
}

// The grouping refuses what it does not model rather than return a plausible number.
func TestKVCacheGroupsRefuses(t *testing.T) {
	window := func(name string, w int) enginefacts.KVCacheLayer {
		return enginefacts.KVCacheLayer{Name: name, Cache: model.Cache{Name: name, Kind: model.CacheWindow,
			Owned: true, BytesPerEntry: 100, Window: w}}
	}
	for _, c := range []struct {
		name     string
		pack     *pack.Pack
		in       enginefacts.KVCacheGroupsInput
		errorHas string
	}{
		{"no layers", v0_35.Pack(), enginefacts.KVCacheGroupsInput{EngineBlockSize: 16}, "no owned caches"},
		{"unmodeled release", &pack.Pack{Version: "9.9.9"},
			enginefacts.KVCacheGroupsInput{Layers: []enginefacts.KVCacheLayer{kv("a", 0, 1)}, EngineBlockSize: 16}, "not transcribed"},
		{"no block size", v0_35.Pack(),
			enginefacts.KVCacheGroupsInput{Layers: []enginefacts.KVCacheLayer{kv("a", 0, 1)}}, "no block size"},
		{"duplicate layer", v0_35.Pack(),
			enginefacts.KVCacheGroupsInput{Layers: []enginefacts.KVCacheLayer{kv("a", 0, 1), kv("a", 0, 1)}, EngineBlockSize: 16}, "stated twice"},
		{"several types, one page", v0_35.Pack(),
			enginefacts.KVCacheGroupsInput{Layers: []enginefacts.KVCacheLayer{kv("a", 0, 100), window("w", 128)}, EngineBlockSize: 16},
			"_get_kv_cache_groups_uniform_page_size"},
		{"page of zero bytes", v0_35.Pack(),
			enginefacts.KVCacheGroupsInput{Layers: []enginefacts.KVCacheLayer{{Name: "z", Cache: model.Cache{Kind: model.CacheKV,
				Owned: true, BytesPerEntry: 100, TokensPerEntry: 32}}}, EngineBlockSize: 16}, "page of 0 bytes"},
	} {
		t.Run(c.name, func(t *testing.T) {
			_, err := c.pack.KVCacheGroups(c.in)
			if err == nil || !strings.Contains(err.Error(), c.errorHas) {
				t.Fatalf("want an error containing %q, got %v", c.errorHas, err)
			}
		})
	}
}

// Packing mixed pages costs bytes that per-layer pages miss: the shared block is the
// widest group, so a group narrower than it pays padding in every block.
func TestKVCacheGroupsPaddingIsCharged(t *testing.T) {
	got, err := v0_35.Pack().KVCacheGroups(enginefacts.KVCacheGroupsInput{
		Layers: loadLayers(t, "deepseek-v4.1-example"), EngineBlockSize: 64, CacheDType: "fp8_ds_mla"})
	if err != nil {
		t.Fatal(err)
	}
	narrow := 0
	for _, g := range got.Groups {
		if g.PageBytes < got.BytesPerBlock {
			narrow++
		}
	}
	if narrow == 0 {
		t.Errorf("every group fills the %d B block; the example mixes page sizes", got.BytesPerBlock)
	}
}

// The committed layers file is the example graph's own walk, so its goldens describe that
// graph. testdata/kvgroups/deepseek-v4.1-example.graph.yaml is blis-schemas'
// docs/examples/model-graph-deepseek-v4.1.yaml at 2c38342, copied with the goldens.
func TestExampleLayersAreTheGraphs(t *testing.T) {
	g, err := blisschemas.LoadModelGraph(filepath.Join(kvDir, "deepseek-v4.1-example.graph.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	got := enginefacts.OwnedKVCacheLayers(g)
	want := loadLayers(t, "deepseek-v4.1-example")
	if len(got) != len(want) {
		t.Fatalf("the graph has %d owned caches, the layers file %d", len(got), len(want))
	}
	for i := range got {
		gc, wc := got[i].Cache, want[i].Cache
		// The page of an owned cache is the release's (CachePagingRules), which the graph does not state.
		// The example states a block size for its window ring alone, and the alignment of every record.
		if b, a, ok := v0_35.Pack().Paging(enginefacts.ArchDeepseekV41, 9, gc.Name); ok {
			if wc.BlockSize != 0 {
				gc.BlockSize = b
			}
			gc.PageAlignment = a
		}
		if got[i].Name != want[i].Name || gc.Kind != wc.Kind || gc.BytesPerEntry != wc.BytesPerEntry ||
			gc.EntryTokens() != wc.EntryTokens() || gc.Window != wc.Window || gc.Entries != wc.Entries ||
			gc.BlockSize != wc.BlockSize || gc.PageAlignment != wc.PageAlignment {
			t.Errorf("layer %d: graph %+v, file %+v", i, got[i], want[i])
		}
	}
}

// The ring holds the drafts, the bonus token and the previous row, rounded up to a power
// of two of at least 8 (deepseek_v41/compressor.py:252-254@3b3ffc97).
func TestCompressorRingRows(t *testing.T) {
	for k, want := range map[int]int{0: 8, 1: 8, 5: 8, 6: 8, 7: 16, 14: 16, 15: 32} {
		if got := pack.CompressorRingRows(k); got != want {
			t.Errorf("CompressorRingRows(%d) = %d, want %d", k, got, want)
		}
	}
}

// A state cache is never padded by the engine, so a stated alignment on one is refused,
// and its ring is sized from the deployment's K when one is given.
func TestKVCacheGroupsStateCache(t *testing.T) {
	ring := func(align int) enginefacts.KVCacheLayer {
		return enginefacts.KVCacheLayer{Name: "ring", Cache: model.Cache{Name: "ring", Kind: model.CacheState,
			Owned: true, BytesPerEntry: 4096, Entries: 8, PageAlignment: align}}
	}
	in := enginefacts.KVCacheGroupsInput{Layers: []enginefacts.KVCacheLayer{kv("a", 0, 100), ring(576)}, EngineBlockSize: 16}
	if _, err := v0_35.Pack().KVCacheGroups(in); err == nil || !strings.Contains(err.Error(), "never pads") {
		t.Errorf("an aligned state cache was accepted: %v", err)
	}
	k := 7
	in = enginefacts.KVCacheGroupsInput{Layers: []enginefacts.KVCacheLayer{kv("a", 0, 100), ring(0)}, EngineBlockSize: 16, NumSpecTokens: &k}
	got, err := v0_35.Pack().KVCacheGroups(in)
	if err != nil {
		t.Fatal(err)
	}
	if got.PageBytes["ring"] != 16*4096 {
		t.Errorf("ring page at K=7 = %d, want %d", got.PageBytes["ring"], 16*4096)
	}
}
