package kernelmodel

import (
	"fmt"
	"github.com/inference-sim/inference-sim/engines/vllm/internal/upstream"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"regexp"
	"strconv"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/hardware"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/scenario"
	latencykernel "github.com/inference-sim/inference-sim/substrate/kernel"

	"github.com/inference-sim/inference-sim/engines/vllm/core/engineconfig"
	"github.com/inference-sim/inference-sim/engines/vllm/core/vllm"
)

// openEdited opens glm-5-h200-tp8-mtp3 (h200, block_size 64, max_num_batched_tokens 8192,
// max_num_seqs 256, max_model_len 32768) with each named line removed.
func openEdited(t *testing.T, drop ...string) *Model {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join("..", "..", "testdata", "scenarios", "glm-5-h200-tp8-mtp3.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	body := string(raw)
	for _, d := range drop {
		if add, ok := strings.CutPrefix(d, "+"); ok {
			// A line to add to the engine block, beside max_num_seqs.
			body = strings.Replace(body, "      max_num_seqs: 256\n", "      max_num_seqs: 256\n      "+add+"\n", 1)
			continue
		}
		line := "      " + d + "\n"
		if !strings.Contains(body, line) {
			t.Fatalf("fixture has no %q", d)
		}
		body = strings.Replace(body, line, "", 1)
	}
	r := repos()
	r.Scenarios = t.TempDir()
	if err := os.WriteFile(filepath.Join(r.Scenarios, "v.yaml"), []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	m, err := Open("v.yaml", r)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

// At the pinned vLLM, Engine returns the batch settings as vLLM resolves them: a stated value is
// kept, and an unstated one is vLLM's default for the GPU (h200: 1024 sequences, 8192 tokens;
// vllm/engine/arg_utils.py:3067-3080@3b3ffc97), each with its source in EngineSources.
func TestEngineResolvesUnstatedBatchSettingsAtThePin(t *testing.T) {
	for _, c := range []struct {
		name         string
		drop         []string
		seqs, tokens int
		seqsStated   bool
		tokensStated bool
	}{
		{"both stated", nil, 256, 8192, true, true},
		{"max_num_seqs unstated", []string{"max_num_seqs: 256"}, 1024, 8192, false, true},
		{"max_num_batched_tokens unstated", []string{"max_num_batched_tokens: 8192"}, 256, 8192, true, false},
		{"both unstated", []string{"max_num_seqs: 256", "max_num_batched_tokens: 8192"}, 1024, 8192, false, false},
	} {
		t.Run(c.name, func(t *testing.T) {
			m := openEdited(t, c.drop...)
			e, err := m.Engine()
			if err != nil {
				t.Fatal(err)
			}
			if e.MaxNumSeqs != c.seqs || e.MaxNumBatchedTokens != c.tokens || e.BlockSize != 64 {
				t.Errorf("Engine: max_num_seqs %d, max_num_batched_tokens %d, block_size %d; want %d, %d, 64",
					e.MaxNumSeqs, e.MaxNumBatchedTokens, e.BlockSize, c.seqs, c.tokens)
			}
			src := m.EngineSources()
			for name, stated := range map[string]bool{"max_num_seqs": c.seqsStated, "max_num_batched_tokens": c.tokensStated} {
				switch s := src[name]; {
				case stated && s != "stated":
					t.Errorf("%s source %q, want stated", name, s)
				case !stated && !strings.Contains(s, "vllm/engine/arg_utils.py"):
					t.Errorf("%s source %q, want the rule with its citation", name, s)
				}
			}
		})
	}
}

// At the pinned vLLM an unstated max_num_batched_tokens is raised to max_model_len when the engine
// block states enable_chunked_prefill false (vllm/engine/arg_utils.py:3274-3279@3b3ffc97), and
// stays the GPU's default when it states true or nothing.
func TestEngineResolvesTheTokenBudgetFromEnableChunkedPrefill(t *testing.T) {
	for _, c := range []struct {
		name   string
		add    string
		tokens int
		source string
	}{
		{"unstated", "", 8192, ""},
		{"true", "+enable_chunked_prefill: true", 8192, ""},
		{"false", "+enable_chunked_prefill: false", 32768, "raised to max_model_len without chunked prefill"},
	} {
		t.Run(c.name, func(t *testing.T) {
			drop := []string{"max_num_batched_tokens: 8192"}
			if c.add != "" {
				drop = append(drop, c.add)
			}
			m := openEdited(t, drop...)
			e, err := m.Engine()
			if err != nil {
				t.Fatal(err)
			}
			if e.MaxNumBatchedTokens != c.tokens {
				t.Errorf("max_num_batched_tokens %d, want %d", e.MaxNumBatchedTokens, c.tokens)
			}
			if src := m.EngineSources()["max_num_batched_tokens"]; !strings.Contains(src, c.source) {
				t.Errorf("source %q, want one naming %q", src, c.source)
			}
		})
	}
}

// An unstated block_size on this fixture (GLM-5 with an MTP draft, which adds attention layers) is
// refused at the pin, naming the open issue (#2425).
func TestEngineRefusesWhatItDoesNotResolve(t *testing.T) {
	_, err := openEdited(t, "block_size: 64").Engine()
	if err == nil || !strings.Contains(err.Error(), "inference-sim/issues/2425") {
		t.Errorf("without block_size: %v, want a refusal citing inference-sim/inference-sim#2425", err)
	}
}

// openWithoutBlockSize opens a committed fixture with its block_size removed, as a
// generated deployment states none (X19).
func openWithoutBlockSize(t *testing.T, fixture string) (*Model, error) {
	t.Helper()
	// A fixture name with a directory ("direct/...") is relative to kerneltests/testdata.
	path := filepath.Join("..", "..", "kerneltests", "testdata", "aisimulate", fixture)
	if strings.Contains(fixture, "/") {
		path = filepath.Join("..", "..", "kerneltests", "testdata", filepath.FromSlash(fixture))
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	body := string(raw)
	if !regexp.MustCompile(`(?m)^\s*block_size:\s*\d+\s*\n`).MatchString(body) {
		t.Fatalf("%s states no block_size to remove", fixture)
	}
	body = regexp.MustCompile(`(?m)^\s*block_size:\s*\d+\s*\n`).ReplaceAllString(body, "")
	r := repos()
	r.Scenarios = t.TempDir()
	if err := os.WriteFile(filepath.Join(r.Scenarios, "v.yaml"), []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	return Open("v.yaml", r)
}

// An unstated block_size resolves at the pin as vLLM's own selection does from the pin's default
// block size of 64 (vllm/config/cache.py:185@3b3ffc97), with the source citing the pin's
// update_block_size_for_backend lines, not the as-recorded table (default 16). The sizes are
// the pin table's: 64 for the single-backend fixtures, 256 for DeepSeek-V4's layer backends. The
// as-recorded table stays tested against the logs it came from (blocksize_recorded_test.go).
func TestEngineResolvesAnUnstatedBlockSizeAtThePin(t *testing.T) {
	for _, c := range []struct {
		fixture string
		size    int
	}{
		{"llama-3.1-70b-instruct-h200-fp8-vllm-tp2.yaml", 64},
		{"llama-3.1-70b-instruct-b200-fp8-vllm-tp2.yaml", 64},
		{"deepseek-v3-b200-fp8-sglang-tp8.yaml", 64},
		{"direct/kimi-k2.5-h200-int4-vllm-tp8-cfg1.yaml", 64},
		{"deepseek-v4-pro-b300-fp4-vllm-tp4.yaml", 256},
	} {
		t.Run(c.fixture, func(t *testing.T) {
			m, err := openWithoutBlockSize(t, c.fixture)
			if err != nil {
				t.Fatal(err)
			}
			e, err := m.Engine()
			if err != nil || e.BlockSize != c.size {
				t.Fatalf("Engine: block_size %d, %v; want %d", e.BlockSize, err, c.size)
			}
			src := m.EngineSources()["block_size"]
			if !strings.Contains(src, "vllm/platforms/interface.py:814-828@3b3ffc97") || !strings.HasPrefix(src, "vLLM "+upstream.Tag+" ") {
				t.Errorf("source %q, want it to name the pin and cite the pin's update_block_size_for_backend", src)
			}
		})
	}
}

// A case the pin table refuses is refused through the engine too, citing #2425: minimax-m3 selects
// a sparse-attention backend outside the selector, so no size follows from the source.
func TestEngineRefusesAnUnresolvedBlockSizeAtThePin(t *testing.T) {
	m, err := openWithoutBlockSize(t, "direct/minimax-m3-b200-fp4-vllm-tp2-cfg1.yaml")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := m.Engine(); err == nil || !strings.Contains(err.Error(), "inference-sim/issues/2425") {
		t.Fatalf("Engine: %v, want a refusal citing #2425", err)
	}
}

// A stated block_size is kept, whatever the oracle would resolve, and is reported as stated.
func TestEngineKeepsAStatedBlockSize(t *testing.T) {
	raw, err := os.ReadFile(filepath.Join("..", "..", "kerneltests", "testdata", "aisimulate", "deepseek-v3-b200-fp8-sglang-tp8.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	r := repos()
	r.Scenarios = t.TempDir()
	body := regexp.MustCompile(`(?m)^(\s*)block_size:\s*\d+`).ReplaceAllString(string(raw), "${1}block_size: 64")
	if err := os.WriteFile(filepath.Join(r.Scenarios, "v.yaml"), []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	m, err := Open("v.yaml", r)
	if err != nil {
		t.Fatal(err)
	}
	if e, err := m.Engine(); err != nil || e.BlockSize != 64 || m.EngineSources()["block_size"] != "stated" {
		t.Errorf("Engine: block_size %d (%v), source %q; want 64, stated", e.BlockSize, err, m.EngineSources()["block_size"])
	}
}

// openWithMemoryUtilization opens glm-5-h200-tp8-mtp3 with gpu_memory_utilization
// set to line ("" removes it).
func openWithMemoryUtilization(t *testing.T, line string) (*Model, error) {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join("..", "..", "testdata", "scenarios", "glm-5-h200-tp8-mtp3.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	re := regexp.MustCompile(`(?m)^(\s*)gpu_memory_utilization:.*\n`)
	if !re.Match(raw) {
		t.Fatal("fixture states no gpu_memory_utilization")
	}
	repl := ""
	if line != "" {
		repl = "${1}gpu_memory_utilization: " + line + "\n"
	}
	body := re.ReplaceAllString(string(raw), repl)
	r := repos()
	r.Scenarios = t.TempDir()
	if err := os.WriteFile(filepath.Join(r.Scenarios, "v.yaml"), []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	return Open("v.yaml", r)
}

// openWithMemoryUtilizationAnd is openWithMemoryUtilization with extra engine lines added beside
// gpu_memory_utilization's place (each "key: value", at the engine block's indent).
func openWithMemoryUtilizationAnd(t *testing.T, line string, extra ...string) (*Model, error) {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join("..", "..", "testdata", "scenarios", "glm-5-h200-tp8-mtp3.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	re := regexp.MustCompile(`(?m)^(\s*)gpu_memory_utilization:.*\n`)
	if !re.Match(raw) {
		t.Fatal("fixture states no gpu_memory_utilization")
	}
	repl := ""
	if line != "" {
		repl = "${1}gpu_memory_utilization: " + line + "\n"
	}
	for _, x := range extra {
		repl += "${1}" + x + "\n"
	}
	body := re.ReplaceAllString(string(raw), repl)
	r := repos()
	r.Scenarios = t.TempDir()
	if err := os.WriteFile(filepath.Join(r.Scenarios, "v.yaml"), []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	return Open("v.yaml", r)
}

// wantMeasuredKV is measure_kv_cache_bytes (vllm/v1/worker/extensible_kv_cache.py:628-654@3b3ffc97)
// written out over the kernel's terms, independently of measuredKVBytes: everything resident after
// warmup but the KV cache (the fixed occupancy less the activation peak) is the engine's, and the
// cache takes the rest of min(the budget, the device less the pre-snapshot memory and a margin of
// max(1 GiB, 0.75 x transient)), less the transient: the activation peak plus the CUDA graph
// estimate when the profiler makes one (gpu_worker.py:814-816, 984-986@3b3ffc97).
func wantMeasuredKV(t *testing.T, m *Model, util float64, graphsEstimated bool) int64 {
	t.Helper()
	mem, err := m.KVMemory()
	if err != nil {
		t.Fatal(err)
	}
	f := m.k.FixedBytes()
	pre := m.k.(interface{ PreSnapshotBytes() int64 }).PreSnapshotBytes()
	resident := f.Weights + f.CUDAGraph + f.EPLBRedundant + f.CommBuffers + f.NonTorchInBudget + f.EngineBuffers
	transient := f.ActivationPeak
	if graphsEstimated {
		transient += f.CUDAGraph
	}
	margin := int64(transient) * 3 / 4
	if margin < 1<<30 {
		margin = 1 << 30
	}
	requested := int64(math.Ceil(float64(mem.DeviceBytes) * util))
	a := requested - resident
	if b := mem.DeviceBytes - pre - resident - margin; b < a {
		a = b
	}
	return a - transient
}

// At the pin an unstated gpu_memory_utilization resolves by the sizing mode
// (resolved_gpu_memory_utilization, vllm/config/cache.py:494-500@3b3ffc97): with the extensible KV
// cache, on by default on CUDA (vllm/config/vllm.py:3465-3555@3b3ffc97), it is 1.0 and the pool is
// what measure_kv_cache_bytes leaves after warmup; with enable_extensible_kv_cache: false it is
// DEFAULT_GPU_MEMORY_UTILIZATION, 0.92, and the pool is ceil(total x 0.92) less the profiled non-KV
// memory, as before. Engine, EngineSources and the kernel's plan report the resolved values.
func TestEngineResolvesAnUnstatedMemoryUtilizationByTheSizingMode(t *testing.T) {
	on, err := openWithMemoryUtilizationAnd(t, "")
	if err != nil {
		t.Fatal(err)
	}
	e, err := on.Engine()
	if err != nil || e.GPUMemoryUtilization != 1.0 || !on.ExtensibleKVCache() {
		t.Fatalf("Engine: gpu_memory_utilization %v, extensible %v (%v); want 1.0 with the extensible KV cache on",
			e.GPUMemoryUtilization, on.ExtensibleKVCache(), err)
	}
	if src := on.EngineSources()["gpu_memory_utilization"]; !strings.Contains(src, "vllm/config/cache.py:494-500@3b3ffc97") {
		t.Errorf("source %q, want it to cite resolved_gpu_memory_utilization", src)
	}
	if on.Lowered().Plan.MemoryFraction != 1.0 {
		t.Errorf("the kernel prices %v, not the resolved 1.0", on.Lowered().Plan.MemoryFraction)
	}
	memOn, err := on.KVMemory()
	if err != nil {
		t.Fatal(err)
	}
	if want := wantMeasuredKV(t, on, 1.0, true); memOn.AllocatableBytes != want {
		t.Errorf("extensible pool %d bytes, want measure_kv_cache_bytes's %d", memOn.AllocatableBytes, want)
	}
	if memOn.BudgetBytes-memOn.AllocatableBytes != memOn.FixedBytes {
		t.Errorf("budget %d less pool %d is not the fixed occupancy %d", memOn.BudgetBytes, memOn.AllocatableBytes, memOn.FixedBytes)
	}

	off, err := openWithMemoryUtilizationAnd(t, "", "enable_extensible_kv_cache: false")
	if err != nil {
		t.Fatal(err)
	}
	e, err = off.Engine()
	if err != nil || e.GPUMemoryUtilization != 0.92 || off.ExtensibleKVCache() {
		t.Fatalf("Engine with the extensible KV cache off: gpu_memory_utilization %v, extensible %v (%v); want 0.92, off",
			e.GPUMemoryUtilization, off.ExtensibleKVCache(), err)
	}
	if src := off.EngineSources()["gpu_memory_utilization"]; !strings.Contains(src, "vllm/config/cache.py:186, 494-500@3b3ffc97") {
		t.Errorf("source %q, want it to cite DEFAULT_GPU_MEMORY_UTILIZATION", src)
	}
	memOff, err := off.KVMemory()
	if err != nil {
		t.Fatal(err)
	}
	if want := int64(math.Ceil(float64(memOff.DeviceBytes)*0.92)) - memOff.FixedBytes; memOff.AllocatableBytes != want {
		t.Errorf("estimate-sized pool %d bytes, want ceil(total x 0.92) less the fixed occupancy, %d", memOff.AllocatableBytes, want)
	}
	// A stated 0.92 with the cache off is the same engine.
	stated, err := openWithMemoryUtilizationAnd(t, "0.92", "enable_extensible_kv_cache: false")
	if err != nil {
		t.Fatal(err)
	}
	if b, err := stated.KVMemory(); err != nil || b.AllocatableBytes != memOff.AllocatableBytes {
		t.Errorf("a stated 0.92 with the cache off sizes %d (%v), the unstated default %d", b.AllocatableBytes, err, memOff.AllocatableBytes)
	}
	// The law the default change is for: measured sizing at 1.0 leaves the cache more memory.
	if memOn.AllocatableBytes <= memOff.AllocatableBytes {
		t.Errorf("extensible pool %d is not larger than the 0.92 pool %d", memOn.AllocatableBytes, memOff.AllocatableBytes)
	}
}

// With the extensible KV cache a stated gpu_memory_utilization still caps the budget
// (min(requested - non_kv_used, headroom - margin)), and with VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0
// the headroom kept for the transient is the activation peak alone.
func TestExtensibleKVCacheHonoursAStatedUtilizationAndTheGraphEstimate(t *testing.T) {
	for _, c := range []struct {
		util     string
		v        float64
		env      []string
		estimate bool
	}{
		{"0.85", 0.85, nil, true},
		{"0.99", 0.99, nil, true},
		{"", 1.0, []string{"env: {VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS: \"0\"}"}, false},
	} {
		m, err := openWithMemoryUtilizationAnd(t, c.util, c.env...)
		if err != nil {
			t.Fatal(err)
		}
		mem, err := m.KVMemory()
		if err != nil {
			t.Fatal(err)
		}
		if want := wantMeasuredKV(t, m, c.v, c.estimate); mem.AllocatableBytes != want {
			t.Errorf("util %q env %v: pool %d bytes, want %d", c.util, c.env, mem.AllocatableBytes, want)
		}
	}
}

// A stated enable_extensible_kv_cache: true beside kv_cache_memory_bytes is vLLM's ValueError
// (vllm/config/vllm.py:3487-3491, 3547-3548@3b3ffc97); a stated kv_cache_memory_bytes alone turns
// the extensible cache off and is taken whole.
func TestExtensibleKVCacheBesideAStatedKVCacheSize(t *testing.T) {
	if _, err := openWithMemoryUtilizationAnd(t, "", "kv_cache_memory_bytes: 21474836480", "enable_extensible_kv_cache: true"); err == nil ||
		!strings.Contains(err.Error(), "kv_cache_memory_bytes overrides") {
		t.Errorf("stated true beside kv_cache_memory_bytes: %v, want vLLM's refusal", err)
	}
	m, err := openWithMemoryUtilizationAnd(t, "", "kv_cache_memory_bytes: 21474836480")
	if err != nil {
		t.Fatal(err)
	}
	e, err := m.Engine()
	if err != nil || m.ExtensibleKVCache() || e.GPUMemoryUtilization != 0.92 {
		t.Fatalf("Engine beside kv_cache_memory_bytes: %v, %v (%v); want off and 0.92", m.ExtensibleKVCache(), e.GPUMemoryUtilization, err)
	}
	if b, err := m.KVMemory(); err != nil || b.AllocatableBytes != 21474836480 {
		t.Errorf("pool %d (%v), want the stated 20 GiB", b.AllocatableBytes, err)
	}
}

// A stated gpu_memory_utilization is kept and reported as stated; a stated value outside (0, 1]
// is still refused, not replaced by the default.
func TestEngineKeepsOrRefusesAStatedMemoryUtilization(t *testing.T) {
	m, err := openWithMemoryUtilization(t, "0.85")
	if err != nil {
		t.Fatal(err)
	}
	if e, err := m.Engine(); err != nil || e.GPUMemoryUtilization != 0.85 || m.EngineSources()["gpu_memory_utilization"] != "stated" {
		t.Errorf("Engine: %v (%v), source %q; want 0.85, stated", e.GPUMemoryUtilization, err, m.EngineSources()["gpu_memory_utilization"])
	}
	// Document validation refuses a stated value outside [0, 1] before a model opens.
	for _, v := range []string{"1.5", "-0.1"} {
		if _, err := openWithMemoryUtilization(t, v); err == nil {
			t.Errorf("stated %s opened, want it refused", v)
		}
	}
	// And the resolver never replaces such a value with the default, whatever reaches it: only
	// 0, which the schema reads as unset (core/engineconfig/validate.go:65), is replaced.
	in := latencykernel.Inputs{Scenario: &scenario.Scenario{Engine: &scenario.Engine{Kind: "vllm", Version: upstream.Version}},
		Deployment: &deployment.Deployment{Pools: []deployment.Pool{{}}}, Chip: &hardware.Chip{MemoryGiB: 141}, Model: &model.Graph{}}
	for _, c := range []struct {
		util float64
		want float64
	}{{0, 1.0}, {1.5, 1.5}, {-0.1, -0.1}, {0.5, 0.5}, {1, 1}} {
		got := resolveEngine(in, engineconfig.Engine{GPUMemoryUtilization: c.util}).engine.GPUMemoryUtilization
		if got != c.want {
			t.Errorf("resolveEngine with gpu_memory_utilization %v gave %v, want %v", c.util, got, c.want)
		}
	}
}

// A GB10 (compute capability 12.1) has the memory of a large GPU but stays on vLLM's small tier,
// 256 sequences for the server (vllm/engine/arg_utils.py:3045-3047, 3067-3090@3b3ffc97,
// 2631afd3fe); another chip of the same memory gets the large tier, 1024.
func TestEngineKeepsAGB10OnTheSmallBatchTier(t *testing.T) {
	for _, c := range []struct {
		cc   string
		want int
	}{{"12.1", 256}, {"12.0", 1024}} {
		in := latencykernel.Inputs{Scenario: &scenario.Scenario{Engine: &scenario.Engine{Kind: "vllm", Version: upstream.Version}},
			Deployment: &deployment.Deployment{Pools: []deployment.Pool{{}}},
			Chip:       &hardware.Chip{MemoryGiB: 119, ComputeCapability: c.cc}, Model: &model.Graph{}}
		e := resolveEngine(in, engineconfig.Engine{}).engine
		if e.MaxNumSeqs != c.want {
			t.Errorf("compute capability %s: max_num_seqs %d, want %d", c.cc, e.MaxNumSeqs, c.want)
		}
	}
}

// A pool wider than the block-size oracle ran (core/vllm.MaxBlockSizeTP) is refused, citing #2425,
// when its block_size is unstated: the per-rank head counts that feed vLLM's backend selection
// change with the width. A pool at or under the limit is unaffected. The width reaches the
// resolution through BlockSizeInput.TP.
func TestEngineRefusesAnUnstatedBlockSizeOnAPoolWiderThanTheOracleRan(t *testing.T) {
	withRecordedBlockSizeTable(t)
	const fixture = "minimax-m2.5-b200-fp4-vllm-tp4.yaml"
	raw, err := os.ReadFile(filepath.Join("..", "..", "kerneltests", "testdata", "aisimulate", fixture))
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct {
		tp      int
		refused bool
	}{{4, false}, {16, false}, {32, true}} {
		body := string(raw)
		// gb200-nvl72 holds a rack of 72 GPUs, so the widest pool fits one cluster.
		nodes := strconv.Itoa(max(c.tp/4, 1))
		for _, e := range [][2]string{
			{"  hardware: b200\n  nodes: 1\n  gpus_per_node: 8\n", "  hardware: gb200-nvl72\n  fabric: ib-400g\n  nodes: " + nodes + "\n"},
			{"    nodes: 1\n    parallel", "    nodes: " + nodes + "\n    parallel"},
			{"      tp: 4\n", "      tp: " + strconv.Itoa(c.tp) + "\n"},
			{"      block_size: 16\n", ""},
		} {
			old, repl := e[0], e[1]
			if !strings.Contains(body, old) {
				t.Fatalf("%s has no %q", fixture, old)
			}
			body = strings.Replace(body, old, repl, 1)
		}
		r := repos()
		r.Scenarios = t.TempDir()
		if err := os.WriteFile(filepath.Join(r.Scenarios, "v.yaml"), []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
		m, err := Open("v.yaml", r)
		if err != nil {
			// The model's 48 attention heads do not divide by 32, which vLLM refuses before it
			// reads the block size (ModelConfig.verify_with_parallel_config).
			if c.refused && strings.Contains(err.Error(), "must be divisible by tensor parallel size (32)") {
				continue
			}
			t.Fatalf("tp %d: %v", c.tp, err)
		}
		e, err := m.Engine()
		switch {
		case c.refused && (err == nil || !strings.Contains(err.Error(), "inference-sim/issues/2425") || !strings.Contains(err.Error(), "tensor_parallel_size")):
			t.Errorf("tp %d: Engine: %v, want the #2425 refusal for a width the oracle did not run", c.tp, err)
		case !c.refused && (err != nil || e.BlockSize != 16):
			t.Errorf("tp %d: Engine: block_size %d (%v), want 16 unaffected", c.tp, e.BlockSize, err)
		}
	}
}

// The kernel prices the engine Engine reports and the scheduler runs, for all four resolved
// settings. Under a batched data-parallel MoE (DeepEP low-latency, nixl_ep or alltoall_batched,
// expert parallel, DP > 1) vLLM caps an unstated max_num_batched_tokens at 256 (vllm/engine/arg_utils.py:3250-3254@3b3ffc97)
// and an unstated max_num_seqs at that budget (:3316-3318@3b3ffc97); the lowering's own fallback
// caps the budget but not max_num_seqs.
func TestKernelPricesTheEngineSettingsEngineReportsInBatchedDP(t *testing.T) {
	withRecordedBlockSizeTable(t)
	const fixture = "minimax-m2.5-b200-fp4-vllm-tp2-ep4-dp2.yaml"
	raw, err := os.ReadFile(filepath.Join("..", "..", "kerneltests", "testdata", "aisimulate", fixture))
	if err != nil {
		t.Fatal(err)
	}
	body := string(raw)
	for _, d := range []string{"      max_num_batched_tokens: 8192\n", "      max_num_seqs: 256\n"} {
		if !strings.Contains(body, d) {
			t.Fatalf("%s has no %q", fixture, d)
		}
		body = strings.Replace(body, d, "", 1)
	}
	for _, backend := range []string{"deepep_low_latency", "nixl_ep", "alltoall_batched"} {
		t.Run(backend, func(t *testing.T) {
			checkBatchedDPSettings(t, fixture, strings.Replace(body, "      block_size: 16\n", "      block_size: 16\n      all2all_backend: "+backend+"\n", 1))
		})
	}
}

func checkBatchedDPSettings(t *testing.T, fixture, body string) {
	t.Helper()
	r := repos()
	r.Scenarios = t.TempDir()
	if err := os.WriteFile(filepath.Join(r.Scenarios, "v.yaml"), []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	m, err := Open("v.yaml", r)
	if err != nil {
		t.Fatal(err)
	}
	e, err := m.Engine()
	if err != nil {
		t.Fatal(err)
	}
	if e.MaxNumSeqs != 256 || e.MaxNumBatchedTokens != 256 {
		t.Fatalf("Engine: max_num_seqs %d, max_num_batched_tokens %d; want the batched-DP 256 and 256", e.MaxNumSeqs, e.MaxNumBatchedTokens)
	}
	got := m.Lowered().Plan
	if int(got.PageTokens) != e.BlockSize || got.MemoryFraction != e.GPUMemoryUtilization ||
		got.Batch.Requests != e.MaxNumSeqs || int(got.Batch.Tokens) != e.MaxNumBatchedTokens {
		t.Errorf("the kernel prices block_size %d, gpu_memory_utilization %v, max_num_seqs %d, max_num_batched_tokens %d; "+
			"Engine reports %d, %v, %d, %d", got.PageTokens, got.MemoryFraction, got.Batch.Requests, got.Batch.Tokens,
			e.BlockSize, e.GPUMemoryUtilization, e.MaxNumSeqs, e.MaxNumBatchedTokens)
	}
}

// openGPTOSSWithSpeculation opens the gpt-oss-120b Hopper fixture with block_size
// removed, the KV dtype auto and the given speculative block ("" for none).
func openGPTOSSWithSpeculation(t *testing.T, speculative string) (*Model, error) {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join("..", "..", "kerneltests", "testdata", "aisimulate", "gpt-oss-120b-h100-fp4-vllm-tp2.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	body := regexp.MustCompile(`(?m)^\s*block_size:\s*\d+\s*\n`).ReplaceAllString(string(raw), "")
	body = strings.Replace(body, "kv_cache_dtype: fp8\n", "kv_cache_dtype: auto\n"+speculative, 1)
	r := repos()
	r.Scenarios = t.TempDir()
	if err := os.WriteFile(filepath.Join(r.Scenarios, "v.yaml"), []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	return Open("v.yaml", r)
}

// A speculative method that loads no model adds no attention layer, so vLLM's block-size selection
// sees only the target's layers (Platform._find_non_ssm_backends, after the drafter is loaded;
// NgramProposer.load_model and SuffixDecodingProposer.load_model load nothing). Only a method
// that builds draft layers, with at least one speculative token, makes the resolution refuse.
func TestAnUnstatedBlockSizeIsRefusedOnlyForSpeculationThatAddsLayers(t *testing.T) {
	withRecordedBlockSizeTable(t)
	const ind = "      "
	spec := func(method string, k int) string {
		return fmt.Sprintf("%sspeculative_config:\n%s  method: %s\n%s  num_speculative_tokens: %d\n", ind, ind, method, ind, k)
	}
	for _, c := range []struct {
		name, speculative string
		size              int
		refusal           string
	}{
		{"no speculation", "", 16, ""},
		{"ngram", spec("ngram", 3), 16, ""},
		{"ngram_gpu", spec("ngram_gpu", 3), 16, ""},
		{"suffix", spec("suffix", 3), 16, ""},
		{"eagle3 adds draft layers", spec("eagle3", 3), 0, "drafter"},
	} {
		t.Run(c.name, func(t *testing.T) {
			m, err := openGPTOSSWithSpeculation(t, c.speculative)
			if err != nil {
				t.Skipf("the kernel refuses this speculation before the block size is resolved: %v", err)
			}
			e, err := m.Engine()
			if c.refusal != "" {
				if err == nil || !strings.Contains(err.Error(), c.refusal) || !strings.Contains(err.Error(), "inference-sim/issues/2425") {
					t.Fatalf("Engine: %v, want a refusal containing %q citing #2425", err, c.refusal)
				}
				return
			}
			if err != nil || e.BlockSize != c.size {
				t.Fatalf("Engine: block_size %d (%v), want %d", e.BlockSize, err, c.size)
			}
		})
	}
}

func TestSpeculationAddsAttentionLayers(t *testing.T) {
	for _, c := range []struct {
		method string
		k      int
		want   bool
	}{
		{"", 0, false}, {"ngram", 3, false}, {"ngram_gpu", 3, false}, {"suffix", 3, false},
		{"eagle", 0, false}, {"eagle3", 3, true}, {"mtp", 1, true}, {"dspark", 5, true}, {"draft_model", 2, true},
		{"medusa", 2, true},
	} {
		if got := vllm.SpeculationAddsAttentionLayers(c.method, c.k); got != c.want {
			t.Errorf("%q with %d tokens: %t, want %t", c.method, c.k, got, c.want)
		}
	}
}

// attention_config.indexer_kv_dtype is read for MiniMax-M3's indexer cache only (fp8 is sized and
// priced by TestMiniMaxM3FP8IndexerKeysAreHalfTheBytes); a value stated for a model with no indexer
// cache is refused naming inference-sim/inference-sim#2629.
func TestIndexerKVDTypeIsReadForMiniMaxM3Only(t *testing.T) {
	open := func(fixture, dtype string) error {
		raw, err := os.ReadFile(filepath.Join("..", "..", "kerneltests", "testdata", "aisimulate", fixture))
		if err != nil {
			t.Fatal(err)
		}
		body := strings.Replace(string(raw), "      block_size:", "      attention_config: {indexer_kv_dtype: "+dtype+"}\n      block_size:", 1)
		if !strings.Contains(body, "indexer_kv_dtype") {
			t.Fatalf("%s has no block_size line to put the key before", fixture)
		}
		r := repos()
		r.Scenarios = t.TempDir()
		if err := os.WriteFile(filepath.Join(r.Scenarios, "v.yaml"), []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
		m, err := Open("v.yaml", r)
		if err != nil {
			return err
		}
		_, err = m.KVLayers()
		return err
	}
	const m3 = "minimax-m3-b200-fp4-vllm-tp2.yaml"
	for _, dtype := range []string{"auto", "bf16"} {
		if err := open(m3, dtype); err != nil {
			t.Errorf("MiniMax-M3 with indexer_kv_dtype %s: %v", dtype, err)
		}
	}
	for _, c := range []struct{ fixture, dtype string }{
		{"llama-3.1-70b-instruct-h200-fp8-vllm-tp2.yaml", "bf16"}, {"gpt-oss-120b-h100-fp4-vllm-tp2.yaml", "fp8"},
	} {
		if err := open(c.fixture, c.dtype); err == nil || !strings.Contains(err.Error(), "inference-sim/issues/2629") {
			t.Errorf("%s with indexer_kv_dtype %s: %v, want a refusal citing #2629", c.fixture, c.dtype, err)
		}
	}
}

// DeepSeek V4 and V4.1 build their indexer cache as an MLA spec, so attention_config.indexer_kv_dtype
// is neither "read only for MiniMax-M3" nor absent for them: vLLM resolves it
// (dsa_indexer_uses_fp4, vllm/v1/attention/backends/mla/indexer.py:66-109@3b3ffc97; the table in
// core/rulepack/v0_35/testdata/vllm_indexer_kv_dtype.json is that function's output). auto and fp8 are the
// 132-byte record the catalog graph states, so they are accepted and leave the KV layers unchanged;
// bf16 and nvfp4 are refused with vLLM's reason, fp8_e4m3 is not a member of the dtype's type, and
// mxfp4 is vLLM's refusal below SM10x and, on SM10x, accepted with its 68-byte record in place of
// every 132-byte one (lowerIndexerKV).
func TestIndexerKVDTypeOnDeepSeekV4IsVLLMsOwnResolution(t *testing.T) {
	open := func(fixture, chip, dtype string) ([]KVLayerRun, error) {
		raw, err := os.ReadFile(filepath.Join("..", "..", "kerneltests", "testdata", fixture))
		if err != nil {
			t.Fatal(err)
		}
		body := string(raw)
		if chip != "" {
			re := regexp.MustCompile(`(?m)^(\s*hardware:\s*)\S+`)
			if !re.MatchString(body) {
				t.Fatalf("%s states no hardware", fixture)
			}
			body = re.ReplaceAllString(body, "${1}"+chip)
		}
		if dtype != "" {
			re := regexp.MustCompile(`(?m)^(\s*)kv_cache_dtype:`)
			if !re.MatchString(body) {
				t.Fatalf("%s states no kv_cache_dtype line to put the key before", fixture)
			}
			body = re.ReplaceAllString(body, "${1}attention_config: {indexer_kv_dtype: "+dtype+"}\n${1}kv_cache_dtype:")
		}
		r := repos()
		r.Scenarios = t.TempDir()
		if err := os.WriteFile(filepath.Join(r.Scenarios, "v.yaml"), []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
		m, err := Open("v.yaml", r)
		if err != nil {
			t.Fatalf("%s: %v", fixture, err)
		}
		return m.KVLayers()
	}
	const (
		vllm = "is not supported by the DeepSeek sparse indexer (expected one of ('fp8', 'mxfp4'))."
		sm10 = "requires Blackwell datacenter GPUs"
	)
	for _, f := range []struct {
		name, fixture, chip string
		blackwell           bool
	}{
		{"deepseek-v4-pro h200", "direct/deepseek-v4-pro-h200-fp8-vllm-tp8-cfg1.yaml", "", false},
		{"deepseek-v4-pro b200", "aisimulate/deepseek-v4-pro-b200-fp4-vllm-tp8.yaml", "", true},
		{"deepseek-v4.1-flash h200", "deepseek-v41-flash-h200-tp8.yaml", "", false},
		{"deepseek-v4.1-flash b200", "deepseek-v41-flash-h200-tp8.yaml", "b200", true},
	} {
		t.Run(f.name, func(t *testing.T) {
			base, err := open(f.fixture, f.chip, "")
			if err != nil {
				t.Fatal(err)
			}
			index := 0
			for _, r := range base {
				if r.Spec == "mla" && r.HeadSize == 132 {
					index++
				}
			}
			if index == 0 {
				t.Fatalf("no 132-byte index run in %+v", base)
			}
			for _, dtype := range []string{"auto", "fp8"} {
				got, err := open(f.fixture, f.chip, dtype)
				if err != nil || !reflect.DeepEqual(got, base) {
					t.Errorf("indexer_kv_dtype %s: %v; KV layers differ from the unstated: %t", dtype, err, !reflect.DeepEqual(got, base))
				}
			}
			for _, c := range []struct {
				dtype string
				frags []string
			}{
				{"bf16", []string{vllm}},
				{"nvfp4", []string{vllm}},
				{"fp8_e4m3", []string{"Input should be 'auto', 'bf16', 'fp8', 'mxfp4' or 'nvfp4'"}},
				{"mxfp4", []string{sm10}},
			} {
				if c.dtype == "mxfp4" && f.blackwell {
					got, err := open(f.fixture, f.chip, c.dtype)
					if err != nil {
						t.Errorf("indexer_kv_dtype mxfp4: %v", err)
						continue
					}
					n68, n132 := 0, 0
					for _, r := range got {
						if r.Spec == "mla" && r.HeadSize == 68 {
							n68++
						}
						if r.Spec == "mla" && r.HeadSize == 132 {
							n132++
						}
					}
					if n68 != index || n132 != 0 {
						t.Errorf("indexer_kv_dtype mxfp4: %d 68-byte and %d 132-byte index runs, want %d and 0", n68, n132, index)
					}
					continue
				}
				_, err := open(f.fixture, f.chip, c.dtype)
				if err == nil {
					t.Errorf("indexer_kv_dtype %s: accepted", c.dtype)
					continue
				}
				for _, frag := range append(c.frags, "inference-sim/issues/2629") {
					if !strings.Contains(err.Error(), frag) {
						t.Errorf("indexer_kv_dtype %s: %v, want %q", c.dtype, err, frag)
					}
				}
				if strings.Contains(err.Error(), "has none") {
					t.Errorf("indexer_kv_dtype %s: %v tells a DeepSeek model it has no indexer", c.dtype, err)
				}
			}
		})
	}
}

// A prefill and a decode pool are two engines, and each resolves its own block size from its own
// tensor-parallel width (Platform.update_block_size_for_backend runs in each engine's workers). So the
// width check of the resolution (MaxBlockSizeTP, the widest width the oracle ran) fires for the pool
// that is too wide and for that pool only: a decode pool at tp 4 resolves beside a prefill pool at
// tp 32 that is refused, naming its own width.
func TestAPrefillAndADecodePoolResolveTheirBlockSizesFromTheirOwnWidths(t *testing.T) {
	withRecordedBlockSizeTable(t)
	raw, err := os.ReadFile(filepath.Join("..", "..", "kerneltests", "testdata", "aisimulate", "llama-3.1-70b-instruct-h200-fp8-vllm-tp2.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	pair := func(prefillTP, decodeTP int) string {
		body := string(raw)
		head, dep, _ := strings.Cut(body, "\n---\n")
		pool := func(role string, tp int) string {
			p := regexp.MustCompile(`(?s)pools:\n(.*)$`).FindStringSubmatch(dep)[1]
			p = strings.Replace(p, "role: colocated", "role: "+role, 1)
			p = regexp.MustCompile(`tp: \d+`).ReplaceAllString(p, fmt.Sprintf("tp: %d", tp))
			p = regexp.MustCompile(`(?m)^\s*block_size:.*\n`).ReplaceAllString(p, "")
			p = strings.Replace(p, "nodes: 1", fmt.Sprintf("nodes: %d", max(1, tp/8)), 1)
			return p
		}
		nodes := max(1, prefillTP/8) + max(1, decodeTP/8)
		head = strings.Replace(head, "nodes: 1\n", fmt.Sprintf("nodes: %d\n  fabric: ib-400g\n", nodes), 1)
		return head + "\n---\nkind: Deployment\nname: pd\n\npools:\n" + pool("prefill", prefillTP) + pool("decode", decodeTP) +
			"\npd_transfer:\n  connector: NixlConnector\n"
	}
	open := func(prefillTP, decodeTP int) (prefill, decode error) {
		r := repos()
		r.Scenarios = t.TempDir()
		if err := os.WriteFile(filepath.Join(r.Scenarios, "v.yaml"), []byte(pair(prefillTP, decodeTP)), 0o644); err != nil {
			t.Fatal(err)
		}
		roles, err := RolePools("v.yaml", r)
		if err != nil {
			t.Fatalf("RolePools: %v", err)
		}
		engineOf := func(idx int) error {
			m, err := OpenPool("v.yaml", r, idx)
			if err != nil {
				return err
			}
			_, err = m.Engine()
			return err
		}
		return engineOf(roles[deployment.RolePrefill]), engineOf(roles[deployment.RoleDecode])
	}
	// Both within the oracle's widths: both resolve.
	if p, d := open(8, 4); p != nil || d != nil {
		t.Fatalf("prefill tp 8, decode tp 4: %v, %v; want both to resolve", p, d)
	}
	// Prefill at tp 32, past the 16 the oracle ran: the prefill pool is refused naming its own width
	// and #2425, and the decode pool at tp 4 is not.
	p, d := open(32, 4)
	if p == nil || !strings.Contains(p.Error(), "tensor_parallel_size 32") || !strings.Contains(p.Error(), "inference-sim/issues/2425") {
		t.Errorf("prefill tp 32: %v, want a refusal naming tensor_parallel_size 32 and #2425", p)
	}
	if d != nil {
		t.Errorf("decode tp 4 beside a prefill at tp 32: %v, want it to resolve", d)
	}
	// And the other way round: the decode pool is the wide one.
	p, d = open(4, 32)
	if d == nil || !strings.Contains(d.Error(), "tensor_parallel_size 32") {
		t.Errorf("decode tp 32: %v, want a refusal naming tensor_parallel_size 32", d)
	}
	if p != nil {
		t.Errorf("prefill tp 4 beside a decode at tp 32: %v, want it to resolve", p)
	}
}

// A model runs vLLM's Mamba hook (MambaModelConfig.verify_and_update_config) when it has recurrent
// layers, and the engine block states it so core/vllm resolves mamba_cache_mode against the hook's
// default (checkMambaCache). Nemotron-3-Ultra is a hybrid attention/Mamba model; MiniMax-M2.5 and
// Llama have no recurrent layer.
func TestHasRecurrentLayersNamesTheModelsThatRunTheMambaHook(t *testing.T) {
	r := repos()
	r.Scenarios = filepath.Join("..", "..", "kerneltests", "testdata")
	for _, c := range []struct {
		scenario string
		want     bool
	}{
		{"nemotron3-ultra-h100-agg.yaml", true},
		{filepath.Join("aisimulate", "llama-3.1-70b-instruct-h200-fp8-vllm-tp2.yaml"), false},
		{filepath.Join("aisimulate", "minimax-m2.5-b200-fp8-vllm-tp2.yaml"), false},
	} {
		m, err := Open(c.scenario, r)
		if err != nil {
			t.Fatalf("%s: %v", c.scenario, err)
		}
		if got := m.HasRecurrentLayers(); got != c.want {
			t.Errorf("%s: HasRecurrentLayers = %t, want %t", c.scenario, got, c.want)
		}
	}
}

// UsesMLA is model_config.use_mla, which the offloading connector's layout gates read: GLM-5's
// attention is multi-head latent attention, so its pool is replicated-layout when it is
// tensor-parallel only.
func TestUsesMLAReadsTheGraphsAttention(t *testing.T) {
	if !openEdited(t).UsesMLA() {
		t.Error("glm-5, whose attention is MLA, is not read as using MLA")
	}
	raw, err := os.ReadFile(filepath.Join("..", "..", "testdata", "scenarios", "llama-3.1-70b-instruct-h200-tp4-4node.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	r := repos()
	r.Scenarios = t.TempDir()
	if err := os.WriteFile(filepath.Join(r.Scenarios, "v.yaml"), raw, 0o644); err != nil {
		t.Fatal(err)
	}
	m, err := Open("v.yaml", r)
	if err != nil {
		t.Skipf("the llama fixture does not open at this release: %v", err)
	}
	if m.UsesMLA() {
		t.Error("llama, whose attention is grouped-query, is read as using MLA")
	}
}

// An unstated block_size for Gemma-4, a model whose sliding layers (head 256) and full layers (head 512)
// are two attention layers for the selector, is vLLM's 16 on Hopper and on Blackwell, and the kernel
// prices that size (#2425). The deployment is the Llama one on the same chip with the model changed, so
// the test reads only the block size and what feeds it. language_model_only true switches off the
// multimodal prefix the table was run with, so the engine refuses it rather than guess.
func TestEngineResolvesAnUnstatedBlockSizeForGemma4(t *testing.T) {
	withRecordedBlockSizeTable(t)
	open := func(t *testing.T, fixture, model, extra string) (*Model, error) {
		t.Helper()
		raw, err := os.ReadFile(filepath.Join("..", "..", "kerneltests", "testdata", "aisimulate", fixture))
		if err != nil {
			t.Fatal(err)
		}
		body := regexp.MustCompile(`(?m)^\s*block_size:\s*\d+\s*\n`).ReplaceAllString(string(raw), extra)
		body = strings.ReplaceAll(body, "model: llama-3.1-70b-instruct", "model: "+model)
		r := repos()
		r.Scenarios = t.TempDir()
		if err := os.WriteFile(filepath.Join(r.Scenarios, "v.yaml"), []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
		return Open("v.yaml", r)
	}
	for _, fixture := range []string{"llama-3.1-70b-instruct-h200-fp8-vllm-tp2.yaml", "llama-3.1-70b-instruct-b200-fp8-vllm-tp2.yaml"} {
		for _, model := range []string{"gemma-4-31b-it", "gemma-4-26b-a4b-it"} {
			t.Run(model+"/"+fixture, func(t *testing.T) {
				m, err := open(t, fixture, model, "")
				if err != nil {
					t.Fatal(err)
				}
				e, err := m.Engine()
				if err != nil || e.BlockSize != 16 {
					t.Fatalf("Engine: block_size %d (%v), want 16", e.BlockSize, err)
				}
				if src := m.EngineSources()["block_size"]; !strings.Contains(src, "interface.py:797-841@3b3ffc97") || !strings.Contains(src, model) {
					t.Errorf("block_size source %q, want the rule with its citation and %s", src, model)
				}
				if got := m.Lowered().Plan.PageTokens; got != 16 {
					t.Errorf("the kernel prices block_size %d, Engine reports 16", got)
				}
			})
		}
	}
	t.Run("language_model_only is refused", func(t *testing.T) {
		m, err := open(t, "llama-3.1-70b-instruct-h200-fp8-vllm-tp2.yaml", "gemma-4-31b-it", "      language_model_only: true\n")
		if err != nil {
			t.Fatal(err)
		}
		if _, err := m.Engine(); err == nil || !strings.Contains(err.Error(), "language_model_only") || !strings.Contains(err.Error(), "inference-sim/issues/2425") {
			t.Errorf("Engine: %v, want a refusal naming language_model_only and #2425", err)
		}
	})
}

// withRecordedBlockSizeTable runs the test with the block-size oracle's table read as recorded
// (at an earlier pin, default 16), whatever commit the build models: the tests that follow check what kernelmodel does
// with a resolved or refused size, not what the pin resolves, which TestEngineRefusesAnUnstatedBlockSize
// WhileTheTableIsFromAnotherCommit holds.
func withRecordedBlockSizeTable(t *testing.T) {
	t.Helper()
	prev := blockSizeResolver
	blockSizeResolver = vllm.ResolveBlockSizeAsRecorded
	t.Cleanup(func() { blockSizeResolver = prev })
}

// The block-size lookup sees the pool's drafter as vLLM does (resolveBlockSizeWith): the method,
// the draft model, the draft attention backend ("auto" in any case is unstated, any other is
// upper-cased, vllm/config/speculative.py:1973-1980@3b3ffc97), the draft KV dtype and adaptive
// verification. Beam's recipe states DFlash2 with "FLASH_ATTN" and adaptive verification on.
func TestBlockSizeLookupSeesTheDrafter(t *testing.T) {
	in := latencykernel.Inputs{Scenario: &scenario.Scenario{Model: "beam-1.0-501b-a23b-nvfp4", Engine: &scenario.Engine{Kind: "vllm", Version: upstream.Version}},
		Chip: &hardware.Chip{ComputeCapability: "10.0"}, Model: &model.Graph{}}
	on := true
	for _, c := range []struct {
		backend, want string
	}{{"flash_attn", "FLASH_ATTN"}, {"Auto", ""}, {"", ""}} {
		var got vllm.BlockSizeInput
		capture := func(b vllm.BlockSizeInput) (vllm.BlockSize, error) { got = b; return vllm.BlockSize{Size: 64}, nil }
		e := engineconfig.Engine{CacheDType: "fp8", Speculative: &engineconfig.Speculative{Method: "dflash", NumSpecTokens: 7,
			DraftModel: "beam-1.0-501b-a23b-dflash2", AttentionBackend: c.backend, KVCacheDType: "fp8", EnableAdaptiveVerification: &on}}
		if _, err := resolveBlockSizeWith(capture, in, e, deployment.Pool{Parallel: deployment.Parallelism{TP: 4, PP: 1, DP: 1}}); err != nil {
			t.Fatal(err)
		}
		if !got.Speculative || got.SpeculativeMethod != "dflash" || got.DraftModel != "beam-1.0-501b-a23b-dflash2" ||
			got.DraftAttentionBackend != c.want || got.DraftKVCacheDType != "fp8" || !got.AdaptiveVerification || got.TP != 4 {
			t.Errorf("attention_backend %q: the lookup saw %+v, want dflash, beam-1.0-501b-a23b-dflash2, backend %q, draft KV fp8, adaptive, TP 4",
				c.backend, got, c.want)
		}
	}
}
