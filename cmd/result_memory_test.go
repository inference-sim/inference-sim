package cmd

// Behavioral contracts of the Result's memory breakdown (reports.kernel.<role>.memory):
//
//	BC-M1 the parts of a GPU's memory (each term of the kernel's fixed occupancy, the LoRA
//	      reservation and the KV pool) plus the slack the engine leaves add up to the budget, which
//	      is the device total times gpu_memory_utilization rounded up (or fixed +
//	      kv_cache_memory_bytes when stated); the CUDA-graph term counts only when the engine took
//	      it from the budget.
//	BC-M2 a replica's figures are its GPUs' figures summed (absent under pipeline parallelism).
//	BC-M3 the KV pool's bytes divide into num_gpu_blocks blocks, of which one data-parallel rank's
//	      instances can use all but the null block (kv_blocks); for a model with one KV cache
//	      group num_gpu_blocks * block_size_tokens is kv_capacity_tokens_per_replica.
//	BC-M4 each opened pool of a disaggregated run has its own breakdown; an SGLang run states its
//	      colocated pool from SGLang's own sizing, on the same terms.
//	BC-M5 the block states the engine that sized it and the data-parallel width of one instance;
//	      aggregate_blocks is what one instance holds.

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"strconv"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/sim"
	"github.com/inference-sim/inference-sim/sim/cluster"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
)

// memoryOf reads the breakdown of each pool a Result reports.
func memoryOf(t *testing.T, stdout string) map[string]poolMemory {
	t.Helper()
	out := map[string]poolMemory{}
	for role, section := range parseResult(t, stdout).Reports.Kernel {
		raw, err := json.Marshal(section)
		if err != nil {
			t.Fatal(err)
		}
		var s struct {
			Memory *poolMemory `json:"memory"`
		}
		if err := json.Unmarshal(raw, &s); err != nil {
			t.Fatalf("reports.kernel.%s: %v", role, err)
		}
		if s.Memory != nil {
			out[role] = *s.Memory
		}
	}
	return out
}

// partsSum is the sum of the parts of b that the budget is spent on; graphs says whether the
// CUDA-graph estimate is one of them.
func (b memoryBytes) partsSum(graphs bool) int64 {
	sum := b.Weights + b.ActivationPeak + b.EPLBRedundant + b.CommBuffers + b.NonTorchInBudget +
		b.EngineBuffers + b.LoRAReserved + b.KVPool + b.SlackBytes
	if graphs {
		sum += b.CUDAGraph
	}
	return sum
}

func TestResult_MemoryPartsSumToTheBudget(t *testing.T) {
	for name, c := range map[string]struct {
		args  []string
		roles []string
	}{
		// four-way tensor parallel on one replica, MoE
		"tensor parallel": {resultRunArgs(), []string{"colocated"}},
		// two pools, each its own model and parallelism
		"prefill and decode pools": {append([]string{"run"}, pdBurst...), []string{"prefill", "decode"}},
	} {
		args := c.args
		t.Run(name, func(t *testing.T) {
			// GIVEN a run on the kernel backend
			stdout, stderr, err := runKernelCLI(t, args...)
			if err != nil {
				t.Fatalf("run: %v\n%s", err, lastLines(stderr, 5))
			}
			// WHEN the Result is read
			mem := memoryOf(t, stdout)
			for _, role := range c.roles {
				if _, ok := mem[role]; !ok {
					t.Fatalf("the Result carries no memory breakdown for the %s pool: %v", role, mem)
				}
			}
			// THEN every pool's parts add up to its budget, per GPU and per replica
			for role, pm := range mem {
				if pm.PerGPU.KVPool <= 0 || pm.PerGPU.Weights <= 0 {
					t.Errorf("%s: weights %d, KV pool %d; both must be positive", role, pm.PerGPU.Weights, pm.PerGPU.KVPool)
				}
				if got := pm.PerGPU.partsSum(pm.CUDAGraphInBudget); got != pm.PerGPU.Budget {
					t.Errorf("%s per GPU: the parts add up to %d, the budget is %d", role, got, pm.PerGPU.Budget)
				}
				if pm.PerGPU.Budget > pm.PerGPU.DeviceTotal {
					t.Errorf("%s: budget %d exceeds the device's %d", role, pm.PerGPU.Budget, pm.PerGPU.DeviceTotal)
				}
				if pm.PerReplica == nil {
					continue
				}
				if want := pm.PerGPU.scaled(int64(pm.GPUsPerReplica)); *pm.PerReplica != want {
					t.Errorf("%s per replica: %+v, want the per-GPU figures times %d GPUs, %+v", role, *pm.PerReplica, pm.GPUsPerReplica, want)
				}
				if got := pm.PerReplica.partsSum(pm.CUDAGraphInBudget); got != pm.PerReplica.Budget {
					t.Errorf("%s per replica: the parts add up to %d, the budget is %d", role, got, pm.PerReplica.Budget)
				}
			}
		})
	}
}

// The tensor-parallel fixture keeps one GPU's shard of the weights in each of its four GPUs,
// and the replica holds four of them.
func TestResult_MemoryIsPerGPUAndPerReplicaUnderTensorParallelism(t *testing.T) {
	stdout, stderr, err := runKernelCLI(t, resultRunArgs()...)
	if err != nil {
		t.Fatalf("run: %v\n%s", err, lastLines(stderr, 5))
	}
	pm, ok := memoryOf(t, stdout)["colocated"]
	if !ok {
		t.Fatal("no breakdown for the colocated pool")
	}
	if pm.GPUsPerReplica != 4 || pm.PerReplica == nil {
		t.Fatalf("gpus_per_replica %d, per_replica %v; want 4 GPUs and a replica total", pm.GPUsPerReplica, pm.PerReplica)
	}
	if pm.PerReplica.Weights != 4*pm.PerGPU.Weights {
		t.Errorf("replica weights %d, want 4 x %d", pm.PerReplica.Weights, pm.PerGPU.Weights)
	}
}

// A vLLM block states vLLM, the data-parallel width of its instance, and the usable blocks of
// that instance: per rank for a dense model, whose data parallelism is replicas, and DP-scaled
// for an MoE model, whose DP cores share one pool. vLLM charges every admitted term to the
// budget, so it leaves no slack.
func TestResult_MemoryStatesTheEngineDataParallelismAndAggregate(t *testing.T) {
	for name, c := range map[string]struct {
		scenario string
		wantDP   int
	}{
		"dense model, one rank of data parallelism": {kernelTestScenario, 1},
		"MoE model, two data-parallel ranks":        {dpScenario, 2},
	} {
		t.Run(name, func(t *testing.T) {
			stdout, stderr, err := runKernelCLI(t, "run", "--scenario", c.scenario, "--seed", "7",
				"--num-requests", "10", "--rate", "10", "--horizon", "600000000")
			if err != nil {
				t.Fatalf("run: %v\n%s", err, lastLines(stderr, 5))
			}
			pm, ok := memoryOf(t, stdout)["colocated"]
			if !ok {
				t.Fatal("no breakdown for the colocated pool")
			}
			if pm.Engine != engineKindVLLM {
				t.Errorf("engine %q, want %q", pm.Engine, engineKindVLLM)
			}
			if pm.DataParallel != c.wantDP {
				t.Errorf("data_parallel %d, want %d", pm.DataParallel, c.wantDP)
			}
			if pm.PerGPU.SlackBytes != 0 {
				t.Errorf("slack_bytes = %d; vLLM charges every admitted term to the budget", pm.PerGPU.SlackBytes)
			}
			want := pm.KVBlocks
			if c.wantDP > 1 {
				want = pm.KVBlocks * int64(c.wantDP)
			}
			if pm.AggregateBlocks != want {
				t.Errorf("aggregate_blocks %d, want %d (kv_blocks %d x data_parallel %d)",
					pm.AggregateBlocks, want, pm.KVBlocks, c.wantDP)
			}
		})
	}
}

// denseScenario is a model with one KV cache group (Llama 3.1 70B, full attention only), whose
// reported KV capacity is its blocks times the block size. kernelTestScenario (gpt-oss-120b,
// sliding window and full attention) has two groups, and its reported capacity is the tokens one
// max_model_len request can hold across both (inference-sim#1969), not blocks times block size.
const denseScenario = "llama-3.1-70b-instruct-h200-fp8-vllm-tp4.yaml"

func TestResult_MemoryKVPoolHoldsTheInstancesBlocks(t *testing.T) {
	for name, c := range map[string]struct {
		scenario string
		// oneGroup: num_gpu_blocks x block_size_tokens is kv_capacity_tokens_per_replica.
		oneGroup bool
	}{
		"one KV cache group":  {denseScenario, true},
		"two KV cache groups": {kernelTestScenario, false},
		"MoE data parallel":   {dpScenario, true},
	} {
		t.Run(name, func(t *testing.T) {
			// GIVEN a run of the model
			stdout, stderr, err := runKernelCLI(t, "run", "--scenario", c.scenario, "--seed", "7",
				"--num-requests", "10", "--rate", "10", "--horizon", "600000000")
			if err != nil {
				t.Fatalf("run: %v\n%s", err, lastLines(stderr, 5))
			}
			// WHEN its breakdown and its reported capacity are read
			r := parseResult(t, stdout)
			pm, ok := memoryOf(t, stdout)["colocated"]
			if !ok {
				t.Fatal("no breakdown for the colocated pool")
			}
			if pm.NumGPUBlocks <= 0 || pm.KVBlocks <= 0 || pm.BlockSizeTokens <= 0 || pm.KVBytesPerBlock <= 0 {
				t.Fatalf("num_gpu_blocks %d, kv_blocks %d, block_size_tokens %d, kv_bytes_per_block %d; all must be positive",
					pm.NumGPUBlocks, pm.KVBlocks, pm.BlockSizeTokens, pm.KVBytesPerBlock)
			}
			cluster, _ := r.Reports.Engine["cluster"].(map[string]any)
			capacity, err := strconv.ParseInt(fmt.Sprint(cluster["kv_capacity_tokens_per_replica"]), 10, 64)
			if err != nil || capacity <= 0 {
				t.Fatalf("reports.engine.cluster.kv_capacity_tokens_per_replica = %v", cluster["kv_capacity_tokens_per_replica"])
			}
			// THEN a one-group pool's blocks are its reported capacity, and a two-group pool's are not
			tokens := pm.NumGPUBlocks * pm.BlockSizeTokens
			if c.oneGroup && tokens != capacity {
				t.Errorf("num_gpu_blocks %d x block_size_tokens %d = %d tokens, kv_capacity_tokens_per_replica is %d",
					pm.NumGPUBlocks, pm.BlockSizeTokens, tokens, capacity)
			}
			if !c.oneGroup && tokens == capacity {
				t.Errorf("num_gpu_blocks x block_size_tokens = %d equals the reported capacity; a two-group model's should differ", tokens)
			}
			// AND the pool's bytes divide into num_gpu_blocks blocks, all but the null block usable
			if blocks := pm.PerGPU.KVPool / pm.KVBytesPerBlock; blocks != pm.NumGPUBlocks {
				t.Errorf("the pool's %d bytes hold %d blocks of %d bytes, num_gpu_blocks is %d", pm.PerGPU.KVPool, blocks, pm.KVBytesPerBlock, pm.NumGPUBlocks)
			}
			if pm.KVBlocks != pm.NumGPUBlocks-1 {
				t.Errorf("kv_blocks %d, want num_gpu_blocks %d less the null block", pm.KVBlocks, pm.NumGPUBlocks)
			}
		})
	}
}

// An SGLang run states its colocated pool under the same reports.kernel.<role>.memory record,
// from SGLang's own sizing: the budget is the device's free memory before the weights load, and
// the part of it neither an occupancy term nor the KV pool claims is the slack. kernelOpened is
// the host's vLLM twin, so a report read from the kernel models would be the wrong pool.
func TestResult_MemoryReportsSGLangPool(t *testing.T) {
	dir, err := filepath.Abs(filepath.Join("..", "testdata", "kernel", "sglang"))
	if err != nil {
		t.Fatal(err)
	}
	stdout, stderr, err := runKernelCLI(t, "run", "--scenarios", dir, "--scenario", "deepseek-r1-h200-fp8-sglang-tp8.yaml",
		"--rate", "4", "--num-requests", "4", "--seed", "1")
	if err != nil {
		t.Fatalf("run: %v\n%s", err, lastLines(stderr, 5))
	}
	r := parseResult(t, stdout)
	if r.Reports.Kernel["colocated"] == nil {
		t.Fatal("expected SGLang kernel provenance under reports.kernel.colocated")
	}
	pm, ok := memoryOf(t, stdout)["colocated"]
	if !ok {
		t.Fatal("no breakdown for the colocated pool")
	}
	// THEN the block names SGLang and describes SGLang's pool, not the vLLM twin's
	if pm.Engine != engineKindSGLang {
		t.Errorf("engine %q, want %q", pm.Engine, engineKindSGLang)
	}
	if pm.PerGPU.KVPool <= 0 || pm.PerGPU.Weights <= 0 {
		t.Errorf("weights %d, KV pool %d; both must be positive", pm.PerGPU.Weights, pm.PerGPU.KVPool)
	}
	// SGLang subtracts the weights and a flat memory-fraction slack from the budget, so the part
	// no term claims is stated rather than charged to one.
	if pm.PerGPU.SlackBytes <= 0 {
		t.Errorf("slack_bytes = %d, want the budget SGLang leaves unclaimed", pm.PerGPU.SlackBytes)
	}
	if got := pm.PerGPU.partsSum(pm.CUDAGraphInBudget); got != pm.PerGPU.Budget {
		t.Errorf("per GPU: the parts and slack add up to %d, the budget is %d", got, pm.PerGPU.Budget)
	}
	if pm.GPUsPerReplica != 8 || pm.PerReplica == nil {
		t.Fatalf("gpus_per_replica %d, per_replica %v; want 8 GPUs and a replica total", pm.GPUsPerReplica, pm.PerReplica)
	}
	if want := pm.PerGPU.scaled(int64(pm.GPUsPerReplica)); *pm.PerReplica != want {
		t.Errorf("per replica: %+v, want the per-GPU figures times %d GPUs, %+v", *pm.PerReplica, pm.GPUsPerReplica, want)
	}
	if got := pm.PerReplica.partsSum(pm.CUDAGraphInBudget); got != pm.PerReplica.Budget {
		t.Errorf("per replica: the parts and slack add up to %d, the budget is %d", got, pm.PerReplica.Budget)
	}
	// SGLang states one block count, so the sized and usable figures are the same.
	if pm.KVBlocks != pm.NumGPUBlocks {
		t.Errorf("kv_blocks %d, num_gpu_blocks %d; SGLang states one count", pm.KVBlocks, pm.NumGPUBlocks)
	}
	if pm.DataParallel != 1 || pm.AggregateBlocks != pm.KVBlocks {
		t.Errorf("data_parallel %d, aggregate_blocks %d, kv_blocks %d; SGLang models one rank",
			pm.DataParallel, pm.AggregateBlocks, pm.KVBlocks)
	}
}

// When kv_cache_memory_bytes is stated, the engine skips profiling and does not take the LoRA
// reservation from the KV pool: lora_reserved_bytes is 0 and kv_pool_bytes is the stated size.
func TestResult_MemoryLoRAWithAndWithoutStatedKVCache(t *testing.T) {
	loraFile := filepath.Join(t.TempDir(), "lora.yaml")
	loraYAML := "lora:\n  adapter_capacity: 4\n  adapters:\n    - id: a0\n      rank: 16\n    - id: a1\n      rank: 16\n"
	if err := os.WriteFile(loraFile, []byte(loraYAML), 0o644); err != nil {
		t.Fatal(err)
	}
	const statedBytes int64 = 21474836480 // 20 GiB per GPU
	scenarios, _, _ := kernelRepos(t)
	statedDir := t.TempDir()
	raw := readFile(t, filepath.Join(scenarios, denseScenario))
	const anchor = "      max_model_len: 32768\n"
	if !strings.Contains(raw, anchor) {
		t.Fatalf("fixture %s has no %q", denseScenario, anchor)
	}
	edited := strings.Replace(raw, anchor, fmt.Sprintf("%s      kv_cache_memory_bytes: %d\n", anchor, statedBytes), 1)
	if err := os.WriteFile(filepath.Join(statedDir, denseScenario), []byte(edited), 0o644); err != nil {
		t.Fatal(err)
	}

	for name, c := range map[string]struct {
		scenariosDir string
		wantLoRA     bool
		wantKVPool   int64
	}{
		"profiled budget reserves LoRA":           {"", true, 0},
		"stated kv_cache_memory_bytes skips LoRA": {statedDir, false, statedBytes},
	} {
		t.Run(name, func(t *testing.T) {
			args := []string{"run", "--scenario", denseScenario, "--lora-config", loraFile,
				"--seed", "7", "--num-requests", "4", "--rate", "4", "--horizon", "600000000"}
			if c.scenariosDir != "" {
				args = append(args, "--scenarios", c.scenariosDir)
			}
			stdout, stderr, err := runKernelCLI(t, args...)
			if err != nil {
				t.Fatalf("run: %v\n%s", err, lastLines(stderr, 5))
			}
			pm, ok := memoryOf(t, stdout)["colocated"]
			if !ok {
				t.Fatal("no breakdown for the colocated pool")
			}
			if c.wantLoRA && pm.PerGPU.LoRAReserved <= 0 {
				t.Errorf("lora_reserved_bytes = %d, want > 0 when profiling with adapters", pm.PerGPU.LoRAReserved)
			}
			if !c.wantLoRA && pm.PerGPU.LoRAReserved != 0 {
				t.Errorf("lora_reserved_bytes = %d, want 0 when kv_cache_memory_bytes is stated", pm.PerGPU.LoRAReserved)
			}
			if c.wantKVPool > 0 && pm.PerGPU.KVPool != c.wantKVPool {
				t.Errorf("kv_pool_bytes = %d, want stated %d", pm.PerGPU.KVPool, c.wantKVPool)
			}
			if got := pm.PerGPU.partsSum(pm.CUDAGraphInBudget); got != pm.PerGPU.Budget {
				t.Errorf("parts add up to %d, budget is %d", got, pm.PerGPU.Budget)
			}
			if blocks := pm.PerGPU.KVPool / pm.KVBytesPerBlock; blocks != pm.NumGPUBlocks {
				t.Errorf("pool %d bytes / %d bytes per block = %d, num_gpu_blocks is %d",
					pm.PerGPU.KVPool, pm.KVBytesPerBlock, blocks, pm.NumGPUBlocks)
			}
			// On a stated kv_cache_memory_bytes run the engine does not take the CLI's LoRA
			// reservation either, so its kv_blocks matches num_gpu_blocks - 1.
			if !c.wantLoRA && pm.KVBlocks != pm.NumGPUBlocks-1 {
				t.Errorf("kv_blocks %d, want num_gpu_blocks %d - 1", pm.KVBlocks, pm.NumGPUBlocks)
			}
		})
	}
}

// poolKVBlocks attributes shared (prefill-decode) instances to the decode pool ("decode wins",
// matching cluster.DeploymentConfig.resolveConfigForRole), skips encode-only instances, and takes
// the smallest per-rank count across every instance in each pool.
func TestResult_MemoryPoolKVBlocksIncludesSharedInstances(t *testing.T) {
	d := newKernelDeployment(t, 7, nil)
	baseBlocks := d.Config.TotalKVBlocks
	if baseBlocks <= 100 {
		t.Fatalf("unexpectedly small fixture TotalKVBlocks = %d", baseBlocks)
	}
	baseFactory := compatEngineFactory(0)

	for name, c := range map[string]struct {
		prefill, decode, shared, encode int
		blocksByIndex                   []int64
		want                            map[string]int64
	}{
		"prefill and shared without pure decode": {
			prefill: 1, decode: 0, shared: 1, encode: 1,
			blocksByIndex: []int64{baseBlocks, baseBlocks - 10, baseBlocks - 20},
			want:          map[string]int64{"prefill": baseBlocks - 1, "decode": baseBlocks - 11},
		},
		"mixed pure decode and shared takes shared minimum": {
			prefill: 1, decode: 1, shared: 1, encode: 0,
			blocksByIndex: []int64{baseBlocks, baseBlocks - 5, baseBlocks - 25},
			want:          map[string]int64{"prefill": baseBlocks - 1, "decode": baseBlocks - 26},
		},
		"shared only": {
			prefill: 0, decode: 0, shared: 2, encode: 0,
			blocksByIndex: []int64{baseBlocks - 3, baseBlocks - 17},
			want:          map[string]int64{"decode": baseBlocks - 18},
		},
	} {
		t.Run(name, func(t *testing.T) {
			cfg := deploymentOf(d.Config)
			cfg.NumInstances = c.prefill + c.decode + c.shared + c.encode
			cfg.PrefillInstances = c.prefill
			cfg.DecodeInstances = c.decode
			cfg.SharedInstances = c.shared
			cfg.EncodeInstances = c.encode
			cfg.InstanceEndpoint = func(cluster.InstanceID) plan.Endpoint { return plan.Endpoint{} }
			cfg.NewEngine = func(index int, ic sim.InstanceConfig) (*sim.EngineDriver, error) {
				ec := engineConfigIn(ic)
				ec.TotalKVBlocks = c.blocksByIndex[index]
				return baseFactory(index, instanceConfigOf(ec))
			}
			cs := cluster.NewClusterSimulator(cfg, cluster.NewSliceRequestSource(nil), nil)
			got := poolKVBlocks(cs)
			if !reflect.DeepEqual(got, c.want) {
				t.Errorf("poolKVBlocks() = %v, want %v", got, c.want)
			}
		})
	}
}

// The README's memory paragraph names the block and a set of its keys. Every backticked field
// name in it must be a key the block emits, so a renamed key fails here rather than leaving the
// prose naming a field a client can no longer read (X26).
func TestResultMemoryDocumentedNamesExist(t *testing.T) {
	doc, err := os.ReadFile("../README.md")
	if err != nil {
		t.Fatal(err)
	}
	s := string(doc)
	const start = "Every Result carries each opened pool's memory"
	const end = "one replica."
	i := strings.Index(s, start)
	if i < 0 {
		t.Fatalf("README.md has no memory paragraph (%q)", start)
	}
	j := strings.Index(s[i:], end)
	if j < 0 {
		t.Fatalf("the memory paragraph does not end with %q", end)
	}
	para := s[i : i+j]

	names := map[string]bool{}
	for _, typ := range []reflect.Type{reflect.TypeOf(poolMemory{}), reflect.TypeOf(memoryBytes{})} {
		for n := 0; n < typ.NumField(); n++ {
			name, _, _ := strings.Cut(typ.Field(n).Tag.Get("json"), ",")
			if name != "" && name != "-" {
				names[name] = true
			}
		}
	}

	checked := 0
	for rest := para; ; {
		a := strings.Index(rest, "`")
		if a < 0 {
			break
		}
		rest = rest[a+1:]
		b := strings.Index(rest, "`")
		if b < 0 {
			break
		}
		name := rest[:b]
		rest = rest[b+1:]
		// A field name is a lower-case identifier with an underscore; the block's path and the
		// surrounding words are not.
		if !strings.Contains(name, "_") || strings.ContainsAny(name, ".<> ") || strings.ToLower(name) != name {
			continue
		}
		checked++
		if !names[name] {
			t.Errorf("the README names %q, which is not a key of reports.kernel.<role>.memory", name)
		}
	}
	if checked < 6 {
		t.Fatalf("non-vacuity: checked %d documented field names, want at least 6", checked)
	}
}
