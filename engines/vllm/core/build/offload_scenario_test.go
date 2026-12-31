// Moved from inference-sim/cmd/kv_offload_scenario_test.go at ace1528fe4bba59e510eda48e80ee9b8142ea982.

package build

import (
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/core/engineconfig"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
)

// The mapping: a cpu_dram tier of N bytes, with the OffloadingConnector, either of its specs
// and LRU, resolves to exactly the config a kv_offload file of cpu_bytes_to_use N does --
// vLLM's defaults applied to everything else alike.
func TestKVOffloadFromDeployment_ResolvesAsTheEquivalentFile(t *testing.T) {
	const n = int64(1) << 40
	for _, o := range []deployment.Offload{
		{Tiers: []deployment.Tier{{Device: "cpu_dram", Bytes: n}}},
		{Tiers: []deployment.Tier{{Device: "cpu_dram", Bytes: n}}, Connector: "OffloadingConnector",
			Spec: "TieringOffloadingSpec", EvictionPolicy: "lru"},
		{Tiers: []deployment.Tier{{Device: "cpu_dram", Bytes: n}}, Spec: "CPUOffloadingSpec"},
	} {
		block, err := KVOffloadBlockFromDeployment(&o)
		if err != nil {
			t.Fatalf("%+v: %v", o, err)
		}
		got, err := ResolveKVOffload(block, nil, 64)
		if err != nil {
			t.Fatal(err)
		}
		file, err := ParseKVOffloadBytes([]byte("kv_offload:\n  cpu_bytes_to_use: 1099511627776\n"))
		if err != nil {
			t.Fatal(err)
		}
		want, err := ResolveKVOffload(file.KVOffload, nil, 64)
		if err != nil {
			t.Fatal(err)
		}
		if !reflect.DeepEqual(got, want) {
			t.Errorf("%+v resolves to %+v, the equivalent file to %+v", o, got, want)
		}
		if d := OffloadConfigDiff(got, want); d != "" {
			t.Errorf("OffloadConfigDiff reports %q for equal configs", d)
		}
	}
}

// The default OffloadingConnector accepts a chunk width in GPU blocks. A file
// can supply an omitted width or restate it in tokens, but cannot override it.
func TestKVOffloadFromDeployment_BlocksPerChunk(t *testing.T) {
	o := &deployment.Offload{Tiers: []deployment.Tier{{Device: OffloadCPUTier, Bytes: 1 << 30}}}
	file := filepath.Join(t.TempDir(), "offload.yaml")
	if err := os.WriteFile(file, []byte("kv_offload:\n  cpu_bytes_to_use: 1073741824\n  block_size: 64\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name   string
		blocks int
		path   string
		want   int64
	}{
		{"default", 0, "", 1},
		{"file supplies width", 0, file, 4},
		{"scenario alone", 4, "", 4},
		{"file restates width", 4, file, 4},
	} {
		t.Run(tc.name, func(t *testing.T) {
			scenario := *o
			if tc.blocks != 0 {
				scenario.ConnectorOptions = connectorOptions(engineconfig.ConnectorOptions{BlocksPerChunk: tc.blocks})
			}
			cfg, err := ResolveKVOffloadConfig("s.yaml", &scenario, tc.path, 16, nil)
			if err != nil || cfg.BlocksPerChunk != tc.want || cfg.BlockSize != 16*tc.want || cfg.TokensPerHash != 16 {
				t.Fatalf("got %+v, %v, want %d blocks per chunk and one per hash", cfg, err, tc.want)
			}
		})
	}
	o.ConnectorOptions = connectorOptions(engineconfig.ConnectorOptions{BlocksPerChunk: 4, OffloadPromptOnly: ptrBool(false)})
	if cfg, err := ResolveKVOffloadConfig("s.yaml", o, "", 16, nil); err != nil || cfg.BlocksPerChunk != 4 || cfg.OffloadPromptOnly {
		t.Errorf("combined options: got %+v, %v, want four blocks per chunk and offload_prompt_only false", cfg, err)
	}
	o.ConnectorOptions = connectorOptions(engineconfig.ConnectorOptions{BlocksPerChunk: 1})
	if _, err := ResolveKVOffloadConfig("s.yaml", o, file, 16, nil); err == nil || !strings.Contains(err.Error(), "BlocksPerChunk") {
		t.Errorf("a file overriding an explicit one-block chunk: %v, want the width conflict", err)
	}
}

// Every field the model does not implement is refused by name.
func TestKVOffloadFromDeployment_RefusesWhatTheModelDoesNotImplement(t *testing.T) {
	cpu := []deployment.Tier{{Device: "cpu_dram", Bytes: 1 << 30}}
	for _, tc := range []struct {
		name string
		o    deployment.Offload
		want string
	}{
		{"LMCache", deployment.Offload{Tiers: cpu, Connector: "LMCacheConnectorV1"}, "offload.connector"},
		{"an unknown spec", deployment.Offload{Tiers: cpu, Spec: "MySpec"}, "offload.spec"},
		{"a prefetch depth", deployment.Offload{Tiers: cpu, PrefetchDepth: 2}, "offload.prefetch_depth"},
		{"a secondary tier without the tiering spec", deployment.Offload{Tiers: append(cpu, deployment.Tier{Device: "nvme_gen4", Bytes: 1 << 40})}, `offload.tiers[1] ("nvme_gen4")`},
		{"no CPU tier", deployment.Offload{Spec: "TieringOffloadingSpec", Tiers: []deployment.Tier{{Device: "nvme_gen4", Bytes: 1 << 40}}}, "offload.tiers[0]"},
		{"blocks_per_chunk on the simple connector", deployment.Offload{Tiers: cpu, Connector: SimpleConnector,
			ConnectorOptions: connectorOptions(engineconfig.ConnectorOptions{BlocksPerChunk: 4})}, "offload.connector_options.blocks_per_chunk"},
		{"lazy_offload on the simple connector", deployment.Offload{Tiers: cpu, Connector: SimpleConnector,
			ConnectorOptions: connectorOptions(engineconfig.ConnectorOptions{LazyOffload: ptrBool(true)})}, "offload.connector_options (lazy_offload)"},
		{"every option", deployment.Offload{Tiers: cpu, ConnectorOptions: connectorOptions(engineconfig.ConnectorOptions{
			LoadAsync: ptrBool(true), LookupAsync: ptrBool(false), EnableOffload: ptrBool(true),
			EnableCrossLayersBlocks: ptrBool(true), LazyOffload: ptrBool(false), BlocksPerChunk: 2,
			KVLoadFailurePolicy: "recompute", OffloadPromptOnly: ptrBool(false)})},
			"offload.connector_options (load_async, lookup_async, enable_offload, enable_cross_layers_blocks, lazy_offload, kv_load_failure_policy)"},
		{"an empty block", deployment.Offload{Tiers: cpu, ConnectorOptions: connectorOptions(engineconfig.ConnectorOptions{})}, "offload.connector_options (an empty block)"},
		{"offload_prompt_only on the simple connector", deployment.Offload{Tiers: cpu, Connector: SimpleConnector,
			ConnectorOptions: connectorOptions(engineconfig.ConnectorOptions{OffloadPromptOnly: ptrBool(false)})}, "offload_prompt_only is an OffloadingConnector option"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, err := KVOffloadBlockFromDeployment(&tc.o)
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("err = %v, want one naming %s", err, tc.want)
			}
		})
	}
	// The scenario's path to the engine refuses them too, naming the scenario.
	if _, err := ResolveKVOffloadConfig("s.yaml", &deployment.Offload{Tiers: cpu,
		ConnectorOptions: connectorOptions(engineconfig.ConnectorOptions{LoadAsync: ptrBool(true)})}, "", 16, nil); err == nil ||
		!strings.Contains(err.Error(), `scenario "s.yaml"`) || !strings.Contains(err.Error(), "offload.connector_options") {
		t.Errorf("ResolveKVOffloadConfig: err = %v, want the connector_options refusal naming the scenario", err)
	}
	// arc is the OffloadingConnector's second in-tree policy (#2481), modelled by the cache: the
	// shared resolver accepts it and carries it to the connector.
	block, err := KVOffloadBlockFromDeployment(&deployment.Offload{Tiers: cpu, EvictionPolicy: "arc"})
	if err != nil {
		t.Fatal(err)
	}
	if cfg, err := ResolveKVOffload(block, nil, 64); err != nil || cfg.EvictionPolicy != "arc" {
		t.Fatalf("arc: cfg.EvictionPolicy = %q, err = %v, want arc accepted", cfg.EvictionPolicy, err)
	}
	// A policy that is neither lru nor arc is still refused, naming eviction_policy.
	fifo, err := KVOffloadBlockFromDeployment(&deployment.Offload{Tiers: cpu, EvictionPolicy: "fifo"})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := ResolveKVOffload(fifo, nil, 64); err == nil || !strings.Contains(err.Error(), "eviction_policy") {
		t.Fatalf("fifo: err = %v, want the eviction_policy refusal", err)
	}
	// Two configs that differ are reported field by field.
	a, _ := ResolveKVOffload(&KVOffloadBlock{CPUBytesToUse: ptrInt64(1 << 30)}, nil, 64)
	b, _ := ResolveKVOffload(&KVOffloadBlock{CPUBytesToUse: ptrInt64(2 << 30)}, nil, 64)
	if d := OffloadConfigDiff(a, b); !strings.Contains(d, "CPUBytesToUse") || strings.Contains(d, "BlockSize") {
		t.Fatalf("diff = %q, want exactly CPUBytesToUse", d)
	}
}

// The OffloadingConnector's offload_prompt_only, stated in the scenario, resolves as the
// equivalent kv_offload file does, for either value; unstated it is vLLM's default, true.
func TestKVOffloadFromDeployment_OffloadPromptOnly(t *testing.T) {
	cpu := []deployment.Tier{{Device: "cpu_dram", Bytes: 1 << 30}}
	for _, v := range []bool{false, true} {
		o := deployment.Offload{Tiers: cpu, ConnectorOptions: connectorOptions(engineconfig.ConnectorOptions{OffloadPromptOnly: ptrBool(v)})}
		block, err := KVOffloadBlockFromDeployment(&o)
		if err != nil {
			t.Fatalf("offload_prompt_only %v: %v", v, err)
		}
		got, err := ResolveKVOffload(block, nil, 64)
		if err != nil {
			t.Fatal(err)
		}
		file, err := ParseKVOffloadBytes([]byte(fmt.Sprintf("kv_offload:\n  cpu_bytes_to_use: 1073741824\n  offload_prompt_only: %v\n", v)))
		if err != nil {
			t.Fatal(err)
		}
		want, err := ResolveKVOffload(file.KVOffload, nil, 64)
		if err != nil {
			t.Fatal(err)
		}
		if got.OffloadPromptOnly != v || !reflect.DeepEqual(got, want) {
			t.Errorf("offload_prompt_only %v resolves to %+v, the equivalent file to %+v", v, got, want)
		}
	}
	block, err := KVOffloadBlockFromDeployment(&deployment.Offload{Tiers: cpu})
	if err != nil {
		t.Fatal(err)
	}
	if got, err := ResolveKVOffload(block, nil, 64); err != nil || !got.OffloadPromptOnly {
		t.Errorf("unstated offload_prompt_only resolves to %v (%v), want vLLM's default, true", got.OffloadPromptOnly, err)
	}
}

func ptrInt64(v int64) *int64 { return &v }

func ptrBool(v bool) *bool { return &v }

// A secondary tier in the scenario is vLLM's fs tier behind the CPU tier, as a
// TieringOffloadingSpec secondary_tiers [{type: fs, root_dir}] entry runs it: the device class
// prices it, vLLM's 16+16 thread defaults serve it, it runs O_DIRECT, and it holds the stated
// bytes. It resolves as the equivalent kv_offload file does.
func TestKVOffloadFromDeployment_ASecondaryTierIsTheFSTier(t *testing.T) {
	o := deployment.Offload{Spec: "TieringOffloadingSpec", Tiers: []deployment.Tier{
		{Device: "cpu_dram", Bytes: 1 << 30}, {Device: "nvme_gen4", Bytes: 1 << 40}}}
	block, err := KVOffloadBlockFromDeployment(&o)
	if err != nil {
		t.Fatal(err)
	}
	devices := map[string]KVOffloadDevice{"nvme_gen4": {ReadBandwidth: 7000, WriteBandwidth: 5000, BaseLatency: 80}}
	got, err := ResolveKVOffload(block, devices, 64)
	if err != nil {
		t.Fatal(err)
	}
	file, err := ParseKVOffloadBytes([]byte("kv_offload:\n  cpu_bytes_to_use: 1073741824\n  secondary_tiers:\n" +
		"    - {type: fs, root_dir: " + fsTierRoot + ", direct_io: true, device_class: nvme_gen4, capacity_bytes: 1099511627776}\n"))
	if err != nil {
		t.Fatal(err)
	}
	want, err := ResolveKVOffload(file.KVOffload, devices, 64)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("scenario tier resolves to %+v, the equivalent file to %+v", got, want)
	}
	if tier := got.Tiers[0]; tier.NReadThreads != 16 || tier.NWriteThreads != 16 || !tier.DirectIO || tier.CapacityBytes != 1<<40 {
		t.Fatalf("fs tier %+v: want 16+16 threads, O_DIRECT, 1 TiB", tier)
	}
}

// connectorOptions is an offload's connector options as a deployment holds them, unopened.
func connectorOptions(c engineconfig.ConnectorOptions) deployment.EngineBlock {
	b, err := engineconfig.EncodeConnectorOptions(&c)
	if err != nil {
		panic(err)
	}
	return b
}
