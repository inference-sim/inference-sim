package cmd

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

const adaptiveAcceptanceLegEnv = "BLIS_ADAPTIVE_ACCEPTANCE_LEG"

// beamAdaptiveScenario is Beam's vLLM recipe on gb200-nvl72 (recipes/models/reflection/
// Beam-1.0-501B-A23B.yaml@3b3ffc97): NVFP4 TP4, fp8 KV, the Beam parsers, and DFlash2 with
// adaptive verification, the recipe's default mode. It states no acceptance and no block_size.
const beamAdaptiveScenario = `kind: Scenario
name: beam-adaptive-cli
engine: {kind: vllm}
model: beam-1.0-501b-a23b-nvfp4
coefficients: [cost-model-primitives, cost-model-collectives, cost-model-host-overheads, cost-model-attention, cost-model-recurrent, cost-model-memory, cost-model-fabric]
cluster:
  hardware: gb200-nvl72
  fabric: ib-400g
  nodes: 1
---
kind: Deployment
name: beam-adaptive-cli
pools:
  - role: colocated
    nodes: 1
    parallel: {"tp": 4, "pp": 1, "dp": 1}
    engine:
      kv_cache_dtype: "fp8"
      reasoning_parser: "beam"
      enable_auto_tool_choice: true
      tool_call_parser: "beam"
      speculative_config: {"method": "dflash", "model": "beam-1.0-501b-a23b-dflash2", "num_speculative_tokens": 7, "attention_backend": "FLASH_ATTN", "enable_adaptive_verification": true}
`

// TestAdaptiveAcceptanceLeg is the re-exec target of TestAdaptivePoolTakesTheCommandLinesSelectors.
func TestAdaptiveAcceptanceLeg(t *testing.T) {
	dir := os.Getenv(adaptiveAcceptanceLegEnv)
	if dir == "" {
		t.Skip("re-exec target only; driven by TestAdaptivePoolTakesTheCommandLinesSelectors")
	}
	rootCmd.SetArgs([]string{"run", "--num-requests", "5", "--rate", "2", "--seed", "42",
		"--scenarios", dir, "--scenario", "beam-adaptive-cli.yaml", "--defaults-filepath", "../defaults.yaml",
		"--speculative-thinking", "on", "--speculative-category", "coding"})
	if err := rootCmd.Execute(); err != nil {
		os.Exit(1)
	}
	os.Exit(0)
}

// An adaptive pool resolves its acceptance when it opens (kernelmodel resolveAcceptance), so the
// command line's thinking mode and category reach it before the first pool opens
// (setCommandLineAcceptanceOverrides, cmd/root.go). Without that, the run is refused with "the
// workload states no thinking mode" although both flags are given.
func TestAdaptivePoolTakesTheCommandLinesSelectors(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "beam-adaptive-cli.yaml"), []byte(beamAdaptiveScenario), 0o644); err != nil {
		t.Fatal(err)
	}
	cmd := exec.Command(os.Args[0], "-test.run=^TestAdaptiveAcceptanceLeg$")
	cmd.Env = append(os.Environ(), adaptiveAcceptanceLegEnv+"="+dir, catalogEnvVar+"=")
	var out, errBuf strings.Builder
	cmd.Stdout, cmd.Stderr = &out, &errBuf
	if err := cmd.Run(); err != nil {
		t.Fatalf("the adaptive DFlash2 run with --speculative-thinking on --speculative-category coding failed: %v\n%s",
			err, lastLines(errBuf.String(), 5))
	}
	if !strings.Contains(out.String(), "reflection-beam-dflash2") {
		t.Errorf("the Result names no reflection-beam-dflash2 acceptance profile:\n%s", lastLines(out.String(), 5))
	}
}
