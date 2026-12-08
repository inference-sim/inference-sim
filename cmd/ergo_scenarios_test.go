package cmd

import (
	"encoding/json"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"

	blisvllm "github.com/inference-sim/inference-sim/engines/vllm"
)

// ergoScenarios is the directory of the Amazon Ergo GB200 scenarios: the recipe's presets
// gb200_dep2_tp4 (Ergo) and gb200_dep4_tp4 (Ergo-mxfp8, Ergo-bf16), each with and without the
// DSpark drafter, at recipes/models/Amazon-FMR/Ergo.yaml@3b3ffc97 minus what vLLM 3b3ffc97 refuses
// (tracking issue #2889).
const ergoScenarios = "../testdata/scenarios/ergo"

// Each Ergo GB200 scenario runs at the pin: it serves requests, and its Result names the vLLM
// commit the engine models (GOAL Done-when 6).
func TestErgoScenariosRunAtThePin(t *testing.T) {
	files, err := pinErgoScenarios()
	if err != nil || len(files) != 6 {
		t.Fatalf("non-vacuity: want the six Ergo scenarios in %s, have %d (%v)", ergoScenarios, len(files), err)
	}
	for _, f := range files {
		t.Run(filepath.Base(f), func(t *testing.T) {
			stdout, stderr, err := runKernelCLI(t, "run", "--scenarios", ergoScenarios, "--scenario", filepath.Base(f),
				"--rate", "2", "--num-requests", "20", "--seed", "3")
			if err != nil {
				t.Fatalf("%v\n%s", err, lastLines(stderr, 5))
			}
			var doc struct {
				Engine struct {
					Commit string `json:"commit"`
				} `json:"engine"`
			}
			if err := json.Unmarshal([]byte(stdout), &doc); err != nil {
				t.Fatal(err)
			}
			if doc.Engine.Commit != blisvllm.BehaviourCommit {
				t.Errorf("engine.commit %q, want the pin %q", doc.Engine.Commit, blisvllm.BehaviourCommit)
			}
			if o := parseCapOut(t, stdout); o.num("completed_requests") <= 0 {
				t.Errorf("%s started but served no request", f)
			}
		})
	}
}

// An Ergo DSpark run and the replay of its exported trace give one Result (INV-13).
func TestErgoDSparkRunAndReplayAgree(t *testing.T) {
	capRunReplay(t, []string{"--scenarios", ergoScenarios, "--scenario", "ergo-mxfp8-gb200-dep4-tp4-dspark.yaml"},
		[]string{"--rate", "2", "--num-requests", "20", "--seed", "3"}, nil)
}

// pinErgoScenarios are the Ergo scenarios that run the pin: every file but the opt-in variants, which
// name a vLLM build in their file name (-pr<N>.yaml).
func pinErgoScenarios() ([]string, error) {
	all, err := filepath.Glob(filepath.Join(ergoScenarios, "*.yaml"))
	var pin []string
	for _, f := range all {
		if !strings.Contains(filepath.Base(f), "-pr") {
			pin = append(pin, f)
		}
	}
	return pin, err
}

// Each opt-in Ergo variant runs on its named build (engineconfig.LookupBuild): it serves requests, and
// its Result records the build in the resolved deployment.
func TestErgoOptInScenariosRunOnTheirBuild(t *testing.T) {
	want := map[string]string{
		"ergo-gb200-dep2-tp4-dspark-pr72024.yaml":       "pr-72024",
		"ergo-gb200-dep2-tp4-pr71223.yaml":              "pr-71223",
		"ergo-gb200-dep2-tp4-dspark-pr71223.yaml":       "pr-71223",
		"ergo-mxfp8-gb200-dep4-tp4-pr71223.yaml":        "pr-71223",
		"ergo-mxfp8-gb200-dep4-tp4-dspark-pr71223.yaml": "pr-71223",
		"ergo-bf16-gb200-dep4-tp4-pr71223.yaml":         "pr-71223",
		"ergo-bf16-gb200-dep4-tp4-dspark-pr71223.yaml":  "pr-71223",
	}
	files, err := filepath.Glob(filepath.Join(ergoScenarios, "*-pr*.yaml"))
	if err != nil || len(files) != len(want) {
		t.Fatalf("non-vacuity: want the %d opt-in Ergo scenarios, have %d (%v)", len(want), len(files), err)
	}
	for _, f := range files {
		name := filepath.Base(f)
		t.Run(name, func(t *testing.T) {
			build, ok := want[name]
			if !ok {
				t.Fatalf("%s is not a known opt-in variant", name)
			}
			stdout, stderr, err := runKernelCLI(t, "run", "--scenarios", ergoScenarios, "--scenario", name,
				"--rate", "2", "--num-requests", "20", "--seed", "3")
			if err != nil {
				t.Fatalf("%v\n%s", err, lastLines(stderr, 5))
			}
			if !strings.Contains(stdout, "vllm_build: "+build) && !strings.Contains(stdout, `"vllm_build": "`+build+`"`) &&
				!strings.Contains(stdout, `vllm_build: `+build) {
				t.Errorf("the Result does not record vllm_build %s", build)
			}
			if o := parseCapOut(t, stdout); o.num("completed_requests") <= 0 {
				t.Errorf("%s started but served no request", name)
			}
		})
	}
}

// Dropping vllm_build from an opt-in variant runs the pin, which refuses the build-only setting with
// its own message: the feature runs only on the build that has it.
func TestErgoOptInSettingsAreRefusedAtThePin(t *testing.T) {
	dir := t.TempDir()
	if err := os.CopyFS(dir, os.DirFS(ergoScenarios)); err != nil {
		t.Fatal(err)
	}
	cases := map[string]string{
		"ergo-gb200-dep2-tp4-dspark-pr72024.yaml": "--draft-kv-pool is not a vLLM 3b3ffc97 flag",
		"ergo-gb200-dep2-tp4-pr71223.yaml":        "moe_backend='deep_gemm_mega_moe' is not supported for MXFP4 MoE.",
		"ergo-mxfp8-gb200-dep4-tp4-pr71223.yaml":  "moe_backend='deep_gemm_mega_moe' is not supported for MXFP8 MoE.",
		"ergo-bf16-gb200-dep4-tp4-pr71223.yaml":   "moe_backend='deep_gemm_mega_moe' is not supported for MXFP8 MoE.",
	}
	for name, msg := range cases {
		t.Run(name, func(t *testing.T) {
			f := filepath.Join(dir, name)
			raw, err := os.ReadFile(f)
			if err != nil {
				t.Fatal(err)
			}
			pin := regexp.MustCompile(`(?m)^\s*vllm_build: .*\n`).ReplaceAll(raw, nil)
			if len(pin) == len(raw) {
				t.Fatalf("%s states no vllm_build", name)
			}
			if err := os.WriteFile(f, pin, 0o644); err != nil {
				t.Fatal(err)
			}
			_, stderr, err := runKernelCLI(t, "run", "--scenarios", dir, "--scenario", name,
				"--rate", "2", "--num-requests", "4", "--seed", "3")
			if err == nil || !strings.Contains(stderr, msg) {
				t.Fatalf("without vllm_build %s must be refused with %q; err %v\n%s", name, msg, err, lastLines(stderr, 5))
			}
		})
	}
}
