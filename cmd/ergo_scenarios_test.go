package cmd

import (
	"encoding/json"
	"path/filepath"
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
	files, err := filepath.Glob(filepath.Join(ergoScenarios, "*.yaml"))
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
