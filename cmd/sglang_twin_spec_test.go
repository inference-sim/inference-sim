package cmd

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"gopkg.in/yaml.v3"
)

// adoptSGLangTwin states, in the vLLM-form twin the host reads, the drafter an SGLang block names.
// A DSpark or DFlash block drafts with a separate checkpoint, so the twin names its method and the
// catalog drafter whose repository's basename is the path's; an EAGLE block keeps the target's own
// speculator. Without it the host asked the target's graph for a speculator and refused the scenario
// with "a mtp drafter's KV layers ... are not mapped" (#2489).
func TestSGLangTwinNamesTheDrafterABlockDrafts(t *testing.T) {
	cases := []struct {
		name, block, wantMethod, wantModel string
	}{
		{"EAGLE keeps the target's speculator", `speculative_algorithm: EAGLE
      speculative_num_steps: 3
      speculative_eagle_topk: 1
      speculative_num_draft_tokens: 4`, "mtp", ""},
		{"DSPARK names its drafter", `speculative_algorithm: DSPARK
      speculative_draft_model_path: MiniMaxAI/MiniMax-M3.1-Flash-DSpark
      speculative_num_draft_tokens: 4`, "dspark", "minimax-m3.1-flash-dspark"},
		{"DFLASH names its drafter", `speculative_algorithm: DFLASH
      speculative_draft_model_path: RadixArk/Muse-Spark-Open-DFlash2
      speculative_num_draft_tokens: 4`, "dflash", "muse-spark-open-dflash2"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			dir := t.TempDir()
			doc := `kind: Scenario
name: twin
engine: {kind: sglang}
model: minimax-m3.1-flash
cluster: {hardware: gb300, nodes: 1}
---
kind: Deployment
name: twin
pools:
  - role: colocated
    nodes: 1
    parallel: {tp: 4, pp: 1, dp: 1}
    engine:
      context_length: 262144
      ` + c.block + "\n"
			if err := os.WriteFile(filepath.Join(dir, "twin.yaml"), []byte(doc), 0o644); err != nil {
				t.Fatal(err)
			}
			saveDir, saveName, saveReal := kernelScenarioDir, kernelScenario, sglangRealScenario
			t.Cleanup(func() { kernelScenarioDir, kernelScenario, sglangRealScenario = saveDir, saveName, saveReal })
			kernelScenarioDir, kernelScenario, sglangRealScenario = dir, "twin.yaml", ""
			if err := adoptSGLangTwin(); err != nil {
				t.Fatal(err)
			}
			raw, err := os.ReadFile(filepath.Join(kernelScenarioDir, kernelScenario))
			if err != nil {
				t.Fatal(err)
			}
			var spec map[string]any
			dec := yaml.NewDecoder(strings.NewReader(string(raw)))
			for {
				var d map[string]any
				if err := dec.Decode(&d); err != nil {
					break
				}
				if d["kind"] != "Deployment" {
					continue
				}
				pools := d["pools"].([]any)
				eng := pools[0].(map[string]any)["engine"].(map[string]any)
				spec, _ = eng["speculative_config"].(map[string]any)
			}
			if spec == nil {
				t.Fatal("the twin states no speculative_config")
			}
			if spec["method"] != c.wantMethod {
				t.Errorf("method %v, want %s", spec["method"], c.wantMethod)
			}
			got, _ := spec["model"].(string)
			if got != c.wantModel {
				t.Errorf("draft model %q, want %q", got, c.wantModel)
			}
		})
	}
}
