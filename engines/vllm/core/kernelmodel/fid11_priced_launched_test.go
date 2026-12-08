// Original to blis-vllm.

package kernelmodel

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"testing"
)

// Priced equals launched (design FID-11, T-M4): the work a step asks the cost model to price is
// the work vLLM's own model launches for that step. The launched side is
// oracle/fid11/launched.json, recorded by oracle/fid11/record.py: each catalog model built by
// vLLM's model code at the pinned commit, on meta tensors at tensor-parallel width 1 under a
// one-rank process group, on an H200, with the work per token, per sampling row and per attention
// layer read from the modules vLLM built. The priced side is the kernel's StepFLOPs over the
// same batch: every dense and expert matrix multiply, the head over the rows that sample, and
// each attention's two matmuls over the keys each query reads.
//
// Each model the record built is opened as BLIS opens it (one colocated pool, tp 1, H200) and
// priced on two steps: one prefill of 512 tokens, and a decode of four requests at a context of
// 1,000 tokens. The priced FLOPs must be within flopsTolerance of the launched ones.
//
// The record leaves out a model vLLM cannot build on a CPU (a kernel package it imports at build
// time with no stub, or a layer it selects from a CUDA probe the oracle does not restore); it is
// listed with its reason and counted, never compared. Elementwise work and recurrent mixers are
// not matrix multiplies and neither side counts them, so a model with recurrent layers is
// compared on its matrix multiplies alone.
const flopsTolerance = 0.01

// knownLaunchGaps are the models whose priced work differs from the launched work today, each with
// the measured cause. The list only shrinks: a listed model that matches fails, so its line goes
// with the fix.
var knownLaunchGaps = map[string]string{
	// vLLM's MXFP4 fused-MoE layer runs its experts at a hidden width padded from 2,880 to 3,072
	// (FusedMoEConfig.hidden_dim); the plan prices the unpadded width, 4.3 to 4.9% low.
	"gpt-oss-120b": "MXFP4 expert GEMMs priced at the unpadded hidden width",
}

type launchedRecord struct {
	Provenance struct {
		Engine string `json:"engine"`
		Commit string `json:"commit"`
		Chip   string `json:"chip"`
		TP     int    `json:"tp"`
	} `json:"provenance"`
	Models map[string]launchedModel `json:"models"`
}

type launchedModel struct {
	NotBuilt  string  `json:"not_built"`
	Dense     float64 `json:"dense_flops_per_token"`
	Experts   float64 `json:"expert_flops_per_token"`
	Head      float64 `json:"head_flops_per_row"`
	LeftOut   int     `json:"left_out_modules"`
	Attention []struct {
		QHeads   int `json:"q_heads"`
		HeadSize int `json:"head_size"`
		Window   int `json:"window"`
	} `json:"attention"`
}

// launched is the oracle's count for a batch: tokens through every linear and expert layer, the
// head over the sampling rows, and each attention layer's 4 x heads x head size per (query, key)
// pair it reads.
func (m launchedModel) launched(reqs []ReqShape) float64 {
	var tokens, rows float64
	for _, r := range reqs {
		tokens += float64(r.Scheduled)
		if r.Computed >= r.PromptLen {
			rows += float64(r.Scheduled)
		} else {
			rows++
		}
	}
	total := tokens*(m.Dense+m.Experts) + rows*m.Head
	for _, a := range m.Attention {
		var pairs float64
		for _, r := range reqs {
			pairs += oraclePairs(r.Computed, r.Scheduled, a.Window)
		}
		total += 4 * float64(a.QHeads) * float64(a.HeadSize) * pairs
	}
	return total
}

// oraclePairs is the (query, key) pairs a chunk of n tokens after c computed ones reads: each
// query reads every earlier key and its own, or the window's last w.
func oraclePairs(c, n, w int) float64 {
	var p float64
	for i := 0; i < n; i++ {
		keys := c + i + 1
		if w > 0 && keys > w {
			keys = w
		}
		p += float64(keys)
	}
	return p
}

func vllmPin(t *testing.T) string {
	t.Helper()
	var s struct {
		Engines []struct{ Kind, Commit string } `json:"engines"`
	}
	b, err := os.ReadFile(filepath.Join("..", "..", "..", "..", "stack.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(b, &s); err != nil {
		t.Fatal(err)
	}
	for _, e := range s.Engines {
		if e.Kind == "vllm" {
			return e.Commit
		}
	}
	t.Fatal("stack.json pins no vllm engine")
	return ""
}

func TestPricedEqualsLaunched_EachStepPricesTheWorkVLLMBuildsForIt(t *testing.T) {
	b, err := os.ReadFile(filepath.Join("..", "..", "oracle", "fid11", "launched.json"))
	if err != nil {
		t.Fatal(err)
	}
	var rec launchedRecord
	if err := json.Unmarshal(b, &rec); err != nil {
		t.Fatal(err)
	}
	if pin := vllmPin(t); rec.Provenance.Commit != pin {
		t.Fatalf("launched.json was recorded at vLLM %s; stack.json pins %s: re-record it (oracle/fid11/record.py)", rec.Provenance.Commit, pin)
	}
	dir := t.TempDir()
	repos := DefaultRepos()
	repos.Scenarios = dir
	steps := map[string][]ReqShape{
		"prefill of 512 tokens":                 {{Scheduled: 512, Computed: 0, PromptLen: 512}},
		"decode of 4 requests at 1,000 context": {{Scheduled: 1, Computed: 1000, PromptLen: 900}, {Scheduled: 1, Computed: 1000, PromptLen: 900}, {Scheduled: 1, Computed: 1000, PromptLen: 900}, {Scheduled: 1, Computed: 1000, PromptLen: 900}},
	}
	names := make([]string, 0, len(rec.Models))
	for n := range rec.Models {
		names = append(names, n)
	}
	sort.Strings(names)
	compared, notBuilt, notOpened := 0, 0, 0
	matched := map[string]bool{}
	for _, name := range names {
		lm := rec.Models[name]
		if lm.NotBuilt != "" {
			notBuilt++
			t.Logf("%s: not built by the oracle (%s)", name, lm.NotBuilt)
			continue
		}
		file := name + ".yaml"
		doc := fmt.Sprintf(`kind: Scenario
name: %[1]s
engine: {kind: vllm}
model: %[1]s
coefficients: [cost-model-primitives, cost-model-collectives, cost-model-host-overheads, cost-model-attention, cost-model-recurrent, cost-model-memory, cost-model-fabric]
cluster:
  hardware: h200
  fabric: ib-400g
  nodes: 1
  gpus_per_node: 8
---
kind: Deployment
name: %[1]s
pools:
  - role: colocated
    nodes: 1
    parallel: {tp: 1, pp: 1, dp: 1}
`, name)
		if err := os.WriteFile(filepath.Join(dir, file), []byte(doc), 0o644); err != nil {
			t.Fatal(err)
		}
		m, err := Open(file, repos)
		if err != nil {
			notOpened++
			t.Logf("%s: BLIS does not open it at tp 1 on an H200: %v", name, err)
			continue
		}
		compared++
		gap, listed := knownLaunchGaps[name]
		differs := false
		for step, reqs := range steps {
			priced, launched := m.StepFLOPsOfShapes(reqs), lm.launched(reqs)
			if rel := math.Abs(priced-launched) / launched; rel > flopsTolerance {
				differs = true
				if listed {
					t.Logf("%s, %s: known gap (%s): priced %.4g, launched %.4g", name, step, gap, priced, launched)
					continue
				}
				t.Errorf("%s, %s: priced %.4g FLOPs, vLLM launches %.4g (%.1f%% apart; dense %.4g, experts %.4g a token, head %.4g a row, %d attention layers)",
					name, step, priced, launched, 100*(priced-launched)/launched, lm.Dense, lm.Experts, lm.Head, len(lm.Attention))
			}
		}
		if !differs {
			matched[name] = true
		}
	}
	for name := range knownLaunchGaps {
		if _, ok := matched[name]; ok {
			t.Errorf("%s: listed in knownLaunchGaps (%s), now priced as launched: delete its line", name, knownLaunchGaps[name])
		}
	}
	t.Logf("%d models compared, %d not built by the oracle, %d not opened by BLIS at tp 1", compared, notBuilt, notOpened)
	if compared == 0 {
		t.Fatal("no model was compared")
	}
}
