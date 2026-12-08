// Original to blis-sglang.

package sglangengine

import (
	"testing"

	"github.com/inference-sim/inference-sim/engines/sglang/config"
)

// EAGLE3 drafts with a separate head checkpoint: the pool names the catalog drafter its
// speculative_draft_model_path ends in (here eagle3-gpt-oss-120b-bf16) so the cost model prices that
// drafter's graph; without a path it reads the target's own speculator, as before.
func TestEagle3NamesItsCatalogDrafter(t *testing.T) {
	str := func(s string) *string { return &s }
	a := &config.ServerArgs{SpeculativeAlgorithm: str("EAGLE3")}
	if d := draftingOf(a, nil); d.Drafter != "" || d.Method != "mtp" {
		t.Errorf("EAGLE3 without a draft path: method %q drafter %q, want the target's own (mtp, none)", d.Method, d.Drafter)
	}
	a.SpeculativeDraftModelPath = str("lmsys/EAGLE3-gpt-oss-120b-bf16")
	if d := draftingOf(a, nil); d.Drafter != "eagle3-gpt-oss-120b-bf16" || d.Method != "eagle3" {
		t.Errorf("EAGLE3 with a draft path: method %q drafter %q, want eagle3 and eagle3-gpt-oss-120b-bf16", d.Method, d.Drafter)
	}
}
