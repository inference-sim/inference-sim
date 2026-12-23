// Original to blis-vllm.

package kernelmodel

import (
	"encoding/json"
	"os"
	"slices"
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/core/lowering"
	"github.com/inference-sim/inference-sim/engines/vllm/core/vllm"
)

// The block-size rows are keyed by attention shape (core/vllm BlockSizeShape), which the engine derives
// from a model's graph and the oracle from its config.json. Every catalog model of an architecture the
// oracle has a rule for has a shape. With BLIS_BLOCKSIZE_SHAPES set, the test writes each catalog model's
// architecture, shape and drafter shape there, for the oracle's check-shapes mode (oracle/blocksize), which
// CI runs to hold the two derivations equal.
func TestBlockSizeShapesOfTheCatalog(t *testing.T) {
	data := repos().Data
	archs := vllm.BlockSizeArchitectures()
	type entry struct {
		Architecture string                    `json:"architecture"`
		Shape        *vllm.BlockSizeShape      `json:"shape"`
		DraftShape   *vllm.BlockSizeDraftShape `json:"draft_shape"`
	}
	out := map[string]entry{}
	for _, name := range data.Models() {
		g, err := data.Model(name)
		if err != nil {
			t.Fatal(err)
		}
		e := entry{Architecture: architectureOf(g)}
		e.Shape = vllm.BlockSizeShapeOf(g, e.Architecture)
		if nonCausal, ok := lowering.DrafterNonCausal(name); ok {
			e.DraftShape = vllm.BlockSizeDraftShapeOf(g, nonCausal)
		}
		if slices.Contains(archs, e.Architecture) && e.Shape == nil {
			t.Errorf("%s is a %s, which the oracle has a rule for, but its graph gives no block-size shape", name, e.Architecture)
		}
		out[name] = e
	}
	if path := os.Getenv("BLIS_BLOCKSIZE_SHAPES"); path != "" {
		b, err := json.MarshalIndent(map[string]any{"models": out}, "", " ")
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
}
