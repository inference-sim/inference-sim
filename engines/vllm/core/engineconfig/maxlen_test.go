// Original to blis-vllm.

package engineconfig

import (
	"path/filepath"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts"
)

func catalogGraphs(t *testing.T) map[string]string {
	t.Helper()
	paths, err := filepath.Glob("../../../../substrate/catalog/models/*/graph.yaml")
	if err != nil || len(paths) == 0 {
		t.Fatalf("no catalog graphs: %v", err)
	}
	out := map[string]string{}
	for _, p := range paths {
		out[filepath.Base(filepath.Dir(p))] = p
	}
	return out
}

// vLLM derives max_model_len from the checkpoint's position facts (_get_and_verify_max_len,
// vllm/config/model.py:2833-2966@3b3ffc97). Every graph whose deriver wrote a context_window took
// it by that same rule, so the rule over the graph's position facts gives that window, and the
// window an unstated max_model_len takes, for every one of them: no price moves.
func TestVLLMsWindowFromPositionFactsIsTheWindowTheGraphStated(t *testing.T) {
	stated := 0
	for name, path := range catalogGraphs(t) {
		g, err := contracts.LoadModelGraph(path)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if g.Global.Positions == nil {
			t.Errorf("%s: the graph states no position facts", name)
			continue
		}
		if g.Global.ContextWindow < 1 {
			continue
		}
		stated++
		cw, dw := g.Global.ContextWindow, g.Global.DefaultWindow()
		g.Global.ContextWindow, g.Global.DefaultContextWindow = 0, 0
		derived, def, ok := MaxModelLenWindow(g)
		if !ok || derived != cw || def != dw {
			t.Errorf("%s: vLLM's window from the position facts is %d (default %d); the graph stated %d (default %d)",
				name, derived, def, cw, dw)
		}
	}
	if stated == 0 {
		t.Fatal("no graph states a context window to compare with")
	}
}

// Graphs whose deriver wrote no window: vLLM's rule now derives one. glm-5.1-nvfp4 states
// max_position_embeddings 202752 with a default rope block; codellama-34b states 16384 and no
// block; inkling-2-small states only model_max_length, which wins (the Command-R override). A
// stated max_model_len above the derived window is refused unless model_max_length admits it.
func TestVLLMDerivesTheWindowOfAGraphWithoutOne(t *testing.T) {
	graphs := catalogGraphs(t)
	for _, c := range []struct {
		model string
		want  int
	}{{"glm-5.1-nvfp4", 202752}, {"codellama-34b-instruct-hf", 16384}, {"inkling-2-small", 1048576}} {
		g, err := contracts.LoadModelGraph(graphs[c.model])
		if err != nil {
			t.Fatalf("%s: %v", c.model, err)
		}
		derived, def, ok := MaxModelLenWindow(g)
		if !ok || derived != c.want || def != c.want {
			t.Errorf("%s: window %d (default %d, stated %v), want %d", c.model, derived, def, ok, c.want)
		}
		if a, _ := AdmitsMaxModelLen(g, c.want); !a {
			t.Errorf("%s: max_model_len %d, the derived window, is refused", c.model, c.want)
		}
		if a, _ := AdmitsMaxModelLen(g, c.want+1); a {
			t.Errorf("%s: max_model_len %d, above the derived window, is admitted", c.model, c.want+1)
		}
	}
}
