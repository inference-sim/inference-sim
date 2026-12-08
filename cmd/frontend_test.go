package cmd

import (
	"testing"

	"github.com/spf13/cobra"
)

// The front-end flags default to vLLM's settings at the pin (INV-R1): four render threads per
// API server for a generative runner (renderer_num_workers unset resolves to
// DEFAULT_RENDERER_NUM_WORKERS = 4, vllm/config/model.py:87, 754-757@3b3ffc97; vLLM 93bb688f48
// #69041 raised it from 1) and vLLM's per-mode API-server count (0 here, resolved per endpoint).
func TestFrontendFlagsDefaultToVLLMs(t *testing.T) {
	for _, c := range []*cobra.Command{runCmd, replayCmd} {
		for name, want := range map[string]string{"renderer-num-workers": "4", "api-server-count": "0"} {
			f := c.Flags().Lookup(name)
			if f == nil {
				t.Fatalf("%s has no --%s", c.Name(), name)
			}
			if f.DefValue != want {
				t.Errorf("%s --%s defaults to %s, want vLLM's %s", c.Name(), name, f.DefValue, want)
			}
		}
	}
	defer func(w, a int) { rendererNumWorkers, apiServerCount = w, a }(rendererNumWorkers, apiServerCount)
	rendererNumWorkers, apiServerCount = 2, 3
	if got := frontendConfigFromCLI(); got.RendererNumWorkers != 2 || got.APIServerCount != 3 {
		t.Errorf("frontendConfigFromCLI = %+v, want the flags' values", got)
	}
}
