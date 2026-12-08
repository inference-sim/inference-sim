package cmd

import (
	"strings"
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

// SGLang has no API-server settings, so an SGLang run refuses a front-end flag that states one:
// a render-thread count other than the default, --renderer-num-workers 1 included (the default
// before the pin's 4), or any API-server count. At the defaults there is nothing to refuse.
func TestSGLangRefusesAStatedFrontendSetting(t *testing.T) {
	saved := scenarioEngine
	defer func(w, a int) { rendererNumWorkers, apiServerCount, scenarioEngine = w, a, saved }(rendererNumWorkers, apiServerCount)
	scenarioEngine = engineRef{Kind: engineKindSGLang}
	for _, c := range []struct {
		workers, count int
		refused        bool
	}{
		{defaultRendererNumWorkers, 0, false},
		{1, 0, true},
		{defaultRendererNumWorkers, 2, true},
	} {
		rendererNumWorkers, apiServerCount = c.workers, c.count
		err := setEngineFrontend(nil, "sglang-test")
		if refused := err != nil; refused != c.refused || refused && !strings.Contains(err.Error(), "does not take API-server settings") {
			t.Errorf("--renderer-num-workers %d --api-server-count %d: err %v, want refused %v", c.workers, c.count, err, c.refused)
		}
	}
}
