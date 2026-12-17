package cmd

import (
	"github.com/spf13/cobra"
)

// The API-server front end (INV-R1). blis-schemas states neither setting, so they are flags
// whose defaults are vLLM's at the pin; proposed schema homes: engine.renderer_num_workers and
// parallel.api_server_count.
var (
	// --renderer-num-workers: vLLM renderer_num_workers, which unset resolves to
	// DEFAULT_RENDERER_NUM_WORKERS = 4 for a generative runner (vllm/config/model.py:87,
	// 442, 754-757@3b3ffc97); no scenario reaches the pooling runner
	// (engines/vllm/core/engineconfig/maxlen.go:37-38).
	rendererNumWorkers int
	apiServerCount     int // --api-server-count: vLLM --api-server-count; 0 = vLLM's per-mode default
)

// defaultRendererNumWorkers is --renderer-num-workers' default, vLLM's DEFAULT_RENDERER_NUM_WORKERS.
const defaultRendererNumWorkers = 4

func registerFrontendFlags(cmd *cobra.Command) {
	cmd.Flags().IntVar(&rendererNumWorkers, "renderer-num-workers", defaultRendererNumWorkers, "Render threads per API server (vLLM renderer_num_workers, default 4). "+
		"Each request holds one for its per-token admission time (chat template + tokenize, priced by the kernel), in arrival order, "+
		"so requests queue for it; 0 makes the whole admission time an uncontended delay")
	cmd.Flags().IntVar(&apiServerCount, "api-server-count", 0, "API servers per endpoint (vLLM --api-server-count). 0 = vLLM's default: "+
		"the data-parallel size behind an internal- or hybrid-balancer replica, else 1 (one per rank under external balancing)")
}
