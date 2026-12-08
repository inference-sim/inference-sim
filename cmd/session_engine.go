package cmd

// The one engine-specific line of the in-process entry point, apart so that a move of the engine
// pin changes this file and not session.go.

import "github.com/inference-sim/inference-sim/engines/vllm/core/kernelmodel"

// resetEngineOverrides clears the command line's acceptance and routing layers the engine's cost
// model reads (an in-process evaluation starts each call without the last call's).
func resetEngineOverrides() {
	kernelmodel.SetAcceptanceOverrides(kernelmodel.AcceptanceOverrides{})
	kernelmodel.SetRoutingOverrides(kernelmodel.RoutingOverrides{})
}
