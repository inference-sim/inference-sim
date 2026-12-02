// Original to blis-vllm.

package vllmengine

import (
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"

	vllm "github.com/inference-sim/inference-sim/engines/vllm/core/vllm"
)

// Roles are the deployment roles this build can run the vLLM kind in, as the engine declares
// them. The simulator reads them here rather than holding a list of its own.
func Roles() []deployment.Role { return vllm.Roles() }
