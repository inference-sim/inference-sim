// Original to blis-sglang.

package sglangengine

import (
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"

	"github.com/inference-sim/inference-sim/engines/sglang/core/sglang"
)

// Roles are the deployment roles this build can run the SGLang kind in, as the engine declares
// them. The simulator reads them here rather than holding a list of its own.
func Roles() []deployment.Role { return sglang.Roles() }
