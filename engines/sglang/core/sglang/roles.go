// Original to blis-sglang.

package sglang

import "github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"

// Roles are the deployment roles this engine can run: colocated only. Add refuses a request
// marked for either side of a prefill/decode deployment (inference-sim/inference-sim#2351).
//
// This is the declaration `blis version` reports. roles_test.go drives Add with one request per
// role, so this list cannot offer a mode the engine refuses or omit one it starts to accept.
func Roles() []deployment.Role { return []deployment.Role{deployment.RoleColocated} }
