// Original to blis-sglang.

package sglang

import "github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"

// Roles are the deployment roles this engine can run: colocated, and the prefill and decode nodes of a
// disaggregated pair (disaggregation_mode prefill and decode, over nixl, in the normal loop). A node
// serves only the legs of its own role: Add refuses the others by name, and a colocated engine refuses a leg.
//
// This is the declaration `blis version` reports. roles_test.go builds an engine of each mode and
// drives Add with one request per role, so this list cannot offer a mode the engine refuses or omit
// one it starts to accept.
func Roles() []deployment.Role {
	return []deployment.Role{deployment.RoleColocated, deployment.RolePrefill, deployment.RoleDecode}
}
