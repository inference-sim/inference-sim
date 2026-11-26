// Original to blis-vllm.

package vllm

import "github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"

// Roles are the deployment roles this engine can run: a colocated pool, or one side of a
// prefill/decode deployment. Whether a particular model can disaggregate (its attention backend
// may have no KV connector) is a per-model fact the run refuses, not a fact about the kind.
//
// This is the declaration `blis version` reports. roles_test.go drives Add with one request per
// role, so a role added here without an engine that accepts it, or a leg the engine starts
// accepting without this declaration, fails the test.
func Roles() []deployment.Role {
	return []deployment.Role{deployment.RoleColocated, deployment.RolePrefill, deployment.RoleDecode}
}
