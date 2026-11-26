package sglang

import (
	"reflect"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"

	"github.com/inference-sim/inference-sim/engines/sglang/core/sched"
)

// rolesTestEngine is the smallest engine a request can be added to.
func rolesTestEngine(t *testing.T) *Engine {
	t.Helper()
	return newEngine(t, sched.Config{PageSize: 16, MaxTotalNumTokens: 1024, ReqPoolSize: 8,
		MaxContextLen: 512, VocabSize: 128, TreeCache: "UnifiedRadixCache",
		Allocator: "TokenToKVPoolAllocator", Policy: "fcfs", RadixEvictionPolicy: "lru",
		EOSTokenIDs: []int64{100}})
}

// TestRolesAgreeWithAdd drives Add with one request per deployment role: a colocated request is
// accepted, and a prefill or decode leg is refused by name (inference-sim/inference-sim#2351).
// The accepted set must equal Roles, so the declaration cannot offer a mode this engine refuses
// or omit one it starts to accept.
func TestRolesAgreeWithAdd(t *testing.T) {
	e := rolesTestEngine(t)
	accepted := map[deployment.Role]bool{}
	cases := []struct {
		role deployment.Role
		set  func(*engine.Request)
	}{
		{deployment.RoleColocated, func(*engine.Request) {}},
		{deployment.RolePrefill, func(r *engine.Request) { r.RemoteDecode = true }},
		{deployment.RoleDecode, func(r *engine.Request) {
			r.RemotePrefill, r.Peer = true, &plan.Endpoint{Node: 1}
		}},
	}
	for _, c := range cases {
		r := engine.Request{ID: string(c.role), Prompt: []int32{1, 2, 3}, Output: []int32{4}, MaxOutputTokens: 1}
		c.set(&r)
		err := e.Add(r, 0)
		if err == nil {
			accepted[c.role] = true
			continue
		}
		if c.role == deployment.RoleColocated {
			t.Errorf("Add refused a colocated request: %v", err)
		} else if !strings.Contains(err.Error(), "#2351") {
			t.Errorf("%s: Add refused the leg for another reason: %v", c.role, err)
		}
	}
	var got []deployment.Role
	for _, r := range []deployment.Role{deployment.RoleColocated, deployment.RolePrefill, deployment.RoleDecode} {
		if accepted[r] {
			got = append(got, r)
		}
	}
	if want := Roles(); !reflect.DeepEqual(got, want) {
		t.Errorf("Add accepts %v, Roles declares %v", got, want)
	}
}
