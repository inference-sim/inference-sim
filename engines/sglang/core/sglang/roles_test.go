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

// TestRolesAgreeWithAdd builds an engine of each disaggregation mode and drives Add with one request
// per deployment role. A role is accepted when some engine serves its request, and each engine serves
// exactly the role of its mode: a prefill node refuses a decode leg and a colocated request, and so on.
// The accepted set must equal Roles, so the declaration cannot offer a mode no engine runs.
func TestRolesAgreeWithAdd(t *testing.T) {
	engines := map[deployment.Role]*Engine{
		deployment.RoleColocated: rolesTestEngine(t),
		deployment.RolePrefill:   pdEngine(t, "prefill", 16, 1024, 8, 0),
		deployment.RoleDecode:    pdEngine(t, "decode", 16, 1024, 8, 0),
	}
	for _, e := range engines {
		if e.pd != nil {
			if err := e.SetPeerAddr("self:1"); err != nil {
				t.Fatal(err)
			}
		}
	}
	cases := map[deployment.Role]func(*engine.Request){
		deployment.RoleColocated: func(*engine.Request) {},
		deployment.RolePrefill: func(r *engine.Request) {
			r.RemoteDecode, r.Tags = true, map[string]string{TagBootstrapRoom: "11"}
		},
		deployment.RoleDecode: func(r *engine.Request) {
			r.RemotePrefill, r.Peer = true, &plan.Endpoint{Node: 1}
			r.Tags = map[string]string{TagBootstrapRoom: "12", TagBootstrapHost: "peer:1"}
		},
	}
	accepted := map[deployment.Role]bool{}
	for mode, e := range engines {
		for role, set := range cases {
			r := engine.Request{ID: string(mode) + "-" + string(role), Prompt: []int32{1, 2, 3}, Output: []int32{4}, MaxOutputTokens: 1}
			set(&r)
			err := e.Add(r, 0)
			if (err == nil) != (mode == role) {
				t.Errorf("a %s engine given a %s request: error %v", mode, role, err)
			}
			if err == nil {
				accepted[role] = true
			}
			if mode != role && err != nil && !strings.Contains(err.Error(), "only a") && !strings.Contains(err.Error(), "cannot serve a request alone") {
				t.Errorf("a %s engine refused a %s request for another reason: %v", mode, role, err)
			}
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
