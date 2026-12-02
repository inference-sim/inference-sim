package vllm

import (
	"reflect"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
)

// TestRolesAgreeWithAdd drives Engine.Add with one request per deployment role and requires the
// set of roles the engine accepts to equal Roles. A role added to the declaration without an
// engine that accepts it, or a leg the engine starts accepting without the declaration, fails
// here: `blis version` may not offer a mode the engine cannot run or hide one it can.
func TestRolesAgreeWithAdd(t *testing.T) {
	cases := []struct {
		role  deployment.Role
		extra string
		set   func(*engine.Request)
	}{
		{deployment.RoleColocated, "", func(*engine.Request) {}},
		// A P/D proxy sends the prefiller do_remote_decode and the decoder do_remote_prefill.
		{deployment.RolePrefill, producer, func(r *engine.Request) {
			r.RemoteDecode, r.MaxOutputTokens = true, 1
		}},
		{deployment.RoleDecode, consumer, func(r *engine.Request) {
			r.RemotePrefill, r.Peer = true, peer
		}},
	}
	accepted := map[deployment.Role]bool{}
	for _, c := range cases {
		e := mustEngine(t, c.extra)
		r := req("a", 80, 6)
		c.set(&r)
		if err := e.Add(r, 0); err != nil {
			t.Errorf("%s: Add refused the role's request: %v", c.role, err)
			continue
		}
		accepted[c.role] = true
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
