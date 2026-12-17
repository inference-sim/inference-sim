package controlloop

import (
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/plugin"
)

func TestADecisionTheContractAllowsPasses(t *testing.T) {
	for name, d := range map[string]Decision{
		"no action, no wake": {},
		"every role once, wake later": {Actions: []Action{
			{Pool: "pd", Role: RolePrefill, Replicas: 3}, {Pool: "chat", Role: RolePrefillDecode, Replicas: 0}, {Pool: "pd", Role: RoleDecode, Replicas: 2},
		}, NextWake: 101, HasWake: true},
		// Kubernetes accepts a count above what fits and leaves the extra pods Pending.
		"a count above any capacity": {Actions: []Action{{Pool: "chat", Role: RolePrefillDecode, Replicas: 1 << 20}}},
		// NextWake is read only with HasWake.
		"a stale NextWake without HasWake": {NextWake: 5},
	} {
		if err := CheckDecision(100, goodView(), d); err != nil {
			t.Errorf("%s: %v", name, err)
		}
	}
}

// Each rule of a decision, broken alone, is refused naming the action or the wake.
func TestEachBrokenDecisionRuleIsRefused(t *testing.T) {
	cases := []struct {
		name string
		d    Decision
		want string
	}{
		{"unknown pool", Decision{Actions: []Action{{Pool: "absent", Role: RolePrefillDecode, Replicas: 1}}}, "action 0 names pool \"absent\""},
		{"role the pool lacks", Decision{Actions: []Action{{Pool: "chat", Role: RoleDecode, Replicas: 1}}}, "action 0 names role \"decode\" of pool \"chat\""},
		{"negative count", Decision{Actions: []Action{{Pool: "pd", Role: RoleDecode, Replicas: 1}, {Pool: "pd", Role: RolePrefill, Replicas: -1}}}, "action 1 sets pool \"pd\" role \"prefill\" to -1"},
		{"a role set twice", Decision{Actions: []Action{{Pool: "pd", Role: RoleDecode, Replicas: 1}, {Pool: "chat", Role: RolePrefillDecode}, {Pool: "pd", Role: RoleDecode, Replicas: 2}}}, "actions 0 and 2 both set pool \"pd\" role \"decode\""},
		{"a wake now", Decision{NextWake: 100, HasWake: true}, "not after the wake at 100"},
		{"a wake before now", Decision{NextWake: 99, HasWake: true}, "not after the wake at 100"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			err := CheckDecision(100, goodView(), c.d)
			if err == nil || !strings.Contains(err.Error(), c.want) {
				t.Errorf("CheckDecision: %v, want an error containing %q", err, c.want)
			}
		})
	}
}

// StatusOf reports the decision's wake and nothing held: a loop holds no work the run waits on.
func TestStatusOfReportsTheWakeAndNoHeldWork(t *testing.T) {
	got := StatusOf(Decision{Actions: []Action{{Pool: "chat", Role: RolePrefillDecode, Replicas: 2}}, NextWake: 250, HasWake: true})
	if want := (plugin.Status{NextWake: 250, HasWake: true}); got != want {
		t.Errorf("StatusOf: %+v, want %+v", got, want)
	}
	if got := StatusOf(Decision{}); got != (plugin.Status{}) {
		t.Errorf("StatusOf of no wake: %+v, want the zero Status", got)
	}
}
