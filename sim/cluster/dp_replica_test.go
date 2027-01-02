package cluster

import (
	"testing"
)

// DPReplicas exposes the lockstep grouping itself -- each replica's ranks in rank order -- for
// the Result, which reports each replica at its slowest rank rather than once per rank (design
// section 9.5, VAL-16); nil when every instance is an independent engine.
func TestDPReplicasExposesTheLockstepGroups(t *testing.T) {
	cs := newTestCluster(func() DeploymentConfig {
		cfg := newTestDeploymentConfig(4)
		cfg.DPLockstepRanks = 2
		return cfg
	}(), NewSliceRequestSource(nil), nil)
	if cs.startupErr != nil {
		t.Fatal(cs.startupErr)
	}
	reps := cs.DPReplicas()
	if len(reps) != 2 {
		t.Fatalf("4 instances of 2 lockstep ranks are 2 replicas, got %d", len(reps))
	}
	for i, want := range [2][2]string{{"instance_0", "instance_1"}, {"instance_2", "instance_3"}} {
		got := make([]string, len(reps[i]))
		for k, inst := range reps[i] {
			got[k] = string(inst.ID())
		}
		if len(got) != 2 || got[0] != want[0] || got[1] != want[1] {
			t.Errorf("replica %d is %v, want %v in rank order", i, got, want)
		}
	}

	solo := newTestCluster(newTestDeploymentConfig(3), NewSliceRequestSource(nil), nil)
	if reps := solo.DPReplicas(); reps != nil {
		t.Errorf("independent engines state no replica, got %v", reps)
	}
}
