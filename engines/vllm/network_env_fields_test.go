// Original to blis-vllm.

package blisvllm

import (
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/fields"
)

// AgentX recipes state two interface variables vLLM does not read: Gloo reads GLOO_SOCKET_IFNAME and NCCL reads
// NCCL_SOCKET_IFNAME. The field list prices each as a stand-in so the point is scored and says so: the interface
// names, stated as the corpus states them, are left unset and the stand-in is exact. CUDA_LAUNCH_BLOCKING is no
// longer a stand-in: the kernel prices it (launch_blocking_test.go), so the run keeps it. A value outside what the evidence covers stays refused.
func TestTheNetworkInterfaceAndLaunchVariablesAreStoodIn(t *testing.T) {
	l, err := fields.Load("fields.json")
	if err != nil {
		t.Fatal(err)
	}
	find := func(name string) *fields.Field {
		for i := range l.Fields {
			if l.Fields[i].Name == name && l.Fields[i].Source == fields.SourceEnv {
				return &l.Fields[i]
			}
		}
		t.Fatalf("%s is not in the field list, so a recipe that states it is refused as a field the release does not have", name)
		return nil
	}
	for _, c := range []struct {
		field, value string
		exact        bool
		approximated bool
	}{
		{"GLOO_SOCKET_IFNAME", "eth0", true, false},
		{"GLOO_SOCKET_IFNAME", "ib0", false, false},
		{"NCCL_SOCKET_IFNAME", "eth0", true, false},
		{"NCCL_SOCKET_IFNAME", "ib0", false, false},
	} {
		f := find(c.field)
		facts := fields.Facts{Value: c.value, ComputeCapability: "9.0"}
		if got := fields.Exact(f.Estimation, facts); got != c.exact {
			t.Errorf("%s=%s: exact %v, want %v", c.field, c.value, got, c.exact)
		}
		if _, got := fields.Approximate(f.Estimation, facts); got != c.approximated {
			t.Errorf("%s=%s: approximated %v, want %v", c.field, c.value, got, c.approximated)
		}
	}
}

// CUDA_LAUNCH_BLOCKING is modelled, not stood in for: a run that states it keeps it, and the kernel prices it.
func TestCUDALaunchBlockingIsModelledNotStoodIn(t *testing.T) {
	l, err := fields.Load("fields.json")
	if err != nil {
		t.Fatal(err)
	}
	for _, f := range l.Fields {
		if f.Name == "CUDA_LAUNCH_BLOCKING" && f.Source == fields.SourceEnv {
			if f.Status != fields.StatusModelled {
				t.Errorf("CUDA_LAUNCH_BLOCKING status %q, want modelled", f.Status)
			}
			if _, approximated := fields.Approximate(f.Estimation, fields.Facts{Value: "1", ComputeCapability: "9.0"}); approximated {
				t.Error("CUDA_LAUNCH_BLOCKING=1 is still approximated by a stand-in")
			}
			return
		}
	}
	t.Fatal("CUDA_LAUNCH_BLOCKING is not in the field list")
}
