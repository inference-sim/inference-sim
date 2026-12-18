package cmd

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/sim/cluster"
)

// p2pDrainEnv carries the drain a TestP2PDrainLeg run applies, "<policy>:<at µs>:<summary file>",
// beside the command line in kernelCLIArgsEnv.
const p2pDrainEnv = "BLIS_P2P_DRAIN"

// p2pDrainSummary is what a TestP2PDrainLeg run reports from its cluster.
type p2pDrainSummary struct {
	Generated, Completed, Dropped int
	NoWrite                       int   // p2p handoffs whose decode emitted a token without a landed WRITE
	MaxTTFTUs                     int64 // the largest first-token delay of a completed request
	DrainedState                  string
}

// TestP2PDrainLeg is the re-exec target for runP2PDrain: the blis command line it is handed, with
// instance_0 (a prefill pod) drained by the named policy at the named instant, as a scale-down
// drains it. It writes the cluster's summary to the file the environment names.
func TestP2PDrainLeg(t *testing.T) {
	raw, spec := os.Getenv(kernelCLIArgsEnv), os.Getenv(p2pDrainEnv)
	if raw == "" || spec == "" {
		t.Skip("re-exec target only; driven by runP2PDrain")
	}
	parts := strings.SplitN(spec, ":", 3)
	at, err := strconv.ParseInt(parts[1], 10, 64)
	if err != nil {
		t.Fatal(err)
	}
	clusterEventLoop = func(cs *cluster.ClusterSimulator) error {
		if parts[0] != "" {
			cs.Schedule(at, cluster.PriorityGatewayRequest, false, func() {
				cluster.NewDrainPolicy(cluster.DrainPolicyName(parts[0])).Drain(cs.Instances()[0], cs)
			})
		}
		if err := cs.Run(); err != nil {
			return err
		}
		m := cs.AggregatedMetrics()
		s := p2pDrainSummary{Generated: cs.Arrivals(), Completed: m.CompletedRequests, Dropped: m.DroppedUnservable,
			NoWrite: cs.PDMetrics().P2PHandoffsWithoutWrite, DrainedState: string(cs.Instances()[0].State)}
		for _, p := range cs.ParentRequests() {
			if d := p.DecodeSubReq; d != nil && d.TTFTSet {
				s.MaxTTFTUs = max(s.MaxTTFTUs, d.FirstTokenTime-p.ArrivalTime)
			}
		}
		b, _ := json.Marshal(s)
		return os.WriteFile(parts[2], b, 0o644)
	}
	rootCmd.SetArgs(strings.Split(raw, "\x1f"))
	if err := rootCmd.Execute(); err != nil {
		os.Exit(1)
	}
	os.Exit(0)
}

// runP2PDrain runs pd-p2p.yaml (two prefill pods, one decode pod, peered: every handoff goes
// through vLLM's p2p tier) at 20 requests/s for 120 requests, draining instance_0 by policy at
// atUs ("" drains nothing), and returns the cluster's summary.
func runP2PDrain(t *testing.T, policy string, atUs int64) p2pDrainSummary {
	t.Helper()
	_, catalog, registry := kernelRepos(t)
	out := filepath.Join(t.TempDir(), "summary.json")
	args := []string{"run", "--scenario", "pd-p2p.yaml", "--scenarios", capExamplesDir, "--num-instances", "3",
		"--prefill-instances", "2", "--decode-instances", "1", "--rate", "20", "--num-requests", "120", "--seed", "1",
		"--catalog", catalog, "--registry", registry, "--defaults-filepath", "../defaults.yaml"}
	cmd := exec.Command(os.Args[0], "-test.run=^TestP2PDrainLeg$")
	cmd.Env = append(os.Environ(), kernelCLIArgsEnv+"="+strings.Join(args, "\x1f"),
		p2pDrainEnv+"="+fmt.Sprintf("%s:%d:%s", policy, atUs, out))
	var stderr bytes.Buffer
	cmd.Stdout, cmd.Stderr = new(bytes.Buffer), &stderr
	if err := cmd.Run(); err != nil {
		t.Fatalf("p2p run, %q drain at %d µs: %v\n%s", policy, atUs, err, lastLines(stderr.String(), 6))
	}
	var s p2pDrainSummary
	raw, err := os.ReadFile(out)
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &s); err != nil {
		t.Fatal(err)
	}
	return s
}

// A prefill pod drained under WAIT or REDIRECT in a p2p deployment stays until every decode it
// served has loaded its prompt from it: no decode waits out the p2p tier's timeout on a
// terminated peer and recomputes (a first token ~30 s late, one more handoff that moved no KV),
// as one did per drain before (#2826 H3a review). Under IMMEDIATE, a decode still loading its
// prompt from the terminated pod is dropped and counted rather than left to that timeout.
func TestP2PDrain_PrefillDrainUnderLoad(t *testing.T) {
	const late = 5_000_000 // µs: a first token this late waited out the p2p tier's timeout
	base := runP2PDrain(t, "", 0)
	if base.Completed != base.Generated || base.MaxTTFTUs >= late {
		t.Fatalf("baseline: %+v", base)
	}
	for _, policy := range []cluster.DrainPolicyName{cluster.DrainPolicyWait, cluster.DrainPolicyRedirect} {
		for _, at := range []int64{2_000_000, 3_000_000, 4_000_000} {
			t.Run(fmt.Sprintf("%s/%ds", policy, at/1_000_000), func(t *testing.T) {
				s := runP2PDrain(t, string(policy), at)
				if s.DrainedState != "Terminated" {
					t.Errorf("instance_0 ended %s, want Terminated", s.DrainedState)
				}
				if s.Completed != s.Generated || s.Dropped != 0 {
					t.Errorf("%d of %d completed, %d dropped; want all completed", s.Completed, s.Generated, s.Dropped)
				}
				if s.MaxTTFTUs >= late {
					t.Errorf("a first token %d µs after arrival: a decode waited out the timeout on the drained pod", s.MaxTTFTUs)
				}
				if s.NoWrite != base.NoWrite {
					t.Errorf("%d handoffs moved no KV, %d without the drain", s.NoWrite, base.NoWrite)
				}
			})
		}
	}
	t.Run("IMMEDIATE/4s", func(t *testing.T) {
		s := runP2PDrain(t, string(cluster.DrainPolicyImmediate), 4_000_000)
		if s.MaxTTFTUs >= late {
			t.Errorf("a first token %d µs after arrival: a decode loading from the terminated pod waited out the timeout", s.MaxTTFTUs)
		}
		if s.Dropped == 0 || s.Completed+s.Dropped != s.Generated {
			t.Errorf("%d completed and %d dropped of %d: want the terminated pod's work dropped and every request counted once",
				s.Completed, s.Dropped, s.Generated)
		}
	})
}
