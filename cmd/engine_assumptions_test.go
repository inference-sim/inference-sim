package cmd

import (
	"slices"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
)

// silentEngine states no assumptions; statingEngine states the ones it is given.
type silentEngine struct{ engine.Engine }

type statingEngine struct {
	engine.Engine
	a []string
}

func (s statingEngine) Assumptions() []string { return s.a }

// kernelReport is the Result's reports.kernel.<pool> object.
func kernelReport(t *testing.T, stdout, pool string) map[string]any {
	t.Helper()
	reports, _ := resultDoc(t, stdout)["reports"].(map[string]any)
	kernels, _ := reports["kernel"].(map[string]any)
	p, ok := kernels[pool].(map[string]any)
	if !ok {
		t.Fatalf("the Result carries no reports.kernel.%s", pool)
	}
	return p
}

func stringsOf(t *testing.T, v any) []string {
	t.Helper()
	list, _ := v.([]any)
	var out []string
	for _, e := range list {
		s, ok := e.(string)
		if !ok {
			t.Fatalf("%v is not a string", e)
		}
		out = append(out, s)
	}
	return out
}

// What an engine says it assumed in pricing a pool reaches the Result, not only stderr. The
// fixture runs two prefill and two decode pods, so each pool's engines state the same text twice;
// the Result lists each pool's assumptions sorted and once each. The two pools differ: the
// routing-imbalance default names the decode profile that was missing, so the decode pool lists it
// and the prefill pool does not.
func TestResult_CarriesTheEnginesDisclosedAssumptions(t *testing.T) {
	const (
		routing       = "routing_imbalance = 1 (evenly loaded): no default-role routing profile for minimax-m2.5//decode/linear/ep4:"
		routingDecode = "routing_imbalance = 1 (evenly loaded): no default-role routing profile for minimax-m2.5//decode/linear/ep8:"
	)
	dir, name := dpPoolScenarios(t, 4, 4)
	stdout, stderr, err := runKernelCLI(t, "run", "--scenarios", dir, "--scenario", name,
		"--num-instances", "4", "--prefill-instances", "2", "--decode-instances", "2",
		"--rate", "5", "--num-requests", "4", "--seed", "3")
	if err != nil {
		t.Fatalf("%v\n%s", err, lastLines(stderr, 5))
	}
	if !strings.Contains(stderr, routing) {
		t.Fatalf("non-vacuity: the engine did not state the routing assumption on stderr:\n%s", lastLines(stderr, 4))
	}
	// Each pool's expert-parallel width (ep4 in the prefill pool, ep8 in the decode pool) is in the
	// text of the assumption its own engines state.
	has := func(list []string) bool {
		return slices.ContainsFunc(list, func(a string) bool { return strings.HasPrefix(a, routing) })
	}
	hasDecode := func(list []string) bool {
		return slices.ContainsFunc(list, func(a string) bool { return strings.HasPrefix(a, routingDecode) })
	}
	pre := stringsOf(t, kernelReport(t, stdout, "prefill")["engine_assumptions"])
	dec := stringsOf(t, kernelReport(t, stdout, "decode")["engine_assumptions"])
	if len(pre) == 0 || len(dec) == 0 {
		t.Fatalf("a pool's engine_assumptions are empty: prefill %d, decode %d", len(pre), len(dec))
	}
	if !hasDecode(dec) {
		t.Errorf("the decode pool's engine_assumptions lack its routing assumption: %q", dec)
	}
	if !has(pre) {
		t.Errorf("the prefill pool's engine_assumptions lack its routing assumption: %q", pre)
	}
	if hasDecode(pre) {
		t.Errorf("the prefill pool lists the decode pool's routing assumption: %q", pre)
	}
	if has(dec) {
		t.Errorf("the decode pool lists the prefill pool's routing assumption: %q", dec)
	}
	for pool, list := range map[string][]string{"prefill": pre, "decode": dec} {
		if !slices.IsSorted(list) || len(slices.Compact(slices.Clone(list))) != len(list) {
			t.Errorf("%s engine_assumptions are not sorted and distinct (two pods state the same text): %q", pool, list)
		}
	}
}

// A pool whose engine states no assumption shows no engine_assumptions member.
func TestResult_OmitsEngineAssumptionsWhenNoneAreDisclosed(t *testing.T) {
	saved := engineAssumed
	t.Cleanup(func() { engineAssumed = saved })
	engineAssumed = map[int]map[string]bool{}
	recordAssumptions(0, silentEngine{})
	if got := assumptionsOfPool(0); got != nil {
		t.Errorf("an engine that states nothing yields assumptions %q", got)
	}
	recordAssumptions(1, statingEngine{a: []string{"b", "a", "b"}})
	if got := assumptionsOfPool(1); !slices.Equal(got, []string{"a", "b"}) {
		t.Errorf("assumptions = %q, want sorted and distinct [a b]", got)
	}
	if got := assumptionsOfPool(0); got != nil {
		t.Errorf("pool 0 gained assumptions from pool 1's engine: %q", got)
	}
}

func TestResult_LoRAWithMultipleAPIServers(t *testing.T) {
	for _, tc := range []struct {
		name, extra string
		servers     string
		warn        bool
	}{
		{"default_dp2", "      max_loras: 1\n", "", true},
		{"one_server", "      max_loras: 1\n", "1", false},
		{"disabled", "", "2", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			args := []string{"run", "--scenarios", dp032Variant(t, tc.extra), "--scenario", "v032-dp2.yaml",
				"--rate", "4", "--num-requests", "4", "--seed", "1"}
			if tc.servers != "" {
				args = append(args, "--api-server-count", tc.servers)
			}
			out, stderr, err := runKernelCLI(t, args...)
			if err != nil {
				t.Fatalf("%v: %s", err, lastLines(stderr, 5))
			}
			assumptions := stringsOf(t, kernelReport(t, out, "colocated")["engine_assumptions"])
			if got := strings.Contains(strings.Join(assumptions, " "), "vllm:lora_requests_info"); got != tc.warn {
				t.Errorf("LoRA assumption present = %v, want %v", got, tc.warn)
			}
		})
	}
}
