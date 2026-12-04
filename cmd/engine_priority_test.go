package cmd

import (
	"encoding/csv"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
)

// priorityOrderRequests are the trace's requests by id (the trace format numbers them).
var priorityOrderRequests = []struct {
	name, class string
	at          int
}{{"first", "standard", 0}, {"standard", "standard", 1000}, {"background", "background", 2000}, {"critical", "critical", 3000}}

// priorityOrderTrace is a trace of four requests that contend for a one-sequence engine: "first"
// arrives alone and holds the sequence slot, and the other three arrive while it runs, in the
// order standard, background, critical (arrival order is the opposite of urgency order). Every
// request has the same shape, so only the queue order can separate their service order.
func priorityOrderTrace(t *testing.T) (header, data string) {
	t.Helper()
	dir := t.TempDir()
	header, data = filepath.Join(dir, "t.yaml"), filepath.Join(dir, "t.csv")
	if err := os.WriteFile(header, []byte("trace_version: 4\ntime_unit: microseconds\nmode: generated\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	body := "request_id,client_id,tenant_id,slo_class,session_id,round_index,prefix_group,prefix_length," +
		"streaming,input_tokens,output_tokens,text_tokens,image_tokens,audio_tokens,video_tokens,reason_ratio," +
		"model,deadline_us,arrival_time_us,first_chunk_time_us,last_chunk_time_us,status\n"
	for i, r := range priorityOrderRequests {
		body += fmt.Sprintf("%d,c-%s,t1,%s,,0,,0,false,512,64,512,0,0,0,0.0,,0,%d,0,0,ok\n", i, r.name, r.class, r.at)
	}
	if err := os.WriteFile(data, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	return header, data
}

// vllmPriorityScenario is the colocated vLLM scenario on a one-sequence engine stating policy.
func vllmPriorityScenario(t *testing.T, policy string) (dir, name string) {
	return writeColocatedVariant(t, "      max_model_len: 32768\n",
		"      max_model_len: 32768\n      max_num_seqs: 1\n      scheduling_policy: "+policy+"\n"), "variant.yaml"
}

// sglangPriorityScenario is the SGLang scenario on a one-request engine, with priority scheduling
// enabled or not.
func sglangPriorityScenario(t *testing.T, enabled bool) (dir, name string) {
	const fixture = "deepseek-r1-h200-fp8-sglang-tp8.yaml"
	extra := ""
	if enabled {
		extra = "      enable_priority_scheduling: true\n"
	}
	return sglangScenarioCopy(t, fixture, func(s string) string {
		if !strings.Contains(s, "      max_running_requests: 512\n") {
			t.Fatal("the fixture no longer states max_running_requests: 512")
		}
		return strings.Replace(s, "      max_running_requests: 512\n", "      max_running_requests: 1\n"+extra, 1)
	}), fixture
}

// serviceOrder replays the trace on the scenario (with an optional --policy-config bundle) and
// returns the request names by the time the engine finished them.
func serviceOrder(t *testing.T, dir, scenario, bundle string) []string {
	t.Helper()
	header, data := priorityOrderTrace(t)
	prefix := filepath.Join(t.TempDir(), "out")
	args := []string{"replay", "--scenarios", dir, "--scenario", scenario, "--trace-header", header,
		"--trace-data", data, "--seed", "1", "--trace-output", prefix}
	if bundle != "" {
		args = append(args, "--policy-config", bundle)
	}
	stdout, stderr, err := runKernelCLI(t, args...)
	if err != nil {
		t.Fatalf("%v\n%s", err, lastLines(stderr, 4))
	}
	if !completedIs(stdout, 4) {
		t.Fatalf("want all four requests completed\n%s", lastLines(stdout, 3))
	}
	f, err := os.Open(prefix + ".csv")
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = f.Close() }()
	rows, err := csv.NewReader(f).ReadAll()
	if err != nil {
		t.Fatal(err)
	}
	col := map[string]int{}
	for i, h := range rows[0] {
		col[h] = i
	}
	type done struct {
		id string
		at int64
	}
	var finished []done
	for _, r := range rows[1:] {
		at, err := strconv.ParseInt(r[col["last_chunk_time_us"]], 10, 64)
		if err != nil || at <= 0 {
			t.Fatalf("request %s has no finish time in the exported trace: %q", r[col["request_id"]], r[col["last_chunk_time_us"]])
		}
		n, err := strconv.Atoi(r[col["request_id"]])
		if err != nil || n < 0 || n >= len(priorityOrderRequests) {
			t.Fatalf("exported request id %q is not one of the trace's", r[col["request_id"]])
		}
		finished = append(finished, done{priorityOrderRequests[n].name, at})
	}
	slices.SortFunc(finished, func(a, b done) int { return int(a.at - b.at) })
	var ids []string
	for _, d := range finished {
		ids = append(ids, d.id)
	}
	return ids
}

func order(ids []string) string { return strings.Join(ids, ",") }

func priorityBundle(t *testing.T, yaml string) string {
	t.Helper()
	bundle := filepath.Join(t.TempDir(), "policy.yaml")
	if err := os.WriteFile(bundle, []byte(yaml), 0o644); err != nil {
		t.Fatal(err)
	}
	return bundle
}

// Request priority reaches the vLLM engine. Under engine.scheduling_policy priority the queue is
// served by SLO class, most urgent first, not by arrival: critical, then standard, then
// background. Under fcfs the same trace is served by arrival, so the order is the policy's doing.
func TestReplayCmd_PrioritySchedulingServesTheQueueBySLOClass(t *testing.T) {
	dir, name := vllmPriorityScenario(t, "fcfs")
	if got, want := order(serviceOrder(t, dir, name, "")), "first,standard,background,critical"; got != want {
		t.Errorf("fcfs: service order %s, want arrival order %s", got, want)
	}
	dir, name = vllmPriorityScenario(t, "priority")
	if got, want := order(serviceOrder(t, dir, name, "")), "first,critical,standard,background"; got != want {
		t.Errorf("priority: service order %s, want most urgent class first: %s", got, want)
	}
}

// A --policy-config priority.slo_priorities override re-ranks the classes the engine orders by:
// raising background above critical serves background first among the waiting requests.
func TestReplayCmd_PrioritySchedulingFollowsAnSLOPriorityOverride(t *testing.T) {
	bundle := priorityBundle(t, "priority:\n  slo_priorities:\n    background: 9\n")
	dir, name := vllmPriorityScenario(t, "priority")
	if got, want := order(serviceOrder(t, dir, name, bundle)), "first,background,critical,standard"; got != want {
		t.Errorf("priority with background raised to 9: service order %s, want %s", got, want)
	}
}

// SGLang honours the priority too, where its pool enables priority scheduling; without it the
// engine serves by arrival.
func TestReplayCmd_SGLangPrioritySchedulingServesTheQueueBySLOClass(t *testing.T) {
	dir, name := sglangPriorityScenario(t, false)
	if got, want := order(serviceOrder(t, dir, name, "")), "first,standard,background,critical"; got != want {
		t.Errorf("sglang without priority scheduling: service order %s, want arrival order %s", got, want)
	}
	dir, name = sglangPriorityScenario(t, true)
	if got, want := order(serviceOrder(t, dir, name, "")), "first,critical,standard,background"; got != want {
		t.Errorf("sglang with enable_priority_scheduling: service order %s, want most urgent class first: %s", got, want)
	}
	bundle := priorityBundle(t, "priority:\n  slo_priorities:\n    background: 9\n")
	if got, want := order(serviceOrder(t, dir, name, bundle)), "first,background,critical,standard"; got != want {
		t.Errorf("sglang with background raised to 9: service order %s, want %s", got, want)
	}
}

// An SLO priority override ranks classes only for an engine that orders by priority. Where no pool
// does (vLLM under fcfs, SGLang without enable_priority_scheduling) the override would be ignored,
// so the run is refused by name; the same override runs where a pool orders by priority.
func TestRunCmd_SLOPriorityOverrideIsRefusedWhereNoPoolOrdersByPriority(t *testing.T) {
	bundle := priorityBundle(t, "priority:\n  slo_priorities:\n    critical: 9\n")
	run := func(dir, name string) (string, error) {
		stdout, stderr, err := runKernelCLI(t, "run", "--scenarios", dir, "--scenario", name, "--rate", "4",
			"--num-requests", "4", "--seed", "1", "--policy-config", bundle)
		if err == nil && !completedIs(stdout, 4) {
			t.Errorf("the run must complete its four requests\n%s", lastLines(stdout, 3))
		}
		return stderr, err
	}
	for label, mk := range map[string]func() (string, string){
		"vllm fcfs":               func() (string, string) { return vllmPriorityScenario(t, "fcfs") },
		"sglang without priority": func() (string, string) { return sglangPriorityScenario(t, false) },
	} {
		dir, name := mk()
		stderr, err := run(dir, name)
		if err == nil || !strings.Contains(stderr, "priority.slo_priorities override would be ignored") {
			t.Errorf("%s: want a refusal naming the override, got err=%v\n%s", label, err, lastLines(stderr, 3))
		}
	}
	for label, mk := range map[string]func() (string, string){
		"vllm priority":        func() (string, string) { return vllmPriorityScenario(t, "priority") },
		"sglang with priority": func() (string, string) { return sglangPriorityScenario(t, true) },
	} {
		dir, name := mk()
		if stderr, err := run(dir, name); err != nil {
			t.Errorf("%s: the override must run: %v\n%s", label, err, lastLines(stderr, 3))
		}
	}
}
