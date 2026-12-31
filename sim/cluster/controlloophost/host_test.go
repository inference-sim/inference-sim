package controlloophost

import (
	"bytes"
	"encoding/json"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"gopkg.in/yaml.v3"

	"github.com/inference-sim/inference-sim/cmd/blismain"
	"github.com/inference-sim/inference-sim/internal/substratedata"
	"github.com/inference-sim/inference-sim/sim"
	"github.com/inference-sim/inference-sim/sim/cluster"
	"github.com/inference-sim/inference-sim/substrate/contracts"
	"github.com/inference-sim/inference-sim/substrate/contracts/controlloop"
	report "github.com/inference-sim/inference-sim/substrate/contracts/metrics"
	"github.com/inference-sim/inference-sim/substrate/contracts/plugin"
	"github.com/inference-sim/inference-sim/substrate/contracts/plugin/pluginconfig"
	"github.com/inference-sim/inference-sim/substrate/contracts/plugin/pluginrecord"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/coefficient"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/result"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/result/pluginrec"
	"github.com/inference-sim/inference-sim/substrate/contracts/vocab"
)

// steady is the test binary's control loop: it wakes every second from the start and sets its
// pool's role (setting role, prefill-decode by default) to its setting replicas. Setting pool
// names another pool in its action; with wrong_status its Status after a wake names a wake other
// than its decision's. With check_compute it checks that the initial pod's local compute
// counter advances across wakes.
type steady struct {
	replicas     int
	wrongStatus  bool
	pool, role   string
	failFinish   bool
	checkCompute bool
	firstCompute *controlloop.Metric
	advanced     bool
	stated       map[string]bool // the settings the deployment states
	last         controlloop.Decision
	woken        bool
}

func (s *steady) Wake(now int64, v controlloop.View) (controlloop.Decision, error) {
	s.woken = true
	if pods := v.Pools[0].Roles[0].Pods; s.checkCompute && len(pods) > 0 {
		for _, m := range pods[0].Metrics {
			if m.Name != MetricPromptTokensLocalCompute {
				continue
			}
			if s.firstCompute == nil {
				s.firstCompute = &m
			} else if m.Value > s.firstCompute.Value && m.Published > s.firstCompute.Published {
				s.advanced = true
			}
		}
	}
	pool := s.pool
	if pool == "" {
		pool = v.Pools[0].Name
	}
	s.last = controlloop.Decision{NextWake: now + 1_000_000, HasWake: true,
		Actions: []controlloop.Action{{Pool: pool, Role: controlloop.Role(s.role), Replicas: s.replicas}}}
	return s.last, nil
}

func (s *steady) Status(int64) plugin.Status {
	if !s.woken {
		return plugin.Status{NextWake: 0, HasWake: true}
	}
	st := controlloop.StatusOf(s.last)
	if s.wrongStatus {
		st.NextWake++
	}
	return st
}

func (s *steady) Settings() (plugin.Settings, error) {
	canon := map[string]any{"replicas": s.replicas, "wrong_status": s.wrongStatus, "pool": s.pool, "role": s.role,
		"fail_finish": s.failFinish, "check_compute": s.checkCompute}
	b, err := yaml.Marshal(canon)
	if err != nil {
		return plugin.Settings{}, err
	}
	out := plugin.Settings{Canonical: b}
	for _, k := range []string{"check_compute", "fail_finish", "pool", "replicas", "role", "wrong_status"} {
		kind := plugin.SourceSchemaDefault
		if s.stated[k] {
			kind = plugin.SourceDocument
		}
		out.Sources = append(out.Sources, plugin.SettingSource{Setting: k, Kind: kind})
	}
	return out, nil
}

func (s *steady) Finish() (controlloop.Report, error) {
	if s.checkCompute && !s.advanced {
		return controlloop.Report{}, errors.New("the initial pod's prompt_tokens_local_compute_total did not advance across wakes")
	}
	if s.failFinish {
		return controlloop.Report{}, errors.New("the loop could not finish")
	}
	return controlloop.Report{}, nil
}

func newSteady(b plugin.Build[controlloop.Host]) (controlloop.Loop, error) {
	var raw map[string]any
	if err := yaml.Unmarshal(b.Settings, &raw); err != nil {
		return nil, err
	}
	var cfg struct {
		Replicas     int    `yaml:"replicas"`
		WrongStatus  bool   `yaml:"wrong_status"`
		Pool         string `yaml:"pool"`
		Role         string `yaml:"role"`
		FailFinish   bool   `yaml:"fail_finish"`
		CheckCompute bool   `yaml:"check_compute"`
	}
	if err := yaml.Unmarshal(b.Settings, &cfg); err != nil {
		return nil, err
	}
	if cfg.Role == "" {
		cfg.Role = string(controlloop.RolePrefillDecode)
	}
	st := &steady{replicas: cfg.Replicas, wrongStatus: cfg.WrongStatus, pool: cfg.Pool, role: cfg.Role, failFinish: cfg.FailFinish,
		checkCompute: cfg.CheckCompute, stated: map[string]bool{}}
	for k := range raw {
		st.stated[k] = true
	}
	return st, nil
}

// steadyUpstream is the controller steady registers as the one it models.
var steadyUpstream = controlloop.Upstream{Controller: "a fixed replica count (a test loop)", Version: "v1"}

// steadyEvidence is the evidence steady states for its decisions.
var steadyEvidence = pluginrec.Evidence{Status: pluginrec.EvidenceVerified,
	Strength: pluginrec.Strength{Coverage: "every decision of this package's tests", Cases: 1, Sampling: pluginrec.SamplingExhaustive, Bound: "exact"},
	Sources:  []coefficient.Source{{Kind: vocab.SourceModel, Cite: "sim/cluster/controlloophost/host_test.go", Role: vocab.RolePrimary}}}

func (s *steady) Evidence() (pluginrecord.Evidence, error) {
	ev := steadyEvidence
	return pluginrecord.Evidence{Status: &ev}, nil
}

func init() {
	controlloop.Seam.Register("steady", newSteady, controlloop.Registration{Upstream: steadyUpstream})
}

// legArgsEnv carries a blis command line, \x1f-separated, to the re-executed test binary, which
// then runs it as blis does (blismain.Main) with this package and its loop linked: a plugin
// binary.
const legArgsEnv = "BLIS_CONTROL_LOOP_LEG"

func TestMain(m *testing.M) {
	if raw := os.Getenv(legArgsEnv); raw != "" {
		os.Args = append([]string{"blis"}, strings.Split(raw, "\x1f")...)
		blismain.Main()
		os.Exit(0)
	}
	os.Exit(m.Run())
}

// The seam's name, its wake class, call and sender placement, and the role names are the
// contract's.
func TestTheClusterSideNamesAreTheContracts(t *testing.T) {
	if cluster.ControlLoopSeamName != controlloop.SeamName {
		t.Errorf("seam %q, contract %q", cluster.ControlLoopSeamName, controlloop.SeamName)
	}
	if s := cluster.ControlLoopSeam(); s.Name != controlloop.SeamName || s.WakeClass != 8 || s.WakeCall != "Wake" || s.Senders != cluster.SendersAfterAutoscaler {
		t.Errorf("seam %+v, want control_loops waking in class 8 through Wake after the autoscaler's sender", s)
	}
	for r, want := range map[cluster.PoolRole]controlloop.Role{0: controlloop.RolePrefillDecode,
		cluster.PoolRolePrefill: controlloop.RolePrefill, cluster.PoolRoleDecode: controlloop.RoleDecode} {
		if got := cluster.LoopRoleName(r); got != string(want) {
			t.Errorf("role %v is %q, the contract's %q", r, got, want)
		}
		if back, ok := cluster.LoopRole(string(want)); !ok || back != r {
			t.Errorf("role %q reads back as %v", want, back)
		}
	}
	if _, ok := cluster.LoopRole("encode"); ok {
		t.Error("role encode is read as a role a loop scales")
	}
	if h, ok := cluster.PluginSeamHostOf(controlloop.SeamName); !ok || h == nil {
		t.Error("this package does not register itself as the seam's host")
	}
	if pluginrec.ControlLoopSeam != controlloop.SeamName {
		t.Errorf("the Result's control-loop seam is %q, the contract's %q", pluginrec.ControlLoopSeam, controlloop.SeamName)
	}
}

// The list of control loops (sim/cluster's ControlLoops), extended to plugin loops (#2826 H4,
// SIM-14): every loop the binary carries is listed in the Result of a run with it, with the
// columns the list states for a built-in loop: the upstream controller it models and its
// version, as it registered them, its validation status in the list's terms, and where its
// evidence is.
func TestControlLoops_EveryPluginLoopIsListedInTheRecord(t *testing.T) {
	names := controlloop.Seam.Names()
	if len(names) == 0 {
		t.Fatal("the test binary carries no loop")
	}
	var hs []pluginrecord.Hosted
	for i, n := range names {
		built, err := pluginconfig.Build(controlloop.Seam, []pluginconfig.Entry{{Seam: controlloop.SeamName, Name: n, Position: i}},
			func(id plugin.InstanceID) plugin.Streams { return cluster.PluginStreams(1, id) }, controlloop.Host{})
		if err != nil {
			t.Fatal(err)
		}
		h, err := hostedOf(built[0])
		if err != nil {
			t.Fatal(err)
		}
		hs = append(hs, h)
	}
	rec, err := pluginrecord.Start(pluginrecord.RunningBuild(), hs)
	if err != nil {
		t.Fatal(err)
	}
	var r result.Result
	if err := rec.Attach(&r); err != nil {
		t.Fatal(err)
	}
	if len(r.Plugins.Instances) != len(names) {
		t.Fatalf("%d loops in the record, the binary carries %d (%v)", len(r.Plugins.Instances), len(names), names)
	}
	for i, in := range r.Plugins.Instances {
		reg, _ := controlloop.Seam.Data(names[i])
		c := in.ControlLoop
		switch {
		case c == nil:
			t.Errorf("loop %s is not listed: its record has no control_loop", in.ID)
		case c.Upstream.Controller != reg.Upstream.Controller || c.Upstream.Version != reg.Upstream.Version:
			t.Errorf("loop %s lists upstream %+v, it registered %+v", in.ID, c.Upstream, reg.Upstream)
		case c.Status != cluster.ValidationVerified && c.Status != cluster.ValidationValidated:
			t.Errorf("loop %s has the status %q, not one of the list's", in.ID, c.Status)
		case in.Evidence == nil || len(in.Evidence.Sources) == 0:
			t.Errorf("loop %s states no evidence", in.ID)
		}
	}
}

func metrics(at int64, waiting int, preempt int64) *sim.EngineMetrics {
	return &sim.EngineMetrics{PublishedAt: at, Waiting: waiting, Running: 2, KVUsage: 0.5, Preemptions: preempt}
}

// The view of a sequence of snapshots is one the contract allows at every wake and across wakes
// (controlloop.Tracker): one pool named by the snapshot, roles by name, each role's counts its
// pods' states, the four engine values of a serving pod and none of another, the gateway counter
// and the router's queue length published at the wake.
func TestViewOfIsAValidViewAcrossWakes(t *testing.T) {
	pd := []cluster.PoolSnapshot{
		{Name: "llama", At: 1_000_000, Arrivals: 3, FlowControlQueued: 2, Roles: []cluster.LoopRolePods{
			{Role: cluster.PoolRolePrefill, Pods: []cluster.LoopPod{{ID: "instance_0", State: cluster.PodReady, Metrics: metrics(900_000, 1, 0)}}},
			{Role: cluster.PoolRoleDecode, Pods: []cluster.LoopPod{{ID: "instance_1", State: cluster.PodReady, Metrics: metrics(950_000, 0, 1)},
				{ID: "autoscale-m-000001", State: cluster.PodPending}}},
		}},
		{Name: "llama", At: 2_000_000, Arrivals: 9, Roles: []cluster.LoopRolePods{
			{Role: cluster.PoolRolePrefill, Pods: []cluster.LoopPod{{ID: "instance_0", State: cluster.PodDraining, Metrics: metrics(1_900_000, 0, 2)}}},
			{Role: cluster.PoolRoleDecode, Pods: []cluster.LoopPod{{ID: "instance_1", State: cluster.PodReady, Metrics: metrics(1_950_000, 4, 1)},
				{ID: "autoscale-m-000001", State: cluster.PodLoading}, {ID: "autoscale-m-000002", State: cluster.PodPending}}},
		}},
	}
	var tr controlloop.Tracker
	for i, s := range pd {
		v := ViewOf(s)
		if err := tr.Observe(s.At, v); err != nil {
			t.Fatalf("view %d: %v", i, err)
		}
		p := v.Pools[0]
		if len(v.Pools) != 1 || p.Name != "llama" || p.Roles[0].Role != controlloop.RoleDecode || p.Roles[1].Role != controlloop.RolePrefill {
			t.Fatalf("view %d: %+v, want pool llama with roles decode then prefill", i, v)
		}
		if p.Router[0].Value != float64(s.FlowControlQueued) || p.Gateway[0].Value != float64(s.Arrivals) || p.Gateway[0].Published != s.At {
			t.Errorf("view %d: router %+v gateway %+v", i, p.Router, p.Gateway)
		}
		for _, g := range p.Roles {
			for _, pod := range g.Pods {
				serving := pod.State == controlloop.Ready || pod.State == controlloop.Draining
				if serving != (len(pod.Metrics) == 4) {
					t.Errorf("view %d: pod %s (%s) has %d metrics", i, pod.ID, pod.State, len(pod.Metrics))
				}
			}
		}
	}
	d := ViewOf(pd[1]).Pools[0].Roles[0]
	if d.Counts != (controlloop.Counts{Pending: 1, Loading: 1, Ready: 1}) {
		t.Errorf("decode counts %+v", d.Counts)
	}
	if w := d.Pods[0].Metrics[3]; w.Name != MetricRequestsWaiting || w.Value != 4 || w.Published != 1_950_000 || w.Unit != "requests" {
		t.Errorf("waiting %+v, want the engine's 4 published at 1.95 s", w)
	}
	co := ViewOf(cluster.PoolSnapshot{Name: "chat", At: 5, Roles: []cluster.LoopRolePods{{Role: 0, Pods: []cluster.LoopPod{{ID: "instance_0", State: cluster.PodReady, Metrics: metrics(5, 0, 0)}}}}})
	if err := co.Validate(5); err != nil || co.Pools[0].Roles[0].Role != controlloop.RolePrefillDecode {
		t.Errorf("a colocated view: %v %+v", err, co)
	}
}

// The label-free plugin view gives each source a distinct token counter, published at
// the engine's instant. Counters can change as the pod drains after accepting requests.
func TestViewOfPublishesPromptCountersAcrossWakes(t *testing.T) {
	m := metrics(90, 0, 0)
	m.Prompt = sim.PromptCounters{Available: true, PrefixCacheQueries: 100, PrefixCacheHits: 12,
		CachedBySource: report.CacheHits{Device: 12, Disk: 3, Host: 4, P2P: 5, ExternalUnspecified: 6}}
	var tr controlloop.Tracker
	for _, state := range []cluster.PodState{cluster.PodReady, cluster.PodDraining} {
		if state == cluster.PodDraining {
			// The first output arrives after the admission lookups.
			m.PublishedAt = 190
			m.Prompt.LocalCompute, m.Prompt.LocalCacheHit, m.Prompt.ExternalKVTransfer, m.Prompt.Cached = 70, 12, 18, 30
		}
		pod := cluster.LoopPod{ID: "p", State: state, Metrics: m}
		snap := cluster.PoolSnapshot{Name: "chat", At: m.PublishedAt + 10, Roles: []cluster.LoopRolePods{
			{Role: cluster.PoolRolePrefill, Pods: []cluster.LoopPod{pod}},
		}}
		view := ViewOf(snap)
		if err := tr.Observe(snap.At, view); err != nil {
			t.Fatal(err)
		}
		want := map[string]float64{
			"prefix_cache_hits_total": 12, "prefix_cache_queries_total": 100,
			"prompt_tokens_cached_device_total": 12, "prompt_tokens_cached_disk_total": 3,
			"prompt_tokens_cached_external_unspecified_total": 6, "prompt_tokens_cached_host_total": 4,
			"prompt_tokens_cached_p2p_total": 5, "prompt_tokens_cached_total": float64(m.Prompt.Cached),
			"prompt_tokens_external_kv_transfer_total": float64(m.Prompt.ExternalKVTransfer),
			"prompt_tokens_local_cache_hit_total":      float64(m.Prompt.LocalCacheHit),
			"prompt_tokens_local_compute_total":        float64(m.Prompt.LocalCompute),
		}
		for _, got := range view.Pools[0].Roles[0].Pods[0].Metrics {
			if value, ok := want[got.Name]; ok {
				if got.Kind != controlloop.Counter || got.Unit != "tokens" || got.Published != m.PublishedAt || got.Value != value {
					t.Errorf("got %+v, want a counter of %g tokens published at %d", got, value, m.PublishedAt)
				}
				delete(want, got.Name)
			}
		}
		if len(want) != 0 {
			t.Errorf("at wake %d missing counters %v", snap.At, want)
		}
	}
}

// A decision's actions become the cluster's counts in the order returned.
func TestCountsKeepTheOrderReturned(t *testing.T) {
	got, err := Counts(controlloop.Decision{Actions: []controlloop.Action{{Pool: "p", Role: controlloop.RolePrefill, Replicas: 2}, {Pool: "p", Role: controlloop.RoleDecode, Replicas: 0}}})
	want := []cluster.ReplicaCount{{Role: cluster.PoolRolePrefill, Replicas: 2}, {Role: cluster.PoolRoleDecode, Replicas: 0}}
	if err != nil || len(got) != 2 || got[0] != want[0] || got[1] != want[1] {
		t.Errorf("Counts = %v, %v; want %v", got, err, want)
	}
	if _, err := Counts(controlloop.Decision{Actions: []controlloop.Action{{Pool: "p", Role: "encode"}}}); err == nil {
		t.Error("a role the cluster does not scale was read")
	}
}

// Status is held to the contract: never held work, and after a wake the wake's decision.
func TestStatusIsHeldToTheDecision(t *testing.T) {
	l := &loop{last: controlloop.Decision{NextWake: 7, HasWake: true}}
	if err := l.checkStatus("Wake", 5, plugin.Status{NextWake: 7, HasWake: true}); err != nil {
		t.Errorf("the decision's Status refused: %v", err)
	}
	for name, c := range map[string]struct {
		call string
		st   plugin.Status
		want string
	}{
		"other wake":      {"Wake", plugin.Status{NextWake: 8, HasWake: true}, "disagrees with the decision"},
		"no wake":         {"Wake", plugin.Status{}, "disagrees with the decision"},
		"progress":        {"Wake", plugin.Status{NextWake: 7, HasWake: true, Progress: 1}, "disagrees with the decision"},
		"held":            {"Wake", plugin.Status{NextWake: 7, HasWake: true, Held: "x"}, "held work"},
		"held at start":   {"the run's start", plugin.Status{NextWake: 0, HasWake: true, Held: "x"}, "held work"},
		"start any wake?": {"the run's start", plugin.Status{NextWake: 3, HasWake: true}, ""},
	} {
		err := l.checkStatus(c.call, 5, c.st)
		if c.want == "" {
			if err != nil {
				t.Errorf("%s: refused: %v", name, err)
			}
			continue
		}
		if err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: err = %v, want %q", name, err, c.want)
		}
	}
}

// The host refuses a loop on a deployment with a pool at dp > 1, naming the loop; a deployment
// that names no loop hosts none.
func TestHostRefusesDataParallelPools(t *testing.T) {
	two := 2
	dep := &deployment.Deployment{Name: "llama", Pools: []deployment.Pool{{Role: deployment.RoleColocated, Nodes: 1, Instances: &two, Parallel: deployment.Parallelism{TP: 1, PP: 1, DP: 2}}}}
	l, err := pluginconfig.ParseBundle("s.yaml", []byte("kind: Scenario\n---\nkind: Deployment\ncontrol_loops:\n  plugins:\n    - name: steady\n      pools: [{name: llama, roles: [prefill-decode]}]\n      settings: {replicas: 1}\n"))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := Host(nil, cluster.PluginRun{List: l, Deployment: dep}); err == nil || !strings.Contains(err.Error(), "control_loops/steady#0") || !strings.Contains(err.Error(), "dp 2") {
		t.Errorf("err = %v, want a refusal of dp 2 naming the loop", err)
	}
	if hs, err := Host(nil, cluster.PluginRun{Deployment: dep}); err != nil || hs.Hosted != nil {
		t.Errorf("no loop named: %v %+v", err, hs)
	}
}

// scenario writes the cost model's test scenario with edit applied to its deployment, and
// returns the directory and file name.
func scenario(t *testing.T, edit func(*deployment.Deployment)) (dir, name string) {
	t.Helper()
	sc, dep, err := contracts.LoadBundle(filepath.Join("..", "..", "..", "testdata", "kernel", "aisimulate", "gpt-oss-120b-h200-fp4-vllm-tp4.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	edit(dep)
	var b strings.Builder
	for _, v := range []any{sc, dep} {
		d, err := yaml.Marshal(v)
		if err != nil {
			t.Fatal(err)
		}
		b.WriteString("---\n" + string(d))
	}
	dir = t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "s.yaml"), []byte(b.String()), 0o644); err != nil {
		t.Fatal(err)
	}
	return dir, "s.yaml"
}

// withLoop is the scenario with an h200 node pool of two nodes and loop steady at settings on its
// pool's prefill-decode role; extra adds keys to the control_loops block.
func withLoop(t *testing.T, settings map[string]any, extra map[string]any) (dir, name string) {
	return scenario(t, func(d *deployment.Deployment) {
		block := map[string]any{
			"node_pools": []any{map[string]any{"name": "pool-h200", "gpu_type": "h200", "gpus_per_node": 8, "gpu_memory_gib": 139.80072021,
				"initial_nodes": 2, "min_nodes": 1, "max_nodes": 2, "cost_per_hour": 30.0}},
			"plugins": []any{map[string]any{"name": "steady", "pools": []any{map[string]any{"name": d.Name, "roles": []any{"prefill-decode"}}}, "settings": settings}},
		}
		for k, v := range extra {
			block[k] = v
		}
		d.ControlLoops = block
	})
}

// blis runs `blis args...` in this test binary as a plugin binary that carries loop steady and
// this package, against the catalog and registry and the repository's defaults.
func blis(t *testing.T, args ...string) (stdout, stderr string, err error) {
	t.Helper()
	full := append(args, "--catalog", substratedata.MustCatalog(), "--registry", substratedata.MustRegistry(),
		"--defaults-filepath", filepath.Join("..", "..", "..", "defaults.yaml"))
	c := exec.Command(os.Args[0])
	c.Env = append(os.Environ(), legArgsEnv+"="+strings.Join(full, "\x1f"))
	var out, errBuf bytes.Buffer
	c.Stdout, c.Stderr = &out, &errBuf
	err = c.Run()
	// logrus quotes a message, escaping its own quotes; the tests read it as written.
	return out.String(), strings.ReplaceAll(errBuf.String(), `\"`, `"`), err
}

func tail(s string) string {
	lines := strings.Split(strings.TrimSpace(s), "\n")
	return strings.Join(lines[max(0, len(lines)-4):], "\n")
}

// End to end: a plugin binary that carries a loop and this package runs a scenario that names
// the loop. The loop's counts take effect (the pool grows from its one instance to three), the
// Result is valid and records the loop in its plugin record as an acted instance, and two runs
// give the same Result (INV-6).
func TestAPluginBinaryRunsTheLoopItCarries(t *testing.T) {
	if testing.Short() {
		t.Skip("runs blis")
	}
	dir, name := withLoop(t, map[string]any{"replicas": 3, "check_compute": true}, nil)
	run := []string{"run", "--scenarios", dir, "--scenario", name, "--num-requests", "40", "--rate", "20", "--seed", "3"}
	out, stderr, err := blis(t, run...)
	if err != nil {
		t.Fatalf("blis run: %v\n%s", err, tail(stderr))
	}
	var r result.Result
	if err := result.Unmarshal([]byte(out), &r); err != nil {
		t.Fatal(err)
	}
	if p := r.Validate(); !p.OK() {
		t.Errorf("the Result is not valid: %v", p.Errors())
	}
	if r.Plugins == nil || len(r.Plugins.Instances) != 1 {
		t.Fatalf("plugins %+v, want the one loop", r.Plugins)
	}
	in := r.Plugins.Instances[0]
	if in.ID != "control_loops/steady#0" || !in.Acted || in.Package != "github.com/inference-sim/inference-sim/sim/cluster/controlloophost" {
		t.Errorf("instance %+v, want control_loops/steady#0, acted, from this package", in)
	}
	if len(r.Plugins.Sections) == 0 {
		t.Error("an acted loop is a dependency of no section")
	}
	var doc map[string]any
	if err := json.Unmarshal([]byte(out), &doc); err != nil {
		t.Fatal(err)
	}
	// #2826 H4: the loop is named with the controller it models, its status in the list of
	// control loops' terms, and its evidence.
	recorded, _ := doc["plugins"].(map[string]any)["instances"].([]any)[0].(map[string]any)
	cl, _ := recorded["control_loop"].(map[string]any)
	up, _ := cl["upstream"].(map[string]any)
	if up["controller"] != steadyUpstream.Controller || up["version"] != steadyUpstream.Version || cl["status"] != "verified, not validated" {
		t.Errorf("control_loop %v, want upstream %+v and status verified, not validated", cl, steadyUpstream)
	}
	if ev, _ := recorded["evidence"].(map[string]any); ev["status"] != "verified" || ev["sources"] == nil {
		t.Errorf("evidence %v, want the loop's verified evidence and its sources", ev)
	}
	insts, _ := doc["reports"].(map[string]any)["engine"].(map[string]any)["instances"].(map[string]any)
	if len(insts) != 3 {
		t.Errorf("%d instances in the Result, want the 3 the loop set", len(insts))
	}
	again, _, err := blis(t, run...)
	if err != nil {
		t.Fatal(err)
	}
	if withoutRuntime(t, again) != withoutRuntime(t, out) {
		t.Error("two runs of the loop give different Results (INV-6)")
	}
}

func withoutRuntime(t *testing.T, s string) string {
	t.Helper()
	var doc map[string]any
	if err := json.Unmarshal([]byte(s), &doc); err != nil {
		t.Fatal(err)
	}
	delete(doc, "runtime")
	b, _ := json.Marshal(doc)
	return string(b)
}

// End to end, the start-up and run-time refusals: the built-in model autoscaler on the loop's
// pool is refused at start-up naming the loop; a Status that disagrees with the loop's decision,
// an action naming a pool or role the view does not have, a negative count and a loop whose
// Finish fails each end the run naming the loop; blis replay refuses a scenario that names a loop (INV-13).
func TestAPluginBinaryRefusesWhatTheHostRefuses(t *testing.T) {
	if testing.Short() {
		t.Skip("runs blis")
	}
	run := func(dir, name string) (string, error) {
		_, stderr, err := blis(t, "run", "--scenarios", dir, "--scenario", name, "--num-requests", "10", "--rate", "10")
		return stderr, err
	}
	auto, aname := withLoop(t, map[string]any{"replicas": 1}, map[string]any{"autoscaler": map[string]any{"interval_us": 1000000}})
	if stderr, err := run(auto, aname); err == nil || !strings.Contains(stderr, "control_loops/steady#0") || !strings.Contains(stderr, "built-in model-autoscaler") {
		t.Errorf("a loop beside the model autoscaler: %v\n%s", err, tail(stderr))
	}
	bad, bname := withLoop(t, map[string]any{"replicas": 1, "wrong_status": true}, nil)
	if stderr, err := run(bad, bname); err == nil || !strings.Contains(stderr, "plugin control_loops/steady#0: Status") || !strings.Contains(stderr, "disagrees with the decision") {
		t.Errorf("a Status off the decision: %v\n%s", err, tail(stderr))
	}
	for what, c := range map[string]struct {
		settings map[string]any
		want     string
	}{
		"an unknown pool":  {map[string]any{"replicas": 1, "pool": "nope"}, `names pool "nope", which the view does not have`},
		"an unknown role":  {map[string]any{"replicas": 1, "role": "decode"}, `names role "decode" of pool`},
		"a negative count": {map[string]any{"replicas": -1}, "a count is not negative"},
		"a failed Finish":  {map[string]any{"replicas": 1, "fail_finish": true}, "plugin control_loops/steady#0: Finish: the loop could not finish"},
	} {
		dir, name := withLoop(t, c.settings, nil)
		if stderr, err := run(dir, name); err == nil || !strings.Contains(stderr, "plugin control_loops/steady#0: ") || !strings.Contains(stderr, c.want) {
			t.Errorf("%s: %v, want the run to end naming the loop and saying %q\n%s", what, err, c.want, tail(stderr))
		}
	}
	plain, pname := scenario(t, func(*deployment.Deployment) {})
	prefix := filepath.Join(t.TempDir(), "trace")
	if _, stderr, err := blis(t, "run", "--scenarios", plain, "--scenario", pname, "--num-requests", "5", "--rate", "5", "--trace-output", prefix); err != nil {
		t.Fatalf("run for the trace: %v\n%s", err, tail(stderr))
	}
	ok, oname := withLoop(t, map[string]any{"replicas": 1}, nil)
	_, stderr, err := blis(t, "replay", "--scenarios", ok, "--scenario", oname, "--trace-header", prefix+".yaml", "--trace-data", prefix+".csv")
	if err == nil || !strings.Contains(stderr, "blis replay does not support plugins of seam") || !strings.Contains(stderr, "INV-13") {
		t.Errorf("replay of a loop: %v\n%s", err, tail(stderr))
	}
}
