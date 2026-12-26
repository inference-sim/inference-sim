package llmd

import (
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"testing"

	cengine "github.com/inference-sim/inference-sim/engines/vllm/core/runconfig"

	"sigs.k8s.io/yaml"

	"github.com/inference-sim/inference-sim/sim"
	"github.com/inference-sim/inference-sim/sim/cluster"
)

// preciseConfig is llm-d's test/e2e/artifacts/config/sim-epp-kvcache-config.yaml with its two environment
// variables substituted (the model, and a render URL the simulated model servers answer), plus
// any extra producer parameters.
func preciseConfig(extra string) string {
	return `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: token-producer
  parameters:
    modelName: test-model
    vllm:
      url: http://render.blis.local:8000
- type: precise-prefix-cache-producer
  parameters:
    tokenProcessorConfig:
      blockSizeTokens: 16
    kvEventsConfig:
      zmqEndpoint: tcp://0.0.0.0:5557
      allowUntrustedPublishers: true
    indexerConfig:
      kvBlockIndexConfig:
        enableMetrics: false
        metricsLoggingInterval: 60000000000
` + extra + `- type: prefix-cache-scorer
  parameters:
    prefixMatchInfoProducerName: precise-prefix-cache-producer
- type: max-score-picker
- type: single-profile-handler
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: max-score-picker
  - pluginRef: prefix-cache-scorer
    weight: 10
`
}

type preciseRun struct {
	reqs []*sim.Request
	cs   *cluster.ClusterSimulator
	gw   *Gateway
}

func runPrecise(t *testing.T, dep cluster.DeploymentConfig, reqs []*sim.Request, config string, opts Options) preciseRun {
	t.Helper()
	cs := newCluster(dep, cluster.NewSliceRequestSource(reqs), nil)
	opts.Model = "test-model"
	if opts.EPPFlags == nil {
		opts.EPPFlags = append(DefaultEPPFlags(), "--config-text="+config)
	}
	gw := New(opts)
	cs.SetGateway(gw)
	if err := cs.Run(); err != nil {
		t.Fatalf("Run: %v", err)
	}
	return preciseRun{reqs: reqs, cs: cs, gw: gw}
}

// prefixGroups returns n requests per group, each group sharing one prefixLen-token prefix,
// groups interleaved, gapUs apart.
func prefixGroups(groups, n int, prefixLen int, gapUs int64) []*sim.Request {
	var reqs []*sim.Request
	for g := 0; g < groups; g++ {
		for i, r := range testRequests(n, int64(50+g), 0, prefixLen) {
			r.ID = fmt.Sprintf("g%d_%d", g, i)
			r.ArrivalTime = int64(i*groups+g) * gapUs
			r.PrefixGroup = fmt.Sprintf("g%d", g)
			reqs = append(reqs, r)
		}
	}
	return reqs
}

// TestPrecisePrefix_RoutesToTheInstanceHoldingTheBlocks: with the engines' KV events, requests
// sharing a prefix go to the instance whose cache holds it, group by group.
func TestPrecisePrefix_RoutesToTheInstanceHoldingTheBlocks(t *testing.T) {
	run := runPrecise(t, testDeployment(4), prefixGroups(3, 15, 256, 30000), preciseConfig(""), Options{})
	for g := 0; g < 3; g++ {
		where := map[string]int{}
		for _, r := range run.reqs {
			if r.PrefixGroup == fmt.Sprintf("g%d", g) {
				where[r.AssignedInstance]++
			}
		}
		if len(where) != 1 {
			t.Errorf("prefix group %d spread over %v; precise prefix routing keeps it where its blocks are", g, where)
		}
	}
	if len(run.gw.req.PrefixIndexes) != 1 || !run.gw.router.WantsKVEvents() {
		t.Fatalf("%d precise-prefix producers receive KV events, want 1", len(run.gw.req.PrefixIndexes))
	}
}

// One 64-token store supplies four 16-token keys. A later prompt can share only part
// of a page, even on the second page. Only delivered events can earn a score.
func TestPrecisePrefix_ScoresSharedBlocksWithinEnginePages(t *testing.T) {
	// The scorer has weight 10 and the 128-token prompts have eight producer
	// blocks. Sharing 15, 16, 48 or 80 tokens matches 0, 1, 3 or 5 of them.
	probes := []struct {
		shared int
		score  string
	}{{15, "0"}, {16, "1.25"}, {48, "3.75"}, {80, "6.25"}}
	for _, delay := range []int64{0, 10_000_000} {
		dep := testDeployment(2)
		editEngine(&dep, func(c *cengine.SimConfig) {
			c.KVCacheConfig = cengine.NewKVCacheConfig(10000, 64, 0, 0, 0, 0)
		})
		reqs := testRequests(1+len(probes), 37, 500_000, 128)
		for i, r := range reqs {
			r.InputTokens = r.InputTokens[:128]
			if i > 0 {
				r.InputTokens[probes[i-1].shared] ^= 1
			}
		}
		cs := newCluster(dep, cluster.NewSliceRequestSource(reqs), nil)
		config := preciseConfig("    speculativeIndexing: false\n")
		gw := New(Options{Model: "test-model", KVEventDelayUs: delay, EPPFlags: append(DefaultEPPFlags(), "--config-text="+config)})
		scores := map[string]string{}
		gw.observe = func(kind, detail string) {
			if kind == "score" {
				fields := strings.Fields(detail)
				scores[fields[0]] = fields[2]
			}
		}
		cs.SetGateway(gw)
		if err := cs.Run(); err != nil {
			t.Fatal(err)
		}
		for i, probe := range probes {
			r := reqs[i+1]
			want := probe.score
			if delay > 0 {
				want = "0"
			}
			if got := scores[r.ID]; got != want {
				t.Errorf("delay %d, %d shared tokens: score %q, want %s", delay, probe.shared, got, want)
			}
			if want != "0" && r.AssignedInstance != reqs[0].AssignedInstance {
				t.Errorf("%d shared tokens: routed to %s, want %s", probe.shared, r.AssignedInstance, reqs[0].AssignedInstance)
			}
		}
	}
}

// With two decode context ranks, a 16-token block spans 32 tokens. The
// router can also have a second engine without DCP publishing 16-token
// pages. A producer's key must divide both.
func TestPrecisePrefix_DecodeContextParallel(t *testing.T) {
	for _, tc := range []struct {
		name       string
		dcp        [2]int
		key        int
		score      string
		refuseSize int
	}{
		{"split", [2]int{2, 2}, 16, "3.75", 0},
		{"whole", [2]int{2, 2}, 32, "2.5", 0},
		{"non-divisor", [2]int{2, 2}, 24, "", 32},
		{"mixed", [2]int{2, 1}, 16, "3.75", 0},
		{"too-large-for-second", [2]int{2, 1}, 32, "", 16},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dep := testDeployment(2)
			editEngine(&dep, func(c *cengine.SimConfig) { c.TP = 2 })
			dep.NewEngine = func(index int, cfg sim.InstanceConfig) (*sim.EngineDriver, error) {
				extra := fmt.Sprintf("enable_scale_out: true\ndecode_context_parallel_size: %d\n", tc.dcp[index])
				return compatEngineFactoryStating(false, pdTicks, extra)(index, cfg)
			}
			// Each cold prompt warms one engine. Its follow-up shares 48 of
			// 128 tokens, or 3/8 of the 16-token keys and 1/4 of the 32-token
			// keys. Only delivered stores can earn the score (weight 10).
			reqs := prefixGroups(2, 2, 128, 500_000)
			for i, r := range reqs {
				r.InputTokens = r.InputTokens[:128]
				if i%2 == 1 {
					r.InputTokens[48] ^= 1
				}
			}
			cs := newCluster(dep, cluster.NewSliceRequestSource(reqs), nil)
			config := strings.Replace(preciseConfig("    speculativeIndexing: false\n"),
				"blockSizeTokens: 16", fmt.Sprintf("blockSizeTokens: %d", tc.key), 1)
			gw := New(Options{Model: "test-model", EPPFlags: append(DefaultEPPFlags(), "--config-text="+config)})
			scores := map[string]string{}
			gw.observe = func(kind, detail string) {
				if kind == "score" {
					fields := strings.Fields(detail)
					scores[fields[0]] = fields[2]
				}
			}
			cs.SetGateway(gw)
			err := cs.Run()
			if tc.refuseSize != 0 {
				want := fmt.Sprintf("KV block size is %d", tc.refuseSize)
				if err == nil || !strings.Contains(err.Error(), want) {
					t.Fatalf("want a refusal containing %q, got %v", want, err)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if reqs[0].AssignedInstance == reqs[2].AssignedInstance {
				t.Fatal("the two cold prompts did not exercise both engines")
			}
			for _, i := range []int{0, 2} {
				first, next := reqs[i], reqs[i+1]
				if scores[next.ID] != tc.score || next.AssignedInstance != first.AssignedInstance {
					t.Errorf("%s scored %q on %s, want %s on %s", next.ID, scores[next.ID], next.AssignedInstance, tc.score, first.AssignedInstance)
				}
			}
			for _, inst := range cs.Instances() {
				if err := gw.checkLatePod(inst); err != nil {
					t.Errorf("the same engine must also be accepted at scale-up: %v", err)
				}
			}
		})
	}
}

// TestPrecisePrefix_EventDelay: the router learns of cached blocks only when their events arrive.
// With no delay a group's later requests follow the first; with a delay longer than the run the
// router never sees a block and the prefix scorer cannot keep the group together.
func TestPrecisePrefix_EventDelay(t *testing.T) {
	spread := func(delay int64) int {
		run := runPrecise(t, testDeployment(4), prefixGroups(1, 20, 256, 30000), preciseConfig(""), Options{KVEventDelayUs: delay})
		where := map[string]bool{}
		for _, r := range run.reqs {
			where[r.AssignedInstance] = true
		}
		return len(where)
	}
	if prompt, late := spread(0), spread(3_600_000_000); prompt != 1 || late < 2 {
		t.Errorf("instances used: %d with no delay (want 1), %d with a one-hour delay (want several)", prompt, late)
	}
}

// TestPrecisePrefix_FollowsEvictions: when a small cache evicts blocks of a prefix, the precise
// index (fed by removed-block events) stops matching them on that pod, so the prefix score drops;
// the approximate index, which has no eviction signal until its own LRU evicts, still matches the
// whole prefix there at that moment.
//
// The test asserts this at the router: for one request, the score the prefix-cache scorer gives the
// pod the request goes to. That score is matchBlocks/totalBlocks times the weight (llm-d-router's
// scorer/prefix/plugin.go:163), so the matched blocks follow from the score and the prompt length:
// totalBlocks is floor(tokens/16) for the precise producer (preciseprefixcache/producer.go:609) and
// ceil(tokens/64) for the approximate one, whose block is at least minBlockSizeTokens 64
// (approximateprefix/plugin.go:63, :407).
//
// Mean TTFT is only logged. On llm-d v1.1.0 it no longer separates the two indexes in this scenario:
// the approximate index sizes itself in router blocks converted from the engine's blocks
// (approximateprefix/plugin.go:925-928), 160 engine blocks of 16 tokens becoming 40 router blocks of
// 64, so it no longer outlives the engine's cache by 4x; and the max-score picker breaks ties by a
// strict per-pool round-robin (picker/maxscore/picker.go:108-121), so 12 groups land 4 per instance
// under both indexes. A partly evicted prefix still scores highest on the same pod under both, so
// both route alike (2389 us each, against 2402 and 3941 us on the fork before v1.1.0).
func TestPrecisePrefix_FollowsEvictions(t *testing.T) {
	const approx = `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: approx-prefix-cache-producer
- type: prefix-cache-scorer
- type: max-score-picker
- type: single-profile-handler
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: max-score-picker
  - pluginRef: prefix-cache-scorer
    weight: 10
`
	const prefixLen, weight = 512, 10.0
	type routed struct {
		inst    string
		matched int // prefix blocks the index matched on inst
		removed int // blocks inst's engine had reported removed when the request was routed
	}
	run := func(config string, blockTokens int, ceil bool) (map[string]routed, float64) {
		dep := testDeployment(3)
		// A few prompts' worth per instance. 160, not 120: under #1946's engine admission (#1943,
		// #1948) a 120-block engine thrashes and records no prefix hit at all, even on main with
		// one instance, so no prefix index could be compared there.
		editEngine(&dep, func(c *cengine.SimConfig) { c.KVCacheConfig = cengine.NewKVCacheConfig(160, 16, 0, 0, 0, 0) })
		reqs := prefixGroups(12, 6, prefixLen, 20000)
		tokens := map[string]int{}
		for _, r := range reqs {
			tokens[r.ID] = len(r.InputTokens)
		}
		cs := newCluster(dep, cluster.NewSliceRequestSource(reqs), nil)
		gw := New(Options{Model: "test-model", EPPFlags: append(DefaultEPPFlags(), "--config-text="+config)})
		removed := map[string]int{}
		out := map[string]routed{}
		gw.observe = func(kind, detail string) {
			f := strings.Fields(detail)
			switch kind {
			case "kvevent":
				if f[len(f)-1] == "true" {
					removed[f[0]]++
				}
			case "score":
				score, err := strconv.ParseFloat(f[2], 64)
				if err != nil {
					t.Fatalf("score %q: %v", detail, err)
				}
				total := tokens[f[0]] / blockTokens
				if ceil && tokens[f[0]]%blockTokens != 0 {
					total++
				}
				m := score / weight * float64(total)
				if math.Abs(m-math.Round(m)) > 1e-6 {
					t.Fatalf("%s: score %g is not a whole number of %d blocks out of %d", f[0], score, blockTokens, total)
				}
				out[f[0]] = routed{inst: f[1], matched: int(math.Round(m)), removed: removed[f[1]]}
			}
		}
		cs.SetGateway(gw)
		if err := cs.Run(); err != nil {
			t.Fatalf("Run: %v", err)
		}
		m := cs.AggregatedMetrics()
		var sum float64
		for _, v := range m.RequestTTFTs {
			sum += v
		}
		return out, sum / float64(len(m.RequestTTFTs))
	}
	precise, preciseTTFT := run(preciseConfig(""), 16, false)
	approximate, approxTTFT := run(approx, 64, true)
	t.Logf("mean TTFT (logged, not asserted): precise %.0f us, approximate %.0f us", preciseTTFT, approxTTFT)

	// (a) A request whose group the precise index has seen on the pod it goes to, after that pod's
	// engine reported removed blocks: the precise index matches fewer than the whole prefix there.
	// (b) For that request the approximate index, on the same pod, still matches the whole prefix.
	seen := map[string]bool{} // group@pod, for requests routed before
	dropped := 0
	for g := 0; g < 12; g++ {
		for i := 0; i < 6; i++ {
			id := fmt.Sprintf("g%d_%d", g, i)
			p, a := precise[id], approximate[id]
			key := fmt.Sprintf("g%d@%s", g, p.inst)
			if seen[key] && p.removed > 0 && p.matched < prefixLen/16 {
				dropped++
				t.Logf("%s on %s after %d removed blocks: precise matches %d of %d prefix blocks, approximate %d of %d on %s",
					id, p.inst, p.removed, p.matched, prefixLen/16, a.matched, prefixLen/64, a.inst)
				if a.inst != p.inst || a.matched != prefixLen/64 {
					t.Errorf("%s: the approximate index matches %d of %d prefix blocks on %s, want the whole prefix on %s (it has no eviction signal)",
						id, a.matched, prefixLen/64, a.inst, p.inst)
				}
			}
			seen[key] = true
		}
	}
	if dropped == 0 {
		t.Errorf("the precise index never dropped an evicted prefix block: it does not follow the engines' evictions")
	}
}

// TestPrecisePrefix_IndexFollowsTheEnginesCache: every block an engine still caches at the end of a
// run with no event delay is in the router's index for that pod, and nothing else is.
func TestPrecisePrefix_IndexFollowsTheEnginesCache(t *testing.T) {
	skipRetiredEngine(t, "the engine does not list its cached block hashes")
	dep := testDeployment(2)
	editEngine(&dep, func(c *cengine.SimConfig) { c.KVCacheConfig = cengine.NewKVCacheConfig(200, 16, 0, 0, 0, 0) })
	run := runPrecise(t, dep, prefixGroups(6, 5, 128, 15000), preciseConfig(""), Options{})
	for _, inst := range run.cs.Instances() {
		got := kvBlocks(t, run.gw, inst.ID(), "")
		want := inst.CachedBlockHashes()
		if len(want) == 0 {
			t.Fatalf("%s caches no block; the check would be vacuous", inst.ID())
		}
		if len(got) != len(want) {
			t.Errorf("%s: the router indexes %d blocks, the engine caches %d", inst.ID(), len(got), len(want))
		}
		for _, h := range want {
			if !got[engineKey(h)] {
				t.Errorf("%s: cached block %s is not in the router's index", inst.ID(), h[:12])
				break
			}
		}
	}
}

// TestPrecisePrefix_SampleConfigs: llm-d's own precise-prefix sample configurations either run
// (environment variables substituted, as kind-dev-env.sh does) or are refused with the reason.
func TestPrecisePrefix_SampleConfigs(t *testing.T) {
	dir := forkConfigDir(t)
	for _, tc := range []struct {
		file       string
		blockSize  int64
		wantRefuse string
	}{
		{"epp-precise-prefix-cache-config.yaml", 64, ""},
		{"sim-epp-kvcache-config.yaml", 16, ""},
		{"sim-epp-tokenizer-vllm-http-config.yaml", 16, ""},
		{"sim-epp-no-hit-lru.yaml", 5, ""},
		{"sim-epp-no-hit-lru.yaml", 16, "cuts block keys every 5 tokens"}, // on engines with another block size
	} {
		t.Run(fmt.Sprintf("%s/%d-token-blocks", tc.file, tc.blockSize), func(t *testing.T) {
			raw, err := os.ReadFile(filepath.Join(dir, tc.file))
			if err != nil {
				t.Fatal(err)
			}
			config := strings.NewReplacer("${MODEL_NAME}", "test-model", "${VLLM_RENDER_URL}", "http://render.blis.local:8000",
				"hf-repo/model-name", "test-model", "http://localhost:8000", "http://render.blis.local:8000").Replace(string(raw))
			dep := testDeployment(2)
			editEngine(&dep, func(c *cengine.SimConfig) {
				c.KVCacheConfig = cengine.NewKVCacheConfig(10000, tc.blockSize, 0, 0, 0, 0)
			})
			cs := newCluster(dep, cluster.NewSliceRequestSource(prefixGroups(2, 5, 128, 20000)), nil)
			cs.SetGateway(New(Options{Model: "test-model", EPPFlags: append(DefaultEPPFlags(), "--config-text="+config)}))
			err = cs.Run()
			switch {
			case tc.wantRefuse == "" && err != nil:
				t.Fatalf("want it to run, got %v", err)
			case tc.wantRefuse != "" && (err == nil || !strings.Contains(err.Error(), tc.wantRefuse)):
				t.Fatalf("want a refusal containing %q, got %v", tc.wantRefuse, err)
			}
		})
	}
}

// forkConfigDir is test/e2e/artifacts/config of the router module BLIS builds against (deploy/config
// before llm-d v1.1.0).
func forkConfigDir(t *testing.T) string {
	t.Helper()
	out, err := goListModuleDir("github.com/llm-d/llm-d-router")
	if err != nil {
		t.Fatal(err)
	}
	return filepath.Join(out, "test", "e2e", "artifacts", "config")
}

// TestPrecisePrefix_ClearIsOrderedWithDelayedBatches: when an instance terminates while its KV
// event batches are still in flight (a delivery delay), the clear arrives after every batch the
// instance published before terminating, nothing of it is delivered after the clear, and the
// router's index for its pod ends empty.
func TestPrecisePrefix_ClearIsOrderedWithDelayedBatches(t *testing.T) {
	reqs := prefixGroups(1, 10, 256, 30000) // one group: it stays on one instance
	late := testRequests(1, 99, 0, 0)[0]
	late.ID, late.ArrivalTime = "late", 2_000_000
	after := testRequests(1, 98, 0, 0)[0] // keeps the run going past the clear (deliveries are daemon events)
	after.ID, after.ArrivalTime = "after", 6_000_000
	reqs = append(reqs, late, after)
	cs := newCluster(testDeployment(2), cluster.NewSliceRequestSource(reqs), nil)
	gw := New(Options{Model: "test-model", KVEventDelayUs: 1_900_000, EPPFlags: append(DefaultEPPFlags(), "--config-text="+preciseConfig(""))})
	var victim cluster.InstanceID
	var events []string
	gw.observe = func(kind, detail string) {
		switch kind {
		case "request":
			if detail == "late" {
				victim = cluster.InstanceID(reqs[0].AssignedInstance)
				events = append(events, "terminate")
				for _, inst := range cs.Instances() {
					if inst.ID() == victim {
						inst.TransitionTo(sim.InstanceStateTerminated)
					}
				}
			}
		case "kvdeliver":
			if victim != "" && strings.HasPrefix(detail, string(victim)+" ") {
				events = append(events, "deliver")
			}
		case "kvclear":
			events = append(events, "clear "+detail)
		}
	}
	cs.SetGateway(gw)
	if err := cs.Run(); err != nil {
		t.Fatalf("Run: %v", err)
	}
	seq := strings.Join(events, ",")
	if !strings.HasPrefix(seq, "terminate,deliver") || !strings.HasSuffix(seq, ",clear "+string(victim)) {
		t.Fatalf("after termination: %s; want the in-flight batches delivered, then the clear, then nothing", seq)
	}
	if got := kvBlocks(t, gw, victim, ""); len(got) != 0 {
		t.Fatalf("the terminated pod still indexes %d blocks", len(got))
	}
}

// TestPrecisePrefix_PerfHelmConfig: the EndpointPickerConfig and EPP flags embedded in llm-d's
// test/perf/config/router-configs/precise-prefix.yaml (Helm values) run unchanged: endpoint
// notification source, pod discovery settings (inert: the simulated pods are given, not
// discovered), speculative indexing, and the active-request, KV-utilization, prefix and no-hit-LRU
// scorers.
func TestPrecisePrefix_PerfHelmConfig(t *testing.T) {
	raw, err := os.ReadFile(filepath.Join(forkConfigDir(t), "..", "..", "..", "..", "test", "perf", "config", "router-configs", "precise-prefix.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	var values struct {
		Router struct {
			EPP struct {
				Flags               map[string]any    `json:"flags"`
				PluginsConfigFile   string            `json:"pluginsConfigFile"`
				PluginsCustomConfig map[string]string `json:"pluginsCustomConfig"`
			} `json:"epp"`
		} `json:"router"`
	}
	if err := yaml.Unmarshal(raw, &values); err != nil {
		t.Fatal(err)
	}
	epp := values.Router.EPP
	config := epp.PluginsCustomConfig[epp.PluginsConfigFile]
	if !strings.Contains(config, "precise-prefix-cache-producer") || !strings.Contains(config, "speculativeIndexing: true") {
		t.Fatalf("the embedded config %q was not found or changed shape", epp.PluginsConfigFile)
	}
	flags := DefaultEPPFlags()
	for name, v := range epp.Flags {
		flags = append(flags, fmt.Sprintf("--%s=%v", name, v))
	}
	sort.Strings(flags[2:])
	flags = append(flags, "--config-text="+config)
	run := runPrecise(t, testDeployment(3), prefixGroups(3, 8, 256, 20000), "", Options{EPPFlags: flags})
	if m := run.cs.AggregatedMetrics(); m.CompletedRequests != len(run.reqs) {
		t.Fatalf("completed %d of %d", m.CompletedRequests, len(run.reqs))
	}
}

// observedTierStores installs an observer over the KV events the router receives. `stored` is, per
// pod and per tier, the engine keys it was told to STORE there — a store-only set, because the
// gateway refcounts an engine hash's stores, so a full net reconstruction would not match the
// router; the set still bounds the router's index soundly (it may never index on a tier a block
// never stored there). `byTier` counts store events per tier and `removedByTier` removal events per
// tier ("" is normalized to "gpu", the router's device-cache tier). All fill as the run delivers
// events; a clear event (empty hash, a dropped field) is skipped.
func observedTierStores(gw *Gateway) (stored map[string]map[uint64]bool, byTier, removedByTier map[string]int) {
	stored = map[string]map[uint64]bool{}
	byTier = map[string]int{}
	removedByTier = map[string]int{}
	gw.observe = func(kind, detail string) {
		if kind != "kvevent" {
			return
		}
		f := strings.Fields(detail) // inst "tier" hash removed
		if len(f) != 4 {
			return // a clear event prints an empty hash and drops a field
		}
		tier := strings.Trim(f[1], `"`)
		if tier == "" {
			tier = "gpu" // the router keys the device cache under "gpu" (empty medium normalized)
		}
		if f[3] == "true" {
			removedByTier[tier]++
			return
		}
		byTier[tier]++
		key := f[0] + " " + tier
		if stored[key] == nil {
			stored[key] = map[uint64]bool{}
		}
		stored[key][engineKey(f[2])] = true
	}
	return stored, byTier, removedByTier
}

// TestPrecisePrefix_OffloadTiersReachTheRouter (#3085 regression): with a CPU tier and a storage
// (fs) tier that enables KV events, the router receives events for BOTH offload tiers, not the GPU
// cache alone. Before the fix every event carried an empty tier (the device cache) and the router
// indexed nothing on cpu or storage.
func TestPrecisePrefix_OffloadTiersReachTheRouter(t *testing.T) {
	dep := testDeployment(2)
	editEngine(&dep, func(c *cengine.SimConfig) { c.KVCacheConfig = cengine.NewKVCacheConfig(64, 16, 0, 0, 0, 0) })
	extra := "enable_scale_out: true\n" +
		"placement: {hardware: H100, tensor: 1, ranks_per_node: 8, nodes: 1}\n" +
		"kv_offload: {connector: OffloadingConnector, spec: TieringOffloadingSpec, cpu_bytes: 98304, bytes_per_block: 4096, " +
		"secondary_tiers: [{type: fs, root_dir: /mnt, device_class: nvme_gen4, enable_kv_events: true}]}\n"
	dep.NewEngine = compatEngineFactoryStating(false, pdTicks, extra)
	cs := newCluster(dep, cluster.NewSliceRequestSource(prefixGroups(16, 4, 48, 2000)), nil)
	gw := New(Options{Model: "test-model", EPPFlags: append(DefaultEPPFlags(), "--config-text="+preciseConfig(""))})
	_, byTier, _ := observedTierStores(gw)
	cs.SetGateway(gw)
	if err := cs.Run(); err != nil {
		t.Fatalf("Run: %v", err)
	}
	for _, tier := range []string{"cpu", "storage"} {
		if byTier[tier] == 0 {
			t.Errorf("the router received no %q-tier events; events by tier: %v", tier, byTier)
		}
	}
}

// TestPrecisePrefix_IndexFollowsEveryTier (#3085): with a CPU offload tier, the engine publishes the
// tier's stores and removals (medium CPU), so the router indexes the CPU tier, not the GPU cache
// alone. The router never indexes on a tier a block its events never stored there, the CPU tier is
// not empty, and CPU removals reach the router (the tier evicts under this config).
func TestPrecisePrefix_IndexFollowsEveryTier(t *testing.T) {
	dep := testDeployment(2)
	editEngine(&dep, func(c *cengine.SimConfig) { c.KVCacheConfig = cengine.NewKVCacheConfig(64, 16, 0, 0, 0, 0) }) // small GPU forces eviction to CPU
	extra := "enable_scale_out: true\n" +
		"placement: {hardware: H100, tensor: 1, ranks_per_node: 8, nodes: 1}\n" +
		"kv_offload: {connector: OffloadingConnector, spec: CPUOffloadingSpec, cpu_bytes: 98304, bytes_per_block: 4096}\n"
	dep.NewEngine = compatEngineFactoryStating(false, pdTicks, extra)
	reqs := prefixGroups(16, 4, 48, 2000)
	cs := newCluster(dep, cluster.NewSliceRequestSource(reqs), nil)
	gw := New(Options{Model: "test-model", EPPFlags: append(DefaultEPPFlags(), "--config-text="+preciseConfig(""))})
	stored, byTier, removedByTier := observedTierStores(gw)
	cs.SetGateway(gw)
	if err := cs.Run(); err != nil {
		t.Fatalf("Run: %v", err)
	}
	if byTier["cpu"] == 0 {
		t.Fatal("the router received no CPU-tier events: the CPU offload tier is invisible to it")
	}
	if removedByTier["cpu"] == 0 {
		t.Error("the router received no CPU-tier removals though the tier evicts under this config")
	}
	cpuIndexed := 0
	for _, inst := range cs.Instances() {
		for _, tier := range []string{"gpu", "cpu"} {
			got := kvBlocks(t, gw, inst.ID(), tier)
			if tier == "cpu" {
				cpuIndexed += len(got)
			}
			// The router may never index on a tier a block its events never stored there.
			ever := stored[string(inst.ID())+" "+tier]
			for k := range got {
				if !ever[k] {
					t.Errorf("%s %s: the router indexes a block its events never stored there", inst.ID(), tier)
					break
				}
			}
		}
	}
	if cpuIndexed == 0 {
		t.Error("the router's CPU-tier index is empty though it received CPU events")
	}
}

// TestPrecisePrefix_CachedBlockSurvivesCanonicalizerChurn (review 6205960463): unique prompts
// churn the prompt canonicalizer far past its capacity while a shared prefix stays cached on an
// engine; a later request with that prefix still matches it in the router's index and goes there.
func TestPrecisePrefix_CachedBlockSurvivesCanonicalizerChurn(t *testing.T) {
	first := prefixGroups(1, 1, 256, 0)[0]
	var reqs []*sim.Request
	reqs = append(reqs, first)
	for i, r := range testRequests(40, 77, 20000, 0) { // ~6 unique blocks each: ~240 chains
		r.ID = fmt.Sprintf("unique_%d", i)
		r.ArrivalTime += 100000
		reqs = append(reqs, r)
	}
	again := prefixGroups(1, 2, 256, 0)[1] // same prefix as first, new suffix
	again.ID, again.ArrivalTime = "again", 2_000_000
	reqs = append(reqs, again)

	cs := newCluster(testDeployment(4), cluster.NewSliceRequestSource(reqs), nil)
	gw := New(Options{Model: "test-model", EPPFlags: append(DefaultEPPFlags(), "--config-text="+preciseConfig(""))})
	gw.canonCapacity = 40 // far below the chains the unique prompts introduce
	var score string
	gw.observe = func(kind, detail string) {
		if kind == "score" && strings.HasPrefix(detail, "again ") {
			score = detail
		}
	}
	cs.SetGateway(gw)
	if err := cs.Run(); err != nil {
		t.Fatalf("Run: %v", err)
	}
	if again.AssignedInstance != first.AssignedInstance || strings.HasSuffix(score, " 0") {
		t.Fatalf("the repeated prefix went to %s (score %q), not %s where it is cached", again.AssignedInstance, score, first.AssignedInstance)
	}
}

// TestPrecisePrefix_DelayedRemovalKeepsTheRouterKey (review 6206561059): an engine evicts a cached
// prefix while unique prompts churn the prompt canonicalizer far past its capacity, and the
// removal's delivery is delayed. Until it arrives the router still indexes the prefix, so a
// matching request still matches it; after it arrives, one no longer does. The probes are too
// long ever to fit the engine's cache, so they are routed and then dropped, caching nothing.
func TestPrecisePrefix_DelayedRemovalKeepsTheRouterKey(t *testing.T) {
	skipRetiredEngine(t, "the engine does not list its cached block hashes")
	const delay = 1_000_000
	group := prefixGroups(1, 1, 256, 0)
	reqs := []*sim.Request{group[0]}
	for i, r := range testRequests(12, 77, 20000, 320) { // each needs most of the cache
		r.ID = fmt.Sprintf("unique_%d", i)
		r.ArrivalTime += 2_000_000 // after the prefix's store has reached the router
		reqs = append(reqs, r)
	}
	probe := func(id string, at int64) *sim.Request {
		r := *group[0]
		r.ID, r.ArrivalTime, r.State = id, at, sim.StateQueued
		r.InputTokens = append(append([]sim.TokenID{}, group[0].InputTokens[:256]...), make([]sim.TokenID, 700)...)
		return &r
	}
	reqs = append(reqs, probe("before", 2_500_000), probe("after", 4_500_000))

	dep := testDeployment(1)
	editEngine(&dep, func(c *cengine.SimConfig) { c.KVCacheConfig = cengine.NewKVCacheConfig(40, 16, 0, 0, 0, 0) })
	cs := newCluster(dep, cluster.NewSliceRequestSource(reqs), nil)
	gw := New(Options{Model: "test-model", KVEventDelayUs: delay, EPPFlags: append(DefaultEPPFlags(), "--config-text="+preciseConfig(""))})
	gw.canonCapacity = 20
	var prefixBlocks []string
	scores := map[string]string{}
	gw.observe = func(kind, detail string) {
		switch kind {
		case "request":
			inst := cs.Instances()[0]
			switch detail {
			case "unique_0":
				prefixBlocks = inst.CachedBlockHashes() // the first request's blocks
			case "before":
				cached := map[string]bool{}
				for _, h := range inst.CachedBlockHashes() {
					cached[h] = true
				}
				for _, h := range prefixBlocks {
					if cached[h] {
						t.Errorf("the engine still caches the prefix when %q arrives; the check would be vacuous", detail)
						break
					}
				}
			}
		case "score":
			f := strings.Fields(detail)
			scores[f[0]] = f[2]
		}
	}
	cs.SetGateway(gw)
	if err := cs.Run(); err != nil {
		t.Fatalf("Run: %v", err)
	}
	if len(prefixBlocks) == 0 {
		t.Fatal("the first request cached nothing")
	}
	if scores["before"] == "0" || scores["after"] != "0" {
		t.Fatalf("prefix score before the removal arrives %s (want > 0), after %s (want 0)", scores["before"], scores["after"])
	}
	if m := cs.AggregatedMetrics(); m.DroppedUnservable != 2 {
		t.Fatalf("%d requests dropped as unservable, want the 2 probes", m.DroppedUnservable)
	}
}

// TestPrecisePrefix_IndexFollowsAFilesystemTier (review 6206521350): with a filesystem offload
// tier, prefixes cycle through GPU and CPU eviction, survive on the tier, and are promoted back
// to CPU. When the tier publishes KV events (vLLM's per-tier enable_kv_events; medium
// shared_storage, as llm-d's filesystem backend), the router's index holds, per pod and per tier,
// exactly the blocks the engine holds there, and a recurring prefix is routed to the pod whose
// tiers hold it; when it does not, the router indexes nothing on the tier and never a block the
// engine does not hold.
func TestPrecisePrefix_IndexFollowsAFilesystemTier(t *testing.T) {
	for _, events := range []bool{true, false} {
		t.Run(fmt.Sprintf("enable_kv_events=%v", events), func(t *testing.T) {
			// A TieringOffloadingSpec with a filesystem secondary tier. The fs tier publishes its
			// stores (medium STORAGE, the router's "storage" tier) only when its enable_kv_events is
			// set; the CPU tier always publishes. Small GPU and CPU cascade blocks down to fs.
			extra := "enable_scale_out: true\n" +
				"placement: {hardware: H100, tensor: 1, ranks_per_node: 8, nodes: 1}\n" +
				fmt.Sprintf("kv_offload: {connector: OffloadingConnector, spec: TieringOffloadingSpec, cpu_bytes: 98304, "+
					"bytes_per_block: 4096, secondary_tiers: [{type: fs, root_dir: /mnt, device_class: nvme_gen4, enable_kv_events: %v}]}\n", events)
			dep := testDeployment(2)
			editEngine(&dep, func(c *cengine.SimConfig) { c.KVCacheConfig = cengine.NewKVCacheConfig(64, 16, 0, 0, 0, 0) })
			dep.NewEngine = compatEngineFactoryStating(false, pdTicks, extra)
			reqs := prefixGroups(16, 4, 48, 2000) // 16 three-block prefixes, cycled 4 times
			cs := newCluster(dep, cluster.NewSliceRequestSource(reqs), nil)
			gw := New(Options{Model: "test-model", EPPFlags: append(DefaultEPPFlags(), "--config-text="+preciseConfig(""))})
			stored, byTier, _ := observedTierStores(gw)
			scores := map[string]string{}
			base := gw.observe
			gw.observe = func(kind, detail string) {
				base(kind, detail)
				if kind == "score" {
					f := strings.Fields(detail)
					scores[f[0]] = f[2]
				}
			}
			cs.SetGateway(gw)
			if err := cs.Run(); err != nil {
				t.Fatalf("Run: %v", err)
			}

			if !events {
				// With the tier silent, no STORAGE event reaches the router and it indexes nothing
				// there; it still never indexes on any tier a block that tier never stored.
				if byTier["storage"] != 0 {
					t.Errorf("enable_kv_events off, yet the router received %d storage events", byTier["storage"])
				}
				for _, inst := range cs.Instances() {
					if got := kvBlocks(t, gw, inst.ID(), "storage"); len(got) != 0 {
						t.Errorf("%s: router indexes %d storage blocks with events off", inst.ID(), len(got))
					}
				}
				assertTierIndexSound(t, gw, cs, stored, []string{"gpu", "cpu"})
				return
			}

			// With the tier's events on, its stores reach the router and it indexes the storage tier.
			if byTier["storage"] == 0 {
				t.Fatal("no block reached the fs tier (no storage event); the check would be vacuous")
			}
			storageIndexed := 0
			for _, inst := range cs.Instances() {
				storageIndexed += len(kvBlocks(t, gw, inst.ID(), "storage"))
			}
			if storageIndexed == 0 {
				t.Error("the router's storage-tier index is empty though it received storage events")
			}
			assertTierIndexSound(t, gw, cs, stored, []string{"gpu", "cpu", "storage"})
			// By the last cycle every prefix has run before and some tier of its pod holds it, so the
			// precise scorer finds it (a non-zero score).
			hit := false
			for _, r := range reqs {
				if strings.HasSuffix(r.ID, "_3") && scores[r.ID] != "0" && scores[r.ID] != "" {
					hit = true
				}
			}
			if !hit {
				t.Error("no recurring prefix scored a hit on any pod: the tiers' index does not drive routing")
			}
		})
	}
}

// assertTierIndexSound checks that for each tier the router indexes no block its events never stored
// there (a store-only bound; see observedTierStores).
func assertTierIndexSound(t *testing.T, gw *Gateway, cs *cluster.ClusterSimulator, stored map[string]map[uint64]bool, tiers []string) {
	t.Helper()
	for _, inst := range cs.Instances() {
		for _, tier := range tiers {
			ever := stored[string(inst.ID())+" "+tier]
			for k := range kvBlocks(t, gw, inst.ID(), tier) {
				if !ever[k] {
					t.Errorf("%s %s: the router indexes a block its events never stored there", inst.ID(), tier)
					break
				}
			}
		}
	}
}

// TestPrecisePrefix_NoEventsWithPrefixCachingDisabled: an engine launched without prefix caching
// caches no block for reuse and, as vLLM, publishes no KV event; the router's index stays empty
// and no request is scored for a hit the engine would not take.
func TestPrecisePrefix_NoEventsWithPrefixCachingDisabled(t *testing.T) {
	dep := testDeployment(2)
	editEngine(&dep, func(c *cengine.SimConfig) {
		c.BatchConfig = cengine.NewBatchConfig(256, 2048, 0, cengine.WithPrefixCachingDisabled(true))
	})
	cs := newCluster(dep, cluster.NewSliceRequestSource(prefixGroups(2, 8, 256, 20000)), nil)
	gw := New(Options{Model: "test-model", EPPFlags: append(DefaultEPPFlags(), "--config-text="+preciseConfig(""))})
	delivered := 0
	gw.observe = func(kind, detail string) {
		switch kind {
		case "kvdeliver":
			delivered++
		case "score":
			if !strings.HasSuffix(detail, " 0") {
				t.Errorf("scored for a prefix hit with prefix caching disabled: %s", detail)
			}
		}
	}
	cs.SetGateway(gw)
	if err := cs.Run(); err != nil {
		t.Fatalf("Run: %v", err)
	}
	if delivered != 0 {
		t.Errorf("%d KV event batches delivered with prefix caching disabled", delivered)
	}
	for _, inst := range cs.Instances() {
		if got := kvBlocks(t, gw, inst.ID(), ""); len(got) != 0 {
			t.Errorf("%s: the router indexes %d blocks", inst.ID(), len(got))
		}
	}
}

// goListModuleDir is the directory of module mod in the build list.
func goListModuleDir(mod string) (string, error) {
	out, err := exec.Command("go", "list", "-m", "-f", "{{.Dir}}", mod).Output()
	return strings.TrimSpace(string(out)), err
}
