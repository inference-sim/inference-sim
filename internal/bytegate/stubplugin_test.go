package bytegate

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"golang.org/x/mod/module"
	modzip "golang.org/x/mod/zip"

	"github.com/inference-sim/inference-sim/internal/substratedata"
)

// blisModule is BLIS's module path.
const blisModule = "github.com/inference-sim/inference-sim"

// stubBLISVersion is the pseudo-version the stub's build selects BLIS at: this checkout, served
// by a file-system module proxy, so BLIS is a versioned, unreplaced dependency, as the start-up
// check (cmd/blismain's checkPins) requires of a plugin binary.
const stubBLISVersion = "v0.0.0-20261201000000-000000000000"

// stubSeamName is the seam the stub module declares. It stands for a seam this repository does not
// have, so the stub module carries one, with its suite, as a seam's contract package does.
const stubSeamName = "blisstub-loops"

// stubFiles is a plugin binary's module of its own, example.com/blisstub, apart from its go.mod
// (written from BLIS's, see TestStubPluginBinaryRunsTheCorpusAsStockBlis). Package seam stands in
// for a seam's contract package: it declares the seam and registers its conformance suite. Package
// stub is the plugin: it registers one plugin under the seam. Package loop is a control loop of
// the control-loop seam (#2826), which the binary hosts: the main blank-imports the seam's host
// (sim/cluster/controlloophost) and its suite beside the loop. The main calls blismain.Main with
// blank imports of the plugins, as #2888 H3 asks. No scenario of the corpus names a plugin, so
// the binary, which carries a loop and its host, must run each as stock blis does (#2826 H2's
// no-op default); the control-loop subtest's scenario names the loop (#2826 H6).
var stubFiles = map[string]string{
	"main.go": `package main

import (
	_ "example.com/blisstub/loop"
	_ "example.com/blisstub/stub"

	_ "github.com/inference-sim/inference-sim/sim/cluster/controlloophost"
	_ "github.com/inference-sim/inference-sim/substrate/contracts/conformance/controllooptest"

	"github.com/inference-sim/inference-sim/cmd/blismain"
)

func main() { blismain.Main() }
`,
	"seam/seam.go": `// Package seam stands in for a seam's contract package: it declares the seam and its suite.
package seam

import (
	"fmt"
	"math/rand"

	"github.com/inference-sim/inference-sim/substrate/contracts/conformance/plugintest"
	"github.com/inference-sim/inference-sim/substrate/contracts/plugin"
)

// Loop is the seam's instance: woken on the simulated clock, it answers each wake.
type Loop interface {
	plugin.Finisher[int]
	plugin.Hosted
	Tick(now int64) string
}

var Seam = plugin.NewSeam[Loop, int, struct{}, struct{}]("` + stubSeamName + `", nil)

func script(name string) *plugintest.Script[Loop, int] {
	return &plugintest.Script[Loop, int]{
		New: func() (*plugin.Instance[Loop, int], error) {
			return Seam.New(name, 0, nil, plugin.StreamsFunc(func(string) *rand.Rand { return rand.New(rand.NewSource(1)) }), struct{}{})
		},
		Wake:    func(p Loop, now int64) (string, error) { return p.Tick(now), nil },
		Horizon: 300,
		Report:  func(r int) string { return fmt.Sprint(r) },
	}
}

func init() {
	plugin.Declare(Seam)
	plugintest.RegisterSuite(Seam.Name(), func(name string) ([]plugintest.Case, error) {
		return []plugintest.Case{{Name: "ticks", Subject: script(name)}}, nil
	})
}
`,
	"loop/loop.go": `// Package loop is a control loop: every 15 s it sets its pool's prefill-decode role to its
// setting replicas; with none it sets nothing.
package loop

import (
	"fmt"

	"gopkg.in/yaml.v3"

	"github.com/inference-sim/inference-sim/substrate/contracts/controlloop"
	"github.com/inference-sim/inference-sim/substrate/contracts/plugin"
	"github.com/inference-sim/inference-sim/substrate/contracts/plugin/pluginrecord"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/coefficient"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/result/pluginrec"
	"github.com/inference-sim/inference-sim/substrate/contracts/vocab"
)

type fixed struct {
	replicas *int
	woken    bool
	last     controlloop.Decision
}

func (l *fixed) Wake(now int64, v controlloop.View) (controlloop.Decision, error) {
	l.woken = true
	l.last = controlloop.Decision{NextWake: now + 15_000_000, HasWake: true}
	if l.replicas != nil {
		l.last.Actions = []controlloop.Action{{Pool: v.Pools[0].Name, Role: controlloop.RolePrefillDecode, Replicas: *l.replicas}}
	}
	return l.last, nil
}

func (l *fixed) Status(int64) plugin.Status {
	if !l.woken {
		return plugin.Status{NextWake: 0, HasWake: true}
	}
	return controlloop.StatusOf(l.last)
}

func (l *fixed) Settings() (plugin.Settings, error) {
	if l.replicas == nil {
		return plugin.Settings{}, nil
	}
	return plugin.Settings{Canonical: []byte(fmt.Sprintf("replicas: %d\n", *l.replicas)),
		Sources: []plugin.SettingSource{{Setting: "replicas", Kind: plugin.SourceDocument}}}, nil
}

func (l *fixed) Evidence() (pluginrecord.Evidence, error) {
	return pluginrecord.Evidence{Status: &pluginrec.Evidence{Status: pluginrec.EvidenceVerified,
		Strength: pluginrec.Strength{Coverage: "the stub's one scenario", Cases: 1, Sampling: pluginrec.SamplingExhaustive, Bound: "exact"},
		Sources:  []coefficient.Source{{Kind: vocab.SourceModel, Cite: "internal/bytegate/stubplugin_test.go", Role: vocab.RolePrimary}}}}, nil
}

func (l *fixed) Finish() (controlloop.Report, error) { return controlloop.Report{}, nil }

func init() {
	controlloop.Seam.Register("fixed", func(b plugin.Build[controlloop.Host]) (controlloop.Loop, error) {
		var s struct{ Replicas *int }
		if err := yaml.Unmarshal(b.Settings, &s); err != nil {
			return nil, err
		}
		return &fixed{replicas: s.Replicas}, nil
	}, controlloop.Registration{Upstream: controlloop.Upstream{Controller: "a fixed replica count (a stub)", Version: "v0"}})
}
`,
	"stub/stub.go": `// Package stub is the plugin: it wakes every 100 µs and counts its wakes.
package stub

import (
	"fmt"

	"example.com/blisstub/seam"
	"github.com/inference-sim/inference-sim/substrate/contracts/plugin"
)

type ticker struct {
	next  int64
	ticks uint64
}

func (p *ticker) Tick(now int64) string {
	p.ticks++
	p.next = now + 100
	return fmt.Sprintf("tick %d", p.ticks)
}

func (p *ticker) Status(int64) plugin.Status {
	return plugin.Status{NextWake: p.next, HasWake: true, Held: "work", Progress: p.ticks}
}

func (p *ticker) Finish() (int, error) { return int(p.ticks), nil }

func init() {
	seam.Seam.Register("stub", func(plugin.Build[struct{}]) (seam.Loop, error) { return &ticker{next: 100}, nil }, struct{}{})
}
`,
}

// stubLoopScenario is the scenario the control-loop subtest runs, a fixed copy (as the gate's
// scenarios are) of testdata/kernel/aisimulate/gpt-oss-120b-h200-fp4-vllm-tp4.yaml with a
// control_loops block: loop fixed sets the pool to three replicas, on a node pool with room for
// them.
const stubLoopScenario = `kind: Scenario
name: stub-loop
engine: {kind: vllm}
model: gpt-oss-120b
coefficients: [cost-model-primitives, cost-model-collectives, cost-model-host-overheads, cost-model-attention, cost-model-recurrent, cost-model-memory]
cluster: {hardware: h200, nodes: 1, gpus_per_node: 8}
---
kind: Deployment
name: stub-loop
pools:
  - role: colocated
    nodes: 1
    parallel: {tp: 4, pp: 1, dp: 1, enable_expert_parallel: false}
    engine: {quantization: nvfp4, max_model_len: 32768}
control_loops:
  node_pools:
    - {name: pool-h200, gpu_type: h200, gpus_per_node: 8, gpu_memory_gib: 139.80072021, initial_nodes: 2, min_nodes: 1, max_nodes: 2, cost_per_hour: 30.0}
  plugins:
    - {name: fixed, pools: [{name: stub-loop, roles: [prefill-decode]}], settings: {replicas: 3}}
`

// binaryRevisions are the members of a Result's revisions that name the binary that ran: BLIS's
// version as the build information gives it, which is the main module's in stock blis and BLIS's
// dependency entry in a plugin binary (cmd's revisionsFrom). The router and llm-d members are not
// among them: both binaries must give the same.
var binaryRevisions = []string{"simulator", "substrate", "engine_module"}

// binaryMask stands in for a member of binaryRevisions in a compared Result.
const binaryMask = `"<the binary>"`

// maskBinaryRevisions returns doc, a Result, with the value of each member of binaryRevisions in
// its top-level revisions object replaced by binaryMask, and the values it replaced. Every other
// byte is kept as written. It fails when doc has no revisions object or one of the members.
func maskBinaryRevisions(doc []byte) ([]byte, map[string]string, error) {
	dec := json.NewDecoder(bytes.NewReader(doc))
	if tok, err := dec.Token(); err != nil || tok != json.Delim('{') {
		return nil, nil, fmt.Errorf("standard output is not one JSON object")
	}
	type span struct{ from, to int64 }
	var cuts []span
	values := map[string]string{}
	for dec.More() {
		tok, err := dec.Token()
		if err != nil {
			return nil, nil, err
		}
		if tok != "revisions" {
			var skip json.RawMessage
			if err := dec.Decode(&skip); err != nil {
				return nil, nil, err
			}
			continue
		}
		if tok, err := dec.Token(); err != nil || tok != json.Delim('{') {
			return nil, nil, fmt.Errorf("revisions is not an object")
		}
		for dec.More() {
			key, err := dec.Token()
			if err != nil {
				return nil, nil, err
			}
			start := dec.InputOffset()
			var v json.RawMessage
			if err := dec.Decode(&v); err != nil {
				return nil, nil, err
			}
			k, _ := key.(string)
			if !slices.Contains(binaryRevisions, k) {
				continue
			}
			values[k] = string(v)
			// InputOffset after the key is just past it; the value starts after the colon and
			// any space.
			from := start + int64(bytes.Index(doc[start:], v))
			cuts = append(cuts, span{from, from + int64(len(v))})
		}
		if _, err := dec.Token(); err != nil {
			return nil, nil, err
		}
	}
	for _, k := range binaryRevisions {
		if _, ok := values[k]; !ok {
			return nil, nil, fmt.Errorf("the Result's revisions has no %s member", k)
		}
	}
	out := make([]byte, 0, len(doc))
	at := int64(0)
	for _, c := range cuts {
		out = append(out, doc[at:c.from]...)
		out = append(out, binaryMask...)
		at = c.to
	}
	return append(out, doc[at:]...), values, nil
}

func TestMaskBinaryRevisionsMasksOnlyThoseMembers(t *testing.T) {
	in := []byte("{\n  \"simulator\": \"x\",\n  \"revisions\": {\n    \"simulator\": \"v1\",\n    \"substrate\": \"v1\",\n    \"router\": \"r\",\n    \"engine_module\": \"v1\"\n  },\n  \"b\": 1\n}\n")
	got, values, err := maskBinaryRevisions(in)
	if err != nil {
		t.Fatal(err)
	}
	want := "{\n  \"simulator\": \"x\",\n  \"revisions\": {\n    \"simulator\": " + binaryMask + ",\n    \"substrate\": " + binaryMask +
		",\n    \"router\": \"r\",\n    \"engine_module\": " + binaryMask + "\n  },\n  \"b\": 1\n}\n"
	if string(got) != want {
		t.Errorf("got %s\nwant %s", got, want)
	}
	if values["simulator"] != `"v1"` || values["substrate"] != `"v1"` || values["engine_module"] != `"v1"` || len(values) != 3 {
		t.Errorf("values %v", values)
	}
	if _, _, err := maskBinaryRevisions([]byte(`{"revisions": {"simulator": "v1"}}`)); err == nil {
		t.Error("a revisions object without substrate and engine_module was accepted")
	}
}

// serveBLIS writes this checkout, as the module zip the Go proxy would serve, at stubBLISVersion
// into the file-system module proxy dir.
func serveBLIS(t *testing.T, root, dir string) {
	t.Helper()
	v := filepath.Join(dir, filepath.FromSlash(blisModule), "@v")
	if err := os.MkdirAll(v, 0o755); err != nil {
		t.Fatal(err)
	}
	gomod, err := os.ReadFile(filepath.Join(root, "go.mod"))
	if err != nil {
		t.Fatal(err)
	}
	writeFile(t, filepath.Join(v, "list"), stubBLISVersion+"\n")
	writeFile(t, filepath.Join(v, stubBLISVersion+".info"), `{"Version":"`+stubBLISVersion+`","Time":"2026-12-01T00:00:00Z"}`)
	writeFile(t, filepath.Join(v, stubBLISVersion+".mod"), string(gomod))
	f, err := os.Create(filepath.Join(v, stubBLISVersion+".zip"))
	if err != nil {
		t.Fatal(err)
	}
	if err := modzip.CreateFromDir(f, module.Version{Path: blisModule, Version: stubBLISVersion}, root); err != nil {
		t.Fatalf("zipping the checkout as %s@%s: %v", blisModule, stubBLISVersion, err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
}

func writeFile(t *testing.T, path, content string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
}

// goEnv is `go env key` from the go command goBin.
func goEnv(t *testing.T, goBin, key string) string {
	t.Helper()
	out, err := exec.Command(goBin, "env", key).Output()
	if err != nil {
		t.Fatal(err)
	}
	return strings.TrimSpace(string(out))
}

// pinnedGo returns the go command of the toolchain go selects here, so the stub's build, under
// GOTOOLCHAIN=local, runs that toolchain and not a wrapper's older one. It must be the toolchain
// stack.json names, since a plugin binary off it is refused, and selecting it would download it.
// Off the pin the test skips on a developer's machine and fails in CI (CI set), where a missing
// toolchain is a broken environment, not a reason to check nothing (X16).
func pinnedGo(t *testing.T, root string) string {
	t.Helper()
	goBin := filepath.Join(goEnv(t, "go", "GOROOT"), "bin", "go")
	var pins struct {
		Toolchain string `json:"toolchain"`
	}
	stackJSON, err := os.ReadFile(filepath.Join(root, "cmd", "blismain", "stack.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(stackJSON, &pins); err != nil || pins.Toolchain == "" {
		t.Fatalf("cmd/blismain/stack.json names no toolchain: %v", err)
	}
	if v := goEnv(t, goBin, "GOVERSION"); v != pins.Toolchain {
		msg := fmt.Sprintf("the local go is %s and stack.json pins %s; a plugin binary is refused off the pinned toolchain, and selecting it would download it", v, pins.Toolchain)
		if os.Getenv("CI") != "" {
			t.Fatal(msg)
		}
		t.Skip(msg)
	}
	return goBin
}

// buildStub builds the stub module into a plugin binary as a plugin's team would: BLIS at a
// version from a module proxy, no replacement of it and no workspace, BLIS's router replace
// repeated in the stub's go.mod, and the toolchain stack.json names. The build is hermetic: it
// downloads nothing and writes nothing to this machine's module cache. Its module cache is a
// fresh directory filled from BLIS's file proxy and, for BLIS's dependencies (the router fork
// among them), from the real cache's download directory read as a second file
// proxy, which buildBlis, called first, fills.
func buildStub(t *testing.T, root, goBin string) string {
	t.Helper()
	modCache := goEnv(t, goBin, "GOMODCACHE")

	realDownload := filepath.Join(modCache, "cache", "download")
	inRealCache := []string{filepath.Join(modCache, filepath.FromSlash(blisModule)+"@"+stubBLISVersion),
		filepath.Join(realDownload, filepath.FromSlash(blisModule), "@v", stubBLISVersion+".zip")}
	for _, p := range inRealCache {
		if _, err := os.Stat(p); err == nil {
			t.Fatalf("%s is in this machine's module cache before the test; remove it, or the test cannot show it writes nothing there", p)
		}
	}

	tmp := t.TempDir()
	proxy, app := filepath.Join(tmp, "proxy"), filepath.Join(tmp, "blisstub")
	serveBLIS(t, root, proxy)
	// The stub's go.mod states BLIS's own requirements and repeats its router replace, as H3 asks
	// of a plugin module, so its pruned module graph needs only modules BLIS's own build reads.
	// The caller builds stock blis first (buildBlis), which fills the real cache's download
	// directory with all of them, so the test does not depend on another test having run.
	blisMod, err := os.ReadFile(filepath.Join(root, "go.mod"))
	if err != nil {
		t.Fatal(err)
	}
	gomod := strings.Replace(string(blisMod), "module "+blisModule+"\n", "module example.com/blisstub\n", 1)
	if gomod == string(blisMod) {
		t.Fatal("BLIS's go.mod does not start with its module line")
	}
	gomod += "\nrequire " + blisModule + " " + stubBLISVersion + "\n"
	writeFile(t, filepath.Join(app, "go.mod"), gomod)
	blisSum, err := os.ReadFile(filepath.Join(root, "go.sum"))
	if err != nil {
		t.Fatal(err)
	}
	writeFile(t, filepath.Join(app, "go.sum"), string(blisSum))
	for name, src := range stubFiles {
		writeFile(t, filepath.Join(app, filepath.FromSlash(name)), src)
	}

	bin := filepath.Join(tmp, "blisstub.bin")
	build := exec.Command(goBin, "build", "-trimpath", "-o", bin, ".")
	build.Dir = app
	// GOFLAGS keeps the caller's flags (the memos-off gate's build tag), as buildBlis does.
	build.Env = append(os.Environ(), "GOMODCACHE="+filepath.Join(tmp, "modcache"),
		"GOPROXY=file://"+filepath.ToSlash(proxy)+",file://"+filepath.ToSlash(realDownload)+",off",
		"GOFLAGS="+strings.TrimSpace(os.Getenv("GOFLAGS")+" -mod=mod -modcacherw"),
		"GOSUMDB=off", "GONOSUMDB=", "GONOPROXY=", "GOPRIVATE=", "GOWORK=off", "GOTOOLCHAIN=local")
	if out, err := build.CombinedOutput(); err != nil {
		t.Fatalf("go build of the stub plugin binary: %v\n%s", err, out)
	}
	for _, p := range inRealCache {
		if _, err := os.Stat(p); err == nil {
			t.Errorf("the build wrote %s into this machine's module cache", p)
		}
	}
	return bin
}

// runCase runs one byte-gate case through bin at GOMAXPROCS 1, as the gate runs it, and returns
// its standard output and the fatal message on standard error (scenarios replaced by
// <scenarios>), with whether the run failed.
func runCase(t *testing.T, bin, scenarios string, c gateCase, catalog, registry string) (stdout []byte, fatal string, failed bool) {
	t.Helper()
	return runCaseAt(t, bin, "1", scenarios, c, catalog, registry)
}

// runCaseAt is runCase at GOMAXPROCS procs.
func runCaseAt(t *testing.T, bin, procs, scenarios string, c gateCase, catalog, registry string) (stdout []byte, fatal string, failed bool) {
	t.Helper()
	args := append(append([]string{}, c.args...), "--scenarios", scenarios, "--catalog", catalog, "--registry", registry)
	cmd := exec.Command(bin, args...)
	cmd.Dir = t.TempDir()
	cmd.Env = []string{"GOMAXPROCS=" + procs, "HOME=" + cmd.Dir, "PATH=" + os.Getenv("PATH")}
	var out, stderr bytes.Buffer
	cmd.Stdout, cmd.Stderr = &out, &stderr
	err := cmd.Run()
	if m := fatalMessage.FindStringSubmatch(stderr.String()); m != nil {
		fatal = strings.ReplaceAll(m[1], scenarios, "<scenarios>")
	}
	if err != nil && fatal == "" {
		fatal = "no fatal message: " + tail(stderr.String())
	}
	return out.Bytes(), fatal, err != nil
}

// TestStubPluginBinaryRunsTheCorpusAsStockBlis is #2888 H3's evidence: a plugin binary built from
// a module outside this repository, with a stub plugin, runs every byte-gate case exactly as
// stock blis built from the same checkout does, outside the revisions members that name the
// binary (and the host-dependent runtime member the gate leaves out). A refused case is refused
// with the same message. The stub binary then passes `blis plugins check`, its seam's
// conformance suite run in BLIS's CI against a stub plugin (#2888 H5, H6).
func TestStubPluginBinaryRunsTheCorpusAsStockBlis(t *testing.T) {
	if testing.Short() {
		t.Skip("builds two blis binaries and runs the byte gate's corpus through both")
	}
	root := repoRoot(t)
	gate := filepath.Join(root, "testdata", "bytegate")
	cases, err := readCases(filepath.Join(gate, "cases.txt"))
	if err != nil {
		t.Fatal(err)
	}
	if len(cases) < minCases {
		t.Fatalf("cases.txt holds %d cases; the gate needs at least %d", len(cases), minCases)
	}
	goBin := pinnedGo(t, root)
	// Stock blis first: its build fills the module cache's download directory the stub's build
	// reads as a proxy (buildStub).
	stock := buildBlis(t, root)
	stub := buildStub(t, root, goBin)
	catalog, registry := substratedata.MustCatalog(), substratedata.MustRegistry()
	scenarios := filepath.Join(gate, "scenarios")

	t.Run("corpus", func(t *testing.T) {
		for _, c := range cases {
			t.Run(c.name, func(t *testing.T) {
				t.Parallel()
				stockOut, stockFatal, stockFailed := runCase(t, stock, scenarios, c, catalog, registry)
				stubOut, stubFatal, stubFailed := runCase(t, stub, scenarios, c, catalog, registry)
				if stockFailed != c.refused {
					t.Fatalf("stock blis: failed %t, and the case states refused %t: %s", stockFailed, c.refused, stockFatal)
				}
				if stubFailed != stockFailed || stubFatal != stockFatal {
					t.Fatalf("the stub binary failed %t with %q; stock blis failed %t with %q", stubFailed, stubFatal, stockFailed, stockFatal)
				}
				if c.refused {
					return
				}
				normalize := func(out []byte) ([]byte, map[string]string) {
					t.Helper()
					doc, err := withoutMembers(out, excluded)
					if err != nil {
						t.Fatal(err)
					}
					doc, values, err := maskBinaryRevisions(doc)
					if err != nil {
						t.Fatal(err)
					}
					return doc, values
				}
				want, _ := normalize(stockOut)
				got, values := normalize(stubOut)
				// The masked members are the ones that name the binary: in the stub binary each is
				// BLIS's dependency version, the pseudo-version the proxy served.
				for _, k := range binaryRevisions {
					if values[k] != `"`+stubBLISVersion+`"` {
						t.Errorf("the stub binary's revisions.%s is %s, want %q", k, values[k], stubBLISVersion)
					}
				}
				if !bytes.Equal(want, got) {
					t.Errorf("the stub binary's Result differs from stock blis's at byte %d, outside the revisions members that name the binary (#2888 H3)", firstDiff(want, got))
				}
			})
		}
	})

	// #2826 H6: the loop, from a module outside this repository, runs a scenario that names it
	// in the stub binary, and stock blis, which registers no loop under the seam, refuses it.
	t.Run("control loop", func(t *testing.T) {
		dir := t.TempDir()
		writeFile(t, filepath.Join(dir, "s.yaml"), stubLoopScenario)
		run := gateCase{name: "control loop", args: []string{"run", "--scenario", "s.yaml", "--num-requests", "40", "--rate", "20", "--seed", "3"}}
		out, fatal, failed := runCase(t, stub, dir, run, catalog, registry)
		if failed {
			t.Fatalf("the stub binary refused the scenario naming its loop: %s", fatal)
		}
		var doc struct {
			Plugins struct {
				Instances []struct {
					ID          string `json:"id"`
					Package     string `json:"package"`
					Acted       bool   `json:"acted"`
					ControlLoop struct {
						Upstream struct{ Controller, Version string } `json:"upstream"`
						Status   string                               `json:"status"`
					} `json:"control_loop"`
				} `json:"instances"`
			} `json:"plugins"`
			Reports struct {
				Engine struct {
					Instances map[string]json.RawMessage `json:"instances"`
				} `json:"engine"`
			} `json:"reports"`
		}
		if err := json.Unmarshal(out, &doc); err != nil {
			t.Fatal(err)
		}
		if n := len(doc.Reports.Engine.Instances); n != 3 {
			t.Errorf("%d instances in the Result, want the 3 the loop set", n)
		}
		if ins := doc.Plugins.Instances; len(ins) != 1 || ins[0].ID != "control_loops/fixed#0" || ins[0].Package != "example.com/blisstub/loop" || !ins[0].Acted ||
			ins[0].ControlLoop.Upstream.Controller != "a fixed replica count (a stub)" || ins[0].ControlLoop.Upstream.Version != "v0" ||
			ins[0].ControlLoop.Status != "verified, not validated" {
			t.Errorf("plugins.instances %+v, want the stub's acted loop with its upstream and status (#2826 H4)", ins)
		}
		// The second run at GOMAXPROCS 4, as the gate runs its cases at 1 and 4.
		again, _, _ := runCaseAt(t, stub, "4", dir, run, catalog, registry)
		a, errA := withoutMembers(out, excluded)
		b, errB := withoutMembers(again, excluded)
		if errA != nil || errB != nil || !bytes.Equal(a, b) {
			t.Errorf("runs of the loop at GOMAXPROCS 1 and 4 give different Results (INV-6): %v %v", errA, errB)
		}
		_, fatal, failed = runCase(t, stock, dir, run, catalog, registry)
		if !failed || !strings.Contains(fatal, `carries no control loop \"fixed\"; the loops it carries are none`) {
			t.Errorf("stock blis ran the scenario naming the stub's loop, or refused it otherwise: %s", fatal)
		}
	})

	t.Run("plugins check", func(t *testing.T) {
		cmd := exec.Command(stub, "plugins", "check")
		cmd.Dir = t.TempDir()
		cmd.Env = []string{"HOME=" + cmd.Dir, "PATH=" + os.Getenv("PATH")}
		var stdout, stderr bytes.Buffer
		cmd.Stdout, cmd.Stderr = &stdout, &stderr
		if err := cmd.Run(); err != nil {
			t.Fatalf("blis plugins check on the stub binary: %v\n%s\n%s", err, stdout.String(), tail(stderr.String()))
		}
		var doc struct {
			Kind  string `json:"kind"`
			Seams []struct {
				Seam    string `json:"seam"`
				Suite   bool   `json:"suite"`
				Plugins []struct {
					Plugin  string `json:"plugin"`
					Checked bool   `json:"checked"`
					Error   string `json:"error"`
					Cases   []struct {
						Laws []struct {
							Law     string `json:"law"`
							Verdict string `json:"verdict"`
						} `json:"laws"`
					} `json:"cases"`
				} `json:"plugins"`
			} `json:"seams"`
		}
		if err := json.Unmarshal(stdout.Bytes(), &doc); err != nil {
			t.Fatalf("%v\n%s", err, stdout.String())
		}
		// The seams, by name: the stub seam, then the control-loop seam with its loop.
		if doc.Kind != "PluginCheckReport" || len(doc.Seams) != 2 || doc.Seams[0].Seam != stubSeamName || !doc.Seams[0].Suite ||
			len(doc.Seams[0].Plugins) != 1 {
			t.Fatalf("the report does not hold the stub seam with its suite and one plugin, and the control-loop seam:\n%s", stdout.String())
		}
		if cl := doc.Seams[1]; cl.Seam != "control_loops" || !cl.Suite || len(cl.Plugins) != 1 || cl.Plugins[0].Plugin != "fixed" ||
			!cl.Plugins[0].Checked || cl.Plugins[0].Error != "" {
			t.Fatalf("the control-loop seam's loop was not checked by the seam's suite:\n%s", stdout.String())
		}
		p := doc.Seams[0].Plugins[0]
		if p.Plugin != "stub" || !p.Checked || p.Error != "" || len(p.Cases) != 1 {
			t.Fatalf("the stub plugin was not checked by its one case:\n%s", stdout.String())
		}
		verdicts := map[string]string{}
		for _, l := range p.Cases[0].Laws {
			verdicts[l.Law] = l.Verdict
		}
		// Each law the stub's script can exercise passes: fresh instances, other processes (the
		// stub binary re-executed at GOMAXPROCS 1 and 8) and the timer law. The suite commits no
		// digest and has no unordered calls, so those two are not_checked, never pass.
		for law, want := range map[string]string{
			"same-calls/fresh-instances": "pass", "same-calls/processes": "pass", "timer": "pass",
			"same-calls/platforms": "not_checked", "unordered-calls": "not_checked",
		} {
			if verdicts[law] != want {
				t.Errorf("law %s: %q, want %q", law, verdicts[law], want)
			}
		}
	})
}
