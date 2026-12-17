package cmd

import (
	"bytes"
	blisvllm "github.com/inference-sim/inference-sim/engines/vllm"
	"os"
	"reflect"
	"regexp"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/engines/sglang/sglangengine"
	coreengine "github.com/inference-sim/inference-sim/engines/vllm/vllmengine"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/version"
)

func withBundledStack(t *testing.T) {
	t.Helper()
	b, err := os.ReadFile("../stack.json")
	if err != nil {
		t.Fatal(err)
	}
	prev := bundledStack
	SetBundledStack(b)
	t.Cleanup(func() { SetBundledStack(prev) })
}

// runVersion writes `blis version`'s output for the given --json flag and returns it.
func runVersion(t *testing.T, asJSON bool) string {
	t.Helper()
	prev := versionJSON
	versionJSON = asJSON
	t.Cleanup(func() { versionJSON = prev })
	var out bytes.Buffer
	versionCmd.SetOut(&out)
	t.Cleanup(func() { versionCmd.SetOut(nil) })
	if err := versionCmd.RunE(versionCmd, nil); err != nil {
		t.Fatal(err)
	}
	return out.String()
}

// byKind is the report's records keyed by engine kind.
func byKind(t *testing.T, models []engineReport) map[string]engineReport {
	t.Helper()
	out := map[string]engineReport{}
	for _, m := range models {
		if _, dup := out[m.Kind]; dup {
			t.Fatalf("%q is reported twice", m.Kind)
		}
		out[m.Kind] = m
	}
	return out
}

// The version command prints the commit of every engine this build runs, the llm-d commit and
// the substrate, which a scenario no longer states (LIF-6).
func TestVersionCommandPrintsTheCommitsTheBuildRuns(t *testing.T) {
	withBundledStack(t)
	out := runVersion(t, false)
	for _, e := range engineModels() {
		want := "engine " + e.Kind + " " + e.Version + " " + e.Commit +
			" (kernel behaviour " + e.KernelBehaviourVersion + " " + e.KernelBehaviourCommit + "; roles "
		if !strings.Contains(out, want) {
			t.Errorf("output lacks %q:\n%s", want, out)
		}
	}
	if !regexp.MustCompile(`(?m)^llm-d \S+ [0-9a-f]{40} \(router fork `).MatchString(out) ||
		!strings.Contains(out, "substrate ") || !strings.HasPrefix(out, "inference-sim ") {
		t.Errorf("output lacks the simulator, substrate or llm-d line:\n%s", out)
	}
}

// `blis version` reports every kind this build runs, the engine's own pin, the kernel-behaviour
// pin and the roles the engine declares (LIF-6). The engine's pin is the one a Result records; the
// kernel's may be older and is not interchangeable with it.
func TestVersionJSONReportsEachEnginesPinsAndRoles(t *testing.T) {
	withBundledStack(t)
	doc, err := version.Parse("blis version --json", []byte(runVersion(t, true)))
	if err != nil {
		t.Fatalf("the output does not satisfy the version contract: %v", err)
	}
	built := builtEngines()
	if len(doc.Engines) != len(built) {
		t.Fatalf("reported %d kinds, this build runs %d: %+v", len(doc.Engines), len(built), doc.Engines)
	}
	if doc.InferenceSim == "" || doc.Substrate == "" || doc.LLMD == nil {
		t.Errorf("the document leaves the build's identity incomplete: %+v", doc)
	}
	if doc.LLMD.Commit == "" || doc.LLMD.RouterFork == "" {
		t.Errorf("the llm-d block leaves the release or router fork empty: %+v", doc.LLMD)
	}
	got := byKind(t, doc.Engines)

	vllm, ok := got[engineKindVLLM]
	if !ok {
		t.Fatalf("no vLLM record: %+v", doc.Engines)
	}
	// The engine's own pin is the pair stack.json and a Result's engine record state, so it must
	// be the build's upstream.
	if b := built[engineKindVLLM]; vllm.Version != b.Version || vllm.Commit != b.Commit {
		t.Errorf("vLLM version/commit = %s (%s), want the build's upstream %s (%s)",
			vllm.Version, vllm.Commit, b.Version, b.Commit)
	}
	if vllm.KernelBehaviourVersion != blisvllm.BehaviourVersion ||
		vllm.KernelBehaviourCommit != blisvllm.BehaviourCommit {
		t.Errorf("vLLM kernel behaviour = %s (%s), want %s (%s)",
			vllm.KernelBehaviourVersion, vllm.KernelBehaviourCommit,
			blisvllm.BehaviourVersion, blisvllm.BehaviourCommit)
	}
	if vllm.Version == "" || vllm.Commit == "" ||
		vllm.KernelBehaviourVersion == "" || vllm.KernelBehaviourCommit == "" {
		t.Errorf("the vLLM record leaves a pin unreported: %+v", vllm)
	}
	// The lowering encodes the pin's behaviour (blisvllm.BehaviourVersion is upstream.Version), so,
	// as for SGLang, both pairs name the one release the build runs.
	if b := built[engineKindVLLM]; vllm.KernelBehaviourVersion != b.Version || vllm.KernelBehaviourCommit != b.Commit {
		t.Errorf("vLLM kernel behaviour = %s (%s), want the build's upstream %s (%s): the lowering encodes the pin",
			vllm.KernelBehaviourVersion, vllm.KernelBehaviourCommit, b.Version, b.Commit)
	}
	if want := coreengine.Roles(); !reflect.DeepEqual(vllm.Roles, want) {
		t.Errorf("vLLM roles = %v, want the engine's declaration %v", vllm.Roles, want)
	}

	sglang, ok := got[engineKindSGLang]
	if !ok {
		t.Fatalf("no SGLang record: %+v", doc.Engines)
	}
	// SGLang's rules encode its own release, so both pairs name it.
	if b := built[engineKindSGLang]; sglang.Version != b.Version ||
		sglang.Commit != b.Commit || sglang.KernelBehaviourVersion != b.Version ||
		sglang.KernelBehaviourCommit != b.Commit {
		t.Errorf("SGLang record %+v does not name the one release the build runs (%s, %s)",
			sglang, b.Version, b.Commit)
	}
	// The roles are the engine's declaration, not a list held in cmd.
	if want := sglangengine.Roles(); !reflect.DeepEqual(sglang.Roles, want) {
		t.Errorf("SGLang roles = %v, want the engine's declaration %v", sglang.Roles, want)
	}

	// Sorted by kind, so two runs of the same build are byte-identical (X6).
	if kinds := []string{doc.Engines[0].Kind, doc.Engines[1].Kind}; !reflect.DeepEqual(kinds, []string{"sglang", "vllm"}) {
		t.Errorf("kinds are ordered %v, want sorted", kinds)
	}
}

// A build with no compiled-in stack still reports its engines and omits the llm-d block rather
// than inventing one.
func TestVersionJSONOmitsLLMDWithoutAStack(t *testing.T) {
	prev := bundledStack
	SetBundledStack(nil)
	t.Cleanup(func() { SetBundledStack(prev) })
	doc, err := version.Parse("blis version --json", []byte(runVersion(t, true)))
	if err != nil {
		t.Fatalf("a build with no stack writes a document the contract refuses: %v", err)
	}
	if doc.LLMD != nil {
		t.Errorf("a build with no stack reports llm-d %+v", doc.LLMD)
	}
	if len(doc.Engines) == 0 {
		t.Error("a build with no stack reports no engines")
	}
}

// The text output leads with the engine's own pin (the pair a Result records) and puts the
// kernel-behaviour pin and roles in parentheses.
func TestVersionTextLeadsWithTheBuildPin(t *testing.T) {
	withBundledStack(t)
	out := runVersion(t, false)
	built := builtEngines()[engineKindVLLM]
	for _, want := range []string{
		"engine vllm " + built.Version + " " + built.Commit +
			" (kernel behaviour " + blisvllm.BehaviourVersion + " " + blisvllm.BehaviourCommit + ";",
		"roles colocated,prefill,decode",
		"engine sglang " + builtEngines()[engineKindSGLang].Version + " ",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("output lacks %q:\n%s", want, out)
		}
	}
	// The kernel behaviour is the pin itself (blisvllm.BehaviourVersion is upstream.Version), so
	// the parenthesis names the build's own release, not another one.
	if blisvllm.BehaviourVersion != built.Version || blisvllm.BehaviourCommit != built.Commit {
		t.Errorf("the kernel behaviour pin %s (%s) is not the build's vLLM %s (%s)",
			blisvllm.BehaviourVersion, blisvllm.BehaviourCommit, built.Version, built.Commit)
	}
}

// `version` is the one command that reports the build and its engines, and it takes --json; the
// separate `engines` command the facts used to live in is gone.
func TestVersionIsTheOnlyReportAndTakesJSON(t *testing.T) {
	var version, engines bool
	for _, c := range rootCmd.Commands() {
		switch c.Name() {
		case "version":
			version = true
		case "engines":
			engines = true
		}
	}
	if !version {
		t.Fatal("`blis version` is not registered")
	}
	if engines {
		t.Fatal("`blis engines` is still registered: the build's engine report belongs to `version`")
	}
	if versionCmd.Flags().Lookup("json") == nil {
		t.Fatal("`blis version` takes no --json")
	}
}

// Two reports of the same build are byte-identical: the command reads no clock, no environment
// and no unsorted map (X6).
func TestVersionIsDeterministic(t *testing.T) {
	first, second := runVersion(t, true), runVersion(t, true)
	if first != second {
		t.Errorf("two reports of one build differ:\n--- first ---\n%s\n--- second ---\n%s", first, second)
	}
}

// Every Result records the llm-d commit beside the engine commits.
func TestRevisionsRecordTheLLMDCommit(t *testing.T) {
	withBundledStack(t)
	if got := revisionsFrom(nil).LLMD; !regexp.MustCompile(`^[0-9a-f]{40}$`).MatchString(got) {
		t.Errorf("revisions.llm_d = %q, want the 40-hex llm-d commit from stack.json", got)
	}
}
