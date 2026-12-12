package cmd

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"math/rand"
	"os"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/conformance/plugintest"
	"github.com/inference-sim/inference-sim/substrate/contracts/plugin"
)

// A test-only seam, declared with a suite, stands in for the seams this repository has none of
// yet. Its names start with cmdtestSeamPrefix, so the stock-binary test can tell them apart.
const cmdtestSeamPrefix = "cmdtest-"

type cmdtestLoop interface {
	plugin.Finisher[int]
	plugin.Hosted
	Tick(now int64) string
}

// cmdtestPlugin wakes every 100 µs until 300; "rewake" asks to be woken again at its own wake.
type cmdtestPlugin struct {
	rewake bool
	next   int64
	ticks  uint64
}

func (p *cmdtestPlugin) Tick(now int64) string {
	p.ticks++
	p.next = now + 100
	if p.rewake {
		p.next = now
	}
	return fmt.Sprintf("tick %d", p.ticks)
}

func (p *cmdtestPlugin) Status(int64) plugin.Status {
	return plugin.Status{NextWake: p.next, HasWake: true, Held: "work", Progress: p.ticks}
}

func (p *cmdtestPlugin) Finish() (int, error) { return int(p.ticks), nil }

var cmdtestSeam = plugin.NewSeam[cmdtestLoop, int, struct{}, struct{}](cmdtestSeamPrefix+"loops", nil)

// cmdtestBare is a second seam, declared with no suite.
var cmdtestBare = plugin.NewSeam[cmdtestLoop, int, struct{}, struct{}](cmdtestSeamPrefix+"bare", nil)

func cmdtestScript(name string) *plugintest.Script[cmdtestLoop, int] {
	return &plugintest.Script[cmdtestLoop, int]{
		New: func() (*plugin.Instance[cmdtestLoop, int], error) {
			return cmdtestSeam.New(name, 0, nil, plugin.StreamsFunc(func(string) *rand.Rand { return rand.New(rand.NewSource(1)) }), struct{}{})
		},
		Wake:    func(p cmdtestLoop, now int64) (string, error) { return p.Tick(now), nil },
		Horizon: 300,
		Report:  func(r int) string { return fmt.Sprint(r) },
	}
}

func init() {
	for _, n := range []string{"steady", "rewake"} {
		rewake := n == "rewake"
		cmdtestSeam.Register(n, func(plugin.Build[struct{}]) (cmdtestLoop, error) {
			return &cmdtestPlugin{rewake: rewake, next: 100}, nil
		}, struct{}{})
	}
	cmdtestBare.Register("only", func(plugin.Build[struct{}]) (cmdtestLoop, error) { return &cmdtestPlugin{next: 100}, nil }, struct{}{})
	plugin.Declare(cmdtestSeam)
	plugin.Declare(cmdtestBare)
	plugintest.RegisterSuite(cmdtestSeam.Name(), func(name string) ([]plugintest.Case, error) {
		return []plugintest.Case{{Name: "ticks", Subject: cmdtestScript(name)}}, nil
	})
}

// inProcessChild stands in for re-executing the binary, which a test binary cannot do as blis:
// it runs the case's child half (printPluginTranscript) in this process and reads it back.
func inProcessChild(key string) func(int) (plugintest.Transcript, error) {
	return func(int) (plugintest.Transcript, error) {
		var out bytes.Buffer
		if err := printPluginTranscript(&out, key); err != nil {
			return plugintest.Transcript{}, err
		}
		line, ok := strings.CutPrefix(strings.TrimSpace(out.String()), plugintest.TranscriptMarker)
		if !ok {
			return plugintest.Transcript{}, fmt.Errorf("no transcript in %q", out.String())
		}
		var tr plugintest.Transcript
		return tr, json.Unmarshal([]byte(line), &tr)
	}
}

// Stock blis declares no seam: every seam this test binary lists is a test seam.
func TestStockBlisCarriesNoSeam(t *testing.T) {
	for _, s := range plugin.Declared() {
		if !strings.HasPrefix(s.Name(), cmdtestSeamPrefix) {
			t.Errorf("seam %q is declared in the stock binary; a seam arrives with its contract, and stock blis carries no plugin (#2888)", s.Name())
		}
	}
}

// `blis plugins` lists each declared seam, sorted, with its plugins, sorted, and whether it
// ships a suite.
func TestPluginsListsTheSeamsAndPluginsSorted(t *testing.T) {
	var out bytes.Buffer
	pluginsCmd.SetOut(&out)
	t.Cleanup(func() { pluginsCmd.SetOut(nil) })
	if err := pluginsCmd.RunE(pluginsCmd, nil); err != nil {
		t.Fatal(err)
	}
	var doc pluginListDocument
	if err := json.Unmarshal(out.Bytes(), &doc); err != nil {
		t.Fatal(err)
	}
	var got []string
	for _, s := range doc.Seams {
		if strings.HasPrefix(s.Seam, cmdtestSeamPrefix) {
			got = append(got, fmt.Sprintf("%s %v %t", s.Seam, s.Plugins, s.Suite))
		}
	}
	want := []string{"cmdtest-bare [only] false", "cmdtest-loops [rewake steady] true"}
	if strings.Join(got, "; ") != strings.Join(want, "; ") {
		t.Errorf("seams %v, want %v", got, want)
	}
	if doc.Kind != "PluginList" {
		t.Errorf("kind %q, want PluginList", doc.Kind)
	}
}

// `blis plugins check` runs each carried plugin's suite: the steady plugin passes the laws it
// checks, the rewake plugin fails the timer law, a law it cannot check is not_checked (never a
// pass), a seam with no suite checks nothing, and the run fails naming the broken law.
func TestPluginsCheckReportsEachLawAndNeverAnUnestablishedPass(t *testing.T) {
	var diag bytes.Buffer
	doc, failures := checkPlugins(&diag, inProcessChild)
	verdicts := map[string]plugintest.Verdict{}
	for _, s := range doc.Seams {
		for _, p := range s.Plugins {
			if s.Seam == cmdtestBare.Name() && (len(p.Cases) != 0 || p.Checked) {
				t.Errorf("%s/%s: checked %t, cases %v from a seam with no suite", s.Seam, p.Plugin, p.Checked, p.Cases)
			}
			if s.Seam == cmdtestSeam.Name() && !p.Checked {
				t.Errorf("%s/%s: checked false, though its suite ran", s.Seam, p.Plugin)
			}
			for _, c := range p.Cases {
				for _, o := range c.Laws {
					verdicts[s.Seam+"/"+p.Plugin+" "+string(o.Law)] = o.Verdict
				}
			}
		}
	}
	for key, want := range map[string]plugintest.Verdict{
		"cmdtest-loops/steady timer":                      plugintest.Pass,
		"cmdtest-loops/steady same-calls/fresh-instances": plugintest.Pass,
		"cmdtest-loops/steady same-calls/processes":       plugintest.Pass,
		"cmdtest-loops/steady same-calls/platforms":       plugintest.NotChecked,
		"cmdtest-loops/steady unordered-calls":            plugintest.NotChecked,
		"cmdtest-loops/rewake timer":                      plugintest.Fail,
	} {
		if got := verdicts[key]; got != want {
			t.Errorf("%s: %q, want %q", key, got, want)
		}
	}
	if failures != 1 {
		t.Errorf("%d failures, want 1 (the rewake plugin's timer law)", failures)
	}
	if !strings.Contains(diag.String(), "cmdtest-loops/rewake/ticks: law timer broken") ||
		!strings.Contains(diag.String(), "plugins check: seam cmdtest-bare ships no suite, so its plugins only are not checked (checked: false)") {
		t.Errorf("diagnostics do not name the broken law and the seam with no suite:\n%s", diag.String())
	}
	if doc.Kind != "PluginCheckReport" || !strings.Contains(doc.Note, "No Result records it") {
		t.Errorf("kind %q, note %q", doc.Kind, doc.Note)
	}
}

// A suite whose case names repeat is refused: the child half finds a case by name.
func TestPluginsCheckRefusesRepeatedCaseNames(t *testing.T) {
	suite := func(string) ([]plugintest.Case, error) {
		return []plugintest.Case{{Name: "a", Subject: cmdtestScript("steady")}, {Name: "a", Subject: cmdtestScript("steady")}}, nil
	}
	if _, err := suiteCases(suite, "steady"); err == nil {
		t.Error("repeated case names were accepted")
	}
}

// The child half prints one transcript, which ChildTranscript's format reads; an unknown case is
// refused.
func TestPluginsCheckChildPrintsOneTranscript(t *testing.T) {
	tr, err := inProcessChild("cmdtest-loops/steady/ticks")(1)
	if err != nil {
		t.Fatal(err)
	}
	if len(tr.Entries) != 5 || tr.Report != "3" { // start, wakes at 100, 200 and 300, then Finish
		t.Errorf("transcript %+v, want three ticks and Finish", tr)
	}
	if err := printPluginTranscript(&bytes.Buffer{}, "cmdtest-loops/steady/none"); err == nil {
		t.Error("an unknown case was run")
	}
}

// pluginsChildEnv makes this test binary act as blis (TestMain), so the check's real child half
// can be run: pluginsChild re-executes os.Executable() with `plugins check --transcript`.
const pluginsChildEnv = "BLIS_CMD_TEST_AS_BLIS"

// The process law is checked by re-executing the binary: here the test binary, acting as blis,
// at GOMAXPROCS 1 and 8, through pluginsChild itself. A child that cannot run a case is an
// error, so the law fails rather than passes.
func TestPluginsCheckReexecutesTheBinaryForTheProcessLaw(t *testing.T) {
	if os.Getenv(pluginsChildEnv) != "" {
		t.Fatal("the re-executed binary ran the tests, not the command its arguments name (TestMain)")
	}
	t.Setenv(pluginsChildEnv, "1")
	tr, err := pluginsChild("cmdtest-loops/steady/ticks")(8)
	if err != nil {
		t.Fatal(err)
	}
	want, err := inProcessChild("cmdtest-loops/steady/ticks")(1)
	if err != nil {
		t.Fatal(err)
	}
	if tr.String() != want.String() {
		t.Errorf("the child's transcript\n%s\ndiffers from this process's\n%s", tr, want)
	}
	if _, err := pluginsChild("cmdtest-loops/steady/none")(1); err == nil || errors.Is(err, plugintest.ErrNoChild) {
		t.Errorf("a child that ran and failed: %v, want an error that is not ErrNoChild", err)
	}
	rep, err := plugintest.Check(cmdtestScript("steady"), plugintest.Options{Child: pluginsChild("cmdtest-loops/steady/ticks")})
	if err != nil {
		t.Fatal(err)
	}
	if o := rep.Outcome(plugintest.LawProcesses); o.Verdict != plugintest.Pass {
		t.Errorf("law %s: %s (%s), want pass", o.Law, o.Verdict, o.Detail)
	}
}
