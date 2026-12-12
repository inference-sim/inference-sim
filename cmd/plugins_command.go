package cmd

import (
	"fmt"
	"io"
	"os"
	"os/exec"
	"runtime/debug"
	"strconv"
	"strings"

	"github.com/spf13/cobra"

	"github.com/inference-sim/inference-sim/substrate/contracts/conformance/plugintest"
	"github.com/inference-sim/inference-sim/substrate/contracts/plugin"
)

// `blis plugins` lists the plugins a binary carries, by seam, and `blis plugins check` runs each
// carried plugin's conformance suite (inference-sim/inference-sim#2888 H5). Both print one JSON
// document on stdout; progress and failures go to stderr. Stock blis carries no seam, so both
// print an empty list. The report is evidence of this invocation only: no Result records it, and
// a Result never states that its plugins passed (#2888 H5, T5).

// pluginsNote is what every check report says about itself.
const pluginsNote = "This report is evidence of this invocation only. No Result records it: a Result records the BLIS revision, which fixes the static check and suite revisions, and that the run did not check its plugins (#2888 H5)."

// pluginListDocument is `blis plugins`'s output.
type pluginListDocument struct {
	Kind         string            `json:"kind"`
	InferenceSim string            `json:"inference_sim"`
	Seams        []pluginSeamEntry `json:"seams"`
}

type pluginSeamEntry struct {
	Seam    string   `json:"seam"`
	Plugins []string `json:"plugins"`
	// Suite says the seam registered a conformance suite.
	Suite bool `json:"suite"`
}

// pluginCheckDocument is `blis plugins check`'s output.
type pluginCheckDocument struct {
	Kind         string            `json:"kind"`
	InferenceSim string            `json:"inference_sim"`
	Note         string            `json:"note"`
	Seams        []pluginSeamCheck `json:"seams"`
}

type pluginSeamCheck struct {
	Seam    string        `json:"seam"`
	Suite   bool          `json:"suite"`
	Plugins []pluginCheck `json:"plugins"`
}

type pluginCheck struct {
	Plugin string `json:"plugin"`
	// Checked says the plugin's seam ships a suite, which was run for it (Error says what of it
	// could not run); false for a plugin whose seam ships none, which is not a failure.
	Checked bool `json:"checked"`
	// Error is each failure of the suite to build or run the plugin's cases, joined by "; ".
	Error string       `json:"error,omitempty"`
	Cases []pluginCase `json:"cases"`
}

type pluginCase struct {
	Case   string               `json:"case"`
	Digest string               `json:"digest"`
	Laws   []plugintest.Outcome `json:"laws"`
}

var pluginsTranscript string

var pluginsCmd = &cobra.Command{
	Use:   "plugins",
	Short: "List the plugins this binary carries, by seam",
	Long: "List every seam this binary declares, sorted, with the plugins registered under it, sorted, " +
		"and whether the seam ships a conformance suite. Stock blis carries none. Output is one JSON " +
		"document: {\"kind\": \"PluginList\", \"inference_sim\", \"seams\": [{\"seam\", \"plugins\", \"suite\"}]}.",
	Args:         cobra.NoArgs,
	SilenceUsage: true,
	RunE: func(cmd *cobra.Command, _ []string) error {
		doc := pluginListDocument{Kind: "PluginList", InferenceSim: blisRevision(), Seams: []pluginSeamEntry{}}
		for _, s := range plugin.Declared() {
			_, suite := plugintest.SuiteOf(s.Name())
			doc.Seams = append(doc.Seams, pluginSeamEntry{Seam: s.Name(), Plugins: nonNil(s.Names()), Suite: suite})
		}
		return writeJSON(cmd.OutOrStdout(), doc)
	},
}

var pluginsCheckCmd = &cobra.Command{
	Use:   "check",
	Short: "Run each carried plugin's conformance suite and print a report",
	Long: "For every plugin this binary carries whose seam ships a conformance suite, run the suite's " +
		"cases and check the base laws of #2888 H5 on each: the same calls give the same outputs for " +
		"fresh instances, in other processes (this binary, re-executed at GOMAXPROCS 1 and 8) and " +
		"against a digest the suite commits; outputs do not depend on the order of unordered calls; " +
		"and the timer law. A law the check could not establish is reported not_checked, never pass. " +
		"Output is one JSON document, {\"kind\": \"PluginCheckReport\", ...}; progress goes to stderr. " +
		"A plugin whose seam ships no suite is reported with \"checked\": false, with a notice on " +
		"stderr, and does not fail the check. It exits non-zero when a law fails or a suite cannot " +
		"run. The report is evidence of this invocation only; no Result records it.",
	Args:         cobra.NoArgs,
	SilenceUsage: true,
	RunE: func(cmd *cobra.Command, _ []string) error {
		if pluginsTranscript != "" {
			return printPluginTranscript(cmd.OutOrStdout(), pluginsTranscript)
		}
		doc, failures := checkPlugins(cmd.ErrOrStderr(), pluginsChild)
		if err := writeJSON(cmd.OutOrStdout(), doc); err != nil {
			return err
		}
		if failures > 0 {
			return fmt.Errorf("plugins check: %d failure(s); see the report", failures)
		}
		return nil
	},
}

// blisRevision is this binary's BLIS revision, as a Result's revisions record it.
func blisRevision() string {
	info, _ := debug.ReadBuildInfo()
	return revisionsFrom(info).Simulator
}

func nonNil(s []string) []string {
	if s == nil {
		return []string{}
	}
	return s
}

// pluginsChild returns, for the case named key (seam/plugin/case), a way to run it in another
// process: this binary re-executed as `plugins check --transcript key` at the given GOMAXPROCS.
// A test replaces it.
var pluginsChild = func(key string) func(gomaxprocs int) (plugintest.Transcript, error) {
	return func(procs int) (plugintest.Transcript, error) {
		exe, err := os.Executable()
		if err != nil {
			return plugintest.Transcript{}, fmt.Errorf("%w: %v", plugintest.ErrNoChild, err)
		}
		c := exec.Command(exe, "plugins", "check", "--transcript", key)
		c.Env = append(os.Environ(), "GOMAXPROCS="+strconv.Itoa(procs))
		return plugintest.ChildTranscript(c)
	}
}

// checkPlugins runs every carried plugin's suite, writing progress to diag, and returns the
// report and the number of failures: broken laws and suites that could not run.
func checkPlugins(diag io.Writer, child func(key string) func(int) (plugintest.Transcript, error)) (pluginCheckDocument, int) {
	doc := pluginCheckDocument{Kind: "PluginCheckReport", InferenceSim: blisRevision(), Note: pluginsNote, Seams: []pluginSeamCheck{}}
	failures := 0
	for _, s := range plugin.Declared() {
		suite, ok := plugintest.SuiteOf(s.Name())
		sc := pluginSeamCheck{Seam: s.Name(), Suite: ok, Plugins: []pluginCheck{}}
		if !ok && len(s.Names()) > 0 {
			_, _ = fmt.Fprintf(diag, "plugins check: seam %s ships no suite, so its plugins %s are not checked (checked: false)\n", s.Name(), strings.Join(s.Names(), ", "))
		}
		for _, name := range s.Names() {
			pc := pluginCheck{Plugin: name, Cases: []pluginCase{}}
			if !ok {
				sc.Plugins = append(sc.Plugins, pc)
				continue
			}
			var errs []string
			pc.Checked = true
			cases, err := suiteCases(suite, name)
			if err != nil {
				errs = append(errs, err.Error())
				failures++
				_, _ = fmt.Fprintf(diag, "plugins check: %s/%s: %v\n", s.Name(), name, err)
			}
			for _, c := range cases {
				key := s.Name() + "/" + name + "/" + c.Name
				_, _ = fmt.Fprintf(diag, "plugins check: %s\n", key)
				opt := c.Options
				opt.Child = child(key)
				rep, err := plugintest.Check(c.Subject, opt)
				if err != nil {
					errs = append(errs, fmt.Sprintf("case %s: %v", c.Name, err))
					failures++
					_, _ = fmt.Fprintf(diag, "plugins check: %s: %v\n", key, err)
					continue
				}
				for _, o := range rep.Outcomes {
					if o.Verdict == plugintest.Fail {
						failures++
						_, _ = fmt.Fprintf(diag, "plugins check: %s: law %s broken: %s\n", key, o.Law, o.Detail)
					}
				}
				pc.Cases = append(pc.Cases, pluginCase{Case: c.Name, Digest: rep.Digest, Laws: rep.Outcomes})
			}
			pc.Error = strings.Join(errs, "; ")
			sc.Plugins = append(sc.Plugins, pc)
		}
		doc.Seams = append(doc.Seams, sc)
	}
	return doc, failures
}

// suiteCases returns the suite's cases for the plugin, refusing an empty or repeated case name:
// the child half finds a case by name.
func suiteCases(suite plugintest.Suite, name string) ([]plugintest.Case, error) {
	cases, err := suite(name)
	if err != nil {
		return nil, err
	}
	seen := map[string]bool{}
	for _, c := range cases {
		if c.Name == "" || seen[c.Name] {
			return nil, fmt.Errorf("the suite's case name %q is empty or repeated", c.Name)
		}
		seen[c.Name] = true
	}
	return cases, nil
}

// printPluginTranscript is the child half of a check: it runs the case named key once, in
// script order, and prints its transcript.
func printPluginTranscript(w io.Writer, key string) error {
	parts := strings.SplitN(key, "/", 3)
	if len(parts) != 3 {
		return fmt.Errorf("plugins check: --transcript %q is not seam/plugin/case", key)
	}
	suite, ok := plugintest.SuiteOf(parts[0])
	if !ok {
		return fmt.Errorf("plugins check: seam %q ships no suite", parts[0])
	}
	cases, err := suiteCases(suite, parts[1])
	if err != nil {
		return err
	}
	for _, c := range cases {
		if c.Name == parts[2] {
			tr, err := c.Subject.Run(nil)
			if err != nil {
				return err
			}
			return plugintest.PrintTranscript(w, tr)
		}
	}
	return fmt.Errorf("plugins check: %s/%s has no case %q", parts[0], parts[1], parts[2])
}

func init() {
	pluginsCheckCmd.Flags().StringVar(&pluginsTranscript, "transcript", "", "run one case (seam/plugin/case) and print its transcript; how the check runs a case in another process")
	_ = pluginsCheckCmd.Flags().MarkHidden("transcript")
	pluginsCmd.AddCommand(pluginsCheckCmd)
	rootCmd.AddCommand(pluginsCmd)
}
