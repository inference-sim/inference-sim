package cmd

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/spf13/cobra"
)

// sourceCommand is a command with the workload options of one inference command, bound to the
// package's option variables as the real command binds them, with every value reset.
func sourceCommand(t *testing.T, command string) *cobra.Command {
	t.Helper()
	saved := []any{workloadSpecPath, workloadType, agxScenarioFlag, agxWorkloadSpec, traceHeaderPath, traceDataPath, agxConcurrency}
	t.Cleanup(func() {
		workloadSpecPath, workloadType = saved[0].(string), saved[1].(string)
		agxScenarioFlag, agxWorkloadSpec = saved[2].(string), saved[3].(string)
		traceHeaderPath, traceDataPath = saved[4].(string), saved[5].(string)
		agxConcurrency = saved[6].(int)
	})
	c := &cobra.Command{Use: command}
	switch command {
	case "run":
		c.Flags().StringVar(&workloadSpecPath, "workload-spec", "", "")
		c.Flags().StringVar(&workloadType, "workload", "distribution", "")
	case "replay":
		c.Flags().StringVar(&traceHeaderPath, "trace-header", "", "")
		c.Flags().StringVar(&traceDataPath, "trace-data", "", "")
		c.Flags().StringVar(&agxScenarioFlag, "agentic-scenario", "", "")
		c.Flags().StringVar(&agxWorkloadSpec, "workload-spec", "", "")
		c.Flags().IntVar(&agxConcurrency, "concurrency", 0, "")
	}
	return c
}

func writeDoc(t *testing.T, body string) string {
	t.Helper()
	p := filepath.Join(t.TempDir(), "w.yaml")
	if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}

const generatedDoc = "version: \"2\"\nseed: 1\naggregate_rate: 4\nclients:\n  - id: a\n    rate_fraction: 1\n"
const replayDoc = "scenario: inferencex-agentx-mvp\nconcurrency: 4\n"

// SIM-24: each command resolves the source kinds it accepts (run's generated clients, named or the
// preset it falls back to; a replay's trace; a replay's agentic descriptor), and refuses the rest by
// their own causes: a kind it does not accept is refused naming the kind, the command and the
// commands that accept it; no source and two sources are refused as such.
func TestEachCommandResolvesTheKindsItAcceptsAndRefusesTheRest(t *testing.T) {
	for _, c := range []struct {
		name    string
		command string
		flags   map[string]string // a value that is a document body is written to a file first
		docs    map[string]string
		kind    workloadSourceKind
		is      error    // the refusal's cause, when it has a named one
		names   []string // what a refusal names
	}{
		{name: "run with no workload option", command: "run", kind: sourceGenerated},
		{name: "run with a generated spec", command: "run", docs: map[string]string{"workload-spec": generatedDoc}, kind: sourceGenerated},
		{name: "replay of a trace", command: "replay", flags: map[string]string{"trace-header": "t.yaml", "trace-data": "t.csv"}, kind: sourceTrace},
		{name: "replay of an agentic descriptor", command: "replay",
			docs: map[string]string{"workload-spec": "replay:\n  " + strings.ReplaceAll(replayDoc, "\n", "\n  ")}, kind: sourceAgentic},
		{name: "replay reads a document that is neither generated nor a replay descriptor as agentic", command: "replay",
			docs: map[string]string{"workload-spec": "something: else\n"}, kind: sourceAgentic},
		{name: "run refuses an agentic workload naming replay", command: "run",
			docs: map[string]string{"workload-spec": replayDoc}, names: []string{"blis run", "agentic", "blis replay"}},
		{name: "replay refuses a generated workload naming run", command: "replay",
			docs: map[string]string{"workload-spec": generatedDoc}, names: []string{"generated", "blis run"}},
		{name: "replay refuses no source", command: "replay", is: errNoSource},
		{name: "replay refuses two sources", command: "replay", is: errTwoSources, names: []string{"trace", "agentic"},
			flags: map[string]string{"trace-header": "t.yaml", "trace-data": "t.csv", "agentic-scenario": "inferencex-agentx-mvp"}},
	} {
		t.Run(c.name, func(t *testing.T) {
			cmd := sourceCommand(t, c.command)
			for k, v := range c.flags {
				if err := cmd.Flags().Set(k, v); err != nil {
					t.Fatal(err)
				}
			}
			for k, body := range c.docs {
				if err := cmd.Flags().Set(k, writeDoc(t, body)); err != nil {
					t.Fatal(err)
				}
			}
			kind, err := resolveWorkloadSource(cmd, c.command)
			refused := c.is != nil || c.names != nil
			if !refused {
				if err != nil || kind != c.kind {
					t.Fatalf("got %v, %v; want %v", kind, err, c.kind)
				}
				return
			}
			if err == nil {
				t.Fatalf("%s accepted the source as %v", c.command, kind)
			}
			if c.is != nil && !errors.Is(err, c.is) {
				t.Errorf("refusal %q is not %v", err, c.is)
			}
			for _, want := range c.names {
				if !strings.Contains(err.Error(), want) {
					t.Errorf("refusal %q does not name %q", err, want)
				}
			}
		})
	}
}

// SIM-24: replay's --concurrency states an agentic corpus's lanes. Beside a trace it states
// generated clients, a second source, and replay refuses it by name as estimate does, rather than
// replaying the trace with the option silently unused.
func TestReplayRefusesConcurrencyBesideATrace(t *testing.T) {
	c := sourceCommand(t, "replay")
	for k, v := range map[string]string{"trace-header": "t.yaml", "trace-data": "t.csv", "concurrency": "8"} {
		if err := c.Flags().Set(k, v); err != nil {
			t.Fatal(err)
		}
	}
	_, err := resolveWorkloadSource(c, "replay")
	if !errors.Is(err, errTwoSources) || !strings.Contains(err.Error(), "--concurrency") || !strings.Contains(err.Error(), "trace") {
		t.Fatalf("a trace with --concurrency: got %v, want errTwoSources naming the trace and --concurrency", err)
	}
	c = sourceCommand(t, "replay")
	for k, v := range map[string]string{"agentic-scenario": "inferencex-agentx-mvp", "concurrency": "8"} {
		if err := c.Flags().Set(k, v); err != nil {
			t.Fatal(err)
		}
	}
	if k, err := resolveWorkloadSource(c, "replay"); err != nil || k != sourceAgentic {
		t.Fatalf("an agentic corpus with its lane count: %v %v, want agentic", k, err)
	}
}
