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

// SIM-24: a source of a kind the command does not accept is refused naming the kind, the command
// and the commands that accept it.
func TestRunRefusesAnAgenticWorkloadNamingReplay(t *testing.T) {
	c := sourceCommand(t, "run")
	if err := c.Flags().Set("workload-spec", writeDoc(t, replayDoc)); err != nil {
		t.Fatal(err)
	}
	_, err := resolveWorkloadSource(c, "run")
	if err == nil {
		t.Fatal("run accepted an agentic workload")
	}
	for _, want := range []string{"blis run", "agentic", "blis replay"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("refusal %q does not name %q", err, want)
		}
	}
}

func TestReplayRefusesAGeneratedWorkloadNamingRun(t *testing.T) {
	c := sourceCommand(t, "replay")
	if err := c.Flags().Set("workload-spec", writeDoc(t, generatedDoc)); err != nil {
		t.Fatal(err)
	}
	_, err := resolveWorkloadSource(c, "replay")
	if err == nil || !strings.Contains(err.Error(), "generated") || !strings.Contains(err.Error(), "blis run") {
		t.Fatalf("replay of a generated workload: got %v, want a refusal naming generated and blis run", err)
	}
}

// SIM-24: a workload naming no source, and one naming two, are refused by their own causes.
func TestReplayRefusesNoSourceAndTwoSources(t *testing.T) {
	c := sourceCommand(t, "replay")
	if _, err := resolveWorkloadSource(c, "replay"); !errors.Is(err, errNoSource) {
		t.Fatalf("no source: got %v, want errNoSource", err)
	}
	c = sourceCommand(t, "replay")
	for k, v := range map[string]string{"trace-header": "t.yaml", "trace-data": "t.csv", "agentic-scenario": "inferencex-agentx-mvp"} {
		if err := c.Flags().Set(k, v); err != nil {
			t.Fatal(err)
		}
	}
	_, err := resolveWorkloadSource(c, "replay")
	if !errors.Is(err, errTwoSources) || !strings.Contains(err.Error(), "trace") || !strings.Contains(err.Error(), "agentic") {
		t.Fatalf("two sources: got %v, want errTwoSources naming trace and agentic", err)
	}
}

// The accepted kinds resolve: run's generated clients (named or the preset it falls back to), a
// replay's trace, and a replay's agentic descriptor.
func TestEachCommandResolvesTheKindsItAccepts(t *testing.T) {
	c := sourceCommand(t, "run")
	if k, err := resolveWorkloadSource(c, "run"); err != nil || k != sourceGenerated {
		t.Errorf("run with no workload option: %v %v, want generated", k, err)
	}
	c = sourceCommand(t, "run")
	_ = c.Flags().Set("workload-spec", writeDoc(t, generatedDoc))
	if k, err := resolveWorkloadSource(c, "run"); err != nil || k != sourceGenerated {
		t.Errorf("run with a generated spec: %v %v, want generated", k, err)
	}
	c = sourceCommand(t, "replay")
	_ = c.Flags().Set("trace-header", "t.yaml")
	_ = c.Flags().Set("trace-data", "t.csv")
	if k, err := resolveWorkloadSource(c, "replay"); err != nil || k != sourceTrace {
		t.Errorf("replay of a trace: %v %v, want trace", k, err)
	}
	c = sourceCommand(t, "replay")
	_ = c.Flags().Set("workload-spec", writeDoc(t, "replay:\n  "+strings.ReplaceAll(replayDoc, "\n", "\n  ")))
	if k, err := resolveWorkloadSource(c, "replay"); err != nil || k != sourceAgentic {
		t.Errorf("replay of an agentic descriptor: %v %v, want agentic", k, err)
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
