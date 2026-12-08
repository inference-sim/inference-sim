package cmd

// Behavioural contract of the in-process entry point (session.go): an evaluation through a Session
// gives the Result the command line gives for the same inputs, whatever else the Session has
// evaluated and however many evaluations run at once, and a refusal comes back as an error with the
// command line's cause.
//
//	S1 equality: over estimate, run and replay, vLLM and SGLang, closed and open loop and a P/D pair,
//	   the Session's document equals the command line's outside runtime.
//	S2 no leak: the matrix evaluated again, and in the reverse order, on one Session gives the same documents.
//	S3 concurrency: many evaluations at once, mixed, each equal to its serial document (run under -race).
//	S4 refusal: the error's text is the cause the command line dies with.

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"testing"
)

type sessionCase struct {
	name, verb string
	args       []string
	scenarios  string
}

// sessionMatrix is the scenarios the contract is held on. A replay case needs a trace, which the
// first run case exports through the command line.
func sessionMatrix(t *testing.T) []sessionCase {
	t.Helper()
	aisim := testScenariosDir(t)
	sglangDir, _ := filepath.Abs("../testdata/kernel/sglang")
	sg := []string{"--scenario", "deepseek-r1-h200-fp8-sglang-tp8.yaml", "--concurrency", "8", "--num-requests", "48",
		"--prompt-tokens=1000", "--prompt-tokens-stdev=0", "--prompt-tokens-min=1000", "--prompt-tokens-max=1000",
		"--output-tokens=32", "--output-tokens-stdev=0", "--output-tokens-min=32", "--output-tokens-max=32"}
	open := []string{"--scenario", estDenseScenario, "--rate", "4", "--num-requests", "40"}
	pd := pdArgs("../examplescenarios", "glm-5-h200-3p1d-ib.yaml", 3, 1, "2048", "256", "--concurrency", "8", "--num-requests", "48")

	prefix := t.TempDir() + "/tr"
	if _, errs, err := blisLeg(t, "run", append(estClosedLoop(4), "--trace-output", prefix)...); err != nil {
		t.Fatalf("exporting a trace to replay: %v\n%s", err, errs)
	}
	trace := []string{"--scenario", estDenseScenario, "--trace-header", prefix + ".yaml", "--trace-data", prefix + ".csv"}

	return []sessionCase{
		{"estimate vllm closed", "estimate", estClosedLoop(8), aisim},
		{"run vllm closed", "run", estClosedLoop(4), aisim},
		{"estimate vllm open", "estimate", open, aisim},
		{"run vllm open", "run", open, aisim},
		{"estimate sglang closed", "estimate", sg, sglangDir},
		{"run sglang closed", "run", sg, sglangDir},
		{"estimate vllm pd", "estimate", pd, aisim},
		{"run vllm pd", "run", pd, aisim},
		{"replay vllm trace", "replay", trace, aisim},
		{"estimate vllm trace", "estimate", trace, aisim},
	}
}

func sessionFor(t *testing.T) *Session {
	t.Helper()
	s, err := OpenSession(context.Background(), SessionOptions{Data: DataOptions{Catalog: testCatalogDir(), Registry: testRegistryDir()}})
	if err != nil {
		t.Fatal(err)
	}
	return s
}

func (c sessionCase) request() EvalRequest {
	return EvalRequest{Verb: Verb(c.verb), Args: append([]string{"--scenarios", c.scenarios, "--defaults-filepath", "../defaults.yaml"}, c.args...)}
}

// evaluate is the Session's document for c outside runtime.
func evaluate(t *testing.T, s *Session, c sessionCase) string {
	t.Helper()
	ev, err := s.Evaluate(context.Background(), c.request())
	if err != nil {
		t.Fatalf("%s: %v", c.name, err)
	}
	return withoutRuntime(t, string(ev.Stdout))
}

func TestSessionGivesTheResultTheCommandLineGives(t *testing.T) {
	s := sessionFor(t)
	for _, c := range sessionMatrix(t) {
		cli, errs, err := blisLeg(t, c.verb, append([]string{"--scenarios", c.scenarios}, c.args...)...)
		if err != nil {
			t.Fatalf("%s: the command line: %v\n%s", c.name, err, errs)
		}
		want, got := withoutRuntime(t, cli), evaluate(t, s, c)
		if want != got {
			t.Errorf("%s: the Session's document differs from the command line's:\n%s", c.name, firstDiff(want, got))
		}
	}
}

func TestSessionLeaksNothingBetweenEvaluations(t *testing.T) {
	s := sessionFor(t)
	cases := sessionMatrix(t)
	first := make([]string, len(cases))
	for i, c := range cases {
		first[i] = evaluate(t, s, c)
	}
	for i := len(cases) - 1; i >= 0; i-- { // the second pass in the other order: a leak shows as a difference
		if got := evaluate(t, s, cases[i]); got != first[i] {
			t.Errorf("%s: a second evaluation on the same Session differs from the first:\n%s", cases[i].name, firstDiff(first[i], got))
		}
	}
}

func TestSessionEvaluationsMayBeMadeConcurrently(t *testing.T) {
	s := sessionFor(t)
	cases := sessionMatrix(t)
	want := make([]string, len(cases))
	for i, c := range cases {
		want[i] = evaluate(t, s, c)
	}
	var wg sync.WaitGroup
	errs := make(chan string, 3*len(cases))
	for rep := 0; rep < 3; rep++ {
		for i, c := range cases {
			wg.Add(1)
			go func() {
				defer wg.Done()
				ev, err := s.Evaluate(context.Background(), c.request())
				if err != nil {
					errs <- c.name + ": " + err.Error()
					return
				}
				if got := withoutRuntime(t, string(ev.Stdout)); got != want[i] {
					errs <- c.name + ": concurrent document differs from the serial one"
				}
			}()
		}
	}
	wg.Wait()
	close(errs)
	for e := range errs {
		t.Error(e)
	}
}

func TestSessionRefusesWithTheCauseTheCommandLineGives(t *testing.T) {
	s := sessionFor(t)
	aisim := testScenariosDir(t)
	for name, args := range estimateRefusalManifest {
		for _, verb := range []string{"run", "estimate"} {
			_, cliErr, e := blisLeg(t, verb, append([]string{"--scenarios", aisim}, args...)...)
			if e == nil {
				t.Fatalf("%s %s: the command line accepted the input", verb, name)
			}
			_, err := s.Evaluate(context.Background(), EvalRequest{Verb: Verb(verb), Args: append([]string{"--scenarios", aisim, "--defaults-filepath", "../defaults.yaml"}, args...)})
			if err == nil {
				t.Errorf("%s %s: the Session answered what the command line refuses", verb, name)
				continue
			}
			if want := fatalCause(cliErr); !strings.Contains(want, err.Error()) && !strings.Contains(err.Error(), want) {
				t.Errorf("%s %s: causes differ\ncommand line: %s\nsession:      %s", verb, name, want, err)
			}
		}
	}
	// A refusal leaves the Session working.
	if _, err := s.Evaluate(context.Background(), sessionMatrix(t)[0].request()); err != nil {
		t.Errorf("an evaluation after a refusal: %v", err)
	}
}

func TestSessionRefusesReplicationsWithoutStartingProcesses(t *testing.T) {
	s := sessionFor(t)
	c := sessionMatrix(t)[1]
	r := c.request()
	r.Args = append(r.Args, "--replications", "5")
	if _, err := s.Evaluate(context.Background(), r); err == nil || !strings.Contains(err.Error(), "replications") {
		t.Errorf("--replications in process: got %v, want a refusal naming it", err)
	}
}

var _ = os.Getenv
var _ = exec.Command
