package cmd

// Audit of the in-process entry point on inputs outside session_test.go's matrix: every case of the byte gate
// (SGLang aggregated, router, speculative, disaggregated, data-parallel, recurrent, KV events) and an agentic
// replay. The comparison is of the whole standard output, byte for byte, less only the Runtime block the contract
// excludes (wall clock and host); a subset of the document would let a field slip.

import (
	"context"
	"math/rand"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/result"
)

// outsideRuntime is the document less its Runtime block, which is the last key and the only one that depends on the host or
// the wall clock. It fails the test when the document has none, so a document that lost the block is not read as equal.
func outsideRuntime(t testing.TB, doc []byte) string {
	t.Helper()
	s := string(doc)
	i := strings.LastIndex(s, ",\n  \"runtime\": {")
	if i < 0 {
		t.Fatalf("the document has no runtime block as its last key:\n%.300s", s)
	}
	return s[:i]
}

type auditCase struct {
	name, verb string
	args       []string
	scenarios  string
	refused    bool
}

// gateCases reads the byte gate's cases file as evaluations a Session can take.
func gateCases(t *testing.T) []auditCase {
	t.Helper()
	raw, err := os.ReadFile("../testdata/bytegate/cases.txt")
	if err != nil {
		t.Fatal(err)
	}
	dir, _ := filepath.Abs("../testdata/bytegate/scenarios")
	var out []auditCase
	for _, line := range strings.Split(string(raw), "\n") {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		name, rest, _ := strings.Cut(line, ":")
		rest = strings.TrimSpace(rest)
		refused := strings.HasPrefix(rest, "!")
		fields := strings.Fields(strings.TrimPrefix(rest, "!"))
		out = append(out, auditCase{name: name, verb: fields[0], args: fields[1:], scenarios: dir, refused: refused})
	}
	return out
}

func (c auditCase) request() EvalRequest {
	return EvalRequest{Verb: Verb(c.verb), Args: append([]string{"--scenarios", c.scenarios, "--defaults-filepath", "../defaults.yaml"}, c.args...)}
}

// cliDocument is the command line's document for c, or its refusal cause.
func cliDocument(t *testing.T, c auditCase) (doc, cause string) {
	t.Helper()
	out, errs, err := blisLeg(t, c.verb, append([]string{"--scenarios", c.scenarios}, c.args...)...)
	if err != nil {
		return "", fatalCause(errs)
	}
	return out, ""
}

// Every case of the byte gate, evaluated in a shuffled order on one Session (so a case follows others of every kind),
// gives the command line's document byte for byte outside Runtime, and a refused case the command line's cause.
func TestSessionAgreesWithTheCommandLineByteForByteOnTheByteGateCases(t *testing.T) {
	cases := gateCases(t)
	if len(cases) < 20 {
		t.Fatalf("the byte gate lists %d cases", len(cases))
	}
	want := map[string]string{}
	cause := map[string]string{}
	for _, c := range cases {
		doc, why := cliDocument(t, c)
		if c.refused != (why != "") {
			t.Fatalf("%s: refused=%v by the gate's file, command line refusal %q", c.name, c.refused, why)
		}
		if why == "" {
			want[c.name] = outsideRuntime(t, []byte(doc))
		}
		cause[c.name] = why
	}
	s := sessionFor(t)
	for _, seed := range []int64{1, 2} {
		order := rand.New(rand.NewSource(seed)).Perm(len(cases))
		for _, i := range order {
			c := cases[i]
			ev, err := s.Evaluate(context.Background(), c.request())
			if c.refused {
				if err == nil || !strings.Contains(err.Error(), cause[c.name]) && !strings.Contains(cause[c.name], err.Error()) {
					t.Errorf("seed %d %s: the command line refuses with %q, the Session gave %v", seed, c.name, cause[c.name], err)
				}
				continue
			}
			if err != nil {
				t.Errorf("seed %d %s: %v", seed, c.name, err)
				continue
			}
			if got := outsideRuntime(t, ev.Stdout); got != want[c.name] {
				t.Errorf("seed %d %s: the Session's bytes differ from the command line's:\n%s", seed, c.name, firstDiff(want[c.name], got))
			}
		}
	}
}

// An agentic replay (constant load, corpus sessions) and the estimate of the same, through the Session, equal the command line's.
func TestSessionAgreesWithTheCommandLineOnAnAgenticReplay(t *testing.T) {
	if testing.Short() {
		t.Skip("an agentic replay and its estimate")
	}
	dir, _ := filepath.Abs("../testdata/scenarios")
	args := agenticLegArgs(t, "agentx-constant-load-uncapped", 1, dir, "deepseek-v4.1-flash-h100-tp8-dspark5.yaml")
	s := sessionFor(t)
	for _, verb := range []string{"replay", "estimate"} {
		cli, errs, err := blisLeg(t, verb, args...)
		if err != nil {
			t.Fatalf("%s: %s", verb, fatalCause(errs))
		}
		ev, err := s.Evaluate(context.Background(), EvalRequest{Verb: Verb(verb), Args: append([]string{"--defaults-filepath", "../defaults.yaml"}, args...)})
		if err != nil {
			t.Fatalf("%s through the Session: %v", verb, err)
		}
		if want, got := outsideRuntime(t, []byte(cli)), outsideRuntime(t, ev.Stdout); want != got {
			t.Errorf("%s: the Session's bytes differ from the command line's:\n%s", verb, firstDiff(want, got))
		}
		var r result.Result
		if err := result.Unmarshal(ev.Stdout, &r); err != nil {
			t.Errorf("%s: the Session's document is not a Result: %v", verb, err)
		}
	}
}

// Calls that arrive together are evaluated one at a time and each gives the document it gives alone, over gate cases of every
// kind and over many goroutines (run under -race).
func TestSessionConcurrentCallsGiveTheirSerialDocumentsOnTheByteGateCases(t *testing.T) {
	cases := gateCases(t)
	s := sessionFor(t)
	want := make([]string, len(cases))
	for i, c := range cases {
		if c.refused {
			continue
		}
		ev, err := s.Evaluate(context.Background(), c.request())
		if err != nil {
			t.Fatalf("%s: %v", c.name, err)
		}
		want[i] = outsideRuntime(t, ev.Stdout)
	}
	var wg sync.WaitGroup
	errs := make(chan string, 2*len(cases))
	for rep := 0; rep < 2; rep++ {
		for i, c := range cases {
			wg.Add(1)
			go func() {
				defer wg.Done()
				ev, err := s.Evaluate(context.Background(), c.request())
				switch {
				case c.refused && err == nil:
					errs <- c.name + ": a refused case was answered"
				case c.refused:
				case err != nil:
					errs <- c.name + ": " + err.Error()
				case outsideRuntime(t, ev.Stdout) != want[i]:
					errs <- c.name + ": the concurrent document differs from the serial one"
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

// Opening or closing a Session while another evaluates touches none of the state the evaluation reads: the open takes the
// evaluation's turn before it sets the build's pins, and Close does not race the evaluation's reading of the data (-race).
func TestOpeningAndClosingASessionDoesNotRaceAnEvaluation(t *testing.T) {
	s := sessionFor(t)
	c := sessionMatrix(t)[0]
	defaults, err := os.ReadFile("../defaults.yaml")
	if err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	for i := 0; i < 3; i++ {
		wg.Add(2)
		go func() {
			defer wg.Done()
			_, _ = s.Evaluate(context.Background(), c.request())
		}()
		go func() {
			defer wg.Done()
			o, err := OpenSession(context.Background(), SessionOptions{Data: DataOptions{Catalog: testCatalogDir(), Registry: testRegistryDir()}, Defaults: defaults})
			if err != nil {
				t.Error(err)
				return
			}
			o.Close()
		}()
	}
	wg.Wait()
	done := make(chan struct{})
	go func() { _, _ = s.Evaluate(context.Background(), c.request()); close(done) }()
	s.Close()
	<-done
}
