package plugintest

import (
	"bufio"
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"regexp"
	"strconv"
	"strings"
)

// TB is the part of *testing.T the laws use, so this package does not link package testing
// into a binary that runs a suite (`blis plugins check`).
type TB interface {
	Name() string
	Helper()
	Fatal(args ...any)
	Errorf(format string, args ...any)
	Logf(format string, args ...any)
}

// childEnv names the test whose child half a re-executed test binary runs.
const childEnv = "PLUGINTEST_CHILD"

// TranscriptMarker starts the line on which a child process prints its transcript as JSON.
const TranscriptMarker = "plugintest-transcript: "

// TestLaws checks every base law on s and fails t on a broken one. It runs LawProcesses by
// re-executing the test binary for t alone at each of ChildProcesses, so a test or subtest
// calls it at most once; opt.Child, if set, is replaced. A law not checked is logged with its
// reason (LawPlatforms is not checked without opt.WantDigest). It returns the report.
func TestLaws(t TB, s Subject, opt Options) Report {
	t.Helper()
	if InChild(t, s) {
		return Report{}
	}
	opt.Child = Reexec(t)
	rep, err := Check(s, opt)
	if err != nil {
		t.Fatal(err)
	}
	for _, o := range rep.Outcomes {
		switch o.Verdict {
		case Fail:
			t.Errorf("law %s broken: %s", o.Law, o.Detail)
		case NotChecked:
			t.Logf("law %s not checked: %s", o.Law, o.Detail)
		}
	}
	return rep
}

// InChild reports whether this process is the child Reexec started for t. If it is, it runs s
// once in script order and prints its transcript (PrintTranscript), and the caller returns
// without checking anything else.
func InChild(t TB, s Subject) bool {
	t.Helper()
	if os.Getenv(childEnv) != t.Name() {
		return false
	}
	tr, err := s.Run(nil)
	if err != nil {
		t.Fatal(err)
	}
	if err := PrintTranscript(os.Stdout, tr); err != nil {
		t.Fatal(err)
	}
	return true
}

// Reexec returns an Options.Child that re-executes the test binary for t alone, at the
// GOMAXPROCS it is given, where InChild runs the script.
func Reexec(t TB) func(gomaxprocs int) (Transcript, error) {
	name := t.Name()
	return func(procs int) (Transcript, error) {
		cmd := exec.Command(os.Args[0], "-test.run="+runPattern(name), "-test.count=1")
		cmd.Env = append(os.Environ(), childEnv+"="+name, "GOMAXPROCS="+strconv.Itoa(procs))
		return ChildTranscript(cmd)
	}
}

// runPattern is the -test.run pattern that selects exactly the test named name.
func runPattern(name string) string {
	parts := strings.Split(name, "/")
	for i, p := range parts {
		parts[i] = "^" + regexp.QuoteMeta(p) + "$"
	}
	return strings.Join(parts, "/")
}

// PrintTranscript writes tr as a child process reports it: one line, TranscriptMarker and the
// transcript as JSON.
func PrintTranscript(w io.Writer, tr Transcript) error {
	b, err := json.Marshal(tr)
	if err != nil {
		return err
	}
	_, err = fmt.Fprintf(w, "%s%s\n", TranscriptMarker, b)
	return err
}

// ErrNoChild is wrapped by an Options.Child error when no other process could be run (its
// executable could not be found or started), so LawProcesses is not checked rather than broken.
var ErrNoChild = errors.New("plugintest: no other process could be run")

// ChildTranscript runs cmd, a process that prints one transcript with PrintTranscript, and
// returns that transcript. A process that fails or prints no transcript, or more than one, is
// an error naming its output.
func ChildTranscript(cmd *exec.Cmd) (Transcript, error) {
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	out, err := cmd.Output()
	var exit *exec.ExitError
	if err != nil && !errors.As(err, &exit) {
		return Transcript{}, fmt.Errorf("%w: %v", ErrNoChild, err) // it never ran
	}
	if err != nil {
		return Transcript{}, fmt.Errorf("%v\n%s%s", err, out, stderr.Bytes())
	}
	var found []Transcript
	sc := bufio.NewScanner(bytes.NewReader(out))
	sc.Buffer(nil, 1<<26)
	for sc.Scan() {
		line, ok := strings.CutPrefix(sc.Text(), TranscriptMarker)
		if !ok {
			continue
		}
		var tr Transcript
		if err := json.Unmarshal([]byte(line), &tr); err != nil {
			return Transcript{}, fmt.Errorf("reading the child's transcript: %w", err)
		}
		found = append(found, tr)
	}
	if err := sc.Err(); err != nil {
		return Transcript{}, err
	}
	if len(found) != 1 {
		return Transcript{}, fmt.Errorf("the child printed %d transcripts, want one; its output:\n%s%s", len(found), out, stderr.Bytes())
	}
	return found[0], nil
}
