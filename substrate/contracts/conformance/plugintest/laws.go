package plugintest

import (
	"errors"
	"fmt"
	"strings"

	"github.com/inference-sim/inference-sim/substrate/contracts/plugin"
)

// Law names one base law.
type Law string

// The base laws, in the order a Report lists them.
const (
	LawFreshInstances Law = "same-calls/fresh-instances"
	LawProcesses      Law = "same-calls/processes"
	LawPlatforms      Law = "same-calls/platforms"
	LawUnorderedCalls Law = "unordered-calls"
	LawTimer          Law = "timer"
)

// Laws lists the base laws in report order.
var Laws = []Law{LawFreshInstances, LawProcesses, LawPlatforms, LawUnorderedCalls, LawTimer}

// Verdict is what a check established about one law.
type Verdict string

const (
	// Pass: the law was checked and held.
	Pass Verdict = "pass"
	// Fail: the law was checked and broken.
	Fail Verdict = "fail"
	// NotChecked: the law was not checked; Detail says why. It is never a pass.
	NotChecked Verdict = "not_checked"
)

// Outcome is the verdict on one law, with what supports it.
type Outcome struct {
	Law     Law     `json:"law"`
	Verdict Verdict `json:"verdict"`
	Detail  string  `json:"detail,omitempty"`
}

// Report is the outcome of every base law on one script, in the order of Laws.
type Report struct {
	Outcomes []Outcome `json:"laws"`
	// Digest is the digest of the script's transcript in script order (Transcript.Digest).
	Digest string `json:"digest"`
}

// Failed reports whether any law failed.
func (r Report) Failed() bool {
	for _, o := range r.Outcomes {
		if o.Verdict == Fail {
			return true
		}
	}
	return false
}

// Outcome returns the outcome of law l.
func (r Report) Outcome(l Law) Outcome {
	for _, o := range r.Outcomes {
		if o.Law == l {
			return o
		}
	}
	return Outcome{Law: l, Verdict: NotChecked, Detail: "not in the report"}
}

// DefaultRepeats is how many fresh instances Check drives in one process (Options.Repeats).
const DefaultRepeats = 3

// ChildProcesses are the GOMAXPROCS values Check runs a script at in other processes.
var ChildProcesses = []int{1, 8}

// Options are what a check of the base laws needs beyond the script. Every field is optional.
type Options struct {
	// Repeats is how many fresh instances are driven in one process; at least 2, and
	// DefaultRepeats when 0.
	Repeats int
	// Child runs the script in script order in another process at the given GOMAXPROCS and
	// returns its transcript. Nil leaves LawProcesses not checked, and so does an error that
	// wraps ErrNoChild (no process could be started); any other error, a process that ran and
	// failed, breaks it. TestLaws supplies one that re-executes the test binary.
	Child func(gomaxprocs int) (Transcript, error)
	// WantDigest is the digest the suite commits for the script (Transcript.Digest); empty
	// leaves LawPlatforms not checked. The same suite run on every platform CI builds then
	// checks the platforms agree.
	WantDigest string
}

// maxFullPermutation is the largest group whose every order is tried.
const maxFullPermutation = 6

// Check runs the base laws on s in this process (and, through opt.Child, in others) and
// returns the outcome of each. An error is a script that cannot run, not a broken law: a
// malformed script, a factory that fails, or a run that ends before the script does (a call
// that fails, or more than MaxWakes wakes), over which no law could be established.
func Check(s Subject, opt Options) (Report, error) {
	base, err := s.Run(nil)
	if err != nil {
		return Report{}, err
	}
	if base.Ended != "" {
		return Report{}, fmt.Errorf("plugintest: the script did not run to its end, so no law is checked: %s", base.Ended)
	}
	rep := Report{Digest: base.Digest()}
	add := func(l Law, v Verdict, format string, a ...any) {
		rep.Outcomes = append(rep.Outcomes, Outcome{Law: l, Verdict: v, Detail: fmt.Sprintf(format, a...)})
	}

	repeats := opt.Repeats
	if repeats == 0 {
		repeats = DefaultRepeats
	}
	if repeats < 2 {
		return Report{}, fmt.Errorf("plugintest: Repeats %d; at least two instances are compared", repeats)
	}
	fresh := true
	for k := 1; k < repeats && fresh; k++ {
		tr, err := s.Run(nil)
		if err != nil {
			return Report{}, err
		}
		if d := diff(base.String(), tr.String()); d != "" {
			fresh = false
			add(LawFreshInstances, Fail, "fresh instance %d of %d differs from the first: %s", k+1, repeats, d)
		}
	}
	if fresh {
		add(LawFreshInstances, Pass, "%d fresh instances in one process gave the same transcript", repeats)
	}

	if opt.Child == nil {
		add(LawProcesses, NotChecked, "no way to run the script in another process was given")
	} else {
		failed := false
		for _, procs := range ChildProcesses {
			tr, err := opt.Child(procs)
			if errors.Is(err, ErrNoChild) {
				failed = true // not broken, but not established either
				add(LawProcesses, NotChecked, "no other process could be run at GOMAXPROCS=%d: %v", procs, err)
				break
			}
			if err != nil {
				failed = true
				add(LawProcesses, Fail, "the run at GOMAXPROCS=%d in another process failed: %v", procs, err)
				break
			}
			if d := diff(base.String(), tr.String()); d != "" {
				failed = true
				add(LawProcesses, Fail, "another process at GOMAXPROCS=%d differs: %s", procs, d)
				break
			}
		}
		if !failed {
			add(LawProcesses, Pass, "processes at GOMAXPROCS %v gave the same transcript", ChildProcesses)
		}
	}

	switch opt.WantDigest {
	case "":
		add(LawPlatforms, NotChecked, "no committed digest to compare; this platform's is %s", rep.Digest)
	case rep.Digest:
		add(LawPlatforms, Pass, "the transcript's digest is the committed %s", rep.Digest)
	default:
		add(LawPlatforms, Fail, "the transcript's digest is %s, the committed one %s", rep.Digest, opt.WantDigest)
	}

	groups := s.Unordered()
	switch {
	case len(groups) == 0:
		add(LawUnorderedCalls, NotChecked, "the script has no unordered calls")
	case !fresh:
		add(LawUnorderedCalls, NotChecked, "two fresh instances already differ in script order, so an order's effect cannot be told apart")
	default:
		o := checkOrders(s, groups, base)
		rep.Outcomes = append(rep.Outcomes, o)
	}

	switch {
	case !hosted(base):
		add(LawTimer, NotChecked, "the instance does not implement plugin.Hosted")
	case base.Breach != "":
		add(LawTimer, Fail, "%s", base.Breach)
	case s.Wakes() && wakes(base) == 0:
		add(LawTimer, NotChecked, "the script never woke the instance (no wake fell due), so an answer after its own wake was not checked")
	case !s.Wakes():
		add(LawTimer, NotChecked, "the script has no wake call (Script.Wake is nil), so an answer after the instance's own wake was not checked")
	default:
		add(LawTimer, Pass, "%d answers, %d of them wakes, held to the next-wake rule and the progress counter", len(base.Entries)-1, wakes(base))
	}
	return rep, nil
}

// wakes counts the instance's own wakes in t: the entries of no script call but the first
// Status read and Finish.
func wakes(t Transcript) int {
	n := 0
	for i, e := range t.Entries {
		if e.Index == -1 && e.Call != "Finish" && (i != 0 || e.Call != "start") {
			n++
		}
	}
	return n
}

func hosted(t Transcript) bool {
	for _, e := range t.Entries {
		if e.Hosted {
			return true
		}
	}
	return false
}

// checkOrders runs every order of each group (one group at a time, the others in script order)
// and compares each run's canonical transcript with the script order's.
func checkOrders(s Subject, groups [][]int, base Transcript) Outcome {
	want := canonical(base, groups)
	runs := 0
	for gi, g := range groups {
		for _, perm := range orders(g) {
			order := make([][]int, len(groups))
			order[gi] = perm
			tr, err := s.Run(order)
			if err != nil {
				return Outcome{Law: LawUnorderedCalls, Verdict: Fail, Detail: fmt.Sprintf("order %v: %v", perm, err)}
			}
			runs++
			if d := diff(want, canonical(tr, groups)); d != "" {
				return Outcome{Law: LawUnorderedCalls, Verdict: Fail, Detail: fmt.Sprintf("calls %v made in the order %v: %s", g, perm, d)}
			}
		}
	}
	return Outcome{Law: LawUnorderedCalls, Verdict: Pass, Detail: fmt.Sprintf("%d orders of %d unordered groups gave the same outputs", runs, len(groups))}
}

// orders returns the orders tried for a group: every permutation up to maxFullPermutation calls,
// else the reversal and every rotation.
func orders(g []int) [][]int {
	if len(g) <= maxFullPermutation {
		var out [][]int
		permute(append([]int(nil), g...), 0, &out)
		return out
	}
	var out [][]int
	for k := 0; k < len(g); k++ {
		out = append(out, append(append([]int(nil), g[k:]...), g[:k]...))
	}
	rev := make([]int, len(g))
	for i, v := range g {
		rev[len(g)-1-i] = v
	}
	return append(out, rev)
}

func permute(a []int, k int, out *[][]int) {
	if k == len(a) {
		*out = append(*out, append([]int(nil), a...))
		return
	}
	for i := k; i < len(a); i++ {
		a[k], a[i] = a[i], a[k]
		permute(a, k+1, out)
		a[k], a[i] = a[i], a[k]
	}
}

// canonical is a transcript's text with each unordered group's entries put back in script
// order, and only the Status after the group's last call kept: each call's own output, the
// state after the group and everything else must not depend on the order.
func canonical(t Transcript, groups [][]int) string {
	member := map[int]int{}
	for gi, g := range groups {
		for _, idx := range g {
			member[idx] = gi
		}
	}
	entries := append([]Entry(nil), t.Entries...)
	for i := 0; i < len(entries); {
		gi, ok := member[entries[i].Index]
		if !ok {
			i++
			continue
		}
		j := i + 1
		for j < len(entries) {
			if g2, ok := member[entries[j].Index]; !ok || g2 != gi || entries[j].At != entries[i].At {
				break
			}
			j++
		}
		run := entries[i:j]
		last := run[len(run)-1].Status
		for k := range run { // sort the run by script index (insertion sort; groups are small)
			for m := k; m > 0 && run[m].Index < run[m-1].Index; m-- {
				run[m], run[m-1] = run[m-1], run[m]
			}
		}
		for k := range run {
			if k < len(run)-1 {
				run[k].Status = plugin.Status{}
			} else {
				run[k].Status = last
			}
		}
		i = j
	}
	c := t
	c.Entries = entries
	return c.String()
}

// diff returns the first line where a and b differ, or "" when they are equal.
func diff(a, b string) string {
	if a == b {
		return ""
	}
	al, bl := strings.Split(a, "\n"), strings.Split(b, "\n")
	for i := 0; i < len(al) || i < len(bl); i++ {
		var x, y string
		if i < len(al) {
			x = al[i]
		}
		if i < len(bl) {
			y = bl[i]
		}
		if x != y {
			return fmt.Sprintf("line %d: want %q, got %q", i+1, x, y)
		}
	}
	return "the transcripts differ"
}
