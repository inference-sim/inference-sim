package cmd

// Metamorphic and monotone properties of blis front's per-point certification and of --band, through the command: what a caller
// reads must not depend on the order the files are given in or the names the points carry, and a larger stated error for
// the estimate never certifies more.

import (
	"fmt"
	"math"
	"os"
	"testing"

	"pgregory.net/rapid"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/result"
	"github.com/inference-sim/inference-sim/substrate/decision"
)

type auditPoint struct {
	x, itl, ttft float64
	est          bool
}

func drawAuditCase(rt *rapid.T) []auditPoint {
	n := rapid.IntRange(2, 6).Draw(rt, "n")
	pts := make([]auditPoint, n)
	for i := range pts {
		pts[i] = auditPoint{
			x: math.Exp(rapid.Float64Range(-1, 1).Draw(rt, "lx")), itl: 1000 / math.Exp(rapid.Float64Range(-1, 1).Draw(rt, "li")),
			ttft: math.Exp(rapid.Float64Range(-1, 1).Draw(rt, "lt")), est: rapid.Bool().Draw(rt, "est")}
	}
	return pts
}

// writeAuditCase writes the points in the order given, named by names.
func writeAuditCase(t *testing.T, base *result.Result, pts []auditPoint, names []string, order []int) []string {
	t.Helper()
	dir, err := os.MkdirTemp("", "auditcase")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.RemoveAll(dir) })
	var files []string
	for _, i := range order {
		p := pts[i]
		if p.est {
			files = append(files, writeFrontResult(t, dir, estimated(t, base, names[i], "closed-loop", p.x, p.itl, p.ttft)))
		} else {
			files = append(files, writeFrontResult(t, dir, variant(t, base, names[i], p.x, p.itl, p.ttft)))
		}
	}
	return files
}

func auditStatuses(t *testing.T, files []string, eps float64) (map[string]string, map[string]bool) {
	t.Helper()
	rep := frontOut(t, frontOptions{Artifact: certifiedArtifact(t, 0.1), Epsilon: decision.DefaultEpsilon, AllPairs: true, Files: files, Context: llamaSizes(t),
		EstimateError: writeErrors(t, map[string][3]float64{"*": {eps, eps, eps}})})
	st, cert := map[string]string{}, map[string]bool{}
	for _, p := range rep.Points {
		st[p.Name] = p.Fronts["XIT"].Status
	}
	for _, pr := range rep.Pairs {
		if pr.Front == "XIT" {
			cert[pr.A+"|"+pr.B] = pr.Certified
		}
	}
	return st, cert
}

// Permuting the files and relabelling the points leaves each point's status, and each pair's certification, unchanged.
func TestFrontStatusesDoNotDependOnFileOrderOrPointNames(t *testing.T) {
	base, _ := aRealResult(t, "4")
	rapid.Check(t, func(rt *rapid.T) {
		pts := drawAuditCase(rt)
		eps := rapid.Float64Range(0, 0.4).Draw(rt, "eps")
		n := len(pts)
		ident, names := make([]int, n), make([]string, n)
		for i := range ident {
			ident[i], names[i] = i, fmt.Sprintf("p%d", i)
		}
		perm := rapid.SliceOfNDistinct(rapid.IntRange(0, n-1), n, n, func(i int) int { return i }).Draw(rt, "perm")
		renamed := make([]string, n)
		for i := range renamed {
			renamed[i] = fmt.Sprintf("z%02d", (i*7+3)%n+10*i) // different names, different sort order
		}
		a, ca := auditStatuses(t, writeAuditCase(t, base, pts, names, ident), eps)
		b, cb := auditStatuses(t, writeAuditCase(t, base, pts, renamed, perm), eps)
		for i := range pts {
			if a[names[i]] != b[renamed[i]] {
				rt.Fatalf("point %d is %s as %s and %s as %s", i, a[names[i]], names[i], b[renamed[i]], renamed[i])
			}
		}
		for i := range pts {
			for j := range pts {
				if i == j {
					continue
				}
				x, okx := ca[names[i]+"|"+names[j]]
				y, oky := cb[renamed[i]+"|"+renamed[j]]
				if okx && oky && x != y {
					rt.Fatalf("pair (%d,%d) certified %v then %v", i, j, x, y)
				}
			}
		}
	})
}

// A larger stated error for the estimate never turns an open point certified, never certifies a pair that was not, and no point is both
// certified on and certified off.
func TestFrontALargerEstimateErrorNeverCertifiesMoreThroughTheCommand(t *testing.T) {
	base, _ := aRealResult(t, "4")
	rapid.Check(t, func(rt *rapid.T) {
		pts := drawAuditCase(rt)
		n := len(pts)
		ident, names := make([]int, n), make([]string, n)
		for i := range ident {
			ident[i], names[i] = i, fmt.Sprintf("p%d", i)
		}
		files := writeAuditCase(t, base, pts, names, ident)
		small := rapid.Float64Range(0, 0.3).Draw(rt, "small")
		large := small + rapid.Float64Range(0, 0.5).Draw(rt, "extra")
		s, cs := auditStatuses(t, files, small)
		l, cl := auditStatuses(t, files, large)
		for _, nm := range names {
			if l[nm] != "open" && l[nm] != s[nm] {
				rt.Fatalf("%s is %s at error %.3f and %s at %.3f", nm, s[nm], small, l[nm], large)
			}
		}
		for k, v := range cl {
			if v && !cs[k] {
				rt.Fatalf("pair %s certified at the larger error only", k)
			}
		}
	})
}

// Permuting the files and relabelling the points leaves each point's entry width and band membership unchanged, and the run order
// lists the same points by the same widths.
func TestBandDoesNotDependOnFileOrderOrPointNames(t *testing.T) {
	base, _ := aRealResult(t, "4")
	rapid.Check(t, func(rt *rapid.T) {
		pts := drawAuditCase(rt)
		for i := range pts {
			pts[i].est = true
		}
		n := len(pts)
		ident, names, renamed := make([]int, n), make([]string, n), make([]string, n)
		for i := range ident {
			ident[i], names[i], renamed[i] = i, fmt.Sprintf("p%d", i), fmt.Sprintf("q%02d", (n-i)*3)
		}
		perm := rapid.SliceOfNDistinct(rapid.IntRange(0, n-1), n, n, func(i int) int { return i }).Draw(rt, "perm")
		eps := rapid.Float64Range(0, 0.4).Draw(rt, "eps")
		errs := writeErrors(t, map[string][3]float64{"*": {eps, eps, eps}})
		ra := bandOut(t, frontOptions{Epsilon: decision.DefaultEpsilon, Files: writeAuditCase(t, base, pts, names, ident), EstimateError: errs})
		rb := bandOut(t, frontOptions{Epsilon: decision.DefaultEpsilon, Files: writeAuditCase(t, base, pts, renamed, perm), EstimateError: errs})
		ma, mb := map[string]bandPoint{}, map[string]bandPoint{}
		for _, p := range ra.Points {
			ma[p.Name] = p
		}
		for _, p := range rb.Points {
			mb[p.Name] = p
		}
		for i := range pts {
			a, b := ma[names[i]], mb[renamed[i]]
			if a.InBand != b.InBand || a.OnEstimateFront != b.OnEstimateFront || (a.EntryWidth == nil) != (b.EntryWidth == nil) ||
				(a.EntryWidth != nil && math.Abs(*a.EntryWidth-*b.EntryWidth) > 1e-12) {
				rt.Fatalf("point %d: %+v then %+v", i, a, b)
			}
		}
		if len(ra.RunOrder) != len(rb.RunOrder) {
			rt.Fatalf("run orders %v and %v", ra.RunOrder, rb.RunOrder)
		}
		for k := range ra.RunOrder {
			wa, wb := ma[ra.RunOrder[k]], mb[rb.RunOrder[k]]
			if (wa.EntryWidth == nil) != (wb.EntryWidth == nil) || (wa.EntryWidth != nil && math.Abs(*wa.EntryWidth-*wb.EntryWidth) > 1e-12) {
				rt.Fatalf("run order position %d: widths differ", k)
			}
		}
	})
}
