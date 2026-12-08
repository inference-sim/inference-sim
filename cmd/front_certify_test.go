package cmd

import (
	"bytes"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"pgregory.net/rapid"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/result"
	"github.com/inference-sim/inference-sim/substrate/decision"
)

// estimated is a Result of blis estimate: a variant of base that names its evaluator and regime and has no request section.
func estimated(t *testing.T, base *result.Result, name, regime string, x, tpot, ttft float64) *result.Result {
	t.Helper()
	r := variant(t, base, name, x, tpot, ttft)
	r.RequestRows = nil
	r.Evaluator = &result.Evaluator{Command: decision.EvaluatorEstimate, Form: result.FormReduced, Regime: regime, Path: "closed-form", PerRequest: result.NoPerRequestStatement}
	return r
}

func writeErrors(t testing.TB, m map[string][3]float64) string {
	t.Helper()
	doc := map[string]map[string]float64{}
	for k, v := range m {
		doc[k] = map[string]float64{"x": v[0], "i": v[1], "t": v[2]}
	}
	b, _ := json.Marshal(doc)
	p := filepath.Join(t.TempDir(), "errors.json")
	if err := os.WriteFile(p, b, 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}

func bandOut(t *testing.T, o frontOptions) bandReport {
	t.Helper()
	o.Band = true
	var buf bytes.Buffer
	if err := runFront(&buf, o); err != nil {
		t.Fatalf("front --band: %v", err)
	}
	var rep bandReport
	if err := json.Unmarshal(buf.Bytes(), &rep); err != nil || rep.Kind != "BandReport" {
		t.Fatalf("not a BandReport: %v\n%s", err, buf.String())
	}
	return rep
}

func byName(rep frontReport) map[string]frontPoint {
	m := map[string]frontPoint{}
	for _, p := range rep.Points {
		m[p.Name] = p
	}
	return m
}

// A Result of blis estimate is refused by a stage fitted to blis run unless the caller states the estimate's error; with it, the point is
// read as an estimate, and each pair it enters must clear the bound plus that error. A pair certified with the point simulated is open
// when the point is estimated with a large error.
func TestFrontCertifiesMixedInputsAndWidensByTheEstimatesError(t *testing.T) {
	base, _ := aRealResult(t, "4")
	dir := t.TempDir()
	// far leads near by a factor of ten on every objective (a bound of 0.5 is cleared by log 10 = 2.3 less the tolerance).
	far := writeFrontResult(t, dir, variant(t, base, "far", 1000, 2, 40))
	near := writeFrontResult(t, dir, variant(t, base, "near", 100, 20, 400))
	art := certifiedArtifact(t, 0.5)
	estDir := t.TempDir()
	nearEst := writeFrontResult(t, estDir, estimated(t, base, "near", "closed-loop", 100, 20, 400))
	opts := func(files []string, errs string) frontOptions {
		return frontOptions{Artifact: art, Epsilon: decision.DefaultEpsilon, AllPairs: true, Files: files, Context: llamaSizes(t), EstimateError: errs}
	}

	// both simulated
	rep := frontOut(t, opts([]string{far, near}, ""))
	got := byName(rep)
	if g, n := got["far"].Fronts["XIT"], got["near"].Fronts["XIT"]; g.Status != "certified_on" || n.Status != "certified_off" {
		t.Fatalf("both simulated: far %s, near %s", g.Status, n.Status)
	}
	if n := got["near"].Fronts["XIT"]; len(n.DecidingPairs) != 1 || n.DecidingPairs[0].With != "far" || n.DecidingPairs[0].Relation != "dominates" ||
		n.CertifiedMargin == nil || !(*n.CertifiedMargin > 0) {
		t.Fatalf("near's deciding pairs %+v margin %v", n.DecidingPairs, n.CertifiedMargin)
	}
	// without the error file the estimate's Result is refused, as before
	var buf bytes.Buffer
	if err := runFront(&buf, opts([]string{far, nearEst}, "")); err == nil || !strings.Contains(err.Error(), "blis estimate") {
		t.Fatalf("an estimate Result without --estimate-error: %v", err)
	}
	// small error: still certified; large error: open
	small := frontOut(t, opts([]string{far, nearEst}, writeErrors(t, map[string][3]float64{"closed-loop": {0.1, 0.1, 0.1}})))
	sp := byName(small)
	if sp["near"].Evaluator != decision.EvaluatorEstimate || sp["far"].Evaluator != decision.EvaluatorRun || sp["near"].EstimateError == nil || sp["far"].EstimateError != nil {
		t.Fatalf("evaluators %q %q, errors %+v %+v", sp["near"].Evaluator, sp["far"].Evaluator, sp["near"].EstimateError, sp["far"].EstimateError)
	}
	if sp["near"].Fronts["XIT"].Status != "certified_off" {
		t.Fatalf("a small error: near is %s", sp["near"].Fronts["XIT"].Status)
	}
	large := frontOut(t, opts([]string{far, nearEst}, writeErrors(t, map[string][3]float64{"near": {3, 3, 3}})))
	lp := byName(large)
	for _, n := range []string{"far", "near"} {
		if s := lp[n].Fronts["XIT"].Status; s != "open" {
			t.Fatalf("a large error: %s is %s", n, s)
		}
	}
	for _, p := range large.Pairs {
		if p.Front == "XIT" && p.Certified {
			t.Fatalf("a pair with an estimate of large error is certified: %+v", p)
		}
	}
	if c := large.Certification.Fronts["XIT"]; c.PointsOpen != 2 || c.PointsOn != 0 || c.PointsOff != 0 || large.Certification.MinPairs != 30 || c.Bound == nil || *c.Bound != 0.5 {
		t.Fatalf("certification block %+v min_pairs %d", c, large.Certification.MinPairs)
	}
	// an error given for neither the name, the regime nor "*" is refused, naming the point
	if err := runFront(&buf, opts([]string{far, nearEst}, writeErrors(t, map[string][3]float64{"other": {0, 0, 0}}))); err == nil || !strings.Contains(err.Error(), "near") {
		t.Fatalf("a missing error: %v", err)
	}
}

// With no estimate Result and no error file the report carries a status for every point and the same pair certification as before.
func TestFrontStatusesWithoutAnEstimateLeavePairCertificationUnchanged(t *testing.T) {
	base, _ := aRealResult(t, "4")
	dir := t.TempDir()
	files := []string{
		writeFrontResult(t, dir, variant(t, base, "far", 1000, 2, 40)),
		writeFrontResult(t, dir, variant(t, base, "near", 100, 20, 400)),
		writeFrontResult(t, dir, variant(t, base, "also-near", 101, 19.9, 401)),
	}
	rep := frontOut(t, frontOptions{Artifact: certifiedArtifact(t, 0.5), Epsilon: decision.DefaultEpsilon, AllPairs: true, Files: files, Context: llamaSizes(t)})
	got := byName(rep)
	if got["far"].Fronts["XIT"].Status != "certified_on" {
		t.Fatalf("far is %s", got["far"].Fronts["XIT"].Status)
	}
	// near and also-near are a hair apart: neither can be certified against the other, but both are certified off by far
	for _, n := range []string{"near", "also-near"} {
		if s := got[n].Fronts["XIT"].Status; s != "certified_off" {
			t.Fatalf("%s is %s", n, s)
		}
	}
	for _, p := range rep.Pairs {
		if p.Front == "XIT" && p.A == "also-near" && p.B == "near" && p.Certified {
			t.Fatal("a pair a hair apart is certified")
		}
	}
}

// The band is written from estimate Results and the error alone (no artifact): each point has its entry width, the widths are nested with the
// band of width 1, and the run order is by increasing width. Given run Results of the band, the front is read from the merged values.
func TestBandOrdersTheBandInsideOutAndReadsTheMergedFront(t *testing.T) {
	base, _ := aRealResult(t, "4")
	dir := t.TempDir()
	// a is best; b is 0.2 behind a on every objective (log); c is far behind; d is slightly behind on one objective only.
	mk := func(name string, lx, li, lt float64) string {
		return writeFrontResult(t, dir, estimated(t, base, name, "closed-loop", math.Exp(lx), 1000/math.Exp(li), math.Exp(lt)))
	}
	files := []string{mk("a", 3, 3, 1), mk("b", 2.8, 2.8, 1.2), mk("c", 0, 0, 5), mk("d", 3.1, 2, 1.2)}
	errs := writeErrors(t, map[string][3]float64{"*": {0.1, 0.1, 0.1}})
	rep := bandOut(t, frontOptions{Epsilon: decision.DefaultEpsilon, Files: files, EstimateError: errs})
	if rep.Front != nil {
		t.Fatal("a front without run Results")
	}
	m := map[string]bandPoint{}
	for _, p := range rep.Points {
		m[p.Name] = p
	}
	if m["a"].EntryWidth == nil || *m["a"].EntryWidth != 0 || !m["a"].OnEstimateFront || *m["d"].EntryWidth != 0 {
		t.Fatalf("the estimate's front enters at 0: %+v %+v", m["a"], m["d"])
	}
	// b trails a by 0.2 on every objective: it enters when 2*lambda*0.1 >= 0.3 - log(1.05), so lambda = (0.2 - 0.0488)/0.2
	want := (0.2 - math.Log(1.05)) / 0.2
	if b := m["b"]; b.EntryWidth == nil || math.Abs(*b.EntryWidth-want) > 1e-9 || !b.InBand || b.OnEstimateFront {
		t.Fatalf("b enters at %v, want %v: %+v", b.EntryWidth, want, b)
	}
	if c := m["c"]; c.InBand || c.EntryWidth == nil || !(*c.EntryWidth > 1) {
		t.Fatalf("c is far behind and outside the band: %+v", c)
	}
	if strings.Join(rep.RunOrder, ",") != "a,d,b" || strings.Join(rep.Pending, ",") != "a,d,b" {
		t.Fatalf("run order %v pending %v", rep.RunOrder, rep.Pending)
	}

	// run Results for a and b: the front is read from the merged values, c and d keep the estimate's
	runs := []string{
		writeFrontResult(t, t.TempDir(), variant(t, base, "a", math.Exp(3), 1000/math.Exp(3), math.Exp(1))),
		writeFrontResult(t, t.TempDir(), variant(t, base, "b", math.Exp(2.7), 1000/math.Exp(2.7), math.Exp(1.3))),
	}
	merged := bandOut(t, frontOptions{Artifact: certifiedArtifact(t, 0.2), Epsilon: decision.DefaultEpsilon, Files: files, Runs: runs, EstimateError: errs, Context: llamaSizes(t)})
	if strings.Join(merged.Pending, ",") != "d" {
		t.Fatalf("pending %v", merged.Pending)
	}
	if merged.Front == nil || len(merged.Front.Points) != 4 {
		t.Fatalf("merged front %+v", merged.Front)
	}
	fp := byName(*merged.Front)
	if fp["a"].Evaluator != "run" || fp["c"].Evaluator != "estimate" || fp["a"].EstimateError != nil || fp["c"].EstimateError == nil {
		t.Fatalf("merged evaluators %+v %+v", fp["a"], fp["c"])
	}
	// a run Result for a point that is not in the case is refused
	stray := writeFrontResult(t, t.TempDir(), variant(t, base, "zz", 1, 1, 1))
	var buf bytes.Buffer
	if err := runFront(&buf, frontOptions{Band: true, Epsilon: decision.DefaultEpsilon, Files: files, Runs: []string{stray}, EstimateError: errs}); err == nil {
		t.Fatal("a run Result of a point outside the case is accepted")
	}
}

// Whenever every estimate lies within its stated error of the run value, the band contains the exact front (the band theorem, through the command).
func TestBandContainsTheRunFrontWhenEveryEstimateIsWithinItsError(t *testing.T) {
	base, _ := aRealResult(t, "4")
	rapid.Check(t, func(rt *rapid.T) {
		dir, err := os.MkdirTemp("", "band")
		if err != nil {
			rt.Fatal(err)
		}
		defer func() { _ = os.RemoveAll(dir) }()
		n := rapid.IntRange(1, 7).Draw(rt, "n")
		eps := [3]float64{rapid.Float64Range(0, 0.4).Draw(rt, "ex"), rapid.Float64Range(0, 0.4).Draw(rt, "ei"), rapid.Float64Range(0, 0.4).Draw(rt, "et")}
		tau := math.Log(1 + decision.DefaultEpsilon)
		exact := make([][3]float64, n) // log x, log interactivity, log ttft
		var files []string
		for i := 0; i < n; i++ {
			for k := range exact[i] {
				exact[i][k] = rapid.Float64Range(-1, 1).Draw(rt, "y")
			}
			var est [3]float64
			for k := range est {
				est[k] = exact[i][k] + eps[k]*rapid.SampledFrom([]float64{-1, 1, 0.3}).Draw(rt, "d")
			}
			files = append(files, writeFrontResult(t, dir, estimated(t, base, "p"+string(rune('a'+i)), "closed-loop", math.Exp(est[0]), 1000/math.Exp(est[1]), math.Exp(est[2]))))
		}
		rep := bandOut(t, frontOptions{Epsilon: decision.DefaultEpsilon, Files: files, EstimateError: writeErrors(t, map[string][3]float64{"*": eps})})
		in := map[string]bool{}
		for _, p := range rep.Points {
			in[p.Name] = p.InBand
		}
		for x := 0; x < n; x++ {
			dominated := false
			for q := 0; q < n && !dominated; q++ {
				dominated = q != x && exact[q][0]-exact[x][0] > tau && exact[q][1]-exact[x][1] > tau && exact[x][2]-exact[q][2] > tau
			}
			if !dominated && !in["p"+string(rune('a'+x))] {
				rt.Fatalf("exact front point %d is outside the band", x)
			}
		}
	})
}
