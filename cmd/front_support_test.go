package cmd

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"strconv"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/result"
	"github.com/inference-sim/inference-sim/substrate/decision"
)

// supportArtifact is the fixture artifact's files with a training support: the named dimensions are the ones that varied in training,
// each over the range min to max. A nil support is the fixture as it is.
func supportArtifact(t *testing.T, varied map[string][2]float64) string {
	t.Helper()
	dir := t.TempDir()
	files, _ := filepath.Glob(frontArtifactFixture + "/*.json")
	for _, f := range files {
		b, err := os.ReadFile(f)
		if err != nil {
			t.Fatal(err)
		}
		if filepath.Base(f) == "artifact.json" && varied != nil {
			var m map[string]any
			if err := json.Unmarshal(b, &m); err != nil {
				t.Fatal(err)
			}
			dims := map[string]any{}
			for k, r := range varied {
				dims[k] = map[string]any{"min": r[0], "max": r[1]}
			}
			m["training_support"] = map[string]any{"dimensions": dims}
			b, _ = json.Marshal(m)
		}
		if err := os.WriteFile(filepath.Join(dir, filepath.Base(f)), b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return dir
}

// routed is a copy of base that runs behind the router configured with flag, with the objectives given.
func routed(t *testing.T, base *result.Result, name, flag string, x, itl, ttft float64) *result.Result {
	t.Helper()
	r := variant(t, base, name, x, itl, ttft)
	r.Input.Deployment.Router = &deployment.Router{EPPFlags: []string{"--" + flag}}
	return r
}

// withInstances is a copy of base that runs n instances of its pool.
func withInstances(t *testing.T, base *result.Result, name string, n int, x, itl, ttft float64) *result.Result {
	t.Helper()
	r := variant(t, base, name, x, itl, ttft)
	r.Input.Options = append(r.Input.Options, result.Option{Name: "num-instances", Value: strconv.Itoa(n), Source: "command_line"})
	return r
}

func frontBytes(t *testing.T, o frontOptions) []byte {
	t.Helper()
	var buf bytes.Buffer
	if err := runFront(&buf, o); err != nil {
		t.Fatalf("front refused a case it must report: %v", err)
	}
	return buf.Bytes()
}

// simVerdict is the simulator's own verdict on points a and b on a front, computed here from the figures the Results state: x throughput
// per GPU, tpot and ttft in ms. A point dominates when it is better on every objective of the front by more than a factor 1.05.
func simVerdict(front string, a, b [3]float64) string {
	e := math.Log(1 + decision.DefaultEpsilon)
	d := [3]float64{math.Log(a[0] / b[0]), math.Log(b[1] / a[1]), math.Log(b[2] / a[2])}
	use := map[string][3]bool{"XI": {true, true, false}, "XT": {true, false, true}, "IT": {false, true, true}, "XIT": {true, true, true}}[front]
	dom := func(sign float64) bool {
		for k := range d {
			if use[k] && !(sign*d[k] > e) {
				return false
			}
		}
		return true
	}
	switch {
	case dom(1):
		return verdictADominates
	case dom(-1):
		return verdictBDominates
	}
	return verdictNeither
}

// A case that varies only the router configuration, which training did not vary and the simulator models with upstream code, is reported
// in class (b) and is not marked extrapolated. Each pair of its points carries the stage's verdict and the simulator's own on each front,
// the simulator's computed from the predicted values and the artifact's epsilon, and a pair on which they differ is marked. The command
// gives the report whether or not a pair was asked for, and does not refuse.
func TestFrontReportsARouterOnlyCaseInClassBWithBothVerdictsPerPair(t *testing.T) {
	base, _ := aRealResult(t, "4")
	dir := t.TempDir()
	figs := map[string][3]float64{"r0": {100, 10, 100}, "r1": {112, 10.5, 95}, "r2": {90, 12, 110}, "r3": {300, 30, 40}}
	var files []string
	for _, n := range []string{"r0", "r1", "r2", "r3"} {
		f := figs[n]
		files = append(files, writeFrontResult(t, dir, routed(t, base, n, "router-"+n, f[0], f[1], f[2])))
	}
	art := supportArtifact(t, map[string][2]float64{"tp": {1, 8}})
	rep := frontOut(t, frontOptions{Artifact: art, Epsilon: decision.DefaultEpsilon, Files: files, Context: llamaSizes(t), AllPairs: true})

	if len(rep.Dimensions) != 1 || rep.Dimensions[0].Name != "router" || rep.Dimensions[0].Class != "b" {
		t.Fatalf("a case that varies only the router is reported in class (b): %+v", rep.Dimensions)
	}
	if want := "not varied in training; carried by the simulator's upstream router model"; rep.Dimensions[0].Note != want {
		t.Errorf("note %q, want %q", rep.Dimensions[0].Note, want)
	}
	if rep.Extrapolated || rep.Dimensions[0].Extrapolated {
		t.Errorf("a router case is not extrapolated")
	}
	for _, p := range rep.Pairs {
		if p.Extrapolated {
			t.Errorf("pair %+v is marked extrapolated", p)
		}
	}
	probs := map[string]frontPairProb{}
	for _, p := range rep.Pairs {
		probs[p.Front+p.A+p.B] = p
	}
	if len(rep.ClassBPairs) != 6*len(decision.Fronts) {
		t.Fatalf("%d pair verdicts, want one per pair per front (%d)", len(rep.ClassBPairs), 6*len(decision.Fronts))
	}
	disagreements := 0
	for _, v := range rep.ClassBPairs {
		if want := simVerdict(v.Front, figs[v.A], figs[v.B]); v.Simulator != want {
			t.Errorf("%s %s:%s simulator verdict %q, from the predicted values %q", v.Front, v.A, v.B, v.Simulator, want)
		}
		p := probs[v.Front+v.A+v.B]
		if p.StageADominatesB == nil || p.StageBDominatesA == nil {
			t.Fatalf("%+v: the stage's probabilities are reported beside the simulator's", p)
		}
		if want := stageVerdict(*p.StageADominatesB, *p.StageBDominatesA); v.Stage != want {
			t.Errorf("%s %s:%s stage verdict %q, from its probabilities %q", v.Front, v.A, v.B, v.Stage, want)
		}
		if v.Disagree != (v.Stage != v.Simulator) {
			t.Errorf("%+v: disagreement marked %v", v, v.Disagree)
		}
		if v.Disagree {
			disagreements++
		}
		if len(v.Dimensions) != 1 || v.Dimensions[0] != "router" {
			t.Errorf("%+v: the pair differs only in the router", v)
		}
	}
	if disagreements == 0 || disagreements == len(rep.ClassBPairs) {
		t.Errorf("the case has pairs on which the stage and the simulator agree and pairs on which they differ; %d of %d disagree", disagreements, len(rep.ClassBPairs))
	}
}

// A case that varies only an instance count that training did not vary is marked extrapolated, reports no class (b) pair, and is not
// refused. When training did vary the instance count, the same case carries no flag.
func TestFrontMarksAnUntrainedInstanceCountExtrapolated(t *testing.T) {
	base, _ := aRealResult(t, "4")
	dir := t.TempDir()
	var files []string
	for i, n := range []int{1, 2, 4} {
		files = append(files, writeFrontResult(t, dir, withInstances(t, base, "n"+strconv.Itoa(n), n, 100*float64(i+1), 10, 100/float64(i+1))))
	}
	o := frontOptions{Artifact: supportArtifact(t, map[string][2]float64{"tp": {1, 8}}), Epsilon: decision.DefaultEpsilon, Files: files, Context: llamaSizes(t), AllPairs: true}
	rep := frontOut(t, o)
	if !rep.Extrapolated || len(rep.Dimensions) != 1 || rep.Dimensions[0].Name != "instances" || rep.Dimensions[0].Class != "c" || !rep.Dimensions[0].Extrapolated {
		t.Fatalf("an untrained instance count is class (c) and extrapolated: %+v extrapolated=%v", rep.Dimensions, rep.Extrapolated)
	}
	if len(rep.Pairs) == 0 {
		t.Fatal("no pairs")
	}
	for _, p := range rep.Pairs {
		if !p.Extrapolated {
			t.Errorf("pair %+v is not marked extrapolated", p)
		}
	}
	if len(rep.ClassBPairs) != 0 {
		t.Errorf("an instance count is not class (b): %d pair verdicts", len(rep.ClassBPairs))
	}
	if len(rep.Points) != 3 {
		t.Errorf("the points are still reported: %d", len(rep.Points))
	}

	o.Artifact = supportArtifact(t, map[string][2]float64{"instances": {1, 4}})
	trained := frontOut(t, o)
	if trained.Extrapolated || len(trained.Dimensions) != 0 {
		t.Errorf("an instance count training varied carries no flag: %+v", trained.Dimensions)
	}
}

// Only a pair that differs along class (b) dimensions alone carries the two verdicts: a pair that also differs in a class (c) dimension
// does not, and is marked extrapolated.
func TestFrontGivesVerdictsOnlyForPairsThatDifferOnlyInClassB(t *testing.T) {
	base, _ := aRealResult(t, "4")
	dir := t.TempDir()
	a := routed(t, base, "a", "one", 100, 10, 100)
	b := routed(t, base, "b", "two", 150, 8, 80)
	c := routed(t, base, "c", "one", 220, 6, 50)
	c.Input.Options = append(c.Input.Options, result.Option{Name: "num-instances", Value: "2", Source: "command_line"})
	var files []string
	for _, r := range []*result.Result{a, b, c} {
		files = append(files, writeFrontResult(t, dir, r))
	}
	rep := frontOut(t, frontOptions{Artifact: supportArtifact(t, map[string][2]float64{"tp": {1, 8}}), Epsilon: decision.DefaultEpsilon, Files: files, Context: llamaSizes(t), AllPairs: true})
	for _, v := range rep.ClassBPairs {
		if v.A != "a" || v.B != "b" {
			t.Errorf("pair %s:%s differs in an instance count and has no class (b) verdicts", v.A, v.B)
		}
	}
	if len(rep.ClassBPairs) != len(decision.Fronts) {
		t.Errorf("%d verdicts, want one per front for the pair a:b", len(rep.ClassBPairs))
	}
	for _, p := range rep.Pairs {
		if want := p.A == "c" || p.B == "c"; p.Extrapolated != want {
			t.Errorf("pair %s:%s extrapolated=%v, want %v", p.A, p.B, p.Extrapolated, want)
		}
	}
	if !rep.Extrapolated {
		t.Errorf("the case is extrapolated along the instance count")
	}
}

// A case whose every difference training varied is reported exactly as it was before the classes existed, byte for byte, with an artifact
// that records its support or one that does not.
func TestFrontIsByteIdenticalForACaseTrainingCovers(t *testing.T) {
	base, _ := aRealResult(t, "4")
	dir := t.TempDir()
	files := aCase(t, base, dir, 1, 1, 1)
	with := supportArtifact(t, map[string][2]float64{"tp": {1, 8}, "concurrency": {1, 64}, "instances": {1, 8}, "router": {0, 1}})
	without := supportArtifact(t, nil)
	run := func(art string) []byte {
		b := frontBytes(t, frontOptions{Artifact: art, Epsilon: decision.DefaultEpsilon, Files: files, Context: llamaSizes(t), AllPairs: true})
		return bytes.ReplaceAll(b, []byte(filepath.Clean(art)), []byte("ARTIFACT"))
	}
	a, b := run(with), run(without)
	if !bytes.Equal(a, b) {
		t.Errorf("the report of a trained case changed with the recorded support")
	}
	for _, key := range []string{`"dimensions"`, `"class_b_pairs"`, `"extrapolated"`} {
		if bytes.Contains(a, []byte(key)) {
			t.Errorf("a case training covers carries %s", key)
		}
	}
	// the same holds for a case that differs in a trained dimension, with the support recorded
	routedFiles := []string{
		writeFrontResult(t, dir, routed(t, base, "ra", "one", 100, 10, 100)),
		writeFrontResult(t, dir, routed(t, base, "rb", "two", 150, 8, 80)),
	}
	trainedRouter := supportArtifact(t, map[string][2]float64{"router": {0, 1}})
	b2 := frontBytes(t, frontOptions{Artifact: trainedRouter, Epsilon: decision.DefaultEpsilon, Files: routedFiles, Context: llamaSizes(t)})
	if bytes.Contains(b2, []byte(`"class_b_pairs"`)) || bytes.Contains(b2, []byte(`"dimensions"`)) {
		t.Errorf("a router that training varied carries no flag")
	}
}

func TestAnArtifactWithAnUnknownTrainingSupportDimensionIsRefused(t *testing.T) {
	dir := supportArtifact(t, map[string][2]float64{"flux_capacitor": {0, 1}})
	if _, _, err := decision.LoadStage(dir, decision.DefaultEpsilon); err == nil {
		t.Fatal("an artifact that names a dimension blis front does not compare was loaded")
	}
}

// The artifact shipped with this build records its training support, and a case that varies only the router, which no training row varied,
// is class (b) under it.
func TestTheShippedArtifactClassifiesARouterOnlyCase(t *testing.T) {
	_, art, err := decision.LoadShipped(decision.DefaultEpsilon)
	if err != nil {
		t.Fatal(err)
	}
	if art.TrainingSupport == nil || !art.TrainingSupport.Varied("tp") {
		t.Fatalf("the shipped artifact records no training support, or not that tp varied: %+v", art.TrainingSupport)
	}
	for _, d := range []string{"router", "scheduler", "instances"} {
		if art.TrainingSupport.Varied(d) {
			t.Errorf("%s is no column of the training table and cannot have varied", d)
		}
	}
	base, _ := aRealResult(t, "4")
	dir := t.TempDir()
	files := []string{
		writeFrontResult(t, dir, routed(t, base, "x", "one", 100, 10, 100)),
		writeFrontResult(t, dir, routed(t, base, "y", "two", 150, 8, 80)),
	}
	rep := frontOut(t, frontOptions{Epsilon: decision.DefaultEpsilon, Files: files, Context: llamaSizes(t)})
	if len(rep.Dimensions) != 1 || rep.Dimensions[0].Class != "b" || rep.Extrapolated || len(rep.ClassBPairs) != len(decision.Fronts) {
		t.Errorf("shipped artifact: %+v extrapolated=%v class (b) pairs %d", rep.Dimensions, rep.Extrapolated, len(rep.ClassBPairs))
	}
}

// withRouterFile is a copy of base routed by the configuration file at path with the given content, which the Result holds whole.
func withRouterFile(t *testing.T, base *result.Result, name, path, content string, x, itl, ttft float64) *result.Result {
	t.Helper()
	r := variant(t, base, name, x, itl, ttft)
	r.Input.Deployment.Router = &deployment.Router{EndpointPickerConfig: path}
	sum := sha256.Sum256([]byte(content))
	r.Input.Files = []result.File{{Path: path, SHA256: hex.EncodeToString(sum[:]), Content: content}}
	return r
}

// A router setting is its configuration's content and effective flags, never the path the file lay at: the same content under two paths is
// one setting, so a pair that differs only in the path is no class (b) difference; different content is.
func TestFrontCountsARouterByItsContentNotItsPath(t *testing.T) {
	base, _ := aRealResult(t, "4")
	dir := t.TempDir()
	same, other := "plugins:\n- type: queue-scorer\n", "plugins:\n- type: random-picker\n"
	files := []string{
		writeFrontResult(t, dir, withRouterFile(t, base, "a", "/runs/one/epp.yaml", same, 100, 10, 100)),
		writeFrontResult(t, dir, withRouterFile(t, base, "b", "/runs/two/epp-copy.yaml", same, 150, 8, 80)),
		writeFrontResult(t, dir, withRouterFile(t, base, "c", "/runs/three/epp.yaml", other, 220, 6, 50)),
	}
	rep := frontOut(t, frontOptions{Artifact: supportArtifact(t, map[string][2]float64{"tp": {1, 8}}), Epsilon: decision.DefaultEpsilon, Files: files, Context: llamaSizes(t)})
	seen := map[string]bool{}
	for _, v := range rep.ClassBPairs {
		seen[v.A+":"+v.B] = true
	}
	if seen["a:b"] {
		t.Errorf("a and b hold the same router configuration under different paths and are reported as differing in the router")
	}
	if !seen["a:c"] || !seen["b:c"] {
		t.Errorf("a configuration with other content is a router difference: %v", seen)
	}
	// the same content and path-only differences everywhere: no dimension differs at all
	only := frontOut(t, frontOptions{Artifact: supportArtifact(t, map[string][2]float64{"tp": {1, 8}}), Epsilon: decision.DefaultEpsilon, Files: files[:2], Context: llamaSizes(t)})
	if len(only.Dimensions) != 0 || len(only.ClassBPairs) != 0 {
		t.Errorf("two paths to one configuration are a difference: %+v", only.Dimensions)
	}
}

// The flag that names the configuration file is not an effective flag: its value is a path.
func TestFrontIgnoresTheConfigFileFlagsPath(t *testing.T) {
	base, _ := aRealResult(t, "4")
	mk := func(name, path string) *result.Result {
		r := withRouterFile(t, base, name, path, "plugins: []\n", 100, 10, 100)
		r.Input.Deployment.Router = &deployment.Router{EPPFlags: []string{"--config-file=" + path, "--pool-name=p"}}
		return r
	}
	a, b := mk("a", "/x/epp.yaml"), mk("b", "/y/epp.yaml")
	if routerValue(&a.Input) != routerValue(&b.Input) {
		t.Errorf("%q differs from %q", routerValue(&a.Input), routerValue(&b.Input))
	}
	b.Input.Deployment.Router.EPPFlags[1] = "--pool-name=q"
	if routerValue(&a.Input) == routerValue(&b.Input) {
		t.Errorf("a different effective flag is not a difference")
	}
}

// ruleROptions are the options of one case under an artifact that records tp as trained; base holds the stage's own report of the same files,
// from an artifact that records no support and so classifies nothing.
func ruleRReports(t *testing.T, files []string) (withSupport, stageOnly frontReport) {
	t.Helper()
	o := frontOptions{Artifact: supportArtifact(t, map[string][2]float64{"tp": {1, 8}, "concurrency": {1, 64}}), Epsilon: decision.DefaultEpsilon, Files: files, Context: llamaSizes(t), AllPairs: true}
	withSupport = frontOut(t, o)
	o.Artifact = supportArtifact(t, nil)
	return withSupport, frontOut(t, o)
}

// Rule R (design 15.1): a case whose points differ only in class (b) dimensions takes the simulator's own front and order, and carries the
// stage's beside them.
func TestFrontTakesTheSimulatorsFrontForARouterOnlyCase(t *testing.T) {
	base, _ := aRealResult(t, "4")
	dir := t.TempDir()
	names := []string{"r0", "r1", "r2", "r3"}
	figs := map[string][3]float64{"r0": {100, 10, 100}, "r1": {112, 10.5, 95}, "r2": {90, 12, 110}, "r3": {300, 30, 40}}
	var files []string
	for _, n := range names {
		f := figs[n]
		files = append(files, writeFrontResult(t, dir, routed(t, base, n, "router-"+n, f[0], f[1], f[2])))
	}
	rep, stageOnly := ruleRReports(t, files)
	if rep.FrontBasis != "simulator" || stageOnly.FrontBasis != "" {
		t.Fatalf("front basis %q (artifact without support %q)", rep.FrontBasis, stageOnly.FrontBasis)
	}
	for _, p := range rep.Pairs {
		want := map[string][2]float64{verdictADominates: {1, 0}, verdictBDominates: {0, 1}, verdictNeither: {0.5, 0.5}}[simVerdict(p.Front, figs[p.A], figs[p.B])]
		if p.ADominatesB != want[0] || p.BDominatesA != want[1] {
			t.Errorf("%s %s:%s probabilities %v %v, the simulator's own verdict gives %v", p.Front, p.A, p.B, p.ADominatesB, p.BDominatesA, want)
		}
	}
	stagePairs := map[string]frontPairProb{}
	for _, p := range stageOnly.Pairs {
		stagePairs[p.Front+p.A+p.B] = p
	}
	for _, p := range rep.Pairs {
		q := stagePairs[p.Front+p.A+p.B]
		if p.StageADominatesB == nil || *p.StageADominatesB != q.ADominatesB || *p.StageBDominatesA != q.BDominatesA {
			t.Errorf("%s %s:%s: the stage's probabilities beside the simulator's are not the stage's own", p.Front, p.A, p.B)
		}
	}
	// the simulator's front: the points that no other point dominates on the front, computed here from the figures
	differs := false
	for i, pt := range rep.Points {
		for f, m := range pt.Fronts {
			on := true
			for _, other := range names {
				if other != pt.Name && simVerdict(f, figs[other], figs[pt.Name]) == verdictADominates {
					on = false
				}
			}
			if m.OnFront != on {
				t.Errorf("%s on %s: on_front %v, the simulator's own front says %v", pt.Name, f, m.OnFront, on)
			}
			if sm := pt.StageFronts[f]; !reflect.DeepEqual(sm, stageOnly.Points[i].Fronts[f]) {
				t.Errorf("%s on %s: stage membership %+v is not the stage's own %+v", pt.Name, f, sm, stageOnly.Points[i].Fronts[f])
			}
			differs = differs || m.OnFront != stageOnly.Points[i].Fronts[f].OnFront
		}
	}
	if !differs {
		t.Errorf("the case does not separate the simulator's front from the stage's, so it shows nothing")
	}
	// load may differ too: the rule still applies
	var loaded []string
	for i, n := range names {
		r := routed(t, base, n, "router-"+n, figs[n][0], figs[n][1], figs[n][2])
		r.Frame.Generator.Load.Concurrency = 4 << (i % 2)
		loaded = append(loaded, writeFrontResult(t, t.TempDir(), r))
	}
	if r, _ := ruleRReports(t, loaded); r.FrontBasis != "simulator" {
		t.Errorf("points that differ in load and in the router are not a case the rule applies to: %q", r.FrontBasis)
	}
}

// Any other case keeps the stage: a router setting with a trained dimension (tp), or an instance count training did not vary.
func TestFrontKeepsTheStageWhenAnotherDimensionDiffers(t *testing.T) {
	base, _ := aRealResult(t, "4")
	figs := [][3]float64{{100, 10, 100}, {112, 10.5, 95}, {90, 12, 110}, {300, 30, 40}}
	cases := map[string]func(i int, r *result.Result){
		"router and tp": func(i int, r *result.Result) {
			r.Input.Deployment.Router = &deployment.Router{EPPFlags: []string{"--r" + strconv.Itoa(i)}}
			r.Input.Deployment.Pools[0].Parallel.TP = 1 << (i % 3)
		},
		"router and instances": func(i int, r *result.Result) {
			r.Input.Deployment.Router = &deployment.Router{EPPFlags: []string{"--r" + strconv.Itoa(i)}}
			r.Input.Options = append(r.Input.Options, result.Option{Name: "num-instances", Value: strconv.Itoa(1 + i%2), Source: "command_line"})
		},
		"instances": func(i int, r *result.Result) {
			r.Input.Options = append(r.Input.Options, result.Option{Name: "num-instances", Value: strconv.Itoa(1 + i), Source: "command_line"})
		},
	}
	for name, mutate := range cases {
		dir := t.TempDir()
		var files []string
		for i, f := range figs {
			r := variant(t, base, "p"+strconv.Itoa(i), f[0], f[1], f[2])
			mutate(i, r)
			files = append(files, writeFrontResult(t, dir, r))
		}
		rep, stageOnly := ruleRReports(t, files)
		if rep.FrontBasis != "" {
			t.Errorf("%s: the case takes the simulator's front", name)
		}
		for i := range rep.Points {
			if !reflect.DeepEqual(rep.Points[i].Fronts, stageOnly.Points[i].Fronts) || rep.Points[i].StageFronts != nil {
				t.Errorf("%s: point %s's fronts are not the stage's", name, rep.Points[i].Name)
			}
		}
		for i, p := range rep.Pairs {
			if p.ADominatesB != stageOnly.Pairs[i].ADominatesB || p.StageADominatesB != nil {
				t.Errorf("%s: pair %s:%s is not the stage's", name, p.A, p.B)
			}
		}
		if strings.Contains(name, "instances") && !rep.Extrapolated {
			t.Errorf("%s: an untrained instance count is marked extrapolated", name)
		}
	}
}
