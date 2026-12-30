package ledger

import (
	"crypto/sha256"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"testing"
	"time"

	"gopkg.in/yaml.v3"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/stewardship"
	"github.com/inference-sim/inference-sim/substrate/validate/steward"
)

var gridFingerprint = stewardship.Fingerprint{Firmware: "1", Driver: "2", Clocks: "c", Power: "p", HostCPU: "h", HostMemory: "m", HarnessCommit: strings.Repeat("ab", 20)}

// gridCatalog writes a catalog root with a steward for example-npu, a space of 200
// deployments at three concurrencies, and the given files; it returns the root and the loaded stewardship.
func gridCatalog(t *testing.T, files map[string]any) (string, *steward.Stewards) {
	t.Helper()
	root := t.TempDir()
	put := func(rel string, v any) {
		p := filepath.Join(root, filepath.FromSlash(rel))
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		b, ok := v.([]byte)
		if !ok {
			var err error
			if b, err = yaml.Marshal(v); err != nil {
				t.Fatal(err)
			}
		}
		if err := os.WriteFile(p, b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	put("hardware/example-npu.yaml", []byte("{}\n"))
	put("models/m/model.yaml", []byte("{}\n"))
	put("workloads/chatbot.yaml", []byte("{}\n"))
	put(steward.RecordsDir+"/example.yaml", stewardship.Record{Kind: stewardship.RecordKind, Organization: "Example Accelerators",
		Team: "example-accelerators/stewards", Contact: "stewards@example.com", Chips: []string{"example-npu"}, RefreshWindowReleases: 1})
	put(steward.SpacesDir+"/example-npu-vllm-v1.yaml", gridSpace([]int{1, 8, 64}))
	for rel, v := range files {
		put(rel, v)
	}
	st, err := steward.Load(root)
	if err != nil {
		t.Fatal(err)
	}
	return root, st
}

// gridSpace is a space of 200 deployments, each at the given concurrencies.
func gridSpace(concurrencies []int) stewardship.Space {
	var layouts []stewardship.Layout
	for dp := 1; dp <= 100; dp++ {
		layouts = append(layouts, stewardship.Layout{TP: 1, PP: 1, DP: dp}, stewardship.Layout{TP: 2, PP: 1, DP: dp})
	}
	return stewardship.Space{Kind: stewardship.SpaceKind, Chip: "example-npu", Engine: "vllm", Version: 1, Repeats: 2,
		Sets:        []stewardship.Set{{Models: []string{"m"}, Layouts: layouts, Workloads: []string{"chatbot"}, Concurrencies: concurrencies}},
		Fingerprint: gridFingerprint, Approval: stewardship.Approval{By: "example-maintainer", Date: "2026-12-01"}}
}

func gridAssigner(t *testing.T, seedHex string) *Assigner {
	t.Helper()
	c := stewardedConfig("acme-a")
	a, err := NewAssigner(c, nil, testRoleKeys, strings.Repeat("5a", 32))
	if err != nil {
		t.Fatal(err)
	}
	if seedHex != "" {
		a.seed.key = []byte(seedHex)
		a.seedSHA256 = fmt.Sprintf("%x", sha256.Sum256(a.seed.key))
	}
	return a
}

func roleOf(t *testing.T, a *Assigner, c stewardship.Configuration) Role {
	t.Helper()
	msg, _ := Canonical(SpaceRoleKey("example-npu", "vllm", c))
	r, _ := allRoles.Role(a.seed.Draw(msg))
	return r
}

// D12, X6: a grid is a function of the partition secret, the space version and the draw's
// inputs; every drawn key draws the role the grid's type requires; it holds Points keys, none
// already drawn; another secret, or any other input, draws another grid.
func TestGridIsAFunctionOfTheSecretAndItsInputs(t *testing.T) {
	_, st := gridCatalog(t, nil)
	sp := st.InForce()[0]
	a := gridAssigner(t, "")
	at := time.Date(2027, 1, 4, 0, 0, 0, 0, time.UTC)
	for _, typ := range []stewardship.GridType{stewardship.GridRelease, stewardship.GridCandidate} {
		d := GridDraw{Type: typ, Space: sp, Index: 1, Judges: "v1.1.0", Commit: strings.Repeat("ab", 20), DrawnAt: at, Points: 10}
		if typ == stewardship.GridCandidate {
			d.Commit = ""
			d.Judges, d.Candidate = strings.Repeat("cd", 32), "example-candidate"
		}
		g, err := a.DrawGrid(d, nil)
		if err != nil {
			t.Fatal(err)
		}
		again, _ := a.DrawGrid(d, nil)
		if fmt.Sprint(again) != fmt.Sprint(g) {
			t.Fatal("the same draw gave two grids")
		}
		if len(g.Configurations) != 10 || !g.Validate().OK() {
			t.Fatalf("%s grid: %d configurations, %s", typ, len(g.Configurations), g.Validate())
		}
		deployments := map[string]bool{}
		for _, c := range g.Configurations {
			if r := roleOf(t, a, c); r != gridRole(typ) {
				t.Fatalf("%s grid drew %s, whose key draws %s", typ, c, r)
			}
			id, _ := ID(SpaceRoleKey("example-npu", "vllm", c))
			deployments[id] = true
		}
		if len(deployments) != 10 {
			t.Fatalf("%s grid: 10 configurations of %d deployments; each point is a deployment", typ, len(deployments))
		}
		used := map[string]bool{}
		for _, c := range g.Configurations[:5] {
			id, _ := ID(SpaceRoleKey("example-npu", "vllm", c))
			used[id] = true
		}
		next, err := a.DrawGrid(d, used)
		if err != nil {
			t.Fatal(err)
		}
		for _, c := range next.Configurations {
			if id, _ := ID(SpaceRoleKey("example-npu", "vllm", c)); used[id] {
				t.Fatalf("a draw picked %s, which an earlier grid drew", c)
			}
		}
		deploymentsOf := func(g *stewardship.Grid) string {
			var ids []string
			for _, c := range g.Configurations[:10] {
				id, _ := ID(SpaceRoleKey("example-npu", "vllm", c))
				ids = append(ids, id)
			}
			sort.Strings(ids)
			return fmt.Sprint(ids)
		}
		for name, edit := range map[string]func(*GridDraw){
			"index":  func(d *GridDraw) { d.Index = 2 },
			"judges": func(d *GridDraw) { d.Judges = strings.Repeat("ef", len(d.Judges)/2) },
			"space":  func(d *GridDraw) { v2 := *d.Space; v2.Version = 2; d.Space = &v2 },
		} {
			e := d
			edit(&e)
			other, _ := a.DrawGrid(e, nil)
			if deploymentsOf(other) == deploymentsOf(g) {
				t.Errorf("%s grid: a different %s drew the same deployments", typ, name)
			}
		}
		// A job dispatched again for the same grid, later, draws the same configurations.
		later := d
		later.DrawnAt = d.DrawnAt.Add(36 * time.Hour)
		if again, _ := a.DrawGrid(later, nil); fmt.Sprint(again.Configurations) != fmt.Sprint(g.Configurations) {
			t.Errorf("%s grid: a draw at another time drew other configurations", typ)
		}
		// The order among eligible keys is secret too, or the grid would show which keys
		// before its last were not eligible.
		mine, _ := a.seed.substream(d)
		theirs, _ := gridAssigner(t, "another secret").seed.substream(d)
		if mine.mac("k") == theirs.mac("k") {
			t.Errorf("%s grid: the draw's substream does not depend on the secret", typ)
		}
		if other, _ := gridAssigner(t, "another secret").DrawGrid(d, nil); fmt.Sprint(other.Configurations) == fmt.Sprint(g.Configurations) {
			t.Errorf("%s grid: another secret drew the same configurations", typ)
		}
	}
	if _, err := a.DrawGrid(GridDraw{Type: stewardship.GridRelease, Space: sp, Index: 1, Judges: "x", DrawnAt: at, Points: 200}, nil); err == nil || !strings.Contains(err.Error(), "a new space version grows it") {
		t.Errorf("a draw larger than the space's unused keys: %v", err)
	}
}

// D12: a committed grid is verified by drawing it again; one that was edited, truncated or not
// drawn by this secret is refused.
func TestVerifyGridRefusesAGridTheSecretDidNotDraw(t *testing.T) {
	_, st := gridCatalog(t, nil)
	a := gridAssigner(t, "")
	d := GridDraw{Type: stewardship.GridRelease, Space: st.InForce()[0], Index: 1, Judges: "v1.1.0", Commit: strings.Repeat("ab", 20),
		DrawnAt: time.Date(2027, 1, 4, 0, 0, 0, 0, time.UTC), Points: 10}
	g, err := a.DrawGrid(d, nil)
	if err != nil {
		t.Fatal(err)
	}
	// short is g without the configuration last in the secret's order: what a draw of 9 gives.
	d.Points = 9
	short, err := a.DrawGrid(d, nil)
	if err != nil {
		t.Fatal(err)
	}
	for name, edit := range map[string]func(*stewardship.Grid){
		"none":      func(*stewardship.Grid) {},
		"truncated": func(g *stewardship.Grid) { g.Configurations = g.Configurations[:9] },
		"cut short": func(g *stewardship.Grid) { g.Configurations = short.Configurations },
		"swapped":   func(g *stewardship.Grid) { g.Configurations[0].Layout.TP = 3 - g.Configurations[0].Layout.TP },
		"later": func(g *stewardship.Grid) {
			g.DrawnAt, g.DeadlineNotBefore = "2027-06-04T00:00:00Z", "2027-08-03T00:00:00Z"
		},
		"judges": func(g *stewardship.Grid) { g.Judges = strings.Repeat("cd", 20) },
	} {
		e := *g
		e.Configurations = append([]stewardship.Configuration(nil), g.Configurations...)
		edit(&e)
		if err := a.VerifyGrid(st, &e); (err == nil) != (name == "none") {
			t.Errorf("%s: %v", name, err)
		}
	}
	if err := gridAssigner(t, "another secret").VerifyGrid(st, g); err == nil {
		t.Error("a grid verified under another secret")
	}
}

// D12: a stewarded unit keeps the held or anchor role its key draws only as a valid measured
// attempt on a verified grid of the type that judges with that role. An invalid attempt, a
// failed one, and a unit at the same key on no grid take none.
func TestProspectiveUnitsKeepTheirRoleOnlyOnAGrid(t *testing.T) {
	_, st := gridCatalog(t, nil)
	a := gridAssigner(t, "")
	g, err := a.DrawGrid(GridDraw{Type: stewardship.GridCandidate, Space: st.InForce()[0], Index: 1, Judges: strings.Repeat("cd", 32),
		Candidate: "example-candidate", DrawnAt: time.Date(2027, 1, 4, 0, 0, 0, 0, time.UTC), Points: 10}, nil)
	if err != nil {
		t.Fatal(err)
	}
	att := func(i, n int, outcome stewardship.Outcome, fp stewardship.Fingerprint) stewardship.Attempt {
		x := stewardship.Attempt{Configuration: g.Configurations[i], Number: n, Outcome: outcome, Fingerprint: fp, ImageDigest: "sha256:" + strings.Repeat("1", 64)}
		if outcome == stewardship.OutcomeMeasured {
			x.Data = &stewardship.Data{URL: "https://data.example.com/x", SHA256: fmt.Sprintf("%064x", 1000+10*i+n)}
		} else {
			x.Reason = "did not start"
		}
		return x
	}
	other := gridFingerprint
	other.Firmware = "1.1"
	sub := stewardship.Attempts{Kind: stewardship.AttemptsKind, Grid: g.ID(), Source: "acme-a", Attempts: []stewardship.Attempt{
		att(0, 1, stewardship.OutcomeMeasured, gridFingerprint), // valid
		att(1, 1, stewardship.OutcomeFailed, gridFingerprint),   // valid, measures nothing
		att(2, 1, stewardship.OutcomeMeasured, other),           // another fingerprint
		att(3, 2, stewardship.OutcomeMeasured, gridFingerprint), // misnumbered
	}}
	rel := steward.AttemptsDir + "/" + g.ID() + "/a.yaml"
	// A grid of an earlier partition secret cannot be verified, so it judges nothing.
	earlier, err := gridAssigner(t, "an earlier secret").DrawGrid(GridDraw{Type: stewardship.GridRelease, Space: st.InForce()[0], Index: 2,
		Judges: "v1.2.0", Commit: strings.Repeat("ab", 20), DrawnAt: time.Date(2027, 1, 5, 0, 0, 0, 0, time.UTC), Points: 10}, nil)
	if err != nil {
		t.Fatal(err)
	}
	_, st = gridCatalog(t, map[string]any{steward.GridsDir + "/" + g.ID() + ".yaml": g, rel: sub, steward.GridsDir + "/" + earlier.ID() + ".yaml": earlier})
	times := &steward.Times{Kind: "StewardshipTimes", At: "2027-02-01T00:00:00Z", Submissions: []steward.SubmissionTime{{File: rel, At: "2027-01-20T00:00:00Z"}}}
	if err := a.UseGrids(st, nil); err == nil {
		t.Error("attempts were judged without their submission times")
	}
	if err := a.UseGrids(st, times); err != nil {
		t.Fatal(err)
	}
	want := map[int]Role{0: RoleHeld, 2: RoleNone, 3: RoleNone}
	for i, w := range want {
		u, err := GridUnit(g, rel, i, &sub.Attempts[i])
		if err != nil {
			t.Fatal(err)
		}
		if r, err := a.Role("acme-a", &u); err != nil || r != w {
			t.Errorf("attempt %d: role %q (%v), want %q", i, r, err, w)
		}
		// Another concurrency of the drawn deployment is the same key.
		c := g.Configurations[i]
		training := stewardedUnit(t, 1000+i, c.Layout.TP, c.Concurrency+1)
		training.Identity["dp"] = c.Layout.DP
		rk, _ := StewardedRoleKey("example-npu")(training.Identity)
		training.UnitID, _ = ID(training.Identity)
		training.RoleKey, _ = ID(rk)
		if r, _ := a.Role("acme-a", &training); r != RoleNone {
			t.Errorf("a unit off the grid at drawn key %d took %s", i, r)
		}
	}
}

// A stewarded unit is a measurement at one concurrency of a deployment: its identity states
// every field of its key and its concurrency, and one missing is refused naming it. A grid
// unit states them all.
func TestAStewardedUnitStatesItsConcurrency(t *testing.T) {
	key := StewardedRoleKey("example-npu")
	for _, f := range append(append([]string{}, stewardedKeyFields...), "concurrency") {
		u := stewardedUnit(t, 1, 1, 8)
		delete(u.Identity, f)
		if _, err := key(u.Identity); err == nil || !strings.HasSuffix(err.Error(), "has no "+f) {
			t.Errorf("an identity with no %s: %v", f, err)
		}
	}
	c := stewardship.Configuration{Model: "m", Layout: stewardship.Layout{TP: 1, PP: 1, DP: 1}, Workload: "chatbot", Concurrency: 8}
	g := &stewardship.Grid{Chip: "example-npu", Engine: "vllm", Index: 1, Configurations: []stewardship.Configuration{c}}
	u, err := GridUnit(g, "a.yaml", 0, &stewardship.Attempt{Configuration: c, Data: &stewardship.Data{SHA256: strings.Repeat("1", 64)}})
	if err != nil {
		t.Fatal(err)
	}
	if rk, err := key(u.Identity); err != nil || u.Identity["concurrency"] != 8 {
		t.Errorf("a grid unit's identity %v (%v)", u.Identity, err)
	} else if id, _ := ID(rk); id != u.RoleKey {
		t.Error("a grid unit's role key is not its deployment's")
	}
}
