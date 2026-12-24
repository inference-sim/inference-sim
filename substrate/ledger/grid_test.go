package ledger

import (
	"crypto/sha256"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"gopkg.in/yaml.v3"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/stewardship"
	"github.com/inference-sim/inference-sim/substrate/validate/steward"
)

var gridFingerprint = stewardship.Fingerprint{Firmware: "1", Driver: "2", Clocks: "c", Power: "p", HostCPU: "h", HostMemory: "m", HarnessCommit: strings.Repeat("ab", 20)}

// gridCatalog writes a catalog root with a steward for example-npu, a space of 200
// configurations, and the given files; it returns the root and the loaded stewardship.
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
	var cs []int
	for c := 1; c <= 100; c++ {
		cs = append(cs, c)
	}
	put(steward.SpacesDir+"/example-npu-vllm-v1.yaml", gridSpace(cs))
	for rel, v := range files {
		put(rel, v)
	}
	st, err := steward.Load(root)
	if err != nil {
		t.Fatal(err)
	}
	return root, st
}

func gridSpace(concurrencies []int) stewardship.Space {
	return stewardship.Space{Kind: stewardship.SpaceKind, Chip: "example-npu", Engine: "vllm", Version: 1, Repeats: 2,
		Sets: []stewardship.Set{{Models: []string{"m"}, Layouts: []stewardship.Layout{{TP: 1, PP: 1, DP: 1}, {TP: 2, PP: 1, DP: 1}},
			Workloads: []string{"chatbot"}, Concurrencies: concurrencies}},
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
		d := GridDraw{Type: typ, Space: sp, Index: 1, Judges: strings.Repeat("ab", 20), DrawnAt: at, Points: 10}
		if typ == stewardship.GridCandidate {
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
		for _, c := range g.Configurations {
			if r := roleOf(t, a, c); r != gridRole(typ) {
				t.Fatalf("%s grid drew %s, whose key draws %s", typ, c, r)
			}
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
		for name, edit := range map[string]func(*GridDraw){
			"index":  func(d *GridDraw) { d.Index = 2 },
			"judges": func(d *GridDraw) { d.Judges = strings.Repeat("ef", len(d.Judges)/2) },
			"time":   func(d *GridDraw) { d.DrawnAt = d.DrawnAt.Add(time.Second) },
			"points": func(d *GridDraw) { d.Points = 11 },
			"space":  func(d *GridDraw) { v2 := *d.Space; v2.Version = 2; d.Space = &v2 },
		} {
			e := d
			edit(&e)
			other, _ := a.DrawGrid(e, nil)
			if fmt.Sprint(other.Configurations[:10]) == fmt.Sprint(g.Configurations) {
				t.Errorf("%s grid: a different %s drew the same configurations", typ, name)
			}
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
	g, err := a.DrawGrid(GridDraw{Type: stewardship.GridRelease, Space: st.InForce()[0], Index: 1, Judges: strings.Repeat("ab", 20),
		DrawnAt: time.Date(2027, 1, 4, 0, 0, 0, 0, time.UTC), Points: 10}, nil)
	if err != nil {
		t.Fatal(err)
	}
	for name, edit := range map[string]func(*stewardship.Grid){
		"none":      func(*stewardship.Grid) {},
		"truncated": func(g *stewardship.Grid) { g.Configurations = g.Configurations[:9] },
		"swapped":   func(g *stewardship.Grid) { g.Configurations[0].Layout.TP = 3 - g.Configurations[0].Layout.TP },
		"later": func(g *stewardship.Grid) {
			g.DrawnAt, g.DeadlineNotBefore = "2027-01-05T00:00:00Z", "2027-03-06T00:00:00Z"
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
		Judges: strings.Repeat("ab", 20), DrawnAt: time.Date(2027, 1, 5, 0, 0, 0, 0, time.UTC), Points: 10}, nil)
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
		training := stewardedUnit(t, 1000+i, 0)
		training.Identity["concurrency"], training.Identity["tp"] = g.Configurations[i].Concurrency, g.Configurations[i].Layout.TP
		rk, _ := StewardedRoleKey("example-npu")(training.Identity)
		training.UnitID, _ = ID(training.Identity)
		training.RoleKey, _ = ID(rk)
		if r, _ := a.Role("acme-a", &training); r != RoleNone {
			t.Errorf("a unit off the grid at drawn key %d took %s", i, r)
		}
	}
}
