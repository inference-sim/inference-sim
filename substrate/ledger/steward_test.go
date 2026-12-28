package ledger

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/stewardship"
	"github.com/inference-sim/inference-sim/substrate/validate/steward"
)

// allRoles draws every role: a stewarded source may hold held and anchor cut-points (D9, D12).
var allRoles = CutPoints{{RoleFit, 0, 29}, {RoleSelect, 30, 39}, {RoleValidate, 40, 49}, {RoleHeld, 50, 79}, {RoleAnchor, 80, 99}}

// stewardedConfig is a partition-version-2 ledger with source "s" (training only) and the
// stewarded sources given, each for chip example-npu with the one rule allRoles.
func stewardedConfig(stewarded ...string) *Config {
	c := &Config{Kind: "Ledger", PartitionVersion: 2, Rules: map[string]SourceRule{"s": {CutPoints: TrainingCutPoints()}},
		stewarded: map[string]string{}}
	seed, _ := hex.DecodeString(strings.Repeat("5a", 32))
	sum := sha256.Sum256(seed)
	c.Seed = SeedRecord{SHA256: hex.EncodeToString(sum[:]), GeneratedBy: "test", GeneratedOn: "2026-11-04", RotationOwner: "test"}
	for _, s := range stewarded {
		c.Rules[s] = SourceRule{CutPoints: allRoles}
		c.stewarded[s] = "example-npu"
	}
	return c
}

func assigner(t *testing.T, c *Config) *Assigner {
	t.Helper()
	if err := c.Validate(); err != nil {
		t.Fatal(err)
	}
	a, err := NewAssigner(c, nil, testRoleKeys, strings.Repeat("5a", 32))
	if err != nil {
		t.Fatal(err)
	}
	return a
}

// stewardedUnit is the n-th measurement of a steward on example-npu at tensor parallelism tp
// and concurrency c, read back from JSON as a unit list is.
func stewardedUnit(t *testing.T, n, tp, c int) Unit {
	t.Helper()
	raw, _ := json.Marshal(map[string]any{"chip": "example-npu", "engine": "vllm", "model": "m", "tp": tp, "pp": 1, "dp": 1,
		"expert_parallel": false, "workload": "chatbot", "concurrency": c, "record": n})
	dec := json.NewDecoder(strings.NewReader(string(raw)))
	dec.UseNumber()
	var id map[string]any
	if err := dec.Decode(&id); err != nil {
		t.Fatal(err)
	}
	rk, err := StewardedRoleKey("example-npu")(id)
	if err != nil {
		t.Fatal(err)
	}
	uid, _ := ID(id)
	rkID, _ := ID(rk)
	return Unit{UnitID: uid, RoleKey: rkID, Identity: id}
}

func rolesOf(t *testing.T, a *Assigner, units map[string][]Unit) map[string]Role {
	t.Helper()
	out := map[string]Role{}
	for src, us := range units {
		for i := range us {
			r, err := a.Role(src, &us[i])
			if err != nil {
				t.Fatal(err)
			}
			out[us[i].UnitID] = r
		}
	}
	return out
}

// D12, metamorphic: the sources one steward files for a chip are one source for roles, so
// renaming one of them, or filing a unit under another of them, changes no unit's role.
func TestStewardedSourcesAreOneSourceForRoles(t *testing.T) {
	split := map[string][]Unit{"s": {testUnit(1, 1), testUnit(2, 2)}}
	for i := 0; i < 300; i++ {
		src := []string{"acme-a", "acme-b"}[i%2]
		split[src] = append(split[src], stewardedUnit(t, i, i/3, 1))
	}
	want := rolesOf(t, assigner(t, stewardedConfig("acme-a", "acme-b")), split)

	renamed := map[string][]Unit{"s": split["s"], "acme-a": split["acme-a"], "acme-z": split["acme-b"]}
	if got := rolesOf(t, assigner(t, stewardedConfig("acme-a", "acme-z")), renamed); !equalRoles(got, want) {
		t.Error("renaming one of a steward's sources moved a unit's role")
	}
	merged := map[string][]Unit{"s": split["s"], "acme-a": append(append([]Unit{}, split["acme-a"]...), split["acme-b"]...)}
	if got := rolesOf(t, assigner(t, stewardedConfig("acme-a")), merged); !equalRoles(got, want) {
		t.Error("filing a steward's units under one source name moved a unit's role")
	}
	// No-op: the training source's roles are those of a ledger with no stewarded source.
	plain := rolesOf(t, assigner(t, stewardedConfig()), map[string][]Unit{"s": split["s"]})
	for id, r := range plain {
		if want[id] != r {
			t.Errorf("a stewarded source moved unit %s of another source from %s to %s", id, r, want[id])
		}
	}
}

func equalRoles(a, b map[string]Role) bool {
	if len(a) != len(b) {
		return false
	}
	for k, v := range a {
		if b[k] != v {
			return false
		}
	}
	return true
}

// D12: no grid is drawn yet, so every stewarded unit whose key draws held or anchor takes no
// role and is counted; every other draws its role as any source's unit does.
func TestStewardedHeldOutDrawsTakeNoRoleAndAreCounted(t *testing.T) {
	a := assigner(t, stewardedConfig("acme-a"))
	var units []Unit
	for i := 0; i < 400; i++ {
		units = append(units, stewardedUnit(t, i, i, 1))
	}
	wantLeft := 0
	seen := map[Role]bool{}
	for i := range units {
		msg, _ := Canonical(mustRoleKey(t, units[i]))
		drawn, _ := allRoles.Role(a.seed.Draw(msg))
		got, err := a.Role("acme-a", &units[i])
		if err != nil {
			t.Fatal(err)
		}
		seen[got] = true
		switch {
		case drawn == RoleHeld || drawn == RoleAnchor:
			wantLeft++
			if got != RoleNone {
				t.Fatalf("a non-prospective unit whose key draws %s took %s", drawn, got)
			}
		case got != drawn:
			t.Fatalf("a unit whose key draws %s took %s", drawn, got)
		}
	}
	if !seen[RoleFit] || !seen[RoleSelect] || !seen[RoleValidate] || wantLeft == 0 {
		t.Fatalf("400 draws did not reach every role: %v, %d left out", seen, wantLeft)
	}
	n, err := a.CountNotProspective(map[string][]Unit{"acme-a": units, "s": {testUnit(1, 1)}})
	if err != nil {
		t.Fatal(err)
	}
	if n != wantLeft {
		t.Errorf("counted %d left out, want %d", n, wantLeft)
	}
}

func mustRoleKey(t *testing.T, u Unit) map[string]any {
	t.Helper()
	rk, err := StewardedRoleKey("example-npu")(u.Identity)
	if err != nil {
		t.Fatal(err)
	}
	return rk
}

// The role key a space gives a configuration is the one a unit measured at it carries, so a
// grid drawn from the space draws the keys its units will hold.
func TestSpaceRoleKeysAreTheUnitsRoleKeys(t *testing.T) {
	s := &stewardship.Space{Chip: "example-npu", Engine: "vllm", Sets: []stewardship.Set{{
		Models: []string{"m"}, Layouts: []stewardship.Layout{{TP: 1, PP: 1, DP: 1}}, Workloads: []string{"chatbot"}, Concurrencies: []int{4, 1, 2}}}}
	keys, err := SpaceRoleKeys(s)
	if err != nil {
		t.Fatal(err)
	}
	for i, k := range keys {
		u := stewardedUnit(t, 7, 1, k.Configuration.Concurrency)
		if u.RoleKey != k.RoleKey {
			t.Errorf("configuration %s: space key %s, unit key %s", k.Configuration, k.RoleKey, u.RoleKey)
		}
		if want := []int{1, 2, 4}[i]; k.Configuration.Concurrency != want {
			t.Errorf("configuration %d is at concurrency %d, want %d", i, k.Configuration.Concurrency, want)
		}
	}
	if _, err := StewardedRoleKey("other-npu")(stewardedUnit(t, 1, 1, 1).Identity); err == nil {
		t.Error("a unit of another chip was given a role key")
	}
	id := stewardedUnit(t, 1, 1, 1).Identity
	delete(id, "concurrency")
	if _, err := StewardedRoleKey("example-npu")(id); err == nil || !strings.Contains(err.Error(), "no concurrency") {
		t.Errorf("a unit with no concurrency: %v", err)
	}
}

// §10.2, T-D2: a deployment's concurrencies are near-copies, so they share one role key and
// one role, and its sweep is never split between fitting and judging the fit.
func TestADeploymentsConcurrenciesShareOneRole(t *testing.T) {
	a := assigner(t, stewardedConfig("acme-a"))
	s := &stewardship.Space{Chip: "example-npu", Engine: "vllm", Sets: []stewardship.Set{{
		Models: []string{"m"}, Layouts: []stewardship.Layout{{TP: 1, PP: 1, DP: 1}}, Workloads: []string{"chatbot"}, Concurrencies: []int{1, 2, 4, 8, 16, 32, 64, 128}}}}
	keys, err := SpaceRoleKeys(s)
	if err != nil {
		t.Fatal(err)
	}
	for tp := 1; tp <= 40; tp++ {
		var roles []Role
		for _, c := range s.Sets[0].Concurrencies {
			u := stewardedUnit(t, tp*1000+c, tp, c)
			if tp == 1 && u.RoleKey != keys[0].RoleKey {
				t.Fatalf("concurrency %d: unit key %s, space key %s", c, u.RoleKey, keys[0].RoleKey)
			}
			r, err := a.Role("acme-a", &u)
			if err != nil {
				t.Fatal(err)
			}
			roles = append(roles, r)
		}
		for i, r := range roles {
			if r != roles[0] {
				t.Errorf("tp %d: concurrency %d took %s, concurrency %d took %s", tp, s.Sets[0].Concurrencies[i], r, s.Sets[0].Concurrencies[0], roles[0])
				break
			}
		}
	}
	for _, k := range keys[1:] {
		if k.RoleKey != keys[0].RoleKey {
			t.Errorf("configuration %s has key %s, not the deployment's %s", k.Configuration, k.RoleKey, keys[0].RoleKey)
		}
	}
}

// ledger.yaml's checks of a stewarded source's rule (D9, D12).
func TestStewardedRulesAreChecked(t *testing.T) {
	if err := stewardedConfig("acme-a").Validate(); err != nil {
		t.Errorf("a stewarded source with held and anchor cut-points was refused: %v", err)
	}
	c := stewardedConfig()
	c.Rules["acme-a"] = SourceRule{CutPoints: allRoles}
	if err := c.Validate(); err == nil || !strings.Contains(err.Error(), "rules.acme-a.cut_points[3].role: held") {
		t.Errorf("an undeclared source with a held cut-point was not refused: %v", err)
	}
	c = stewardedConfig("acme-a", "acme-b")
	c.Rules["acme-b"] = SourceRule{CutPoints: TrainingCutPoints()}
	if err := c.Validate(); err == nil || !strings.Contains(err.Error(), "rules.acme-b: differs from rules.acme-a") {
		t.Errorf("two rules for one steward's chip were not refused: %v", err)
	}
	c = stewardedConfig("acme-a")
	c.Rules["acme-a"] = SourceRule{CutPoints: allRoles, Legacy: map[Side]CutPoints{SideFit: {{RoleFit, 0, 74}, {RoleSelect, 75, 99}}}}
	if err := c.Validate(); err == nil || !strings.Contains(err.Error(), "rules.acme-a: a stewarded source has cut-points only") {
		t.Errorf("a stewarded source with a legacy side was not refused: %v", err)
	}
}

// sources.yaml's checks of a stewarded declaration (LIF-8, D9).
func TestStewardedDeclarationIsChecked(t *testing.T) {
	ok := goodSources()
	ok.Sources[0].Stewarded = &Stewarded{Chip: "example-npu"}
	if err := ok.Validate(); err != nil {
		t.Fatalf("a stewarded source under Apache-2.0 was refused: %v", err)
	}
	for _, c := range []struct {
		name, want string
		edit       func(*Source)
	}{
		{"no chip", "stewarded.chip: required", func(s *Source) { s.Stewarded.Chip = "" }},
		{"independent source", "inferencex is an independent source", func(s *Source) { s.ID = "inferencex" }},
		{"training-only source", "vllm-ci-perf is an independent source", func(s *Source) { s.ID = "vllm-ci-perf" }},
		{"model licence", `licence: "LicenseRef-llama2"`, func(s *Source) { s.Licence.SPDX = "LicenseRef-llama2" }},
		{"no licence asserted", `licence: "NOASSERTION"`, func(s *Source) { s.Licence.SPDX = "NOASSERTION" }},
		{"restricted", "licence:", func(s *Source) { s.Licence.Restrictions = s.Licence.Evidence }},
	} {
		s := goodSources()
		s.Sources[0].Stewarded = &Stewarded{Chip: "example-npu"}
		c.edit(&s.Sources[0])
		if err := s.Validate(); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: got %v, want an error naming %q", c.name, err, c.want)
		}
	}
}

// LIF-8: a source is stewarded only for a chip a stewardship record covers.
func TestStewardedSourceNeedsARecord(t *testing.T) {
	root := t.TempDir()
	write := func(rel, body string) {
		p := filepath.Join(root, filepath.FromSlash(rel))
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	write("hardware/example-npu.yaml", "{}\n")
	srcs := goodSources()
	srcs.Sources[0].Stewarded = &Stewarded{Chip: "example-npu"}
	check := func(srcs *Sources) error {
		st, err := steward.Load(root)
		if err != nil {
			t.Fatal(err)
		}
		return checkStewards(st, srcs, &Config{PartitionVersion: 1})
	}
	if err := check(srcs); err == nil || !strings.Contains(err.Error(), "no record under stewardship/records covers") {
		t.Errorf("a stewarded source with no record was not refused: %v", err)
	}
	write("stewardship/records/example.yaml", "kind: StewardshipRecord\norganization: Example Accelerators\n"+
		"team: example-accelerators/stewards\ncontact: stewards@example.com\nchips: [example-npu]\nrefresh_window_releases: 1\n")
	if err := check(srcs); err != nil {
		t.Errorf("a stewarded source whose chip has a record was refused: %v", err)
	}
	if err := check(goodSources()); err != nil {
		t.Errorf("a ledger with no stewarded source read the records: %v", err)
	}
}

// No-op default (INV-6): the committed ledger declares no stewarded source, so no role moves.
func TestTheCommittedLedgerHasNoStewardedSource(t *testing.T) {
	c, err := LoadConfig(filepath.Join("..", "catalog", "ledger"))
	if err != nil {
		t.Fatal(err)
	}
	if len(c.stewarded) != 0 {
		t.Errorf("the committed ledger declares stewarded sources %v", c.stewarded)
	}
}

// The next partition version keeps a stewarded source and its rule: D12 lets it hold held and
// anchor cut-points, and the proposal is checked as a stewarded ledger.
func TestProposeNextPartitionKeepsStewardedSources(t *testing.T) {
	for _, cut := range []CutPoints{allRoles, {{RoleFit, 0, 49}, {RoleAnchor, 50, 99}}} {
		cur := stewardedConfig("acme")
		cur.Rules["acme"] = SourceRule{CutPoints: cut}
		cur.Rules["configiq"] = SourceRule{CutPoints: anchorOnly}
		next, err := ProposeNextPartition(cur, map[string]*PrepReport{"configiq": {LeftOut: []string{}}})
		if err != nil {
			t.Fatalf("%v: the proposal was refused: %v", cut, err)
		}
		if got := next.Rules["acme"].CutPoints; fmt.Sprint(got) != fmt.Sprint(cut) {
			t.Errorf("the stewarded rule became %v, want %v", got, cut)
		}
		if next.stewarded["acme"] != "example-npu" {
			t.Errorf("the proposal dropped the stewarded source: %v", next.stewarded)
		}
	}
}
