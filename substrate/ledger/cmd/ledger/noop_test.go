package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"gopkg.in/yaml.v3"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/stewardship"
	"github.com/inference-sim/inference-sim/substrate/ledger"
	"github.com/inference-sim/inference-sim/substrate/ledger/configiq"
)

// The digest of the published lists `ledger release` writes for noopLedger,
// computed by the release command of #3199 PR 1 at 9a46963c4, before grids.
const noopReleaseSHA256 = "e611ab0b895833b8b456c41b48ffa073cb9905c7965e4e0e4d629106213f816d"

// noopLedger writes a ledger with a plain source and a stewarded source, its stewardship
// record and space, and no grid: what every ledger is until a steward's first grid is drawn.
func noopLedger(t *testing.T) string {
	t.Helper()
	root := t.TempDir()
	put := func(rel string, b []byte) {
		p := filepath.Join(root, filepath.FromSlash(rel))
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	putYAML := func(rel string, v any) {
		b, err := yaml.Marshal(v)
		if err != nil {
			t.Fatal(err)
		}
		put(rel, b)
	}
	if err := copyTree(filepath.Join("..", "..", "..", "validate", "cmd", "validate-catalog", "testdata", "catalog-ok"), filepath.Join(root, "catalog")); err != nil {
		t.Fatal(err)
	}
	chip, err := os.ReadFile(filepath.Join(root, "catalog", "hardware", "h100.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	put("catalog/hardware/example-npu.yaml", chip)
	put("catalog/stewardship/records/example.yaml", []byte("kind: StewardshipRecord\norganization: Example Accelerators\n"+
		"team: example-accelerators/stewards\ncontact: stewards@example.com\nchips: [example-npu]\nrefresh_window_releases: 1\n"))
	put("catalog/stewardship/spaces/example-npu-vllm-v1.yaml", []byte(fmt.Sprintf(e2eSpace, e2eLayouts(4))))

	raw, _ := hex.DecodeString(e2eSeed)
	sum := sha256.Sum256(raw)
	roles := ledger.CutPoints{{Role: ledger.RoleFit, From: 0, To: 29}, {Role: ledger.RoleSelect, From: 30, To: 39},
		{Role: ledger.RoleValidate, From: 40, To: 49}, {Role: ledger.RoleHeld, From: 50, To: 79}, {Role: ledger.RoleAnchor, From: 80, To: 99}}
	plain := ledger.CutPoints{{Role: ledger.RoleAnchor, From: 0, To: 99}}
	putYAML("catalog/ledger/ledger.yaml", ledger.Config{Kind: "Ledger", PartitionVersion: 2,
		Rules: map[string]ledger.SourceRule{configiq.SourceID: {CutPoints: plain}, e2eSource: {CutPoints: roles}},
		Seed:  ledger.SeedRecord{SHA256: hex.EncodeToString(sum[:]), GeneratedBy: "example-owner", GeneratedOn: "2026-11-04", RotationOwner: "example-owner"}})
	rev := "2f0f4cd8606d580567b253d02f3d699fe36db865"
	source := func(id, repo string, st *ledger.Stewarded) ledger.Source {
		return ledger.Source{ID: id, Title: "Example measurements " + id, Units: "units/" + id + ".jsonl.gz",
			Revision:  ledger.Revision{Kind: "git_commit", URL: "https://github.com/" + repo + "/tree/" + rev, Ref: rev},
			Stewarded: st,
			Licence: ledger.Licence{SPDX: "CC-BY-4.0", Evidence: []ledger.LicenceQuote{{URL: "https://github.com/" + repo + "/blob/" + rev + "/LICENSE",
				SHA256: strings.Repeat("a", 64), Lines: "1", Quote: "Creative Commons Attribution 4.0"}}}}
	}
	putYAML("catalog/ledger/sources.yaml", ledger.Sources{Kind: "LedgerSources", Sources: []ledger.Source{
		source(configiq.SourceID, "example-org/rows", nil), source(e2eSource, "example-accelerators/npu-data", &ledger.Stewarded{Chip: "example-npu"})}})
	units := func(id string, offset int, identity func(int) (map[string]any, map[string]any)) {
		var us []ledger.Unit
		for i := 0; i < 200; i++ {
			ident, rk := identity(i)
			uid, _ := ledger.ID(ident)
			rkID, _ := ledger.ID(rk)
			us = append(us, ledger.Unit{UnitID: uid, RoleKey: rkID, Identity: ident, Measurements: []ledger.Measurement{{Record: fmt.Sprint(i),
				Measured: fmt.Sprintf("%064x", offset+i), Duplicates: []string{}, Merged: []ledger.MergedRecord{}, Recorded: map[string]any{}}}})
		}
		var gz bytes.Buffer
		if err := ledger.EncodeUnits(&gz, us); err != nil {
			t.Fatal(err)
		}
		put("catalog/ledger/units/"+id+".jsonl.gz", gz.Bytes())
	}
	units(configiq.SourceID, 0, func(i int) (map[string]any, map[string]any) {
		id := map[string]any{"source": configiq.SourceID}
		for _, c := range configiq.IdentityColumns {
			id[c] = fmt.Sprintf("%s-%d", c, i)
		}
		rk, err := configiq.RoleKey(id)
		if err != nil {
			t.Fatal(err)
		}
		return id, rk
	})
	units(e2eSource, 1000, func(i int) (map[string]any, map[string]any) {
		rk := ledger.SpaceRoleKey("example-npu", "vllm", stewardship.Configuration{Model: "tiny-llm",
			Layout: stewardship.Layout{TP: 1 + i%2, PP: 1, DP: 1 + i/2}, Workload: "chatbot", Concurrency: 1})
		id := map[string]any{"record": i, "concurrency": 1}
		for k, v := range rk {
			id[k] = v
		}
		return id, rk
	})
	return filepath.Join(root, "catalog", "ledger")
}

// The release of a ledger with no drawn grid is the release before grids: the default is a
// no-op, byte for byte.
func TestReleaseWithoutGridsIsUnchanged(t *testing.T) {
	t.Setenv("LEDGER_SEED", e2eSeed)
	dir := noopLedger(t)
	out := t.TempDir()
	var stdout, stderr bytes.Buffer
	if code := run([]string{"release", "-out", out, dir}, &stdout, &stderr); code != 0 {
		t.Fatalf("release: exit %d: %s", code, stderr.String())
	}
	h := sha256.New()
	for _, f := range []string{"fit.yaml", "anchor.yaml"} {
		b, err := os.ReadFile(filepath.Join(out, f))
		if err != nil {
			t.Fatal(err)
		}
		h.Write(b)
	}
	if got := hex.EncodeToString(h.Sum(nil)); got != noopReleaseSHA256 {
		t.Errorf("release digest %s, want %s:\n%s", got, noopReleaseSHA256, stdout.String())
	}
	// The release job's draw then commits nothing: the one space is smaller than min_points.
	grids := filepath.Join(t.TempDir(), "grids")
	times := filepath.Join(t.TempDir(), "times.json")
	if err := os.WriteFile(times, []byte(`{"kind": "StewardshipTimes", "at": "2027-01-04T00:00:00Z", "cuts": [{"version": "`+e2eRelease+`", "at": "2027-01-03T00:00:00Z"}], "submissions": []}`), 0o644); err != nil {
		t.Fatal(err)
	}
	stdout.Reset()
	if code := run([]string{"draw-grids", "-release", e2eRelease, "-commit", e2eCommit, "-draws", filepath.Join(t.TempDir(), "draws.yaml"), "-at", "2027-01-04T00:00:00Z", "-times", times, "-gates", "../../../registry/gates", "-out", grids, dir}, &stdout, &stderr); code != 0 {
		t.Fatalf("draw-grids: exit %d: %s", code, stderr.String())
	}
	if _, err := os.Stat(grids); !os.IsNotExist(err) || !strings.Contains(stdout.String(), "no grid drawn") {
		t.Errorf("a draw on a ledger with no space to draw from wrote %s (%v):\n%s", grids, err, stdout.String())
	}
}
