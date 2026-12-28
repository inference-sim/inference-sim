package ledger

import (
	"crypto/hmac"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"sort"
	"time"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/stewardship"
	"github.com/inference-sim/inference-sim/substrate/validate/steward"
)

// GridDraw is everything a grid's draw depends on besides the partition secret (D12, X6).
type GridDraw struct {
	Type   stewardship.GridType
	Space  *stewardship.Space
	Index  int
	Judges string
	// Commit is the commit a release grid's tag names.
	Commit    string
	Candidate string
	DrawnAt   time.Time
	// Points is the number of configurations to draw: min_points for a new grid.
	Points int
}

// gridRole is the role every key a grid of type t draws must draw.
func gridRole(t stewardship.GridType) Role {
	if t == stewardship.GridCandidate {
		return RoleHeld
	}
	return RoleAnchor
}

// substream is the named substream of the partition secret a grid is drawn from (X6, DEV-6):
// HMAC-SHA-256 keyed by the secret over the canonical JSON of what the grid is (its type,
// space version and index) and what it judges, so two grids share no randomness and a grid is
// reproducible from the secret and the release commit or candidate hash (D12). The draw time
// is not in it: a job dispatched again for the same grid draws the same configurations.
func (s Seed) substream(d GridDraw) (Seed, error) {
	name, err := Canonical(map[string]any{"purpose": "stewardship-grid", "type": string(d.Type), "chip": d.Space.Chip,
		"engine": d.Space.Engine, "space_version": d.Space.Version, "index": d.Index, "judges": d.Judges,
		"candidate": d.Candidate})
	if err != nil {
		return Seed{}, err
	}
	m := hmac.New(sha256.New, s.key)
	m.Write(name)
	return Seed{key: m.Sum(nil)}, nil
}

func (s Seed) mac(msg string) string {
	m := hmac.New(sha256.New, s.key)
	m.Write([]byte(msg))
	return hex.EncodeToString(m.Sum(nil))
}

// seal returns the partition secret's HMAC over every field of g but its seal (Grid.Seal).
func (s Seed) seal(g *stewardship.Grid) (string, error) {
	var cs []any
	for _, c := range g.Configurations {
		cs = append(cs, c.String())
	}
	msg, err := Canonical(map[string]any{"purpose": "stewardship-grid-seal", "kind": g.Kind, "type": string(g.Type),
		"chip": g.Chip, "engine": g.Engine, "space_version": g.SpaceVersion, "index": g.Index, "judges": g.Judges,
		"candidate": g.Candidate, "drawn_at": g.DrawnAt, "deadline_not_before": g.DeadlineNotBefore,
		"partition_version": g.PartitionVersion, "seed_sha256": g.SeedSHA256, "configurations": cs, "commit": g.Commit})
	if err != nil {
		return "", err
	}
	return s.mac(string(msg)), nil
}

// stewardRule returns the cut-points of the stewarded sources of chip, which share one rule.
func (a *Assigner) stewardRule(chip string) (CutPoints, bool) {
	for _, src := range sortedKeys(a.stewarded) {
		if a.stewarded[src] == chip {
			return a.rules[src].CutPoints, true
		}
	}
	return nil, false
}

// ErrSpaceTooSmall is a draw that finds fewer unused keys of the required role than it needs:
// the space grows by a new version (D12).
var ErrSpaceTooSmall = errors.New("too few unused keys")

// DrawGrid draws a grid from d.Space: d.Points deployments (role keys) that draw the role the
// grid's type requires (anchor for a release grid, held for a candidate grid) and are not in
// used, the role keys earlier grids drew, so a key judges once. Among those it takes the keys
// with the smallest HMAC under the draw's substream, and for each the concurrency whose
// configuration has the smallest. The grid is published, so it holds only the drawn
// configurations; no other key's role can be read from it.
func (a *Assigner) DrawGrid(d GridDraw, used map[string]bool) (*stewardship.Grid, error) {
	cp, ok := a.stewardRule(d.Space.Chip)
	if !ok {
		return nil, fmt.Errorf("chip %s has no stewarded source in %s, so no key has a role to draw", d.Space.Chip, FileLedger)
	}
	sub, err := a.seed.substream(d)
	if err != nil {
		return nil, err
	}
	keys, err := SpaceRoleKeys(d.Space)
	if err != nil {
		return nil, err
	}
	want := gridRole(d.Type)
	// pick holds, by eligible role key, the configuration drawn for it and its order.
	type drawn struct {
		at    int
		order string
	}
	pick := map[string]drawn{}
	roles := map[string]Role{}
	for i, k := range keys {
		if used[k.RoleKey] {
			continue
		}
		r, ok := roles[k.RoleKey]
		if !ok {
			msg, err := Canonical(SpaceRoleKey(d.Space.Chip, d.Space.Engine, k.Configuration))
			if err != nil {
				return nil, err
			}
			if r, err = cp.Role(a.seed.Draw(msg)); err != nil {
				return nil, err
			}
			roles[k.RoleKey] = r
		}
		if r != want {
			continue
		}
		order := sub.mac(k.Configuration.String())
		if p, seen := pick[k.RoleKey]; !seen || order < p.order {
			pick[k.RoleKey] = drawn{i, order}
		}
	}
	if len(pick) < d.Points {
		return nil, fmt.Errorf("space %s-%s-v%d: %d unused deployments, %d needed: %w; a new space version grows it (D12)",
			d.Space.Chip, d.Space.Engine, d.Space.Version, len(pick), d.Points, ErrSpaceTooSmall)
	}
	rks := sortedKeys(pick)
	sort.Slice(rks, func(i, j int) bool { return sub.mac(rks[i]) < sub.mac(rks[j]) })
	var at []int
	for _, rk := range rks[:d.Points] {
		at = append(at, pick[rk].at)
	}
	sort.Ints(at)
	t := d.DrawnAt.UTC()
	g := &stewardship.Grid{Kind: stewardship.GridKind, Type: d.Type, Chip: d.Space.Chip, Engine: d.Space.Engine,
		SpaceVersion: d.Space.Version, Index: d.Index, Judges: d.Judges, Commit: d.Commit, Candidate: d.Candidate,
		DrawnAt: t.Format(time.RFC3339), DeadlineNotBefore: stewardship.NotBefore(t).Format(time.RFC3339),
		PartitionVersion: a.partitionVersion, SeedSHA256: a.seedSHA256}
	for _, i := range at {
		g.Configurations = append(g.Configurations, keys[i].Configuration)
	}
	if g.Seal, err = a.seed.seal(g); err != nil {
		return nil, err
	}
	return g, nil
}

// seedGrids returns the grids drawn under the seed whose SHA-256 is seed. Only those can be
// verified (VerifyGrids), so a grid of another seed draws no key, spends no budget and judges
// no candidate.
func seedGrids(st *steward.Stewards, seed string) []*stewardship.Grid {
	var out []*stewardship.Grid
	for _, g := range st.Grids() {
		if g.SeedSHA256 == seed {
			out = append(out, g)
		}
	}
	return out
}

// UsedKeys returns the role keys the grids of chip and engine before index drew under seed.
func UsedKeys(st *steward.Stewards, seed, chip, engine string, before int) (map[string]bool, error) {
	used := map[string]bool{}
	for _, g := range seedGrids(st, seed) {
		if g.Chip != chip || g.Engine != engine || g.Index >= before {
			continue
		}
		for _, c := range g.Configurations {
			id, err := ID(SpaceRoleKey(chip, engine, c))
			if err != nil {
				return nil, err
			}
			used[id] = true
		}
	}
	return used, nil
}

// NextIndex returns the index the next grid of chip and engine takes. It counts every grid,
// of any seed, since the index is in the grid's file name.
func NextIndex(st *steward.Stewards, chip, engine string) int {
	n := 1
	for _, g := range st.Grids() {
		if g.Chip == chip && g.Engine == engine && g.Index >= n {
			n = g.Index + 1
		}
	}
	return n
}

// VerifyGrid draws g again from its own inputs and refuses it unless the draw gives its
// configurations and its seal matches: a grid the job did not draw, or whose inputs, draw
// time or configurations were edited, is not a drawn grid (D12).
func (a *Assigner) VerifyGrid(st *steward.Stewards, g *stewardship.Grid) error {
	drawn, err := g.Drawn()
	if err != nil {
		return fmt.Errorf("grid %s: %w", g.ID(), err)
	}
	sp := st.Space(g.Chip, g.Engine, g.SpaceVersion)
	used, err := UsedKeys(st, a.seedSHA256, g.Chip, g.Engine, g.Index)
	if err != nil || sp == nil {
		return fmt.Errorf("grid %s: no space version %d (%v)", g.ID(), g.SpaceVersion, err)
	}
	again, err := a.DrawGrid(GridDraw{Type: g.Type, Space: sp, Index: g.Index, Judges: g.Judges, Commit: g.Commit, Candidate: g.Candidate,
		DrawnAt: drawn, Points: len(g.Configurations)}, used)
	if err != nil || fmt.Sprint(again.Configurations) != fmt.Sprint(g.Configurations) || !a.sealed(g) {
		return fmt.Errorf("grid %s is not the draw the partition secret gives for its inputs; it was not drawn by the release or gate job, or was edited (D12)", g.ID())
	}
	return nil
}

// SealDoc returns the partition secret's HMAC over doc for purpose, so a document a seed-holding
// job wrote (a verdict, a release judgment) cannot be written or edited by anyone else. doc
// holds an empty seal.
func (a *Assigner) SealDoc(purpose string, doc any) (string, error) {
	b, err := json.Marshal(doc)
	if err != nil {
		return "", err
	}
	return a.seed.mac(purpose + "\x00" + string(b)), nil
}

// SealedDoc reports whether seal is SealDoc's seal of doc.
func (a *Assigner) SealedDoc(purpose string, doc any, seal string) bool {
	want, err := a.SealDoc(purpose, doc)
	return err == nil && hmac.Equal([]byte(want), []byte(seal))
}

// sealed reports whether g's seal is the partition secret's seal of its other fields.
func (a *Assigner) sealed(g *stewardship.Grid) bool {
	want, err := a.seed.seal(g)
	return err == nil && hmac.Equal([]byte(want), []byte(g.Seal))
}

// VerifyGrids verifies every grid drawn under this partition secret (VerifyGrid). A grid of
// another secret cannot be verified, and judges nothing.
func (a *Assigner) VerifyGrids(st *steward.Stewards) error {
	var errs []error
	for _, g := range seedGrids(st, a.seedSHA256) {
		errs = append(errs, a.VerifyGrid(st, g))
	}
	return errors.Join(errs...)
}

// UseGrids gives the stewarded units their prospective roles (D12): a unit keeps the held or
// anchor role its key draws only if it is a valid measured attempt on a grid this secret drew,
// of the type that judges with that role. Every grid of this partition is verified first, and
// one that does not verify is refused. A grid drawn under another partition secret cannot be
// verified, so its units take no role. times may be nil only when no attempt is submitted.
func (a *Assigner) UseGrids(st *steward.Stewards, times *steward.Times) error {
	if len(st.Submissions) > 0 && times == nil {
		return errors.New("attempts are submitted at drawn grids, and without the times input (-times) none can be judged in time (D12)")
	}
	if err := a.VerifyGrids(st); err != nil {
		return err
	}
	a.prospective = map[string]bool{}
	for _, g := range seedGrids(st, a.seedSHA256) {
		status, err := st.Status(g, times)
		if err != nil {
			return err
		}
		for _, j := range status.Attempts {
			if j.Class != steward.Valid || j.Attempt.Outcome != stewardship.OutcomeMeasured {
				continue
			}
			u, err := GridUnit(g, j.Rel, j.Entry, &j.Attempt)
			if err != nil {
				return err
			}
			a.prospective[u.UnitID] = true
		}
	}
	return nil
}

// GridUnit is the unit a measured attempt is: its identity is the configuration with the grid
// and the attempt's place among the submissions, so its role key is the configuration's
// deployment (StewardedRoleKey); its one measurement is the data the attempt pins.
func GridUnit(g *stewardship.Grid, rel string, entry int, x *stewardship.Attempt) (Unit, error) {
	if x.Data == nil {
		return Unit{}, fmt.Errorf("%s: attempts[%d] measured no data", rel, entry)
	}
	rk := SpaceRoleKey(g.Chip, g.Engine, x.Configuration)
	identity := map[string]any{"grid": g.ID(), "submission": rel, "entry": entry, "concurrency": x.Configuration.Concurrency}
	for k, v := range rk {
		identity[k] = v
	}
	uid, err := ID(identity)
	if err != nil {
		return Unit{}, err
	}
	rkID, err := ID(rk)
	if err != nil {
		return Unit{}, err
	}
	return Unit{UnitID: uid, RoleKey: rkID, Identity: identity, Measurements: []Measurement{{
		Record: fmt.Sprintf("%s#%d", rel, entry), Measured: x.Data.SHA256, Duplicates: []string{}, Merged: []MergedRecord{},
		Recorded: map[string]any{"number": x.Number, "image_digest": x.ImageDigest, "url": x.Data.URL}}}}, nil
}

// gridUnits returns, by source, the units of the measured attempts submitted under each
// stewarded source. A submission names a source stewarded for its grid's chip.
func gridUnits(st *steward.Stewards, srcs *Sources) (map[string][]Unit, error) {
	chips := srcs.stewardedChips()
	out := map[string][]Unit{}
	var errs []error
	for _, sub := range st.Submissions {
		g := st.Grid(sub.Attempts.Grid)
		if chip, ok := chips[sub.Attempts.Source]; !ok || g == nil || chip != g.Chip {
			errs = append(errs, fmt.Errorf("%s: source %q is not stewarded for the grid's chip in %s (D12)", sub.Rel, sub.Attempts.Source, FileSources))
			continue
		}
		for i := range sub.Attempts.Attempts {
			x := &sub.Attempts.Attempts[i]
			if x.Outcome != stewardship.OutcomeMeasured {
				continue
			}
			u, err := GridUnit(g, sub.Rel, i, x)
			if err != nil {
				errs = append(errs, err)
				continue
			}
			out[sub.Attempts.Source] = append(out[sub.Attempts.Source], u)
		}
	}
	return out, errors.Join(errs...)
}
