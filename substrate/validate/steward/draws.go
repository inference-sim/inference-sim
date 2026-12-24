package steward

import (
	"errors"
	"fmt"
	"os"
	"reflect"

	validate "github.com/inference-sim/inference-sim/substrate/contracts/check"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/stewardship"
)

// DrawsKind is Draws.Kind.
const DrawsKind = "StewardshipDraws"

// Draws is the record of every grid drawn, kept on the branch stewardship-draws (D12). The
// drawing job appends each grid the moment it is drawn (ledger record-draws), before anyone can
// see it, so a draw is never lost or drawn again by a second dispatch, and the budget and the
// used keys are counted from it. A committed grid is valid only as the copy of its recorded
// draw; a grid file nobody recorded is not a draw.
type Draws struct {
	Kind  string             `yaml:"kind"`
	Grids []stewardship.Grid `yaml:"grids"`
}

// LoadDraws reads a draws record. An absent file is the empty record: nothing is drawn yet.
func LoadDraws(path string) (*Draws, error) {
	d := &Draws{Kind: DrawsKind}
	raw, err := os.ReadFile(path)
	if errors.Is(err, os.ErrNotExist) {
		return d, nil
	}
	if err != nil {
		return nil, err
	}
	if err := validate.DecodeStrict(path, raw, d); err != nil {
		return nil, err
	}
	if d.Kind != DrawsKind {
		return nil, fmt.Errorf("%s: kind %q, want %q", path, d.Kind, DrawsKind)
	}
	var errs []error
	for i := range d.Grids {
		if p := d.Grids[i].Validate(); !p.OK() {
			errs = append(errs, fmt.Errorf("%s: grids[%d] %s: %v", path, i, d.Grids[i].ID(), p.All()))
		}
	}
	return d, errors.Join(errs...)
}

// Record appends grids to the record, refusing a grid id already recorded and a second release
// grid of a chip and engine for one release (D12).
func (d *Draws) Record(grids []*stewardship.Grid) error {
	for _, g := range grids {
		for _, r := range d.Grids {
			if r.ID() == g.ID() {
				return fmt.Errorf("grid %s is already recorded; a draw is recorded once", g.ID())
			}
			if g.Type == stewardship.GridRelease && r.Type == g.Type && r.Chip == g.Chip && r.Engine == g.Engine && r.Judges == g.Judges {
				return fmt.Errorf("grid %s: chip %s and engine %s already have release grid %s for %s; a release draws one (D12)", g.ID(), g.Chip, g.Engine, r.ID(), g.Judges)
			}
		}
		d.Grids = append(d.Grids, *g)
	}
	return nil
}

// Drawn returns the recorded release grid of chip and engine for release, or nil.
func (d *Draws) Drawn(chip, engine, release string) *stewardship.Grid {
	for i, r := range d.Grids {
		if r.Type == stewardship.GridRelease && r.Chip == chip && r.Engine == engine && r.Judges == release {
			return &d.Grids[i]
		}
	}
	return nil
}

// checkRecorded refuses each committed grid that is not, field for field, a recorded draw.
func (d *Draws) checkRecorded(files []File, st *Stewards) {
	rec := map[string]*stewardship.Grid{}
	for i := range d.Grids {
		rec[d.Grids[i].ID()] = &d.Grids[i]
	}
	for i := range files {
		f := &files[i]
		if f.Problems == nil {
			continue
		}
		for id, g := range st.grids {
			if f.Rel != GridsDir+"/"+id+".yaml" {
				continue
			}
			if r := rec[id]; r == nil || !reflect.DeepEqual(*r, *g) {
				f.Problems.Field("seal", "grid %s is not the draw the drawing job recorded on the branch stewardship-draws; a grid is committed only as a copy of its recorded draw (D12)", id)
			}
		}
	}
}

// UseDraws makes the record the grids st holds: every job that counts a budget, the used keys
// or the next index, and every input built from grids, reads the draws, never a committed file.
func (s *Stewards) UseDraws(d *Draws) {
	s.grids = map[string]*stewardship.Grid{}
	for i := range d.Grids {
		s.grids[d.Grids[i].ID()] = &d.Grids[i]
	}
}

// Void reports whether g is a release grid whose version never became a published release (no
// cut of t names it): its release was abandoned, so nothing judges it and it is never refused
// for want of a judgment.
func (t *Times) Void(g *stewardship.Grid) bool {
	if g.Type != stewardship.GridRelease || t == nil {
		return false
	}
	for _, c := range t.Cuts {
		if c.Version == g.Judges {
			return false
		}
	}
	return true
}
