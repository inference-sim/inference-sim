package steward

import (
	"errors"
	"fmt"
	"os"
	"reflect"
	"strings"
	"time"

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
	// Answers name the release grid that answered each request for one (catalog/stewardship/
	// requests): a request is answered once, and every release grid answers at least one.
	Answers []Answer `yaml:"answers,omitempty"`
}

// Answer is the release grid that answered a request.
type Answer struct {
	Request string `yaml:"request" json:"request"`
	Grid    string `yaml:"grid" json:"grid"`
}

// Answered reports whether request is answered, and by which grid.
func (d *Draws) Answered(request string) (string, bool) {
	for _, a := range d.Answers {
		if a.Request == request {
			return a.Grid, true
		}
	}
	return "", false
}

// checkAnswers refuses a request answered twice, an answer by no recorded release grid of the
// request's chip and engine, and a release grid that answers no request.
func (d *Draws) checkAnswers() error {
	grids := map[string]*stewardship.Grid{}
	for i := range d.Grids {
		grids[d.Grids[i].ID()] = &d.Grids[i]
	}
	var errs []error
	seen, answering := map[string]bool{}, map[string]bool{}
	for _, a := range d.Answers {
		g := grids[a.Grid]
		switch {
		case seen[a.Request]:
			errs = append(errs, fmt.Errorf("request %s is answered twice; a request is answered once (D12)", a.Request))
		case g == nil || g.Type != stewardship.GridRelease || !strings.HasPrefix(a.Request, g.Chip+"-"+g.Engine+"-"):
			errs = append(errs, fmt.Errorf("request %s is answered by %s, which is no recorded release grid of its chip and engine", a.Request, a.Grid))
		}
		seen[a.Request], answering[a.Grid] = true, true
	}
	for _, g := range d.Grids {
		if g.Type == stewardship.GridRelease && !answering[g.ID()] {
			errs = append(errs, fmt.Errorf("release grid %s answers no request; a release grid is drawn only on request (D12)", g.ID()))
		}
	}
	return errors.Join(errs...)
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
	if err := d.checkAnswers(); err != nil {
		errs = append(errs, fmt.Errorf("%s: %w", path, err))
	}
	return d, errors.Join(errs...)
}

// Record appends grids and answers to the record, refusing a grid id already recorded, a second
// release grid of a chip and engine for one release, and answers checkAnswers refuses (D12).
func (d *Draws) Record(grids []*stewardship.Grid, answers []Answer) error {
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
	d.Answers = append(d.Answers, answers...)
	if err := d.checkAnswers(); err != nil {
		d.Grids, d.Answers = d.Grids[:len(d.Grids)-len(grids)], d.Answers[:len(d.Answers)-len(answers)]
		return err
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

// Newest returns the version of the release published last, "" with none.
func (t *Times) Newest() string {
	var v string
	var last time.Time
	for _, c := range t.Cuts {
		if at, err := utc(c.At); err == nil && (v == "" || at.After(last)) {
			v, last = c.Version, at
		}
	}
	return v
}
