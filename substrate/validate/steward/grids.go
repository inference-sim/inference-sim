package steward

import (
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path"
	"path/filepath"
	"sort"

	"github.com/inference-sim/inference-sim/substrate/contracts"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/stewardship"
)

// checkGrids checks each drawn grid: its file name is its id, its space version (of a
// stewarded chip) exists and holds every configuration it draws, the grids of a chip and engine
// are numbered from 1 with no gap, and no candidate has two grids. That a grid is the draw the
// partition secret gives is checked by the jobs that hold the secret (ledger).
func checkGrids(root string, st *Stewards) ([]File, error) {
	rels, err := yamlFiles(root, GridsDir)
	if err != nil {
		return nil, err
	}
	var out []File
	indices := map[string][]int{}
	candidates, releases := map[string]string{}, map[string]string{}
	loaded := map[int]*stewardship.Grid{}
	for _, rel := range rels {
		f := File{Rel: rel}
		g, err := parse(root, rel, contracts.ParseStewardshipGrid)
		if err != nil {
			f.Err = err
			out = append(out, f)
			continue
		}
		f.Problems = g.Validate()
		if path.Base(rel) != g.ID()+".yaml" {
			f.Problems.Field("index", "the file is %s; grid %d of chip %s and engine %s is %s.yaml", path.Base(rel), g.Index, g.Chip, g.Engine, g.ID())
		}
		if sp := st.Space(g.Chip, g.Engine, g.SpaceVersion); sp == nil {
			f.Problems.Field("space_version", "chip %s and engine %s have no space version %d", g.Chip, g.Engine, g.SpaceVersion)
		} else {
			in := map[stewardship.Configuration]bool{}
			for _, c := range sp.Configurations() {
				in[c] = true
			}
			for i, c := range g.Configurations {
				if !in[c] {
					f.Problems.Field(fmt.Sprintf("configurations[%d]", i), "%s is not a configuration of space version %d", c, g.SpaceVersion)
				}
			}
		}
		if g.Type == stewardship.GridRelease {
			k := g.Chip + "/" + g.Engine + "@" + g.Judges
			if other, dup := releases[k]; dup {
				f.Problems.Field("judges", "chip %s and engine %s already have release grid %s for %s; a release draws one (D12)", g.Chip, g.Engine, other, g.Judges)
			}
			releases[k] = g.ID()
		}
		if g.Candidate != "" {
			if other, dup := candidates[g.Candidate]; dup {
				f.Problems.Field("candidate", "%s already has grid %s; a candidate is judged on one grid (D12)", g.Candidate, other)
			}
			candidates[g.Candidate] = g.ID()
		}
		key := g.Chip + "/" + g.Engine
		indices[key] = append(indices[key], g.Index)
		st.grids[g.ID()] = g
		loaded[len(out)] = g
		f.Summary = fmt.Sprintf("%s grid, %d configuration(s), drawn %s", g.Type, len(g.Configurations), g.DrawnAt)
		out = append(out, f)
	}
	for i, g := range loaded {
		if v := firstGap(indices[g.Chip+"/"+g.Engine]); v != 0 && v < g.Index {
			out[i].Problems.Field("index", "chip %s and engine %s have no grid %d; grids count from 1 with no gap", g.Chip, g.Engine, v)
		}
	}
	return out, nil
}

// checkAttempts checks each submission: it is in the directory of its grid, the grid exists,
// and every attempt is at a configuration the grid drew. Whether an attempt is valid (in
// time, numbered, within the bound, with the space's fingerprint) is not a refusal: every
// attempt is submitted, and Status classifies it.
func checkAttempts(root string, st *Stewards) ([]File, error) {
	dirs, err := os.ReadDir(filepath.Join(root, filepath.FromSlash(AttemptsDir)))
	if errors.Is(err, fs.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	var out []File
	for _, d := range dirs {
		if !d.IsDir() {
			return nil, fmt.Errorf("%s/%s: not a directory; %s holds a directory per grid", AttemptsDir, d.Name(), AttemptsDir)
		}
		rels, err := yamlFiles(root, AttemptsDir+"/"+d.Name())
		if err != nil {
			return nil, err
		}
		for _, rel := range rels {
			f := File{Rel: rel}
			a, err := parse(root, rel, contracts.ParseStewardshipAttempts)
			if err != nil {
				f.Err = err
				out = append(out, f)
				continue
			}
			f.Problems = a.Validate()
			if a.Grid != d.Name() {
				f.Problems.Field("grid", "%q, but the file is in the directory of grid %s", a.Grid, d.Name())
			}
			if g := st.grids[a.Grid]; g == nil {
				f.Problems.Field("grid", "no grid %s under %s", a.Grid, GridsDir)
			} else {
				drawn := map[stewardship.Configuration]bool{}
				for _, c := range g.Configurations {
					drawn[c] = true
				}
				for i, x := range a.Attempts {
					if !drawn[x.Configuration] {
						f.Problems.Field(fmt.Sprintf("attempts[%d].configuration", i), "%s is not drawn on grid %s", x.Configuration, a.Grid)
					}
				}
			}
			st.Submissions = append(st.Submissions, Submission{Rel: rel, Attempts: a})
			f.Summary = fmt.Sprintf("%d attempt(s) at grid %s, source %s", len(a.Attempts), a.Grid, a.Source)
			out = append(out, f)
		}
	}
	return out, nil
}

// Records returns each chip's record, by chip.
func (s *Stewards) Records() map[string]*stewardship.Record { return s.byChip }

// Space returns version v of chip and engine's space, or nil.
func (s *Stewards) Space(chip, engine string, v int) *stewardship.Space {
	for _, sp := range s.spaces[chip+"/"+engine] {
		if sp.Version == v {
			return sp
		}
	}
	return nil
}

// InForce returns the latest version of each space, sorted by chip and engine.
func (s *Stewards) InForce() []*stewardship.Space {
	var out []*stewardship.Space
	for _, k := range sortedKeys(s.spaces) {
		vs := s.spaces[k]
		out = append(out, vs[len(vs)-1])
	}
	return out
}

// Grids returns the grids, sorted by chip, engine and index.
func (s *Stewards) Grids() []*stewardship.Grid {
	var out []*stewardship.Grid
	for _, g := range s.grids {
		out = append(out, g)
	}
	sort.Slice(out, func(i, j int) bool {
		a, b := out[i], out[j]
		if a.Chip != b.Chip {
			return a.Chip < b.Chip
		}
		if a.Engine != b.Engine {
			return a.Engine < b.Engine
		}
		return a.Index < b.Index
	})
	return out
}

// Grid returns the grid with id, or nil.
func (s *Stewards) Grid(id string) *stewardship.Grid { return s.grids[id] }

func sortedKeys[V any](m map[string]V) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}
