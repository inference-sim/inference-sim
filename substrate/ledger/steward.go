package ledger

import (
	"errors"
	"fmt"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/stewardship"
	"github.com/inference-sim/inference-sim/substrate/contracts/vocab"
	"github.com/inference-sim/inference-sim/substrate/validate/steward"
)

// Stewarded declares that a source holds measurements a chip's steward publishes for that
// chip (D12). Every source one steward files for a chip is one source for roles: they share
// one role-key rule, StewardedRoleKey, which names no source, and one rule in ledger.yaml.
type Stewarded struct {
	Chip string `yaml:"chip"`
}

// ReasonNotProspective is why a stewarded unit whose key draws held or anchor takes no role:
// it keeps one only as a prospective unit, measured validly on a grid drawn after the values
// it judges were fixed, and it is not one (D12).
const ReasonNotProspective = "a stewarded unit whose key draws held or anchor and that was not measured validly on a drawn grid takes no role (D12)"

// stewardedKeyFields are a stewarded unit's identifying fields that make its role key: the
// deployment of its measurement space it was measured at (stewardship.Configuration without
// its concurrency). A deployment's concurrencies are near-copies and share one role (§10.2,
// T-D2), as InferenceX and configiq leave concurrency out of their keys.
var stewardedKeyFields = []string{"chip", "engine", "model", "tp", "pp", "dp", "expert_parallel", "workload"}

// SpaceRoleKey is the role key of a configuration of a chip and engine's measurement space:
// the role key a unit measured at it carries. It leaves out the concurrency, so every
// concurrency of one deployment has one key.
func SpaceRoleKey(chip, engine string, c stewardship.Configuration) map[string]any {
	return map[string]any{"chip": chip, "engine": engine, "model": c.Model, "tp": c.Layout.TP, "pp": c.Layout.PP,
		"dp": c.Layout.DP, "expert_parallel": c.Layout.ExpertParallel, "workload": c.Workload}
}

// KeyedConfiguration is a configuration of a space and the identifier of its role key.
type KeyedConfiguration struct {
	Configuration stewardship.Configuration
	RoleKey       string
}

// SpaceRoleKeys enumerates a space's configurations, in the space's order, with their role
// keys.
func SpaceRoleKeys(s *stewardship.Space) ([]KeyedConfiguration, error) {
	var out []KeyedConfiguration
	for _, c := range s.Configurations() {
		id, err := ID(SpaceRoleKey(s.Chip, s.Engine, c))
		if err != nil {
			return nil, err
		}
		out = append(out, KeyedConfiguration{c, id})
	}
	return out, nil
}

// StewardedRoleKey is the role-key rule of the stewarded sources of chip: a unit's role key is
// its deployment, read from its identity, and a unit of another chip is refused.
func StewardedRoleKey(chip string) RoleKeyFunc {
	return func(identity map[string]any) (map[string]any, error) {
		rk := map[string]any{}
		for _, k := range stewardedKeyFields {
			v, ok := identity[k]
			if !ok {
				return nil, fmt.Errorf("a stewarded unit's identity has no %s", k)
			}
			rk[k] = v
		}
		if _, ok := identity["concurrency"]; !ok {
			return nil, errors.New("a stewarded unit's identity has no concurrency")
		}
		if rk["chip"] != chip {
			return nil, fmt.Errorf("a unit of chip %v in a source stewarded for chip %s", rk["chip"], chip)
		}
		// The key leaves the concurrency out, but the unit is a measurement at one.
		if _, ok := identity["concurrency"]; !ok {
			return nil, fmt.Errorf("a stewarded unit's identity has no concurrency")
		}
		return rk, nil
	}
}

// stewardedChips returns, by source id, the chip each stewarded source is declared for.
func (s *Sources) stewardedChips() map[string]string {
	out := map[string]string{}
	for _, src := range s.Sources {
		if src.Stewarded != nil {
			out[src.ID] = src.Stewarded.Chip
		}
	}
	return out
}

// checkStewarded is sources.yaml's check of a stewarded source: it is none of the independent
// sources, and its licence is irrevocable, permits deriving coefficients and redistributing
// what is derived, and states no restriction (LIF-8).
func (src Source) checkStewarded(at string) []error {
	var errs []error
	if src.Stewarded.Chip == "" {
		errs = append(errs, fmt.Errorf("%s.stewarded.chip: required: the chip the steward's measurements are for", at))
	}
	for _, list := range [][]string{HeldSources, AnchorSources, TrainingOnlySources} {
		if contains(list, src.ID) {
			errs = append(errs, fmt.Errorf("%s.stewarded: %s is an independent source and is never stewarded (D9, D12)", at, src.ID))
			break
		}
	}
	if !vocab.LicenceStewardable(src.Licence.SPDX) || len(src.Licence.Restrictions) != 0 {
		errs = append(errs, fmt.Errorf("%s.licence: %q; a stewarded source is under one of %v, with no restriction (LIF-8)", at, src.Licence.SPDX, vocab.StewardableLicences()))
	}
	return errs
}

// checkStewardedRules is ledger.yaml's check of the stewarded sources' rules: no legacy side
// and no left-out units, and one rule for every source of a chip (D12).
func (c *Config) checkStewardedRules() []error {
	var errs []error
	first := map[string]string{}
	for _, src := range sortedKeys(c.stewarded) {
		r, ok := c.Rules[src]
		if !ok {
			continue
		}
		if len(r.Legacy) != 0 || len(r.LeftOut) != 0 {
			errs = append(errs, fmt.Errorf("rules.%s: a stewarded source has cut-points only, no legacy side or left-out units", src))
		}
		chip := c.stewarded[src]
		if f, ok := first[chip]; !ok {
			first[chip] = src
		} else if fmt.Sprint(c.Rules[f]) != fmt.Sprint(r) {
			errs = append(errs, fmt.Errorf("rules.%s: differs from rules.%s; the sources stewarded for chip %s are one source for roles and share one rule (D12)", src, f, chip))
		}
	}
	return errs
}

// checkStewards refuses a stewarded source whose chip no stewardship record covers, and a grid
// whose seed is not the one ledger.yaml records for the partition version the grid names, now
// (seed) or before (past_seeds): no job drew it (D12). The records are in the catalog beside
// the ledger directory.
func checkStewards(st *steward.Stewards, srcs *Sources, cfg *Config) error {
	chips := srcs.stewardedChips()
	var errs []error
	for _, g := range st.Grids() {
		if seed, ok := cfg.seedOf(g.PartitionVersion); !ok {
			errs = append(errs, fmt.Errorf("grid %s: %s records no seed for partition version %d; no job drew it (D12)", g.ID(), FileLedger, g.PartitionVersion))
		} else if g.SeedSHA256 != seed {
			errs = append(errs, fmt.Errorf("grid %s: seed_sha256 %s is not the seed %s records for partition version %d; no job drew it (D12)", g.ID(), g.SeedSHA256, FileLedger, g.PartitionVersion))
		}
	}
	for _, src := range sortedKeys(chips) {
		if _, ok := st.Steward(chips[src]); !ok {
			errs = append(errs, fmt.Errorf("%s: source %s is stewarded for chip %s, which no record under %s covers (LIF-8)", FileSources, src, chips[src], steward.RecordsDir))
		}
	}
	return errors.Join(errs...)
}

// CountNotProspective counts the units of the stewarded sources that take no role because
// their key draws held or anchor and they are not prospective (D12): the count the ledger
// reports among the records it leaves out. It runs where the seed is.
func (a *Assigner) CountNotProspective(units map[string][]Unit) (int, error) {
	n := 0
	for _, src := range sortedKeys(units) {
		if _, ok := a.stewarded[src]; !ok {
			continue
		}
		for i := range units[src] {
			_, why, err := a.assign(src, &units[src][i])
			if err != nil {
				return 0, err
			}
			if why == ReasonNotProspective {
				n++
			}
		}
	}
	return n, nil
}
