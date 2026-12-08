package harness

import (
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/core/build"
	"github.com/inference-sim/inference-sim/engines/vllm/core/kernelmodel"
)

// A run that left block_size unstated used the default of the vLLM release it ran. Releases
// before the pin's default change (vLLM 0.33.0 and earlier) selected 16 where the pin selects 64
// (#2678), so scoring such a point at the pin's value simulates a deployment nobody ran. The
// scored point must take the size the recorded release selects, say so as resolved, and where
// the release is unknown name the substitution rather than present the pin's value as resolved.
func TestAnUnstatedBlockSizeTakesTheRecordedReleasesSelection(t *testing.T) {
	// Score as a run does: the pin's own table, not the recorded one TestMain installs for the
	// shipped-scenario tests.
	restorePinBlockSizes()
	t.Cleanup(func() { restorePinBlockSizes = kernelmodel.ReadBlockSizeTableAsRecorded() })

	sw := committedSweep("vllm")
	m, err := kernelmodel.Open(sw.Scenario, testRepos())
	if err != nil {
		t.Fatal(err)
	}
	stated, err := build.StatedRunSettings(m)
	if err != nil {
		t.Fatal(err)
	}
	if stated.BlockSize != 64 {
		t.Fatalf("fixture: the pin resolves this unstated block_size to %d, want 64 (the case under test)", stated.BlockSize)
	}
	at := func(version string) PointConfig {
		set := &EngineSettingSet{Settings: []SweepSettings{{Scenario: sw.Scenario, Label: sw.Label,
			ByConcurrency: map[string]*PointSettings{"4": {Resolved: ResolvedSettings{EngineVersion: version}}}}}}
		return resolveAdmission(sw, 4, stated, build.StatedBlockSize(m), m.ExtensibleKVCache(), m.Deployment(), set)
	}
	for _, tc := range []struct {
		version string
		want    int
		from    SettingSource
	}{
		{"0.18.0", 16, SourceResolved},
		{"0.22.0", 16, SourceResolved},
		{"0.33.0", 16, SourceResolved},
		{"0.34.0", 64, SourceResolved},
		{"", 64, SourceScenario}, // release unknown: the pin's value, named as a substitution
	} {
		got := at(tc.version)
		if got.BlockSize != tc.want || got.BlockFrom != tc.from {
			t.Errorf("engine %q: block_size %d (%s), want %d (%s)", tc.version, got.BlockSize, got.BlockFrom, tc.want, tc.from)
		}
	}
	// A run that passed block_size is simulated with it, whatever the release selects.
	bs := 32
	set := &EngineSettingSet{Settings: []SweepSettings{{Scenario: sw.Scenario, Label: sw.Label,
		ByConcurrency: map[string]*PointSettings{"4": {Passed: PassedSettings{BlockSize: &bs},
			Resolved: ResolvedSettings{EngineVersion: "0.22.0"}}}}}}
	if got := resolveAdmission(sw, 4, stated, build.StatedBlockSize(m), m.ExtensibleKVCache(), m.Deployment(), set); got.BlockSize != 32 || got.BlockFrom != SourceMeasured {
		t.Errorf("passed block_size: %d (%s), want 32 (measured)", got.BlockSize, got.BlockFrom)
	}
}
