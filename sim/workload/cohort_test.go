package workload

import (
	"fmt"
	"math"
	"reflect"
	"strings"
	"testing"

	"gopkg.in/yaml.v3"
)

func TestSpikeSpec_YAMLParsing_WithTraceRate_ParsesCorrectly(t *testing.T) {
	yamlStr := `
spike:
  start_time_us: 300000000
  duration_us: 600000000
  trace_rate: 7.6
`
	var result struct {
		Spike *SpikeSpec `yaml:"spike"`
	}
	err := yaml.Unmarshal([]byte(yamlStr), &result)
	if err != nil {
		t.Fatalf("failed to parse YAML: %v", err)
	}
	if result.Spike == nil {
		t.Fatal("Spike is nil")
	}
	if result.Spike.TraceRate == nil {
		t.Fatal("TraceRate is nil; expected non-nil pointer")
	}
	if *result.Spike.TraceRate != 7.6 {
		t.Errorf("TraceRate = %v; expected 7.6", *result.Spike.TraceRate)
	}
}

func TestSpikeSpec_YAMLParsing_WithoutTraceRate_IsNil(t *testing.T) {
	yamlStr := `
spike:
  start_time_us: 300000000
  duration_us: 600000000
`
	var result struct {
		Spike *SpikeSpec `yaml:"spike"`
	}
	err := yaml.Unmarshal([]byte(yamlStr), &result)
	if err != nil {
		t.Fatalf("failed to parse YAML: %v", err)
	}
	if result.Spike == nil {
		t.Fatal("Spike is nil")
	}
	if result.Spike.TraceRate != nil {
		t.Errorf("TraceRate = %v; expected nil (omitempty)", *result.Spike.TraceRate)
	}
}

func TestSpikeWindow_WithTraceRate_PropagatesField(t *testing.T) {
	rate := 7.6
	spec := &SpikeSpec{
		StartTimeUs: 300000000,
		DurationUs:  600000000,
		TraceRate:   &rate,
	}
	window := spikeWindow(spec)
	if window.TraceRate == nil {
		t.Fatal("ActiveWindow.TraceRate is nil; expected propagated value")
	}
	if *window.TraceRate != 7.6 {
		t.Errorf("ActiveWindow.TraceRate = %v; expected 7.6", *window.TraceRate)
	}
	if window.StartUs != 300000000 {
		t.Errorf("StartUs = %v; expected 300000000", window.StartUs)
	}
	if window.EndUs != 900000000 {
		t.Errorf("EndUs = %v; expected 900000000", window.EndUs)
	}
}

func TestSpikeWindow_WithoutTraceRate_LeavesNil(t *testing.T) {
	spec := &SpikeSpec{
		StartTimeUs: 300000000,
		DurationUs:  600000000,
		TraceRate:   nil,
	}
	window := spikeWindow(spec)
	if window.TraceRate != nil {
		t.Errorf("ActiveWindow.TraceRate = %v; expected nil", *window.TraceRate)
	}
}

func TestExpandCohorts_SpikeTraceRate_DividedByPopulation(t *testing.T) {
	rate := 7.6
	spec := &WorkloadSpec{
		Version:       "2",
		AggregateRate: 0, // Absolute mode
		Cohorts: []CohortSpec{
			{
				ID:           "midnight-critical",
				Population:   7,
				RateFraction: 0.089,
				Arrival:      ArrivalSpec{Process: "poisson"},
				InputDist:    DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 100, "std_dev": 10, "min": 1, "max": 200}},
				OutputDist:   DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 50, "std_dev": 5, "min": 1, "max": 100}},
				Spike:        &SpikeSpec{StartTimeUs: 300000000, DurationUs: 600000000, TraceRate: &rate},
			},
		},
	}
	expanded := ExpandCohorts(spec.Cohorts)
	if len(expanded) != 7 {
		t.Fatalf("expected 7 clients; got %d", len(expanded))
	}
	// Each client should get 7.6 / 7 = 1.086 (approximately)
	for i, client := range expanded {
		if client.Lifecycle == nil || len(client.Lifecycle.Windows) == 0 {
			t.Fatalf("client %d has no lifecycle windows", i)
		}
		window := client.Lifecycle.Windows[0]
		if window.TraceRate == nil {
			t.Fatalf("client %d window TraceRate is nil", i)
		}
		actualRate := *window.TraceRate
		// Allow floating point tolerance
		if actualRate < 1.085 || actualRate > 1.087 {
			t.Errorf("client %d: TraceRate = %v; expected ~1.086 (7.6/7)", i, actualRate)
		}
	}

	// Rate conservation invariant: sum of per-client rates must equal cohort rate
	var sumRates float64
	for _, client := range expanded {
		sumRates += *client.Lifecycle.Windows[0].TraceRate
	}
	if math.Abs(sumRates-7.6) > 1e-9 {
		t.Errorf("rate conservation: sum of per-client rates = %v; expected 7.6 (cohort TraceRate)", sumRates)
	}
}

func TestValidation_AbsoluteMode_CohortWithSpikeTraceRate_Passes(t *testing.T) {
	rate := 7.6
	spec := &WorkloadSpec{
		Version:       "2",
		AggregateRate: 0, // Absolute mode
		Cohorts: []CohortSpec{
			{
				ID:           "midnight-critical",
				Population:   7,
				RateFraction: 0.089,
				Arrival:      ArrivalSpec{Process: "poisson"},
				InputDist:    DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 100, "std_dev": 10, "min": 1, "max": 200}},
				OutputDist:   DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 50, "std_dev": 5, "min": 1, "max": 100}},
				Spike:        &SpikeSpec{StartTimeUs: 300000000, DurationUs: 600000000, TraceRate: &rate},
			},
		},
	}
	err := spec.Validate()
	if err != nil {
		t.Errorf("expected validation to pass; got error: %v", err)
	}
}

func TestValidation_AbsoluteMode_CohortWithoutSpikeTraceRate_Fails(t *testing.T) {
	spec := &WorkloadSpec{
		Version:       "2",
		AggregateRate: 0, // Absolute mode
		Cohorts: []CohortSpec{
			{
				ID:           "test",
				Population:   7,
				RateFraction: 0.089,
				Arrival:      ArrivalSpec{Process: "poisson"},
				InputDist:    DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 100, "std_dev": 10, "min": 1, "max": 200}},
				OutputDist:   DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 50, "std_dev": 5, "min": 1, "max": 100}},
				Spike:        &SpikeSpec{StartTimeUs: 300000000, DurationUs: 600000000}, // No TraceRate
			},
		},
	}
	err := spec.Validate()
	if err == nil {
		t.Fatal("expected validation to fail for cohort without spike trace_rate in absolute mode")
	}
	if !strings.Contains(err.Error(), "spike without trace_rate") {
		t.Errorf("unexpected error message: %v", err)
	}
}

func TestValidation_AbsoluteMode_CohortWithDiurnal_ReturnsError(t *testing.T) {
	spec := &WorkloadSpec{
		Version:       "2",
		AggregateRate: 0, // Absolute mode
		Cohorts: []CohortSpec{
			{
				ID:           "test",
				Population:   5,
				RateFraction: 0.089,
				Arrival:      ArrivalSpec{Process: "poisson"},
				InputDist:    DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 100, "std_dev": 10, "min": 1, "max": 200}},
				OutputDist:   DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 50, "std_dev": 5, "min": 1, "max": 100}},
				Diurnal:      &DiurnalSpec{PeakHour: 14, PeakToTroughRatio: 2.0}, // Diurnal not supported in absolute mode
			},
		},
	}
	err := spec.Validate()
	if err == nil {
		t.Fatal("expected error for diurnal cohort in absolute mode (not yet supported)")
	}
	if !strings.Contains(err.Error(), "diurnal pattern") {
		t.Errorf("expected error about diurnal pattern; got: %v", err)
	}
}

func TestCohortValidation_ZeroPopulation_ReturnsError(t *testing.T) {
	spec := &WorkloadSpec{
		Version:       "2",
		AggregateRate: 10.0,
		Cohorts: []CohortSpec{
			{
				ID: "test", Population: 0, RateFraction: 1.0,
				Arrival:    ArrivalSpec{Process: "poisson"},
				InputDist:  DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 100, "std_dev": 10, "min": 1, "max": 200}},
				OutputDist: DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 50, "std_dev": 5, "min": 1, "max": 100}},
			},
		},
	}
	err := spec.Validate()
	if err == nil {
		t.Fatal("expected error for zero population cohort")
	}
	if !strings.Contains(err.Error(), "population must be positive") {
		t.Errorf("unexpected error: %v", err)
	}
}

func TestCohortValidation_PeakToTroughLessThanOne_ReturnsError(t *testing.T) {
	spec := &WorkloadSpec{
		Version:       "2",
		AggregateRate: 10.0,
		Cohorts: []CohortSpec{
			{
				ID: "test", Population: 5, RateFraction: 1.0,
				Arrival:    ArrivalSpec{Process: "poisson"},
				InputDist:  DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 100, "std_dev": 10, "min": 1, "max": 200}},
				OutputDist: DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 50, "std_dev": 5, "min": 1, "max": 100}},
				Diurnal:    &DiurnalSpec{PeakHour: 14, PeakToTroughRatio: 0.5},
			},
		},
	}
	err := spec.Validate()
	if err == nil {
		t.Fatal("expected error for peak_to_trough_ratio < 1.0")
	}
	if !strings.Contains(err.Error(), "peak_to_trough_ratio must be") {
		t.Errorf("unexpected error: %v", err)
	}
}

func TestCohortValidation_ValidCohort_NoError(t *testing.T) {
	spec := &WorkloadSpec{
		Version:       "2",
		AggregateRate: 10.0,
		Cohorts: []CohortSpec{
			{
				ID: "valid", Population: 10, RateFraction: 1.0,
				Arrival:    ArrivalSpec{Process: "poisson"},
				InputDist:  DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 100, "std_dev": 10, "min": 1, "max": 200}},
				OutputDist: DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 50, "std_dev": 5, "min": 1, "max": 100}},
				Diurnal:    &DiurnalSpec{PeakHour: 14, PeakToTroughRatio: 4.0},
			},
		},
	}
	err := spec.Validate()
	if err != nil {
		t.Fatalf("unexpected validation error: %v", err)
	}
}

func TestCohortValidation_DrainZeroRamp_ReturnsError(t *testing.T) {
	spec := &WorkloadSpec{
		Version:       "2",
		AggregateRate: 10.0,
		Cohorts: []CohortSpec{
			{
				ID: "test", Population: 5, RateFraction: 1.0,
				Arrival:    ArrivalSpec{Process: "poisson"},
				InputDist:  DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 100, "std_dev": 10, "min": 1, "max": 200}},
				OutputDist: DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 50, "std_dev": 5, "min": 1, "max": 100}},
				Drain:      &DrainSpec{StartTimeUs: 1000000, RampDurationUs: 0},
			},
		},
	}
	err := spec.Validate()
	if err == nil {
		t.Fatal("expected error for zero drain ramp duration")
	}
}

// --- Expansion tests ---

func TestExpandCohorts_Determinism_SameSeedSameOutput(t *testing.T) {
	// GIVEN a cohort spec with seed=42
	cohorts := []CohortSpec{
		{
			ID: "workers", Population: 5, RateFraction: 1.0,
			TenantID: "t1", SLOClass: "standard",
			Arrival:    ArrivalSpec{Process: "poisson"},
			InputDist:  DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 100, "std_dev": 10, "min": 1, "max": 200}},
			OutputDist: DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 50, "std_dev": 5, "min": 1, "max": 100}},
		},
	}

	// WHEN expanded twice with the same seed
	result1 := ExpandCohorts(cohorts)
	result2 := ExpandCohorts(cohorts)

	// THEN both expansions produce byte-identical client lists
	if !reflect.DeepEqual(result1, result2) {
		t.Fatal("cohort expansion is not deterministic: two expansions with same seed differ")
	}
	if len(result1) != 5 {
		t.Errorf("expected 5 expanded clients, got %d", len(result1))
	}
}

func TestExpandCohorts_ClientIDsUnique(t *testing.T) {
	cohorts := []CohortSpec{
		{
			ID: "group-a", Population: 3, RateFraction: 1.0,
			Arrival:    ArrivalSpec{Process: "poisson"},
			InputDist:  DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 100, "std_dev": 10, "min": 1, "max": 200}},
			OutputDist: DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 50, "std_dev": 5, "min": 1, "max": 100}},
		},
	}
	result := ExpandCohorts(cohorts)
	ids := make(map[string]bool)
	for _, c := range result {
		if ids[c.ID] {
			t.Errorf("duplicate client ID: %s", c.ID)
		}
		ids[c.ID] = true
	}
}

func TestExpandCohorts_EmptyList_ReturnsEmpty(t *testing.T) {
	result := ExpandCohorts(nil)
	if len(result) != 0 {
		t.Errorf("expected 0 clients, got %d", len(result))
	}
}

func TestExpandCohorts_FieldInheritance(t *testing.T) {
	cohorts := []CohortSpec{
		{
			ID: "inherited", Population: 2, RateFraction: 1.0,
			TenantID: "tenant-x", SLOClass: "critical", Model: "model-y",
			Arrival:    ArrivalSpec{Process: "constant"},
			InputDist:  DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 100, "std_dev": 10, "min": 1, "max": 200}},
			OutputDist: DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 50, "std_dev": 5, "min": 1, "max": 100}},
			Streaming:  true,
		},
	}
	result := ExpandCohorts(cohorts)
	for _, c := range result {
		if c.TenantID != "tenant-x" {
			t.Errorf("client %s: TenantID = %q, want %q", c.ID, c.TenantID, "tenant-x")
		}
		if c.SLOClass != "critical" {
			t.Errorf("client %s: SLOClass = %q, want %q", c.ID, c.SLOClass, "critical")
		}
		if c.Model != "model-y" {
			t.Errorf("client %s: Model = %q, want %q", c.ID, c.Model, "model-y")
		}
		if !c.Streaming {
			t.Errorf("client %s: Streaming = false, want true", c.ID)
		}
	}
}

func TestExpandCohorts_DiurnalPattern_ProducesLifecycleWindows(t *testing.T) {
	cohorts := []CohortSpec{
		{
			ID: "diurnal", Population: 1, RateFraction: 1.0,
			Arrival:    ArrivalSpec{Process: "poisson"},
			InputDist:  DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 100, "std_dev": 10, "min": 1, "max": 200}},
			OutputDist: DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 50, "std_dev": 5, "min": 1, "max": 100}},
			Diurnal:    &DiurnalSpec{PeakHour: 14, PeakToTroughRatio: 4.0},
		},
	}
	result := ExpandCohorts(cohorts)
	if len(result) != 1 {
		t.Fatalf("expected 1 client, got %d", len(result))
	}
	if result[0].Lifecycle == nil {
		t.Fatal("expected lifecycle windows for diurnal cohort")
	}
	if len(result[0].Lifecycle.Windows) != 24 {
		t.Errorf("expected 24 hourly windows, got %d", len(result[0].Lifecycle.Windows))
	}
	// Verify peak hour window is larger than trough hour window
	peakWindow := result[0].Lifecycle.Windows[14]
	troughWindow := result[0].Lifecycle.Windows[2]
	peakDuration := peakWindow.EndUs - peakWindow.StartUs
	troughDuration := troughWindow.EndUs - troughWindow.StartUs
	if peakDuration <= troughDuration {
		t.Errorf("peak window duration (%d) should be > trough window duration (%d)", peakDuration, troughDuration)
	}
}

func TestExpandCohorts_SpikePattern_ProducesLifecycleWindow(t *testing.T) {
	cohorts := []CohortSpec{
		{
			ID: "spiked", Population: 1, RateFraction: 1.0,
			Arrival:    ArrivalSpec{Process: "poisson"},
			InputDist:  DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 100, "std_dev": 10, "min": 1, "max": 200}},
			OutputDist: DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 50, "std_dev": 5, "min": 1, "max": 100}},
			Spike:      &SpikeSpec{StartTimeUs: 1_000_000, DurationUs: 500_000},
		},
	}
	result := ExpandCohorts(cohorts)
	if result[0].Lifecycle == nil {
		t.Fatal("expected lifecycle for spike cohort")
	}
	// Should have a window covering [1_000_000, 1_500_000]
	found := false
	for _, w := range result[0].Lifecycle.Windows {
		if w.StartUs == 1_000_000 && w.EndUs == 1_500_000 {
			found = true
			break
		}
	}
	if !found {
		t.Error("expected spike window [1000000, 1500000] not found in lifecycle")
	}
}

func TestExpandCohorts_DrainPattern_ProducesRampDownWindows(t *testing.T) {
	cohorts := []CohortSpec{
		{
			ID: "draining", Population: 1, RateFraction: 1.0,
			Arrival:    ArrivalSpec{Process: "poisson"},
			InputDist:  DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 100, "std_dev": 10, "min": 1, "max": 200}},
			OutputDist: DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 50, "std_dev": 5, "min": 1, "max": 100}},
			Drain:      &DrainSpec{StartTimeUs: 1_000_000, RampDurationUs: 1_000_000},
		},
	}
	result := ExpandCohorts(cohorts)
	if result[0].Lifecycle == nil {
		t.Fatal("expected lifecycle for drain cohort")
	}
	// Should have pre-drain window + 10 ramp segments = 11 windows
	if len(result[0].Lifecycle.Windows) != 11 {
		t.Errorf("expected 11 windows (1 pre-drain + 10 ramp segments), got %d", len(result[0].Lifecycle.Windows))
	}
	// Last ramp segment should be very short (approaching zero)
	lastWindow := result[0].Lifecycle.Windows[len(result[0].Lifecycle.Windows)-1]
	lastDuration := lastWindow.EndUs - lastWindow.StartUs
	firstRampWindow := result[0].Lifecycle.Windows[1]
	firstRampDuration := firstRampWindow.EndUs - firstRampWindow.StartUs
	if lastDuration >= firstRampDuration {
		t.Errorf("last ramp segment (%d) should be shorter than first (%d)", lastDuration, firstRampDuration)
	}
}

func TestGenerateRequests_WithCohorts_MergesWithExplicitClients(t *testing.T) {
	// GIVEN a spec with 1 explicit client + 1 cohort (population=3)
	spec := &WorkloadSpec{
		Version:       "2",
		Seed:          42,
		AggregateRate: 10.0,
		Clients: []ClientSpec{
			{
				ID: "explicit", RateFraction: 0.5,
				Arrival:    ArrivalSpec{Process: "constant"},
				InputDist:  DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 100, "std_dev": 10, "min": 1, "max": 200}},
				OutputDist: DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 50, "std_dev": 5, "min": 1, "max": 100}},
			},
		},
		Cohorts: []CohortSpec{
			{
				ID: "cohort", Population: 3, RateFraction: 0.5,
				Arrival:    ArrivalSpec{Process: "constant"},
				InputDist:  DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 100, "std_dev": 10, "min": 1, "max": 200}},
				OutputDist: DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 50, "std_dev": 5, "min": 1, "max": 100}},
			},
		},
	}

	// WHEN generating requests over a short horizon
	requests, err := generateRequests(spec, 10_000_000, 50)
	if err != nil {
		t.Fatalf("GenerateRequests failed: %v", err)
	}

	// THEN requests are generated (merged from explicit + cohort clients)
	if len(requests) == 0 {
		t.Fatal("expected non-empty request list")
	}
	// Requests must be sorted by arrival time (INV-5 causality)
	for i := 1; i < len(requests); i++ {
		if requests[i].ArrivalTime < requests[i-1].ArrivalTime {
			t.Errorf("requests not sorted: request[%d].ArrivalTime=%d < request[%d].ArrivalTime=%d",
				i, requests[i].ArrivalTime, i-1, requests[i-1].ArrivalTime)
		}
	}
}

// --- PrefixGroup per-member uniqueness tests ---

func TestExpandCohorts_PrefixGroup_EachMemberGetsUniqueGroup(t *testing.T) {
	// GIVEN a cohort with prefix_group "session", prefix_sharing "per_member", and population 4
	cohorts := []CohortSpec{
		{
			ID: "code-gen", Population: 4, RateFraction: 1.0,
			PrefixGroup:   "session",
			PrefixSharing: "per_member",
			Arrival:       ArrivalSpec{Process: "poisson"},
			InputDist:     DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 100, "std_dev": 10, "min": 1, "max": 200}},
			OutputDist:    DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 50, "std_dev": 5, "min": 1, "max": 100}},
		},
	}

	// WHEN expanded
	result := ExpandCohorts(cohorts)

	// THEN each member has a non-empty and distinct prefix group
	if len(result) != 4 {
		t.Fatalf("expected 4 clients, got %d", len(result))
	}
	groups := make(map[string]bool)
	for _, c := range result {
		if c.PrefixGroup == "" {
			t.Errorf("client %s has empty PrefixGroup; expected non-empty", c.ID)
		}
		if groups[c.PrefixGroup] {
			t.Errorf("duplicate PrefixGroup %q in expanded clients", c.PrefixGroup)
		}
		groups[c.PrefixGroup] = true
	}
	if len(groups) != 4 {
		t.Errorf("expected 4 distinct prefix groups, got %d: %v", len(groups), groups)
	}
}

func TestExpandCohorts_PrefixGroup_NamePattern(t *testing.T) {
	// GIVEN a cohort with PrefixGroup "ctx", PrefixSharing "per_member", and population 3
	cohorts := []CohortSpec{
		{
			ID: "chat", Population: 3, RateFraction: 1.0,
			PrefixGroup:   "ctx",
			PrefixSharing: "per_member",
			Arrival:       ArrivalSpec{Process: "poisson"},
			InputDist:     DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 100, "std_dev": 10, "min": 1, "max": 200}},
			OutputDist:    DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 50, "std_dev": 5, "min": 1, "max": 100}},
		},
	}

	// WHEN expanded
	result := ExpandCohorts(cohorts)

	// THEN each member's prefix group follows the "<prefix_group>-<j>" pattern
	for i, c := range result {
		want := fmt.Sprintf("ctx-%d", i)
		if c.PrefixGroup != want {
			t.Errorf("member %d: PrefixGroup = %q; want %q", i, c.PrefixGroup, want)
		}
	}
}

func TestExpandCohorts_NoPrefixGroup_RemainsEmpty(t *testing.T) {
	// GIVEN a cohort without a prefix_group
	cohorts := []CohortSpec{
		{
			ID: "no-prefix", Population: 3, RateFraction: 1.0,
			// PrefixGroup intentionally not set
			Arrival:    ArrivalSpec{Process: "poisson"},
			InputDist:  DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 100, "std_dev": 10, "min": 1, "max": 200}},
			OutputDist: DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 50, "std_dev": 5, "min": 1, "max": 100}},
		},
	}

	// WHEN expanded
	result := ExpandCohorts(cohorts)

	// THEN each member has an empty PrefixGroup (no unintended groups created)
	for _, c := range result {
		if c.PrefixGroup != "" {
			t.Errorf("client %s: PrefixGroup = %q; expected empty", c.ID, c.PrefixGroup)
		}
	}
}

func TestExpandCohorts_PrefixSharing_SharedDefault_AllMembersShareGroup(t *testing.T) {
	// GIVEN a cohort with prefix_group and no prefix_sharing (or "shared")
	for _, tc := range []struct {
		name          string
		prefixSharing string
	}{
		{"omitted", ""},
		{"explicit shared", "shared"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cohorts := []CohortSpec{
				{
					ID: "system-prompt", Population: 4, RateFraction: 1.0,
					PrefixGroup:   "global-system-prompt",
					PrefixSharing: tc.prefixSharing,
					Arrival:       ArrivalSpec{Process: "poisson"},
					InputDist:     DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 100, "std_dev": 10, "min": 1, "max": 200}},
					OutputDist:    DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 50, "std_dev": 5, "min": 1, "max": 100}},
				},
			}

			// WHEN expanded
			result := ExpandCohorts(cohorts)

			// THEN all members share the same PrefixGroup (backward-compatible behavior)
			for _, c := range result {
				if c.PrefixGroup != "global-system-prompt" {
					t.Errorf("client %s: PrefixGroup = %q; want %q (shared mode)", c.ID, c.PrefixGroup, "global-system-prompt")
				}
			}
		})
	}
}

func TestCohortValidation_PrefixSharing_InvalidValue_ReturnsError(t *testing.T) {
	// GIVEN a cohort with an unrecognised prefix_sharing value
	spec := &WorkloadSpec{
		Version:       "2",
		AggregateRate: 10.0,
		Cohorts: []CohortSpec{
			{
				ID: "test", Population: 3, RateFraction: 1.0,
				PrefixGroup:   "ctx",
				PrefixSharing: "broadcast", // invalid
				Arrival:       ArrivalSpec{Process: "poisson"},
				InputDist:     DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 100, "std_dev": 10, "min": 1, "max": 200}},
				OutputDist:    DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 50, "std_dev": 5, "min": 1, "max": 100}},
			},
		},
	}

	// WHEN validated
	err := spec.Validate()

	// THEN an error is returned mentioning prefix_sharing
	if err == nil {
		t.Fatal("expected error for invalid prefix_sharing value")
	}
	if !strings.Contains(err.Error(), "prefix_sharing") {
		t.Errorf("expected error about prefix_sharing; got: %v", err)
	}
}

func TestCohortValidation_PrefixSharing_PerMemberWithoutPrefixGroup_ReturnsError(t *testing.T) {
	// GIVEN a cohort with prefix_sharing "per_member" but no prefix_group
	spec := &WorkloadSpec{
		Version:       "2",
		AggregateRate: 10.0,
		Cohorts: []CohortSpec{
			{
				ID:            "test",
				Population:    3,
				RateFraction:  1.0,
				PrefixSharing: "per_member",
				Arrival:       ArrivalSpec{Process: "poisson"},
				InputDist:     DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 100, "std_dev": 10, "min": 1, "max": 200}},
				OutputDist:    DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 50, "std_dev": 5, "min": 1, "max": 100}},
			},
		},
	}

	// WHEN validated
	err := spec.Validate()

	// THEN an error is returned mentioning prefix_group
	if err == nil {
		t.Fatal("expected error for per_member without prefix_group")
	}
	if !strings.Contains(err.Error(), "prefix_group") {
		t.Errorf("expected error mentioning prefix_group; got: %v", err)
	}
}

func TestCohortSpec_YAML_PrefixSharing_RoundTrip(t *testing.T) {
	// GIVEN a YAML cohort spec with prefix_sharing: per_member
	yamlStr := `
version: "2"
aggregate_rate: 10.0
cohorts:
  - id: chat-users
    population: 5
    rate_fraction: 1.0
    prefix_group: session-ctx
    prefix_sharing: per_member
    arrival:
      process: poisson
    input_distribution:
      type: gaussian
      params:
        mean: 100
        std_dev: 10
        min: 1
        max: 200
    output_distribution:
      type: gaussian
      params:
        mean: 50
        std_dev: 5
        min: 1
        max: 100
`
	// WHEN decoded with strict YAML (R10: KnownFields)
	var spec WorkloadSpec
	decoder := yaml.NewDecoder(strings.NewReader(yamlStr))
	decoder.KnownFields(true)
	if err := decoder.Decode(&spec); err != nil {
		t.Fatalf("YAML parse failed: %v", err)
	}

	// THEN PrefixSharing is preserved
	if len(spec.Cohorts) != 1 {
		t.Fatalf("expected 1 cohort, got %d", len(spec.Cohorts))
	}
	if spec.Cohorts[0].PrefixSharing != "per_member" {
		t.Errorf("PrefixSharing = %q; want %q", spec.Cohorts[0].PrefixSharing, "per_member")
	}
}

func TestGenerateRequests_CohortPerMember_EachMemberHasDistinctPrefixTokens(t *testing.T) {
	// GIVEN a workload spec with a per_member cohort (population 3, prefix_length 32)
	spec := &WorkloadSpec{
		Version:       "2",
		Seed:          42,
		AggregateRate: 10.0,
		Cohorts: []CohortSpec{
			{
				ID:            "interactive-chat",
				Population:    3,
				RateFraction:  1.0,
				PrefixGroup:   "session",
				PrefixSharing: "per_member",
				PrefixLength:  32,
				Arrival:       ArrivalSpec{Process: "constant"},
				InputDist:     DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 100, "std_dev": 10, "min": 1, "max": 200}},
				OutputDist:    DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 50, "std_dev": 5, "min": 1, "max": 100}},
			},
		},
	}

	// WHEN requests are generated
	requests, err := generateRequests(spec, 5_000_000, 50)
	if err != nil {
		t.Fatalf("GenerateRequests failed: %v", err)
	}
	if len(requests) == 0 {
		t.Fatal("expected non-empty request list")
	}

	// THEN requests carry 3 distinct PrefixGroup values (one per member)
	groups := make(map[string]bool)
	for _, r := range requests {
		if r.PrefixGroup != "" {
			groups[r.PrefixGroup] = true
		}
	}
	if len(groups) != 3 {
		t.Errorf("expected 3 distinct PrefixGroup values (one per member), got %d: %v", len(groups), groups)
	}
}

func TestExpandCohorts_PrefixGroup_PerMember_SingleMember_GetsIndexedGroup(t *testing.T) {
	// GIVEN a cohort with per_member and population 1
	cohorts := []CohortSpec{
		{
			ID: "solo", Population: 1, RateFraction: 1.0,
			PrefixGroup:   "ctx",
			PrefixSharing: "per_member",
			Arrival:       ArrivalSpec{Process: "poisson"},
			InputDist:     DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 100, "std_dev": 10, "min": 1, "max": 200}},
			OutputDist:    DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 50, "std_dev": 5, "min": 1, "max": 100}},
		},
	}

	// WHEN expanded
	result := ExpandCohorts(cohorts)

	// THEN the single member gets "ctx-0" (not "ctx")
	if len(result) != 1 {
		t.Fatalf("expected 1 client, got %d", len(result))
	}
	if result[0].PrefixGroup != "ctx-0" {
		t.Errorf("PrefixGroup = %q; want %q", result[0].PrefixGroup, "ctx-0")
	}
}

func TestExpandCohorts_MixedPrefixSharing_EachCohortBehavesIndependently(t *testing.T) {
	// GIVEN two cohorts: one "shared", one "per_member"
	cohorts := []CohortSpec{
		{
			ID: "global-prompt", Population: 3, RateFraction: 0.5,
			PrefixGroup:   "system-prompt",
			PrefixSharing: "shared",
			Arrival:       ArrivalSpec{Process: "poisson"},
			InputDist:     DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 100, "std_dev": 10, "min": 1, "max": 200}},
			OutputDist:    DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 50, "std_dev": 5, "min": 1, "max": 100}},
		},
		{
			ID: "per-user", Population: 3, RateFraction: 0.5,
			PrefixGroup:   "user-ctx",
			PrefixSharing: "per_member",
			Arrival:       ArrivalSpec{Process: "poisson"},
			InputDist:     DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 100, "std_dev": 10, "min": 1, "max": 200}},
			OutputDist:    DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 50, "std_dev": 5, "min": 1, "max": 100}},
		},
	}

	// WHEN expanded
	result := ExpandCohorts(cohorts)
	if len(result) != 6 {
		t.Fatalf("expected 6 clients, got %d", len(result))
	}

	// THEN shared-cohort members all carry the original group name
	for _, c := range result[:3] {
		if c.PrefixGroup != "system-prompt" {
			t.Errorf("shared member %s: PrefixGroup = %q; want %q", c.ID, c.PrefixGroup, "system-prompt")
		}
	}

	// AND per_member cohort members each carry a distinct indexed group name
	perMemberGroups := make(map[string]bool)
	for _, c := range result[3:] {
		if c.PrefixGroup == "user-ctx" {
			t.Errorf("per_member member %s still has bare group name %q; want indexed", c.ID, c.PrefixGroup)
		}
		if perMemberGroups[c.PrefixGroup] {
			t.Errorf("per_member member %s: duplicate PrefixGroup %q", c.ID, c.PrefixGroup)
		}
		perMemberGroups[c.PrefixGroup] = true
	}
	if len(perMemberGroups) != 3 {
		t.Errorf("expected 3 distinct per_member groups, got %d: %v", len(perMemberGroups), perMemberGroups)
	}
}

// --- New-field tests (BC-1 through BC-7) ---

// BC-4: YAML round-trip with strict decoder preserves reasoning.multi_turn fields.
func TestCohortSpec_YAMLRoundTrip_Reasoning(t *testing.T) {
	input := `
version: "2"
aggregate_rate: 1.0
cohorts:
  - id: thinkers
    population: 1
    rate_fraction: 1.0
    arrival:
      process: poisson
    input_distribution:
      type: gaussian
      params:
        mean: 100
        std_dev: 10
        min: 1
        max: 200
    output_distribution:
      type: gaussian
      params:
        mean: 50
        std_dev: 5
        min: 1
        max: 100
    reasoning:
      reason_ratio_distribution:
        type: constant
        params:
          value: 50
      multi_turn:
        max_rounds: 5
        think_time_us: 2000000
`
	var spec WorkloadSpec
	decoder := yaml.NewDecoder(strings.NewReader(input))
	decoder.KnownFields(true)
	if err := decoder.Decode(&spec); err != nil {
		t.Fatalf("YAML decode failed: %v", err)
	}
	if len(spec.Cohorts) != 1 {
		t.Fatalf("expected 1 cohort, got %d", len(spec.Cohorts))
	}
	c := spec.Cohorts[0]
	if c.Reasoning == nil {
		t.Fatal("Reasoning is nil after YAML decode")
	}
	if c.Reasoning.MultiTurn == nil {
		t.Fatal("Reasoning.MultiTurn is nil after YAML decode")
	}
	if c.Reasoning.MultiTurn.MaxRounds != 5 {
		t.Errorf("MaxRounds = %d, want 5", c.Reasoning.MultiTurn.MaxRounds)
	}
	if c.Reasoning.MultiTurn.ThinkTimeUs != 2_000_000 {
		t.Errorf("ThinkTimeUs = %d, want 2000000", c.Reasoning.MultiTurn.ThinkTimeUs)
	}
}

// BC-1 + BC-5: All 6 new fields propagate to every expanded ClientSpec.
func TestExpandCohorts_NewFieldsPropagate(t *testing.T) {
	closedLoopFalse := false
	timeoutVal := int64(60_000_000)
	cohorts := []CohortSpec{
		{
			ID: "agents", Population: 3, RateFraction: 1.0,
			Arrival:      ArrivalSpec{Process: "poisson"},
			InputDist:    DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 100, "std_dev": 10, "min": 1, "max": 200}},
			OutputDist:   DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 50, "std_dev": 5, "min": 1, "max": 100}},
			PrefixLength: 64,
			Reasoning: &ReasoningSpec{
				MultiTurn: &MultiTurnSpec{MaxRounds: 4, ThinkTimeUs: 1_000_000},
			},
			ClosedLoop: &closedLoopFalse,
			Timeout:    &timeoutVal,
			Network:    &NetworkSpec{RTTMs: 2.5},
			Multimodal: &MultimodalSpec{
				TextDist: DistSpec{Type: "constant", Params: map[string]float64{"value": 128}},
			},
		},
	}

	result := ExpandCohorts(cohorts)
	if len(result) != 3 {
		t.Fatalf("expected 3 expanded clients, got %d", len(result))
	}

	for _, c := range result {
		if c.PrefixLength != 64 {
			t.Errorf("client %s: PrefixLength = %d, want 64", c.ID, c.PrefixLength)
		}
		if c.Reasoning == nil || c.Reasoning.MultiTurn == nil || c.Reasoning.MultiTurn.MaxRounds != 4 {
			t.Errorf("client %s: Reasoning.MultiTurn.MaxRounds not propagated", c.ID)
		}
		if c.ClosedLoop == nil || *c.ClosedLoop != false {
			t.Errorf("client %s: ClosedLoop not propagated as false", c.ID)
		}
		if c.Timeout == nil || *c.Timeout != 60_000_000 {
			t.Errorf("client %s: Timeout not propagated", c.ID)
		}
		if c.Network == nil || c.Network.RTTMs != 2.5 {
			t.Errorf("client %s: Network not propagated", c.ID)
		}
		if c.Multimodal == nil {
			t.Errorf("client %s: Multimodal is nil", c.ID)
		}
	}
}

// BC-6: nil/zero new fields leave expanded clients without accidental injection.
func TestExpandCohorts_NilNewFields_NoChange(t *testing.T) {
	cohorts := []CohortSpec{
		{
			ID: "simple", Population: 2, RateFraction: 1.0,
			Arrival:    ArrivalSpec{Process: "constant"},
			InputDist:  DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 100, "std_dev": 10, "min": 1, "max": 200}},
			OutputDist: DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 50, "std_dev": 5, "min": 1, "max": 100}},
			// PrefixLength, Reasoning, ClosedLoop, Timeout, Network, Multimodal all zero/nil
		},
	}

	result := ExpandCohorts(cohorts)
	for _, c := range result {
		if c.PrefixLength != 0 {
			t.Errorf("client %s: PrefixLength = %d, want 0", c.ID, c.PrefixLength)
		}
		if c.Reasoning != nil {
			t.Errorf("client %s: Reasoning should be nil", c.ID)
		}
		if c.ClosedLoop != nil {
			t.Errorf("client %s: ClosedLoop should be nil", c.ID)
		}
		if c.Timeout != nil {
			t.Errorf("client %s: Timeout should be nil", c.ID)
		}
		if c.Network != nil {
			t.Errorf("client %s: Network should be nil", c.ID)
		}
		if c.Multimodal != nil {
			t.Errorf("client %s: Multimodal should be nil", c.ID)
		}
	}
}

// BC-2: reasoning.multi_turn.max_rounds < 1 → validation error.
func TestCohortValidation_InvalidMaxRounds_ReturnsError(t *testing.T) {
	spec := &WorkloadSpec{
		Version:       "2",
		AggregateRate: 10.0,
		Cohorts: []CohortSpec{
			{
				ID: "bad-rounds", Population: 1, RateFraction: 1.0,
				Arrival:    ArrivalSpec{Process: "poisson"},
				InputDist:  DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 100, "std_dev": 10, "min": 1, "max": 200}},
				OutputDist: DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 50, "std_dev": 5, "min": 1, "max": 100}},
				Reasoning: &ReasoningSpec{
					MultiTurn: &MultiTurnSpec{MaxRounds: 0, ThinkTimeUs: 1_000_000},
				},
			},
		},
	}
	err := spec.Validate()
	if err == nil {
		t.Fatal("expected error for max_rounds=0")
	}
	if !strings.Contains(err.Error(), "max_rounds must be >= 1") {
		t.Errorf("unexpected error message: %v", err)
	}
}

// BC-3: timeout < 0 → validation error.
func TestCohortValidation_NegativeTimeout_ReturnsError(t *testing.T) {
	negTimeout := int64(-1)
	spec := &WorkloadSpec{
		Version:       "2",
		AggregateRate: 10.0,
		Cohorts: []CohortSpec{
			{
				ID: "bad-timeout", Population: 1, RateFraction: 1.0,
				Arrival:    ArrivalSpec{Process: "poisson"},
				InputDist:  DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 100, "std_dev": 10, "min": 1, "max": 200}},
				OutputDist: DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 50, "std_dev": 5, "min": 1, "max": 100}},
				Timeout:    &negTimeout,
			},
		},
	}
	err := spec.Validate()
	if err == nil {
		t.Fatal("expected error for negative timeout")
	}
	if !strings.Contains(err.Error(), "timeout: -1 µs is negative") {
		t.Errorf("unexpected error message: %v", err)
	}
}

// BC-7: prefix_length < 0 → validation error.
func TestCohortValidation_NegativePrefixLength_ReturnsError(t *testing.T) {
	spec := &WorkloadSpec{
		Version:       "2",
		AggregateRate: 10.0,
		Cohorts: []CohortSpec{
			{
				ID: "bad-prefix", Population: 1, RateFraction: 1.0,
				Arrival:      ArrivalSpec{Process: "poisson"},
				InputDist:    DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 100, "std_dev": 10, "min": 1, "max": 200}},
				OutputDist:   DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 50, "std_dev": 5, "min": 1, "max": 100}},
				PrefixLength: -1,
			},
		},
	}
	err := spec.Validate()
	if err == nil {
		t.Fatal("expected error for negative prefix_length")
	}
	if !strings.Contains(err.Error(), "prefix_length: -1 tokens is negative") {
		t.Errorf("unexpected error message: %v", err)
	}
}

func TestExpandCohorts_IndependentRNG_ReorderingDoesNotChange(t *testing.T) {
	cohortA := CohortSpec{
		ID: "a", Population: 3, RateFraction: 0.5,
		Arrival:    ArrivalSpec{Process: "poisson"},
		InputDist:  DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 100, "std_dev": 10, "min": 1, "max": 200}},
		OutputDist: DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 50, "std_dev": 5, "min": 1, "max": 100}},
	}
	cohortB := CohortSpec{
		ID: "b", Population: 2, RateFraction: 0.5,
		Arrival:    ArrivalSpec{Process: "constant"},
		InputDist:  DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 200, "std_dev": 20, "min": 1, "max": 400}},
		OutputDist: DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 100, "std_dev": 10, "min": 1, "max": 200}},
	}

	// Expand in order [A, B]
	resultAB := ExpandCohorts([]CohortSpec{cohortA, cohortB})
	// Expand individually
	resultA := ExpandCohorts([]CohortSpec{cohortA})

	// Cohort A's expansion should be identical regardless of B's presence
	// (same index 0, same seed)
	for i := 0; i < 3; i++ {
		if resultAB[i].ID != resultA[i].ID {
			t.Errorf("client[%d]: ID differs between AB and A-only expansion", i)
		}
	}
}

// --- Parity drift guard ---

// TestCohortClientSpecFieldParity ensures CohortSpec carries every field present
// on ClientSpec except the two intentionally excluded ones: ID (generated by
// ExpandCohorts per member) and Lifecycle (synthesized from Diurnal/Spike/Drain).
// If a new field is added to ClientSpec without mirroring it in CohortSpec,
// this test fails immediately, preventing the silent-drop bug class.
func TestCohortClientSpecFieldParity(t *testing.T) {
	cohortType := reflect.TypeOf(CohortSpec{})
	clientType := reflect.TypeOf(ClientSpec{})

	cohortFields := make(map[string]bool)
	for i := 0; i < cohortType.NumField(); i++ {
		cohortFields[cohortType.Field(i).Name] = true
	}

	// Fields on ClientSpec that are intentionally absent from CohortSpec.
	// ID: generated per member by ExpandCohorts.
	// Lifecycle: synthesized from Diurnal/Spike/Drain by ExpandCohorts.
	// Concurrency: client-level closed-loop mode; cohorts are rate-based.
	// ThinkTimeUs, RampUpUs: paired with Concurrency; not applicable to cohorts.
	// CustomSamplerFactory: programmatic-only field, not exposed in YAML.
	excluded := map[string]bool{
		"ID":                   true,
		"Lifecycle":            true,
		"Concurrency":          true,
		"ThinkTimeUs":          true,
		"RampUpUs":             true,
		"CustomSamplerFactory": true,
	}

	for i := 0; i < clientType.NumField(); i++ {
		name := clientType.Field(i).Name
		if excluded[name] {
			continue
		}
		if !cohortFields[name] {
			t.Errorf("ClientSpec.%s has no corresponding field in CohortSpec; add it or update the excluded list", name)
		}
	}
}

// --- End-to-end test: cohort with multi-turn reasoning produces multi-round requests ---

// TestGenerateRequests_CohortWithMultiTurn_ProducesMultiRoundRequests verifies
// the core purpose of this PR: a cohort with reasoning.multi_turn set produces
// requests with RoundIndex > 0 through the full generation pipeline. The cohort
// is open-loop, so the generator emits every round itself (a closed-loop session's
// later rounds are the session manager's).
func TestGenerateRequests_CohortWithMultiTurn_ProducesMultiRoundRequests(t *testing.T) {
	openLoop := false
	spec := &WorkloadSpec{
		Version:       "2",
		Seed:          42,
		AggregateRate: 1.0,
		Cohorts: []CohortSpec{
			{
				ID: "agents", Population: 1, RateFraction: 1.0, ClosedLoop: &openLoop,
				Arrival:    ArrivalSpec{Process: "constant"},
				InputDist:  DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 100, "std_dev": 10, "min": 1, "max": 200}},
				OutputDist: DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 50, "std_dev": 5, "min": 1, "max": 100}},
				Reasoning: &ReasoningSpec{
					ReasonRatioDist: DistSpec{Type: "constant", Params: map[string]float64{"value": 50}}, // 50% (0-100 scale; sampler does /100)
					MultiTurn:       &MultiTurnSpec{MaxRounds: 3, ThinkTimeUs: 100_000, ContextGrowth: "accumulate"},
				},
			},
		},
	}

	// Use a long enough horizon to fit 3 rounds (3 × 100ms think time + generation time).
	requests, err := generateRequests(spec, 10_000_000_000, 0) // 10 seconds
	if err != nil {
		t.Fatalf("GenerateRequests failed: %v", err)
	}
	if len(requests) == 0 {
		t.Fatal("expected requests from multi-turn cohort, got none")
	}

	// At least one request must have RoundIndex > 0 (i.e., a follow-up round).
	hasLaterRound := false
	for _, r := range requests {
		if r.RoundIndex > 0 {
			hasLaterRound = true
			break
		}
	}
	if !hasLaterRound {
		t.Errorf("no request with RoundIndex > 0 found; cohort multi-turn not reaching GenerateRequests reasoning path")
	}

	// INV-10: within each session, each round must arrive at least ThinkTimeUs
	// after the previous round (GenerateReasoningRequests advances time by
	// ThinkTimeUs + estimated output length per round).
	const thinkTimeUs = 100_000
	type sessionState struct {
		lastArrival  int64
		lastRound    int
		lastInputLen int
	}
	sessions := make(map[string]*sessionState)
	for _, r := range requests {
		if r.SessionID == "" {
			continue
		}
		s, ok := sessions[r.SessionID]
		if !ok {
			sessions[r.SessionID] = &sessionState{
				lastArrival:  r.ArrivalTime,
				lastRound:    r.RoundIndex,
				lastInputLen: len(r.InputTokens),
			}
			continue
		}
		gap := r.ArrivalTime - s.lastArrival
		if gap < thinkTimeUs {
			t.Errorf("session %s: round %d→%d arrival gap %d µs < ThinkTimeUs %d (INV-10 violated)",
				r.SessionID, s.lastRound, r.RoundIndex, gap, thinkTimeUs)
		}
		// With context_growth: accumulate, each round's InputTokens must grow.
		if len(r.InputTokens) <= s.lastInputLen {
			t.Errorf("session %s: round %d input len %d <= round %d input len %d (context not accumulating)",
				r.SessionID, r.RoundIndex, len(r.InputTokens), s.lastRound, s.lastInputLen)
		}
		s.lastArrival = r.ArrivalTime
		s.lastRound = r.RoundIndex
		s.lastInputLen = len(r.InputTokens)
	}
}

func TestValidation_AbsoluteMode_CohortWithNegativeTraceRate_Fails(t *testing.T) {
	rate := -5.0
	spec := &WorkloadSpec{
		Version:       "2",
		AggregateRate: 0, // Absolute mode
		Cohorts: []CohortSpec{
			{
				ID:           "test",
				Population:   7,
				RateFraction: 0.089,
				Arrival:      ArrivalSpec{Process: "poisson"},
				InputDist:    DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 100, "std_dev": 10, "min": 1, "max": 200}},
				OutputDist:   DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 50, "std_dev": 5, "min": 1, "max": 100}},
				Spike:        &SpikeSpec{StartTimeUs: 300000000, DurationUs: 600000000, TraceRate: &rate},
			},
		},
	}
	err := spec.Validate()
	if err == nil {
		t.Fatal("expected validation to fail for negative trace_rate")
	}
	if !strings.Contains(err.Error(), "must be > 0") {
		t.Errorf("unexpected error message: %v", err)
	}
}

func TestValidation_AbsoluteMode_CohortWithNaNTraceRate_Fails(t *testing.T) {
	rate := math.NaN()
	spec := &WorkloadSpec{
		Version:       "2",
		AggregateRate: 0, // Absolute mode
		Cohorts: []CohortSpec{
			{
				ID:           "test",
				Population:   7,
				RateFraction: 0.089,
				Arrival:      ArrivalSpec{Process: "poisson"},
				InputDist:    DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 100, "std_dev": 10, "min": 1, "max": 200}},
				OutputDist:   DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 50, "std_dev": 5, "min": 1, "max": 100}},
				Spike:        &SpikeSpec{StartTimeUs: 300000000, DurationUs: 600000000, TraceRate: &rate},
			},
		},
	}
	err := spec.Validate()
	if err == nil {
		t.Fatal("expected validation to fail for NaN trace_rate")
	}
	if !strings.Contains(err.Error(), "is not a finite number") {
		t.Errorf("unexpected error message: %v", err)
	}
}

func TestValidation_AbsoluteMode_CohortWithInfTraceRate_Fails(t *testing.T) {
	rate := math.Inf(1)
	spec := &WorkloadSpec{
		Version:       "2",
		AggregateRate: 0, // Absolute mode
		Cohorts: []CohortSpec{
			{
				ID:           "test",
				Population:   7,
				RateFraction: 0.089,
				Arrival:      ArrivalSpec{Process: "poisson"},
				InputDist:    DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 100, "std_dev": 10, "min": 1, "max": 200}},
				OutputDist:   DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 50, "std_dev": 5, "min": 1, "max": 100}},
				Spike:        &SpikeSpec{StartTimeUs: 300000000, DurationUs: 600000000, TraceRate: &rate},
			},
		},
	}
	err := spec.Validate()
	if err == nil {
		t.Fatal("expected validation to fail for Inf trace_rate")
	}
	if !strings.Contains(err.Error(), "is not a finite number") {
		t.Errorf("unexpected error message: %v", err)
	}
}
