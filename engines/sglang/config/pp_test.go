// Original to blis-sglang.

package config

import (
	"strings"
	"testing"
)

// Pipeline parallelism resolves as SGLang's pipeline resolves it: the overlap schedule is turned off
// (_pipeline_parallel_overlap_disable) and a breakable prefill graph left at its default is disabled
// (apply_cuda_graph_compatibility); then check_pipeline_parallel_compat refuses what pp cannot run.
func TestPipelineParallelismResolvesAsSGLangDoes(t *testing.T) {
	c := readAnswers(t).Cases[0]
	resolve := func(extra map[string]any) (*Resolved, error) {
		args := map[string]any{"model_path": "<model>", "pp_size": 2}
		for k, v := range extra {
			args[k] = v
		}
		return Resolve(Input{Args: args, Chip: c.Chip, Model: c.ModelFacts})
	}
	got, err := resolve(nil)
	if err != nil {
		t.Fatal(err)
	}
	a := got.Args
	if a.PpSize != 2 || !a.DisableOverlapSchedule {
		t.Errorf("pp_size %d, disable_overlap_schedule %v: want 2, true", a.PpSize, a.DisableOverlapSchedule)
	}
	if got.DeclaredBy["disable_overlap_schedule"] != "_pipeline_parallel_overlap_disable" {
		t.Errorf("disable_overlap_schedule declared by %q", got.DeclaredBy["disable_overlap_schedule"])
	}
	if b := a.CudaGraphConfig.Prefill.Backend; b == backendBreakable {
		t.Errorf("prefill graph backend %q under pp: SGLang disables a default breakable one", b)
	}
	if err := CheckServerArgs(&a); err != nil {
		t.Errorf("a plain pp pool is refused: %v", err)
	}

	for _, tc := range []struct {
		extra map[string]any
		want  string
	}{
		{map[string]any{"scheduler_recv_interval": 2}, "--scheduler-recv-interval > 1 is not supported with pipeline parallelism"},
		{map[string]any{"pp_max_micro_batch_size": 0}, "pp_max_micro_batch_size must be a positive integer"},
	} {
		got, err := resolve(tc.extra)
		if err == nil {
			err = CheckServerArgs(&got.Args)
		}
		if err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%v: got %v, want SGLang's refusal %q", tc.extra, err, tc.want)
		}
	}
}

// check_pipeline_parallel_compat refuses speculative decoding under pp except EAGLE on a prefill node.
func TestPipelineParallelCompatRefusesSpeculationOffAPrefillNode(t *testing.T) {
	alg := func(s string) *string { return &s }
	for _, tc := range []struct {
		a    ServerArgs
		want string
	}{
		{ServerArgs{PpSize: 2}, "overlap schedule"},
		{ServerArgs{PpSize: 2, DisableOverlapSchedule: true, SpeculativeAlgorithm: alg("EAGLE3")}, "only supports EAGLE (non-multi-layer)"},
		{ServerArgs{PpSize: 2, DisableOverlapSchedule: true, SpeculativeAlgorithm: alg("EAGLE")}, "only supported on prefill nodes"},
		{ServerArgs{PpSize: 2, DisableOverlapSchedule: true, SpeculativeAlgorithm: alg("DSPARK")}, "Pipeline parallel DSPARK requires disaggregation-mode=prefill"},
		{ServerArgs{PpSize: 2, DisableOverlapSchedule: true, SpeculativeAlgorithm: alg("EAGLE"), DisaggregationMode: "prefill"}, ""},
	} {
		err := checkPipelineParallelCompat(&tc.a)
		if tc.want == "" && err != nil || tc.want != "" && (err == nil || !strings.Contains(err.Error(), tc.want)) {
			t.Errorf("%+v: got %v, want %q", tc.a.SpeculativeAlgorithm, err, tc.want)
		}
	}
}
