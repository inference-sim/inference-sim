package lower

import (
	"testing"
)

// A pool that enables expert parallel spans its experts over the tensor-parallel group, which is
// SGLang's ep_size (--tp N --ep-size N). It was refused as parallelism beyond tensor and data.
func TestAnExpertParallelPoolStatesEpSizeEqualToTheTensorParallelWidth(t *testing.T) {
	d := pool(t, 8, "mem_fraction_static: 0.82\n")
	d.Pools[0].Parallel.EnableExpertParallel = true
	args, err := Args(PoolInput{Deployment: d})
	if err != nil {
		t.Fatalf("an expert-parallel pool: %v", err)
	}
	if got, ok := asInt(args["ep_size"]); !ok || got != 8 {
		t.Errorf("ep_size = %v, want the pool's tensor-parallel width 8", args["ep_size"])
	}
	// The resolution accepts it and carries it.
	d = pool(t, 8, "mem_fraction_static: 0.82\n")
	d.Pools[0].Parallel.EnableExpertParallel = true
	res, err := Resolve(PoolInput{Deployment: d, Model: graph(t, "deepseek-r1-0528"), Chip: h200(t)})
	if err != nil {
		t.Fatalf("resolving an expert-parallel pool: %v", err)
	}
	if res.Args.EpSize != 8 {
		t.Errorf("resolved ep_size %d, want 8", res.Args.EpSize)
	}
}

// Expert parallel beside data parallel is SGLang's attention data parallelism with its experts spread
// over every GPU: tp_size = tp x dp, attn_dp_size = dp, ep_size = tp x dp. It was refused as "expert
// parallel beside data parallel". What cannot be stated stays refused: an engine block that states
// another width, or attention groups the pool's parallelism does not have.
func TestExpertParallelBesideDataParallelIsAttentionDataParallelOverEveryGPU(t *testing.T) {
	d := pool(t, 8, "mem_fraction_static: 0.82\n")
	d.Pools[0].Parallel.TP, d.Pools[0].Parallel.DP, d.Pools[0].Parallel.EnableExpertParallel = 2, 4, true
	args, err := Args(PoolInput{Deployment: d})
	if err != nil {
		t.Fatalf("expert parallel beside data parallel: %v", err)
	}
	for name, want := range map[string]int{"tp_size": 8, "attn_dp_size": 4, "ep_size": 8, "dp_size": 1} {
		if got, ok := asInt(args[name]); !ok || got != want {
			t.Errorf("%s = %v, want %d", name, args[name], want)
		}
	}
	d = pool(t, 8, "ep_size: 4\n")
	d.Pools[0].Parallel.EnableExpertParallel = true
	if _, err := Args(PoolInput{Deployment: d}); err == nil {
		t.Error("a block stating ep_size 4 beside an expert-parallel pool of tp 8 was accepted")
	}
	d = pool(t, 8, "attn_dp_size: 4\n")
	if _, err := Args(PoolInput{Deployment: d}); err == nil {
		t.Error("a block stating attention groups the pool's parallelism does not have was accepted")
	}
}

// X3, SUB-6: the plan states the MoE dispatch. Data parallelism without expert parallelism shares
// the experts across tp x dp ranks and gathers their tokens; one data-parallel rank, with or
// without expert parallelism over the tensor group, dispatches nothing.
func TestThePlanStatesWhereTheMoEDispatchesAndHowWide(t *testing.T) {
	for _, c := range []struct {
		name   string
		ep     bool
		tp, dp int
		width  int
		runs   bool
	}{
		{"tensor parallel alone", false, 8, 1, 1, false},
		{"data parallel gathers across tp x dp", false, 2, 4, 8, true},
		{"expert parallel over the tensor group", true, 8, 1, 8, false},
		{"expert parallel beside data parallel gathers across tp x dp", true, 2, 4, 8, true},
	} {
		t.Run(c.name, func(t *testing.T) {
			d := pool(t, c.tp, "mem_fraction_static: 0.82\n")
			d.Pools[0].Parallel.EnableExpertParallel, d.Pools[0].Parallel.DP = c.ep, c.dp
			l, err := Pool(PoolInput{Deployment: d, Model: graph(t, "deepseek-r1-0528"), Chip: h200(t)})
			if err != nil {
				t.Fatal(err)
			}
			got := l.Plan.Collectives
			if got.MoEDispatches != c.runs || got.MoEGroupWidth != c.width || got.MoERoutedAll2All {
				t.Errorf("states width %d, dispatches %t, routed %t; want %d, %t, false",
					got.MoEGroupWidth, got.MoEDispatches, got.MoERoutedAll2All, c.width, c.runs)
			}
		})
	}
}
