package latencykernel

import (
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
	"github.com/inference-sim/inference-sim/substrate/load"
	"gopkg.in/yaml.v3"
)

// towerOf builds a Kimi-MoonViT-shaped tower whose output is hidden wide.
func towerOf(hidden int) model.Tower {
	return model.Tower{
		Modality: model.TowerImage, Input: model.TowerInput{PatchSize: 14, Channels: 3},
		MergeRatio: 4, OutputHiddenSize: hidden, Parallel: model.EncoderTensor, WeightDType: model.DTypeBF16,
		Embedding: []model.EncoderNode{
			{Op: model.EncoderGEMM, Role: "patch_embed", N: 1152, K: 588, Bias: true},
			{Op: model.EncoderElementwise, Role: "pos_embed", BytesPerRow: 4608, Params: 64 * 64 * 1152},
		},
		LayerKinds: []model.EncoderLayerKind{{ID: "block", Nodes: []model.EncoderNode{
			{Op: model.EncoderGEMM, Role: "qkv", N: 3456, K: 1152, Bias: true},
			{Op: model.EncoderAttention, NumHeads: 16, HeadDim: 72},
			{Op: model.EncoderGEMM, Role: "o", N: 1152, K: 1152, Bias: true},
			{Op: model.EncoderGEMM, Role: "fc1", N: 4304, K: 1152, Bias: true},
			{Op: model.EncoderGEMM, Role: "fc2", N: 1152, K: 4304, Bias: true},
		}}},
		Stack: model.Stack{Pattern: []string{"block"}, Repeat: 27},
		Projector: []model.EncoderNode{
			{Op: model.EncoderGEMM, Role: "merge_fc1", N: 4608, K: 4608, Bias: true, Rows: model.RowsOutputTokens},
			{Op: model.EncoderGEMM, Role: "merge_fc2", N: hidden, K: 4608, Bias: true, Rows: model.RowsOutputTokens},
		},
	}
}

// towerCase opens a catalog text model at tensor-parallel width tp with a vision tower grafted
// on, and the engine's statement of what it does with it.
func towerCase(t *testing.T, tp int, tower func(int) model.Tower, run *plan.EncoderRun) Inputs {
	t.Helper()
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range perturbationScenarios(t, d, "qwen3-30b-a3b") {
		p := c.in.Deployment.Pools[c.in.PoolIndex].Parallel
		if p.TP != tp || p.DP > 1 || p.PP > 1 {
			continue
		}
		b, err := yaml.Marshal(*c.in.Model)
		if err != nil {
			t.Fatal(err)
		}
		var g model.Graph
		if err := yaml.Unmarshal(b, &g); err != nil {
			t.Fatal(err)
		}
		g.Modality = model.ModalityMultimodal
		g.Encoder = &model.Encoder{Towers: []model.Tower{tower(g.Global.HiddenSize)}}
		in := c.in
		in.Model = &g
		lw := *in.Lowered
		if run != nil {
			// The tower states its own nodes' layouts in these cases; an engine states them in its plan.
			r := *run
			if r.Resident && len(r.Sharding) == 0 {
				r.Sharding = towerFixtureLayouts(g.Encoder.Towers[0])
			}
			run = &r
		}
		lw.Encoder = run
		in.Lowered = &lw
		return in
	}
	t.Fatalf("no tensor-parallel width %d case of the model builds", tp)
	return Inputs{}
}

func build(t *testing.T, in Inputs) *Kernel {
	t.Helper()
	k, err := New(in)
	if err != nil {
		t.Fatal(err)
	}
	return k
}

var sharded = &plan.EncoderRun{Resident: true, Mode: plan.EncoderWeightsSharded}

func img(h, w int) EncodeImage { return EncodeImage{HeightPx: h, WidthPx: w, Frames: 1} }

func TestEncodeTimeRisesWithTheImages(t *testing.T) {
	k := build(t, towerCase(t, 4, towerOf, sharded))
	none, err := k.EncodeTime(EncodeBatch{})
	if err != nil || none.Total != 0 {
		t.Fatalf("no images should cost nothing: %v, %v", none.Total, err)
	}
	small, _ := k.EncodeTime(EncodeBatch{Images: []EncodeImage{img(224, 224)}})
	large, _ := k.EncodeTime(EncodeBatch{Images: []EncodeImage{img(896, 896)}})
	two, _ := k.EncodeTime(EncodeBatch{Images: []EncodeImage{img(224, 224), img(224, 224)}})
	if small.Total <= 0 || large.Total <= small.Total {
		t.Errorf("a larger image should take longer: %v vs %v", large.Total, small.Total)
	}
	if two.Total <= small.Total {
		t.Errorf("two images should take longer than one: %v vs %v", two.Total, small.Total)
	}
	if small.OutputTokens[0] != 8*8 {
		t.Errorf("a 224px image under a 2x2 merge of 14px patches yields 64 tokens, got %d", small.OutputTokens[0])
	}
	if small.HostPerImage != 0 || small.HostPerImageNote == "" {
		t.Errorf("the per-image host cost is unmeasured and must say so: %v %q", small.HostPerImage, small.HostPerImageNote)
	}
}

func TestEncodeTimePerImageSumsToTheBatch(t *testing.T) {
	k := build(t, towerCase(t, 4, towerOf, sharded))
	e, err := k.EncodeTime(EncodeBatch{Images: []EncodeImage{img(224, 224), img(896, 448), img(448, 448)}})
	if err != nil {
		t.Fatal(err)
	}
	var sum int64
	for _, d := range e.PerImage {
		sum += int64(d)
	}
	if len(e.PerImage) != 3 || sum != int64(e.Total) {
		t.Errorf("per-image %v should sum to the total %v", e.PerImage, e.Total)
	}
	if e.PerImage[1] <= e.PerImage[2] || e.PerImage[2] <= e.PerImage[0] {
		t.Errorf("a bigger image should take a bigger share: %v", e.PerImage)
	}
}

// An image is attended on its own: two images of R rows cost less attention than one of 2R.
func TestTowerAttentionDoesNotCrossImages(t *testing.T) {
	attnOnly := func(h int) model.Tower {
		tw := towerOf(h)
		tw.Embedding, tw.Projector = nil, nil
		tw.LayerKinds = []model.EncoderLayerKind{{ID: "block", Nodes: []model.EncoderNode{
			{Op: model.EncoderAttention, NumHeads: 16, HeadDim: 72}}}}
		return tw
	}
	k := build(t, towerCase(t, 4, attnOnly, sharded))
	one, _ := k.EncodeTime(EncodeBatch{Images: []EncodeImage{img(896, 896)}})
	two, _ := k.EncodeTime(EncodeBatch{Images: []EncodeImage{img(896, 448), img(896, 448)}})
	if two.Total >= one.Total {
		t.Errorf("two half-size images (%v) should attend less than one whole (%v)", two.Total, one.Total)
	}
}

// An attention node after the merge attends over each image's output tokens, not its
// patches (Granite Vision's QFormer projectors): on a 2x2 merge, a 896px image's output
// tokens are the patches of a 448px one, so the two attend the same pairs at the same width.
func TestOutputTokenAttentionAttendsTheOutputTokens(t *testing.T) {
	attnOn := func(rows model.EncoderRows, window int) func(int) model.Tower {
		return func(h int) model.Tower {
			tw := towerOf(h)
			tw.Embedding, tw.Projector = nil, nil
			tw.LayerKinds = []model.EncoderLayerKind{{ID: "block", Nodes: []model.EncoderNode{
				{Op: model.EncoderAttention, NumHeads: 16, HeadDim: 72, Window: window, Rows: rows}}}}
			return tw
		}
	}
	for _, window := range []int{0, 16} {
		after := build(t, towerCase(t, 4, attnOn(model.RowsOutputTokens, window), sharded))
		before := build(t, towerCase(t, 4, attnOn(model.RowsPatches, window), sharded))
		a, err := after.EncodeTime(EncodeBatch{Images: []EncodeImage{img(896, 896)}})
		if err != nil {
			t.Fatal(err)
		}
		b, err := before.EncodeTime(EncodeBatch{Images: []EncodeImage{img(448, 448)}})
		if err != nil {
			t.Fatal(err)
		}
		if a.Total <= 0 || a.Total != b.Total {
			t.Errorf("window %d: attention over a 896px image's 1024 output tokens (%v) should cost what it costs over a 448px image's 1024 patches (%v)",
				window, a.Total, b.Total)
		}
	}
}

func TestEncodeIsRefusedByNameWhereNothingIsPriced(t *testing.T) {
	// The engine serves the decoder only (language_model_only): an image cannot be encoded.
	k := build(t, towerCase(t, 4, towerOf, &plan.EncoderRun{Resident: false}))
	if _, err := k.EncodeTime(EncodeBatch{Images: []EncodeImage{img(224, 224)}}); err == nil ||
		!strings.Contains(err.Error(), "without its vision tower") {
		t.Errorf("a decoder-only deployment should refuse an image by name, got %v", err)
	}
	// The engine states nothing about the tower.
	k = build(t, towerCase(t, 4, towerOf, nil))
	if _, err := k.EncodeTime(EncodeBatch{Images: []EncodeImage{img(224, 224)}}); err == nil ||
		!strings.Contains(err.Error(), "states no encoder run") {
		t.Errorf("an unstated engine should be refused, got %v", err)
	}
	// A graph with no tower at all.
	in := towerCase(t, 4, towerOf, sharded)
	g := *in.Model
	g.Encoder, g.Modality = nil, ""
	in.Model = &g
	k = build(t, in)
	if _, err := k.EncodeTime(EncodeBatch{Images: []EncodeImage{img(224, 224)}}); err == nil ||
		!strings.Contains(err.Error(), "prices no vision tower") {
		t.Errorf("a text-only graph should refuse an image, got %v", err)
	}
}

// The tower is resident exactly when the engine keeps it, and divides as the mode says.
func TestResidentWeightsIncludeTheTowerUnlessTheEngineDropsIt(t *testing.T) {
	const tp = 4
	base := build(t, towerCase(t, tp, towerOf, &plan.EncoderRun{Resident: false})).FixedBytes().Weights
	tower := towerOf(1)
	var shardedBytes, wholeBytes float64
	add := func(n model.EncoderNode) {
		b := float64(n.ParamCount()) * 2
		wholeBytes += b
		switch towerTestLayout(n) {
		case plan.TPColumn, plan.TPRow, plan.TPSharded:
			shardedBytes += b / tp
		default:
			shardedBytes += b
		}
	}
	for _, n := range tower.Embedding {
		add(n)
	}
	for i := 0; i < 27; i++ {
		for _, n := range tower.LayerKinds[0].Nodes {
			add(n)
		}
	}
	// The projector's last GEMM is hidden wide; take the graph's own width.
	in := towerCase(t, tp, towerOf, sharded)
	hidden := in.Model.Global.HiddenSize
	for _, n := range towerOf(hidden).Projector {
		add(n)
	}

	got := build(t, in).FixedBytes().Weights - base
	if d := float64(got) - shardedBytes; d < -2 || d > 2 {
		t.Errorf("weights-sharded tower adds %d bytes, want %.0f", got, shardedBytes)
	}
	split := &plan.EncoderRun{Resident: true, Mode: plan.EncoderBatchSplit}
	got = build(t, towerCase(t, tp, towerOf, split)).FixedBytes().Weights - base
	if d := float64(got) - wholeBytes; d < -2 || d > 2 {
		t.Errorf("batch-split tower adds %d bytes, want the whole %.0f", got, wholeBytes)
	}
	// A tower the model code replicates is whole on every rank whatever the mode.
	repl := func(h int) model.Tower { tw := towerOf(h); tw.Parallel = model.EncoderReplicated; return tw }
	got = build(t, towerCase(t, tp, repl, sharded)).FixedBytes().Weights - base
	if d := float64(got) - wholeBytes; d < -2 || d > 2 {
		t.Errorf("a replicated tower adds %d bytes, want the whole %.0f", got, wholeBytes)
	}
}

// Splitting the batch over the ranks lets eight images cost about one; sharding the weights
// leaves every rank encoding all eight.
func TestBatchSplitSpreadsImagesOverRanks(t *testing.T) {
	imgs := make([]EncodeImage, 8)
	for i := range imgs {
		imgs[i] = img(448, 448)
	}
	split, err := build(t, towerCase(t, 8, towerOf, &plan.EncoderRun{Resident: true, Mode: plan.EncoderBatchSplit})).
		EncodeTime(EncodeBatch{Images: imgs})
	if err != nil {
		t.Fatal(err)
	}
	shard, _ := build(t, towerCase(t, 8, towerOf, sharded)).EncodeTime(EncodeBatch{Images: imgs})
	oneSplit, _ := build(t, towerCase(t, 8, towerOf, &plan.EncoderRun{Resident: true, Mode: plan.EncoderBatchSplit})).
		EncodeTime(EncodeBatch{Images: imgs[:1]})
	if split.Total != oneSplit.Total {
		t.Errorf("eight images over eight ranks should cost one image's time: %v vs %v", split.Total, oneSplit.Total)
	}
	if shard.Total <= 0 || split.Total <= 0 {
		t.Errorf("both modes should price: %v %v", shard.Total, split.Total)
	}
}

// towerTestLayout is how the engine divides each node of towerOf's tower, by op and role: the
// layouts the Kimi-MoonViT-shaped tower's nodes divide by in vLLM's model code.
func towerTestLayout(n model.EncoderNode) plan.TPLayout {
	switch {
	case n.Op == model.EncoderAttention:
		return plan.TPSharded
	case n.Op == model.EncoderGEMM && n.Role == "patch_embed":
		return plan.TPReplicated
	case n.Op == model.EncoderGEMM && (n.Role == "qkv" || n.Role == "fc1"):
		return plan.TPColumn
	case n.Op == model.EncoderGEMM && (n.Role == "o" || n.Role == "fc2"):
		return plan.TPRow
	}
	return ""
}

// towerFixtureLayouts is the plan an engine's lowering states for the tower: each node's layout.
func towerFixtureLayouts(t model.Tower) []plan.NodeLayout {
	var out []plan.NodeLayout
	section := func(name string, nodes []model.EncoderNode) {
		for i, n := range nodes {
			if l := towerTestLayout(n); l != "" {
				out = append(out, plan.NodeLayout{Section: name, Position: i, Op: string(n.Op), TP: l})
			}
		}
	}
	section("embedding", t.Embedding)
	for _, lk := range t.LayerKinds {
		section("layer:"+lk.ID, lk.Nodes)
	}
	section("projector", t.Projector)
	return out
}

// SUB-15: how a tower's nodes divide is the engine's statement (EncoderRun.Sharding). A tower the
// engine states no layout for is held whole on every rank, however the graph's nodes are written.
func TestATowersLayoutsAreTheOnesTheEngineStates(t *testing.T) {
	const tp = 4
	in := towerCase(t, tp, towerOf, &plan.EncoderRun{Resident: true, Mode: plan.EncoderWeightsSharded})
	sharded := build(t, in).FixedBytes().Weights
	none := cloneLowered(*in.Lowered)
	e := *none.Encoder
	e.Sharding = []plan.NodeLayout{{Section: "layer:nowhere", Op: "gemm", TP: plan.TPColumn}}
	none.Encoder = &e
	in.Lowered = &none
	if whole := build(t, in).FixedBytes().Weights; whole <= sharded {
		t.Errorf("a tower the engine states no layout for holds %d bytes, no more than the sharded tower's %d", whole, sharded)
	}
}
