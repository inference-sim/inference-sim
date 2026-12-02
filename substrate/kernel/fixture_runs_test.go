package latencykernel

import (
	"bufio"
	"fmt"
	"os"
	"sort"
	"strings"
	"sync"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
	"github.com/inference-sim/inference-sim/substrate/kernel/internal/resolve"
)

// SUB-6, SUB-15: the kernel runs the collectives the plan says run (Plan.Collectives.Runs) and
// evaluates no condition of its own. A test plan of plain values (fixtureLowered) therefore has
// to state them, as an engine's lowering does. completeRuns states one for every collective node
// of the graph the kernel will plan that the plan does not already state, by the rule below. The
// rule is this test's own and resolves nothing for any engine: it is the answer the cost model
// itself gave before the engine stated it, kept so that the cases which price one setting hold
// every other collective where it was.

// runsUnder answers a collective's condition (the labels the recorded oracle holds) for a layout.
func runsUnder(l resolve.Layout, c string) bool {
	switch c {
	case "":
		return true
	case "tensor_parallel":
		return l.TP > 1
	case "expert_parallel":
		return l.MoEDispatches()
	case "tensor_parallel_unless_sp_moe":
		return l.TP > 1 && !l.SequenceParallelMoE
	case "sequence_parallel":
		return l.ModelSequenceParallel
	case "tensor_parallel_unless_sequence_parallel":
		return l.TP > 1 && !l.ModelSequenceParallel
	case "tensor_parallel_without_expert_parallel":
		return l.TP > 1 && l.ExpertWidth <= 1
	case "expert_parallel_without_dispatch":
		return l.ExpertWidth > 1 && l.TP > 1 && !l.MoEDispatches()
	}
	return false
}

// The sharding the catalog graphs stated before the engines took it over is recorded in
// testdata/graph-sharding/pre-strip.tsv. A test plan of plain values stands for an engine's lowering
// and states it from there: the layout of each node and the condition of each collective of a
// catalog model, as the cases that price a catalog model have always had them. A node of no catalog
// model (a synthetic graph) has none recorded: its collectives run under the layout's tensor
// parallelism, or its expert dispatch, and it states no layouts.
type fixtureMark struct{ tp, emit string }

var (
	fixtureOracleOnce sync.Once
	fixtureOracle     map[string]fixtureMark
	fixtureModels     map[string]bool
)

func fixtureMarking(modelName, section, op, role string, k int) (fixtureMark, bool) {
	fixtureOracleOnce.Do(func() {
		fixtureOracle, fixtureModels = map[string]fixtureMark{}, map[string]bool{}
		f, err := os.Open("../../testdata/graph-sharding/pre-strip.tsv")
		if err != nil {
			panic(err)
		}
		defer func() { _ = f.Close() }()
		sc := bufio.NewScanner(f)
		for sc.Scan() {
			p := strings.Split(sc.Text(), "\t")
			fixtureOracle[strings.Join(p[:5], "\t")] = fixtureMark{p[5], p[6]}
			fixtureModels[p[0]] = true
		}
	})
	m, ok := fixtureOracle[fmt.Sprintf("%s\t%s\t%s\t%s\t%d", modelName, section, op, role, k)]
	return m, ok
}

// fixtureSection names a part of the kernel's graph as the oracle does, and the model it belongs to:
// the kinds of a grafted drafter belong to the drafter's own graph.
func fixtureSection(in Inputs, name string) (modelName, section string) {
	modelName = in.Model.Name
	switch {
	case strings.HasPrefix(name, "layer:"+draftKindPrefix):
		if in.Draft != nil {
			modelName = in.Draft.Name
		}
		return modelName, "layer:" + strings.TrimPrefix(name, "layer:"+draftKindPrefix)
	case name == plan.SectionDraftEmbedding || name == plan.SectionDraftHead || name == plan.SectionDraftSeqHead:
		if in.Draft != nil {
			modelName = in.Draft.Name
		}
		return modelName, map[string]string{plan.SectionDraftEmbedding: "speculator.embedding",
			plan.SectionDraftHead: "speculator.head", plan.SectionDraftSeqHead: "speculator.sequential_head"}[name]
	}
	return modelName, name
}

// completeRuns is in with a plan that states every collective node of the graph the kernel will
// plan. A node the plan already states keeps its answer. An input the kernel would refuse for
// another reason is returned as it is, so New reports that reason.
func completeRuns(in Inputs) Inputs {
	if in.Lowered == nil || in.Model == nil || in.Deployment == nil || in.Chip == nil {
		return in
	}
	family, _ := in.Chip.CapabilityMajor()
	g, err := in.Model.ForCapability(family)
	if err != nil {
		return in
	}
	if in.Draft != nil {
		d, err := in.Draft.ForCapability(family)
		if err != nil {
			return in
		}
		if g, err = withDrafter(g, d); err != nil {
			return in
		}
	}
	pl := in.Deployment.Pools[in.PoolIndex].Parallel
	lay := resolve.Layout{TP: pl.TP, PP: pl.PP, DP: pl.DP, PCP: pl.PCP, DCP: pl.DCP,
		ExpertWidth: pl.ExpertParallelWidth(), MoEGroupWidth: pl.ExpertParallelWidth(),
		SequenceParallelMoE:   in.Lowered.Plan.Collectives.SequenceParallelMoE,
		ModelSequenceParallel: in.Lowered.Plan.Collectives.SequenceParallelModel}
	if !pl.EnableExpertParallel && pl.DP > 1 {
		lay.MoEGroupWidth = pl.TP * max(pl.PCP, 1) * pl.DP
	}
	l := cloneLowered(*in.Lowered)
	if pp := in.Deployment.Pools[in.PoolIndex].Parallel.PP; pp > 1 && len(l.Plan.Stages) == 0 {
		for _, s := range ppIndices(len(g.Stack.Expand()), pp) {
			l.Plan.Stages = append(l.Plan.Stages, plan.LayerSpan{Start: s[0], End: s[1]})
		}
	}
	// The page the engine's backends give each cache they page, as the catalog graphs stated it before
	// the engines took it over (the recorded oracle, testdata/graph-sharding/pre-strip-paging.tsv).
	if len(l.Plan.Cache.Paging) == 0 {
		l.Plan.Cache.Paging = fixturePaging(in, family)
	}
	// The pages a request holds in each window ring, as an engine's lowering states them, unless
	// the case already did: by the test rules, which are the answer the cost model itself gave
	// before the engine stated it.
	if len(l.Plan.Cache.WindowHolds) == 0 && in.Rules != nil {
		maxLen, block := int(l.Plan.MaxContext), int(l.Plan.PageTokens)
		batches := max(in.Deployment.Pools[in.PoolIndex].Parallel.PP, 1)
		if l.Plan.InFlight > 1 {
			batches++
		}
		maxInFlight := batches * int(l.Plan.Batch.Tokens)
		spec, retained := max(l.Plan.Drafts.Chain, 0), int(l.Plan.Drafts.RetainedTokens)
		rings := model.WindowRings(g, in.Draft)
		for _, pg := range l.Plan.Cache.Paging {
			g.EachNode(func(_ string, n model.Node) {
				for _, c := range n.Caches {
					if c.Kind == model.CacheWindow && c.Name == pg.Cache && c.Window > 0 && pg.BlockSize > 0 {
						rings = append(rings, model.WindowRing{Window: c.Window, Block: pg.BlockSize})
					}
				}
			})
		}
		for _, r := range rings {
			c := model.Cache{Kind: model.CacheWindow, Window: r.Window, BlockSize: r.Block}
			pages := func(inFlight, extra int) int {
				return in.Rules.WindowPagesPerRequest(c, block, inFlight, extra, maxLen)
			}
			l.Plan.Cache.WindowHolds = append(l.Plan.Cache.WindowHolds, plan.WindowHold{
				Window: r.Window, Block: r.Block, Steady: pages(1+spec, 0),
				Admission: pages(maxInFlight, 0), AdmissionRetained: pages(maxInFlight, retained)})
		}
	}
	// The MoE dispatch, stated as an engine's lowering states it, unless the case already did:
	// the answer the cost model itself gave before the engine stated it.
	if c := &l.Plan.Collectives; c.MoEGroupWidth == 0 && !c.MoEDispatches && !c.MoERoutedAll2All {
		c.MoEGroupWidth = lay.MoEGroupWidth
		c.MoEDispatches = lay.ExpertWidth > 1 &&
			(lay.ExpertWidth > max(lay.TP, 1) || lay.SequenceParallelMoE || lay.ModelSequenceParallel) ||
			lay.ExpertWidth <= 1 && lay.MoEGroupWidth > 1
		c.MoERoutedAll2All = pl.EnableExpertParallel && c.MoEDispatches && l.Plan.MoE.Dispatch != (plan.KernelImpl{})
	}
	lay.MoEGroupWidth, lay.MoEDispatch = l.Plan.Collectives.MoEGroupWidth, l.Plan.Collectives.MoEDispatches
	have := map[collectiveKey]bool{}
	for _, r := range l.Plan.Collectives.Runs {
		have[collectiveKey{r.Section, r.Op, r.Role}] = true
	}
	section := func(name string, nodes []model.Node) {
		mn, sn := fixtureSection(in, name)
		nth := map[string]int{}
		for _, n := range nodes {
			k := collectiveKey{name, string(n.Op), n.Role}
			idx := nth[string(n.Op)+"/"+n.Role]
			nth[string(n.Op)+"/"+n.Role]++
			if !n.Op.Collective() || have[k] {
				continue
			}
			have[k] = true
			label := "tensor_parallel"
			if n.Op == model.OpAll2All {
				label = "expert_parallel"
			}
			if m, ok := fixtureMarking(mn, sn, string(n.Op), n.Role, idx); ok {
				label = m.emit
			}
			l.Plan.Collectives.Runs = append(l.Plan.Collectives.Runs,
				plan.CollectiveRun{Section: name, Op: k.op, Role: k.role, Runs: runsUnder(lay, label)})
		}
	}
	for _, lk := range g.LayerKinds {
		section(plan.LayerSection(lk.ID), lk.Nodes)
	}
	if len(l.Plan.Sharding) == 0 {
		l.Plan.Sharding = fixtureLayouts(in, g)
	}
	section(plan.SectionHead, g.Head)
	section(plan.SectionEmbedding, g.Embedding)
	if sp := g.Speculator; sp != nil {
		section(plan.SectionDraftEmbedding, sp.Embedding)
		section(plan.SectionDraftHead, sp.Head)
		section(plan.SectionDraftSeqHead, sp.SequentialHead)
	}
	in.Lowered = &l
	return in
}

// ppIndices is the layers [start, end) each pipeline stage holds, by the rule vLLM's
// get_pp_indices gives (the engine states it in Plan.Stages): the fixtures' own copy, so a plan of
// plain values states what an engine's lowering states.
func ppIndices(layers, pp int) [][2]int {
	parts := make([]int, pp)
	for i := range parts {
		parts[i] = layers / pp
	}
	if rem := layers % pp; rem > 0 {
		for i := 2; i < rem+2; i++ {
			parts[pp-i]++
		}
	}
	out := make([][2]int, pp)
	start := 0
	for i, n := range parts {
		out[i] = [2]int{start, start + n}
		start += n
	}
	return out
}

// fixtureLayouts states, as an engine's lowering does, the layout each node of the graph the kernel
// will plan states for itself: a plan of plain values has to carry how its model is divided. They
// are the layouts the catalog graphs stated, from the recorded oracle.
func fixtureLayouts(in Inputs, g *model.Graph) []plan.NodeLayout {
	var out []plan.NodeLayout
	section := func(name string, nodes []model.Node) {
		mn, sn := fixtureSection(in, name)
		nth := map[string]int{}
		for pos, n := range nodes {
			key := string(n.Op) + "/" + n.Role
			i := nth[key]
			nth[key]++
			if n.Op.Collective() {
				continue
			}
			if m, ok := fixtureMarking(mn, sn, string(n.Op), n.Role, i); ok && m.tp != "" {
				out = append(out, plan.NodeLayout{Section: name, Position: pos, Op: string(n.Op), TP: plan.TPLayout(m.tp)})
			}
		}
	}
	for _, lk := range g.LayerKinds {
		section(plan.LayerSection(lk.ID), lk.Nodes)
	}
	section(plan.SectionHead, g.Head)
	section(plan.SectionEmbedding, g.Embedding)
	if sp := g.Speculator; sp != nil {
		section(plan.SectionDraftEmbedding, sp.Embedding)
		section(plan.SectionDraftHead, sp.Head)
		section(plan.SectionDraftSeqHead, sp.SequentialHead)
	}
	return out
}

// statedLayout is the layout the plan states for nodes[j] of the layer kind kindID, "" where it
// states none.
func statedLayout(in Inputs, kindID string, nodes []model.Node, j int) plan.TPLayout {
	for _, l := range in.Lowered.Plan.Sharding {
		if l.Section == plan.LayerSection(kindID) && l.Op == string(nodes[j].Op) && l.Position == j {
			return l.TP
		}
	}
	return ""
}

// fixtureGraph is the graph the kernel will plan for these inputs: the model as the chip's capability
// family states it, with a drafter grafted on.
func fixtureGraph(in Inputs) (*model.Graph, bool) {
	family, _ := in.Chip.CapabilityMajor()
	g, err := in.Model.ForCapability(family)
	if err != nil {
		return nil, false
	}
	if in.Draft != nil {
		d, err := in.Draft.ForCapability(family)
		if err != nil {
			return nil, false
		}
		if g, err = withDrafter(g, d); err != nil {
			return nil, false
		}
	}
	return g, true
}

// renamedRuns restates a plan's collective decisions for a graph whose roles were renamed, node for
// node by place: the decision of a node is where it is, not what it is called.
func renamedRuns(in, renamed Inputs) []plan.CollectiveRun {
	g0, ok0 := fixtureGraph(in)
	g1, ok1 := fixtureGraph(renamed)
	if !ok0 || !ok1 {
		return nil
	}
	by := map[collectiveKey]bool{}
	for _, r := range in.Lowered.Plan.Collectives.Runs {
		by[collectiveKey{r.Section, r.Op, r.Role}] = r.Runs
	}
	var out []plan.CollectiveRun
	pair := func(name string, a, b []model.Node) {
		for i := range a {
			if !a[i].Op.Collective() || i >= len(b) {
				continue
			}
			if r, ok := by[collectiveKey{name, string(a[i].Op), a[i].Role}]; ok {
				out = append(out, plan.CollectiveRun{Section: name, Op: string(b[i].Op), Role: b[i].Role, Runs: r})
			}
		}
	}
	for i, lk := range g0.LayerKinds {
		pair(plan.LayerSection(lk.ID), lk.Nodes, g1.LayerKinds[i].Nodes)
	}
	pair(plan.SectionHead, g0.Head, g1.Head)
	pair(plan.SectionEmbedding, g0.Embedding, g1.Embedding)
	if g0.Speculator != nil && g1.Speculator != nil {
		pair(plan.SectionDraftEmbedding, g0.Speculator.Embedding, g1.Speculator.Embedding)
		pair(plan.SectionDraftHead, g0.Speculator.Head, g1.Speculator.Head)
		pair(plan.SectionDraftSeqHead, g0.Speculator.SequentialHead, g1.Speculator.SequentialHead)
	}
	return out
}

// restated is the inputs with the layouts an engine states for the model they hold now: the plan
// names a node by its place in its part, so a test that removes nodes from the graph has the
// engine state them again.
func restated(in Inputs) Inputs {
	low := cloneLowered(*in.Lowered)
	low.Plan.Sharding = nil
	in.Lowered = &low
	return completeRuns(in)
}

var (
	pagingOracleOnce sync.Once
	pagingOracle     map[string]plan.CachePaging
)

// fixturePaging is the page the catalog graphs of the target and the drafter stated for each owned
// cache on this chip's capability family, from the recorded oracle: what an engine's lowering states.
func fixturePaging(in Inputs, family int) []plan.CachePaging {
	pagingOracleOnce.Do(func() {
		pagingOracle = map[string]plan.CachePaging{}
		f, err := os.Open("../../testdata/graph-sharding/pre-strip-paging.tsv")
		if err != nil {
			panic(err)
		}
		defer func() { _ = f.Close() }()
		sc := bufio.NewScanner(f)
		for sc.Scan() {
			p := strings.Split(sc.Text(), "\t")
			var b, a int
			_, _ = fmt.Sscanf(p[3], "%d", &b)
			_, _ = fmt.Sscanf(p[4], "%d", &a)
			pagingOracle[strings.Join(p[:3], "\t")] = plan.CachePaging{Cache: p[2], BlockSize: b, PageAlignment: a}
		}
	})
	var out []plan.CachePaging
	seen := map[string]bool{}
	for _, m := range []*model.Graph{in.Model, in.Draft} {
		if m == nil {
			continue
		}
		names := collectCacheNames(m)
		sorted := make([]string, 0, len(names))
		for name := range names {
			sorted = append(sorted, name)
		}
		sort.Strings(sorted)
		for _, name := range sorted {
			if pg, ok := pagingOracle[fmt.Sprintf("%s\t%d\t%s", m.Name, family, name)]; ok && !seen[name] {
				seen[name] = true
				out = append(out, pg)
			}
		}
	}
	return out
}

func collectCacheNames(g *model.Graph) map[string]bool {
	out := map[string]bool{}
	g.EachNode(func(_ string, n model.Node) {
		for _, c := range n.Caches {
			if c.Owned {
				out[c.Name] = true
			}
		}
	})
	return out
}
