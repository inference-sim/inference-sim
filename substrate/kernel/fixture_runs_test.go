package latencykernel

import (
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

// runsUnder answers a graph's emit condition for a layout.
func runsUnder(l resolve.Layout, c model.EmitCondition) bool {
	switch c {
	case model.EmitAlways:
		return true
	case model.EmitTensorParallel:
		return l.TP > 1
	case model.EmitExpertParallel:
		return l.MoEDispatches()
	case model.EmitTensorParallelUnlessSequenceParallelMoE:
		return l.TP > 1 && !l.SequenceParallelMoE
	case model.EmitSequenceParallel:
		return l.ModelSequenceParallel
	case model.EmitTensorParallelUnlessSequenceParallel:
		return l.TP > 1 && !l.ModelSequenceParallel
	case model.EmitTensorParallelWithoutExpertParallel:
		return l.TP > 1 && l.ExpertWidth <= 1
	case model.EmitExpertParallelWithoutDispatch:
		return l.ExpertWidth > 1 && l.TP > 1 && !l.MoEDispatches()
	}
	return false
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
		for _, r := range model.WindowRings(g, in.Draft) {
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
		for _, n := range nodes {
			k := collectiveKey{name, string(n.Op), n.Role}
			if !n.Op.Collective() || have[k] {
				continue
			}
			have[k] = true
			l.Plan.Collectives.Runs = append(l.Plan.Collectives.Runs,
				plan.CollectiveRun{Section: name, Op: k.op, Role: k.role, Runs: runsUnder(lay, n.Emit)})
		}
	}
	for _, lk := range g.LayerKinds {
		section(plan.LayerSection(lk.ID), lk.Nodes)
	}
	if len(l.Plan.Sharding) == 0 {
		l.Plan.Sharding = fixtureLayouts(g)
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
// will plan states for itself: a plan of plain values has to carry how its model is divided.
func fixtureLayouts(g *model.Graph) []plan.NodeLayout {
	var out []plan.NodeLayout
	section := func(name string, nodes []model.Node) {
		nth := map[string]int{}
		for _, n := range nodes {
			key := string(n.Op) + "/" + n.Role
			i := nth[key]
			nth[key]++
			if !n.Op.Collective() && n.TP != "" {
				out = append(out, plan.NodeLayout{Section: name, Op: string(n.Op), Role: n.Role, Index: i, TP: string(n.TP)})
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
