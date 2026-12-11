package cmd

// The pair form of blis estimate: a disaggregated prefill/decode deployment answered as its two
// engines and the handoff between them (design §8.12), without the pair's event loop. Each node is
// answered by the reduced form of one engine (reduceEngine) on its unpaired twin
// (engine.PairNode.UnpairedTwin), which schedules the requests the node serves as the node does:
// the prefill node computes each prompt and samples at most its first token; the decode node holds
// the prompt its peer computed and emits the output. The handoff is the transfers the node that
// starts them states (engine.PairNode.HandoffMoves), priced as a run prices them
// (sim.TransferDemandOf, cluster.AloneTicks), and shared, when the run shares links among the
// handoffs in flight, by the handoffs that cross the same link. A client's cycle runs through both
// nodes, so each node sees the other's time as part of the cycle: the two forms are solved in
// turn until the cycle they imply agrees. The replicas of a role are alike and share the load
// evenly; the router's choice among them is not modelled (a pair form, not a router form). Nor are lockstep
// bursts (inference-sim/inference-sim#2889): with identical output lengths the decode node ends the requests that
// joined one step in one step and releases their clients together, and the group queues at the prefill nodes. The
// form prices each node under spread arrivals, so at 3P1D, 16 clients, 2048/256 tokens and 4 render workers its time
// to first token is 293.4 ms against run's 352.3 ms (332.5 ms at 1 worker, whose single render thread spaces the
// group out); with an output-length spread (stdev 64) run's is 301-308 ms. A fix needs one step-grain trajectory of
// both nodes together, with the router's split of each group over the prefill replicas. Until then such a closed loop
// (identical output lengths) is the open gap pd-lockstep-bursts, which the event loop answers (estimatePD).

import (
	"fmt"
	"math"
	"sort"

	"github.com/sirupsen/logrus"

	"github.com/inference-sim/inference-sim/sim"
	"github.com/inference-sim/inference-sim/sim/cluster"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
)

// pdPassLimit is the most rounds of the two nodes' forms before the pair form leaves the load to
// the timed form; pdAgree is the relative change of the cycle at which the rounds stop.
const (
	pdPassLimit = 12
	pdAgree     = 0.002
)

// isPair says the deployment is disaggregated into prefill and decode instances.
func (d deployFacts) isPair() bool {
	return d.config.PrefillInstances+d.config.DecodeInstances > 0 || kernelPDOpened != nil
}

// pairBlocker names why a disaggregated deployment is not a pair the pair form answers, or "".
func (d deployFacts) pairBlocker() estimateCause {
	c := d.config
	switch {
	case c.PrefillInstances < 1 || c.DecodeInstances < 1:
		return refusedCause("a disaggregated deployment without both a prefill and a decode instance")
	case c.SharedInstances+c.EncodeInstances > 0 || c.PrefillInstances+c.DecodeInstances != len(d.cs.Instances()):
		return refusedCause("a disaggregated deployment with instances that are neither prefill nor decode")
	case c.InstanceEndpoint == nil:
		return refusedCause("a disaggregated deployment that does not place its instances")
	case d.kvOffload.Enabled || d.decodeOffl.Enabled:
		return causeOf(gapKVOffload, "a KV offload tier")
	case d.autoscalerUs > 0 || len(c.NodePools) > 0:
		return causeOf(gapAutoscaler, "an autoscaler or node pools")
	case len(adapterIDsOf(d.lora)) > 0:
		return causeOf(gapLoRA, "LoRA adapters")
	case len(sloPriorityOverrides) > 0:
		return causeOf(gapPriorities, "request priorities")
	}
	return estimateCause{}
}

// pairNodes are the instance indices of each role, in instance order.
func (d deployFacts) pairNodes() (pre, dec []int) {
	roles := d.cs.PoolMembership()
	for i, inst := range d.cs.Instances() {
		switch r := roles[string(inst.ID())]; {
		case r.Has(cluster.PoolRolePrefill) && !r.Has(cluster.PoolRoleDecode):
			pre = append(pre, i)
		case r.Has(cluster.PoolRoleDecode) && !r.Has(cluster.PoolRolePrefill):
			dec = append(dec, i)
		}
	}
	return pre, dec
}

// pairHandoff is one request's handoff from a prefill node to a decode node: its seconds alone on
// the fabric (as the run's cluster prices a handoff, AloneTicks) and, per link it crosses, the
// seconds it holds that link and the handoffs a second each replica pair puts on it (the share
// of the pairs whose handoffs cross the link).
type pairHandoff struct {
	alone float64
	links map[string]pairLink
	// writes says the handoff is peer WRITEs (SGLang's push), which the run's cluster always shares among the
	// transfers on a link (its arbiter admits every WRITE); a pull shares only under PDTransferContention.
	writes bool
}

type pairLink struct {
	hold, share float64
}

// handoffOf prices the handoff of a prompt of promptTokens from instance pi to instance di.
func (d deployFacts) handoffOf(pi, di, promptTokens int, pre, dec []int) (pairHandoff, estimateCause) {
	insts := d.cs.Instances()
	at := func(i int) plan.Endpoint { return d.config.InstanceEndpoint(insts[i].ID()) }
	var moves []struct {
		eng engine.Engine
		drv *sim.EngineDriver
		ts  []engine.Transfer
	}
	for _, n := range []struct{ self, peer int }{{pi, di}, {di, pi}} {
		drv := insts[n.self].Driver()
		node, ok := drv.Engine().(engine.PairNode)
		if !ok {
			return pairHandoff{}, causeOf(gapEngineUnreadable, "a node of a disaggregated pair that does not state its handoff")
		}
		ts, err := node.HandoffMoves(promptTokens, at(n.self), at(n.peer))
		if err != nil {
			return pairHandoff{}, causeOf(gapLoadRefused, "a handoff the pair's node refuses to state: "+err.Error())
		}
		if len(ts) > 0 {
			moves = append(moves, struct {
				eng engine.Engine
				drv *sim.EngineDriver
				ts  []engine.Transfer
			}{drv.Engine(), drv, ts})
		}
	}
	if len(moves) == 0 {
		return pairHandoff{}, causeOf(gapEngineUnreadable, "a disaggregated pair whose nodes state no handoff")
	}
	h := pairHandoff{links: map[string]pairLink{}}
	// The pairs whose handoffs cross a link: those whose prefill (or decode) node sits where this pair's does.
	share := func(nodes []int, of int) float64 {
		n := 0
		for _, i := range nodes {
			if at(i).Node == at(of).Node {
				n++
			}
		}
		return float64(n) / float64(len(nodes))
	}
	for _, m := range moves {
		last := 0.0
		for _, t := range m.ts {
			demand, err := sim.TransferDemandOf(m.eng, m.drv.HostFacts().Environment, t)
			if err != nil {
				return pairHandoff{}, causeOf(gapLoadRefused, "a handoff the cost model refuses: "+err.Error())
			}
			flow := cluster.FlowOf(demand)
			sec := float64(cluster.AloneTicks(flow)) / 1e6
			// A node's loads run one after another for a request; its writes go chunk by chunk as the prefill computes
			// them, so the handoff ends with the last.
			if t.Kind == engine.TransferLoad {
				h.alone += sec
			} else {
				last = sec
			}
			if t.Kind == engine.TransferStore && t.Move.Kind == plan.TransferPeer {
				h.writes = true
			}
			for _, l := range flow.Links {
				if l.BytesPerSecond <= 0 {
					continue
				}
				pl := h.links[l.ID]
				pl.hold += float64(flow.Bytes) / l.BytesPerSecond
				pl.share = math.Max(share(pre, pi), share(dec, di))
				h.links[l.ID] = pl
			}
		}
		h.alone += last
	}
	return h, estimateCause{}
}

// seconds is the handoff's mean time when handoffs arrive at rate requests a second over all the
// pairs: alone without link sharing; with it, the time on the busiest link it crosses as a shared
// (processor-sharing) link, alone / (1 - utilisation).
func (h pairHandoff) seconds(rate float64, shared bool) float64 {
	if !shared {
		return h.alone
	}
	rho := 0.0
	for _, l := range h.links {
		rho = math.Max(rho, rate*l.share*l.hold)
	}
	return h.alone / math.Max(1-rho, 0.05)
}

// reduce is the reduced form's answer for the deployment: the pair form for a disaggregated pair, else one engine's.
func (d deployFacts) reduce(w *reducedWorkload) (*reducedAnswer, estimateCause) {
	if d.isPair() {
		return d.reducePair(w)
	}
	return d.reduceEngine(w)
}

// estimatePD answers a disaggregated pair by the pair form and writes the Result, or returns why
// the pair form does not answer it.
func (d deployFacts) estimatePD(w *reducedWorkload, ctx emitContext) estimateCause {
	a, why := d.reducePair(w)
	if why.some() {
		return why
	}
	// A closed loop with identical output lengths releases the decode node's clients in lockstep groups, which the
	// form does not price (the header's limit): its time to first token is 10 to 20 percent below run's at the README's
	// 3P1D example (TestEstimatePairFormKnownLimitLockstepBursts), so the event loop answers it.
	if w.open == nil && w.outputSD == 0 {
		return causeOf(gapPDLockstep, "a disaggregated pair under a closed loop with identical output lengths, whose decode node "+
			"releases its clients in lockstep groups that the pair form does not price")
	}
	if why := a.timeoutRisk(); why.some() && !w.noRunTimeout {
		return why
	}
	if why := a.deadlineRisk(); why.some() {
		return why
	}
	if why := a.transientRisk(); why.some() {
		return why
	}
	if h := d.cs.Horizon(); h != math.MaxInt64 && float64(h)/1e6 < a.start+a.res.Duration+w.rampMean {
		return causeOf(gapHorizon, "a horizon that ends the run before the form's predicted end")
	}
	d.emitReduced(a, ctx)
	return estimateCause{}
}

// reducePair is the pair form's answer for a reduced workload, the counterpart of reduceEngine for a
// disaggregated pair (an agentic replay's service law asks it as it asks reduceEngine): its time to
// first token from the client's send, its time per output token and its window are the pair's.
func (d deployFacts) reducePair(w *reducedWorkload) (*reducedAnswer, estimateCause) {
	if why := d.pairBlocker(); why.some() {
		return nil, why
	}
	pre, dec := d.pairNodes()
	if len(pre) == 0 || len(dec) == 0 {
		return nil, refusedCause("a disaggregated deployment without both a prefill and a decode instance")
	}
	twin := func(i int) (engine.Engine, estimateCause) {
		drv := d.cs.Instances()[i].Driver()
		if drv == nil {
			return nil, refusedCause("an instance with no engine")
		}
		node, ok := drv.Engine().(engine.PairNode)
		if !ok {
			return nil, causeOf(gapEngineUnreadable, "a node of a disaggregated pair that states no unpaired twin")
		}
		t, err := node.UnpairedTwin(true)
		if err != nil {
			return nil, causeOf(gapEngineUnreadable, "a node of a disaggregated pair whose unpaired twin is refused: "+err.Error())
		}
		return t, estimateCause{}
	}
	pd, dd := d, d
	var why estimateCause
	pd.at, dd.at = pre[0], dec[0]
	if pd.unpaired, why = twin(pre[0]); why.some() {
		return nil, why
	}
	if dd.unpaired, why = twin(dec[0]); why.some() {
		return nil, why
	}
	hand, why := d.handoffOf(pre[0], dec[0], int(math.Round(w.promptMean)), pre, dec)
	if why.some() {
		return nil, why
	}
	gateway := float64(d.router.GatewayLatencyUs) / 1e6
	np, nd := float64(len(pre)), float64(len(dec))
	if w.open == nil { // a closed loop of fewer clients than replicas keeps only as many replicas busy
		np, nd = math.Min(np, float64(w.clients)), math.Min(nd, float64(w.clients))
	}
	// Each replica of a role takes its share of the clients (or of the arrivals) and of the requests.
	wp, wd := *w, *w
	split := func(x *reducedWorkload, n float64) {
		x.clients = max(int(math.Round(float64(w.clients)/n)), 1)
		x.requests = max(int(math.Round(float64(w.requests)/n)), x.clients)
		if w.open != nil {
			o := *w.open
			o.rate /= n
			x.open, x.clients = &o, 1
		}
		if w.maxRunning > 0 {
			x.maxRunning = max(int(math.Ceil(float64(w.maxRunning)/n)), 1)
		}
	}
	split(&wp, np)
	split(&wd, nd)
	wp.pairNode, wd.pairNode = true, true
	// The prefill node's request samples at most the first output token (the proxy's max_tokens 1).
	wp.outMean, wp.outputSD, wp.outputQ = 1, 0, []int{1}
	wd.remotePrompt, wd.probePrompt = true, 1
	var ap, ad *reducedAnswer
	cycle, xfer, prefillTime := 0.0, hand.alone, 0.0
	shared := d.config.PDTransferContention || hand.writes
	for pass := 0; ; pass++ {
		if pass == pdPassLimit {
			return nil, causeOf(gapLoadRefused, "a disaggregated pair whose two nodes' forms do not agree on the cycle")
		}
		if ap, why = pd.reduceEngine(&wp); why.some() {
			return nil, why
		}
		// The prefill node's time for a request, from its send to its prompt's end; the handoff and the decode follow.
		prefillTime = ap.res.TTFTMean + ap.load.CompletionHost - wp.afterExtra
		logrus.Infof("estimate: pair pass %d: prefill node TTFT mean %.4f p90 %.4f, duration %.3f s for %d requests, after %.4f s",
			pass, ap.res.TTFTMean, ap.res.TTFTP90, ap.res.Duration, wp.requests, wp.afterExtra)
		wd.preExtra = prefillTime - gateway + xfer
		if ad, why = dd.reduceEngine(&wd); why.some() {
			return nil, why
		}
		e2e := ad.res.TTFTMean + (w.outMean-1)*ad.res.TPOTMean + ad.load.CompletionHost
		rate := float64(w.clients) / math.Max(e2e, 1e-9) // a closed loop: every client's cycle is its request's time
		if w.open != nil {
			rate = w.open.rate
		}
		xfer = hand.seconds(rate, shared)
		next := math.Max(e2e-prefillTime, 0)
		if w.open != nil || (pass > 0 && math.Abs(e2e/math.Max(cycle, 1e-12)-1) < pdAgree) {
			cycle = e2e
			break
		}
		cycle = e2e
		wp.afterExtra = next
	}
	// The pair's figures are the decode node's: its time to first token counts from the client's send, through the
	// prefill and the handoff (run's parent TTFT, arrival to the first token the decode node emits); its requests and
	// window are the whole deployment's.
	a := *ad
	a.w = w
	// The decode replicas, nd of them, complete wd.requests each in the decode node's window: the deployment's requests take
	// the window in proportion.
	a.res.Duration = ad.res.Duration * float64(w.requests) / (float64(wd.requests) * nd)
	if len(ad.byLength) > 0 && len(ap.byLength) == len(ad.byLength) {
		// An open loop's time to first token by prompt length: each length's own prefill, in place of the mean the decode
		// node was solved with.
		a.byLength = make([]float64, len(ad.byLength))
		for i := range ad.byLength {
			a.byLength[i] = ad.byLength[i] - wd.preExtra + (ap.byLength[i] - gateway) + xfer
		}
	}
	a.regime = fmt.Sprintf("a disaggregated %s pair of %d prefill and %d decode instances, each node by the reduced form "+
		"of one engine and the handoff priced as the run prices it", scenarioEngine.Kind, len(pre), len(dec))
	if w.open == nil {
		a.regime += fmt.Sprintf(", under a closed loop of %d clients", w.clients)
	} else {
		a.regime += fmt.Sprintf(", under open-loop arrivals at %.4g requests/s", w.open.rate)
	}
	links := make([]string, 0, len(hand.links))
	for l := range hand.links {
		links = append(links, l)
	}
	sort.Strings(links)
	a.stats = map[string]float64{"pd_prefill_instances": np, "pd_decode_instances": nd,
		"pd_prefill_time_s": prefillTime, "pd_handoff_s": xfer, "pd_handoff_alone_s": hand.alone,
		"pd_cycle_s": cycle, "pd_handoff_links": float64(len(links))}
	return &a, estimateCause{}
}
