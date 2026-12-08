package cmd

// blis estimate has run's coverage by design (design §8.12, goal ZF): every input run or replay answers,
// estimate answers by a reduced form, and it never runs the event loop. A regime whose reduced form is
// not built yet is an open gap. Its name is a constant here, which the reduced path gives its cause (causeOf), and only an
// open gap may still be answered by the event loop. Estimate warns that it does so and names the gap in
// the Result's evaluator path. Any other input without a reduced form is refused with its cause, so a
// missing form surfaces as a refusal that TestEstimateAnswersWhatRunAnswersByTheReducedForm catches
// (run answers that input), never as a slow answer. A gap leaves this table when its form lands, and
// the table is then empty.

import (
	"slices"

	"github.com/sirupsen/logrus"

	"github.com/inference-sim/inference-sim/sim/cluster"
)

// The open gaps' names. A gap is named where the reduced path gives its cause (causeOf), and listed in
// estimateOpenGaps, so a source cannot name a gap the table lacks.
const (
	gapKVOffload         = "kv-offload"
	gapPrefillRuleUnread = "prefill-rule-unread"
	gapStepUnpriced      = "step-unpriced"
	gapMeasurementWindow = "measurement-window"
	gapPhasedWorkload    = "phased-workload"
	gapRouter            = "router"
	gapAutoscaler        = "autoscaler"
	gapLoRA              = "lora"
	gapPriorities        = "priorities"
	gapHorizon           = "horizon"
	gapDeadline          = "deadline"
	gapOpenLoopTransient = "open-loop-transient"
	gapClosedLoopShort   = "closed-loop-transient"
	gapSessionAccumulate = "session-accumulate"
	gapThinkTime         = "think-time"
	gapClientFeatures    = "client-features"
	gapClientLengths     = "client-lengths"
	gapMixedLoops        = "mixed-loops"
	gapCohorts           = "cohorts"
	gapLengthLaw         = "length-law"
	gapArrivalProcess    = "arrival-process"
	gapSessionRounds     = "session-rounds"
	gapSessionReplay     = "session-replay"
	gapExpiredDeadline   = "expired-deadline"
	gapMultimodal        = "multimodal"
	gapSharedPrefix      = "shared-prefix"
	gapStreamInterval    = "stream-interval"
	gapEngineUnreadable  = "engine-unreadable"
	gapLoadRefused       = "load-refused"
	gapEngineFormLimit   = "engine-reduced-form-limit"
	gapPDLockstep        = "pd-lockstep-bursts"
)

// estimateOpenGaps are the open gaps: the regimes run or replay answers that the reduced path does not
// model yet.
var estimateOpenGaps = []string{
	gapKVOffload, gapPrefillRuleUnread, gapStepUnpriced, gapMeasurementWindow, gapPhasedWorkload, gapRouter,
	gapAutoscaler, gapLoRA, gapPriorities, gapHorizon, gapDeadline, gapOpenLoopTransient, gapClosedLoopShort, gapSessionAccumulate, gapThinkTime,
	gapClientFeatures, gapClientLengths, gapMixedLoops, gapCohorts, gapLengthLaw, gapArrivalProcess,
	gapSessionRounds, gapSessionReplay, gapExpiredDeadline, gapMultimodal, gapSharedPrefix, gapStreamInterval,
	gapEngineUnreadable, gapLoadRefused, gapEngineFormLimit, gapPDLockstep, agenticGap,
}

// estimateCause is why the reduced path does not answer an input: a human-readable text and, for an
// input run or replay answers, the name of the open gap it falls into. The zero value is no cause. A
// cause with no gap is a refusal: run or replay refuses that input too.
type estimateCause struct{ gap, text string }

// causeOf is the cause of an open gap.
func causeOf(gap, text string) estimateCause { return estimateCause{gap, text} }

// refusal is the cause of an input run or replay refuses too (or an engine state no run can have).
func refusedCause(text string) estimateCause { return estimateCause{"", text} }

// some says the cause is a cause (the zero value is none).
func (c estimateCause) some() bool { return c.text != "" || c.gap != "" }

func (c estimateCause) String() string { return c.text }

// agenticGap is the open gap of the agentic presets (agentx-*): every agentic replay the reduced path does
// not answer yet, whatever its cause, which the Result's regime states.
const agenticGap = "agentic"

// refuseUnlessOpenGap refuses an input without a reduced form, naming its cause, unless the cause is an
// open gap's (or the input is an agentic replay); it then warns and returns the gap's name.
func refuseUnlessOpenGap(why estimateCause, agentic bool) string {
	gap := why.gap
	if gap != "" && !slices.Contains(estimateOpenGaps, gap) {
		panic("estimate: a cause names the open gap " + gap + ", which is not in estimateOpenGaps")
	}
	if agentic {
		gap = agenticGap
	}
	if gap == "" {
		logrus.Fatalf("estimate: no reduced form answers this input: %s", why)
	}
	logrus.Warnf("estimate: open gap %s (%s): this regime has no reduced form yet, so the event loop answers it", gap, why)
	return gap
}

// clusterEventLoop is run's and replay's event loop over the cluster. It is a variable only so the
// estimate contract test can replace it with a stub that panics: estimate must answer without it.
var clusterEventLoop = func(cs *cluster.ClusterSimulator) error { return cs.Run() }
