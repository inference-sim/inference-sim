package cmd

// blis estimate has run's coverage by design (design §8.12, goal ZF): every input run or replay answers,
// estimate answers by a reduced form, and it never runs the event loop. A regime whose reduced form is
// not built yet is an open gap. It is named here with the cause the reduced path gives, and only an
// open gap may still be answered by the event loop. Estimate warns that it does so and names the gap in
// the Result's evaluator path. Any other input without a reduced form is refused with its cause, so a
// missing form surfaces as a refusal that TestEstimateAnswersWhatRunAnswersByTheReducedForm catches
// (run answers that input), never as a slow answer. A gap leaves this table when its form lands, and
// the table is then empty.

import (
	"strings"

	"github.com/sirupsen/logrus"

	"github.com/inference-sim/inference-sim/sim/cluster"
)

// estimateOpenGap is one regime with no reduced form yet: the cause the reduced path gives (a prefix of
// it) and the gap's name.
type estimateOpenGap struct{ cause, name string }

// estimateOpenGaps are the open gaps, each named by the cause the reduced path gives.
var estimateOpenGaps = []estimateOpenGap{
	{"a KV offload tier", "kv-offload"},
	{"an engine whose prefill rule cannot be read", "prefill-rule-unread"},
	{"a step the engine refused to price", "step-unpriced"},
	{"a measurement window with a warm-up or a duration", "measurement-window"},
	{"a phased workload", "phased-workload"},
	{"instances behind the router", "router"},
	{"an autoscaler or node pools", "autoscaler"},
	{"LoRA adapters", "lora"},
	{"request priorities", "priorities"},
	{"a horizon that ends the run", "horizon"},
	{"requests that approach the", "deadline"},
	{"an open loop too short to reach its steady state", "open-loop-transient"},
}

// openGapOf names the open gap whose cause why gives, or "" when why is no open gap's.
func openGapOf(why string) string {
	for _, g := range estimateOpenGaps {
		if strings.Contains(why, g.cause) {
			return g.name
		}
	}
	return ""
}

// agenticGap is the open gap of the agentic presets (agentx-*): every agentic replay the reduced path does
// not answer yet, whatever its cause, which the Result's regime states.
const agenticGap = "agentic"

// refuseUnlessOpenGap refuses an input without a reduced form, naming its cause, unless the cause is an
// open gap's (or the input is an agentic replay); it then warns and returns the gap's name.
func refuseUnlessOpenGap(why string, agentic bool) string {
	gap := openGapOf(why)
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
