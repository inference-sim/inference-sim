package cmd

import (
	"github.com/inference-sim/inference-sim/engines/sglang/sglangengine"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
)

// peerMessageLatencyUs is the time a peer message takes from sender to receiver, in microseconds: the
// named substitution peer_message_delivery_latency. vLLM's p2p tier sends them over ZMQ between
// instances; nothing in the data this repository may use measures that round trip, so the run assumes
// one value for every pair and states it in the Result (peer_message_delivery_latency_us) beside the
// messages it carried and dropped. It moves when a measurement replaces it.
const peerMessageLatencyUs = 100

// pdPushProtocol reports whether the run's P/D pairs run as SGLang's disaggregation does
// (cluster.DeploymentConfig.PDPush): the scenario's engine is SGLang's, the run is disaggregated,
// and the engine declares both the prefill and the decode role. A vLLM run, a colocated run and an
// engine that declares only colocated take the pull model. The cluster refuses a pair whose
// instances are not both engines that can take part (mixed-kind P/D).
func pdPushProtocol(pd *kernelPools) bool {
	if pd == nil || scenarioEngine.Kind != engineKindSGLang {
		return false
	}
	var prefill, decode bool
	for _, r := range sglangengine.Roles() {
		prefill = prefill || r == deployment.RolePrefill
		decode = decode || r == deployment.RoleDecode
	}
	return prefill && decode
}
