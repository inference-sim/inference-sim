package latencykernel

import (
	"github.com/inference-sim/inference-sim/substrate/contracts"
	"github.com/inference-sim/inference-sim/substrate/contracts/check"
	"github.com/inference-sim/inference-sim/substrate/contracts/enginefacts"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
)

// rulesPanic is a panic raised inside the caller's rules while a kernel is built.
// buildGuarded recovers only this type, so a panic in the kernel's own code still surfaces as a panic.
type rulesPanic struct{ v any }

// panicTagged forwards every enginefacts.EngineRules method to the caller's rules and re-raises a
// panic from one of them as a rulesPanic. Its method set is the interface's, so a method
// added to enginefacts.EngineRules fails to compile here until it is forwarded too.
type panicTagged struct{ enginefacts.EngineRules }

func tag() {
	if p := recover(); p != nil {
		if _, ok := p.(rulesPanic); ok {
			panic(p)
		}
		panic(rulesPanic{p})
	}
}

func (r panicTagged) EngineVersion() string {
	defer tag()
	return r.EngineRules.EngineVersion()
}

func (r panicTagged) SpeculativeMethodAccepted(method string) bool {
	defer tag()
	return r.EngineRules.SpeculativeMethodAccepted(method)
}

func (r panicTagged) SpeculativeMethodNames() []string {
	defer tag()
	return r.EngineRules.SpeculativeMethodNames()
}

func (r panicTagged) AsyncCompatibleSpeculative(method string) (bool, bool) {
	defer tag()
	return r.EngineRules.AsyncCompatibleSpeculative(method)
}

func (r panicTagged) EngramOnHostByDefault() bool {
	defer tag()
	return r.EngineRules.EngramOnHostByDefault()
}

func (r panicTagged) DCPCommBackendNames() map[string]bool {
	defer tag()
	return r.EngineRules.DCPCommBackendNames()
}

func (r panicTagged) MegaMoEBackend(name string) bool {
	defer tag()
	return r.EngineRules.MegaMoEBackend(name)
}

func (r panicTagged) SequenceParallelMoE(backend string, expertParallel bool, tp, dp int) bool {
	defer tag()
	return r.EngineRules.SequenceParallelMoE(backend, expertParallel, tp, dp)
}

func (r panicTagged) ModelSequenceParallel(architecture string, pl deployment.Parallelism, moeBackend string) bool {
	defer tag()
	return r.EngineRules.ModelSequenceParallel(architecture, pl, moeBackend)
}

func (r panicTagged) CustomAllReduceSupportsWidth(tp int) bool {
	defer tag()
	return r.EngineRules.CustomAllReduceSupportsWidth(tp)
}

func (r panicTagged) TritonFetchWithholdsSMs(pageBytes int) int {
	defer tag()
	return r.EngineRules.TritonFetchWithholdsSMs(pageBytes)
}

func (r panicTagged) DBOEngages(enabled bool, totalTokens int, uniformDecode bool) bool {
	defer tag()
	return r.EngineRules.DBOEngages(enabled, totalTokens, uniformDecode)
}

func (r panicTagged) EffectiveAll2AllBackend(backend string) string {
	defer tag()
	return r.EngineRules.EffectiveAll2AllBackend(backend)
}

func (r panicTagged) ResolveCacheDType(architecture string, family, tp int, requested string) string {
	defer tag()
	return r.EngineRules.ResolveCacheDType(architecture, family, tp, requested)
}

func (r panicTagged) WindowPagesPerRequest(c model.Cache, engineBlock, inFlight, extraRetained, maxModelLen int) int {
	defer tag()
	return r.EngineRules.WindowPagesPerRequest(c, engineBlock, inFlight, extraRetained, maxModelLen)
}

func (r panicTagged) KVCacheGroups(in enginefacts.KVCacheGroupsInput) (enginefacts.KVCacheGrouping, error) {
	defer tag()
	return r.EngineRules.KVCacheGroups(in)
}

func (r panicTagged) CheckEngineBlock(at string, b deployment.EngineBlock) *validate.Problems {
	defer tag()
	return r.EngineRules.CheckEngineBlock(at, b)
}

func (r panicTagged) CheckConnectorOptions(at string, b deployment.EngineBlock) *validate.Problems {
	defer tag()
	return r.EngineRules.CheckConnectorOptions(at, b)
}

func (r panicTagged) DraftTokens(b deployment.EngineBlock) int {
	defer tag()
	return r.EngineRules.DraftTokens(b)
}

func (r panicTagged) CUDAGraphCaptureSizes(in enginefacts.CUDAGraphCaptureInput) (enginefacts.CUDAGraphCapture, bool, error) {
	defer tag()
	return r.EngineRules.CUDAGraphCaptureSizes(in)
}

func (r panicTagged) ResolveDPLoadBalancing(pl deployment.Parallelism) deployment.DPLoadBalancing {
	defer tag()
	return r.EngineRules.ResolveDPLoadBalancing(pl)
}

// checkerTagged forwards the engine's document checks (contracts.EngineChecker) and re-raises a
// panic from one of them as a rulesPanic, as panicTagged does for the rules.
type checkerTagged struct{ contracts.EngineChecker }

func (c checkerTagged) EngineVersion() string {
	defer tag()
	return c.EngineChecker.EngineVersion()
}

func (c checkerTagged) CheckEngineBlock(at string, b deployment.EngineBlock) *validate.Problems {
	defer tag()
	return c.EngineChecker.CheckEngineBlock(at, b)
}

func (c checkerTagged) CheckConnectorOptions(at string, b deployment.EngineBlock) *validate.Problems {
	defer tag()
	return c.EngineChecker.CheckConnectorOptions(at, b)
}

func (c checkerTagged) DraftTokens(b deployment.EngineBlock) int {
	defer tag()
	return c.EngineChecker.DraftTokens(b)
}

// GroupWith is the engine's function for the requests to group KV cache layers, from its rules, with
// a panic in the rules reported as a refusal that names them (NewGrouped).
func GroupWith(r enginefacts.EngineRules) func(enginefacts.KVCacheGroupsInput) (enginefacts.KVCacheGrouping, error) {
	return panicTagged{r}.KVCacheGroups
}
