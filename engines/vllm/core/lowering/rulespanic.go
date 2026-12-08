// Original to blis-vllm.
// Moved unchanged from blis-substrate's kernel/rulespanic.go at
// 00817b10798cbc00f560e51921c30c7084fa5e0c, with the rules calls it guards (inference-sim/inference-sim#2479).

package lowering

import (
	"github.com/inference-sim/inference-sim/engines/vllm/core/rulepack/pack"
	"github.com/inference-sim/inference-sim/substrate/contracts/check"
	"github.com/inference-sim/inference-sim/substrate/contracts/enginefacts"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
)

// rulesPanic is a panic raised inside the caller's rules while a pool is lowered.
// Lower recovers only this type, so a panic in the lowering's own code still surfaces as a panic.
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

// ResolvedAll2AllBackend is not part of enginefacts.EngineRules: a pack that binds a default
// all2all_backend to passthrough beside a self-communicating MoE backend offers it, and the
// wrapper passes it on (resolvedAll2AllBackend falls back to EffectiveAll2AllBackend otherwise).
func (r panicTagged) ResolvedAll2AllBackend(backend, moeBackend string) string {
	defer tag()
	return resolvedAll2AllBackend(r.EngineRules, backend, moeBackend)
}

// ResolvedAll2AllBackendFor is likewise offered by a pack that resolves "auto" against the
// deployment (core/rulepack/pack); the wrapper passes it on, or answers as resolvedAll2AllBackend.
func (r panicTagged) ResolvedAll2AllBackendFor(backend, moeBackend string, d pack.All2AllDeployment) (string, string) {
	defer tag()
	if b, ok := r.EngineRules.(interface {
		ResolvedAll2AllBackendFor(backend, moeBackend string, d pack.All2AllDeployment) (string, string)
	}); ok {
		return b.ResolvedAll2AllBackendFor(backend, moeBackend, d)
	}
	return resolvedAll2AllBackend(r.EngineRules, backend, moeBackend), ""
}

// All2AllBindingRefusal is likewise offered by a pack that knows the binding.
func (r panicTagged) All2AllBindingRefusal(backend, moeBackend string) string {
	defer tag()
	if b, ok := r.EngineRules.(interface {
		All2AllBindingRefusal(backend, moeBackend string) string
	}); ok {
		return b.All2AllBindingRefusal(backend, moeBackend)
	}
	return ""
}

// OwnsSequenceParallel forwards the optional question to the rules, which answer false when they
// carry no such rule.
func (r panicTagged) OwnsSequenceParallel(architecture string) bool {
	defer tag()
	if o, ok := r.EngineRules.(ownSequenceParallel); ok {
		return o.OwnsSequenceParallel(architecture)
	}
	return false
}

// Paging forwards the optional question to the rules, which answer none when they carry no such rule.
func (r panicTagged) Paging(architecture string, family int, cache string) (int, int, bool) {
	defer tag()
	if o, ok := r.EngineRules.(pagingRules); ok {
		return o.Paging(architecture, family, cache)
	}
	return 0, 0, false
}
