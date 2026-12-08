// Moved from inference-sim/sim/kernelmodel/harness/blisrun.go at 01bbf6bf50c4b81bc91b0bfdb9b26f91e3155b60.
// Moved from inference-sim/sim/kernelmodel/harness/gaps.go at 01bbf6bf50c4b81bc91b0bfdb9b26f91e3155b60.
// (writeScenarioVariant, applyPointConfig and schemaValue; StatedRunSettings is original.)

package build

import (
	"bytes"
	"encoding/json"
	"fmt"
	"reflect"
	"strconv"
	"strings"

	"gopkg.in/yaml.v3"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"

	blisschemas "github.com/inference-sim/inference-sim/substrate/contracts"

	"github.com/inference-sim/inference-sim/engines/vllm/core/engineconfig"
	"github.com/inference-sim/inference-sim/engines/vllm/core/kernelmodel"
	"github.com/inference-sim/inference-sim/engines/vllm/core/vllm"
)

// RunSettings are the settings one measured point ran with that a scoring harness restates on a
// scenario before replaying it: the scheduler's caps, the block size, prefix caching, the context
// bound, the memory utilization, expert parallelism and, when the run passed one, the CUDA graph
// capture ceiling. The engine block is the engine model's, so the harness hands these over and
// this package writes them onto it (ScenarioVariant).
//
// EngineVersion is the vLLM release the measured run ran, as its log records it (the same version
// the harness restates block_size by, #2678), or empty for a point of the pin. A release before the
// extensible KV cache became the default (PredatesExtensibleKVCache) sized its KV cache from the
// profiling estimate, so its variant states enable_extensible_kv_cache: false; a release at or
// after it, or an unknown one, states nothing and takes the pin's default. A release before the
// "auto" all-to-all default (PredatesAutoAll2All) ran allgather_reducescatter for an unstated
// backend, so its variant states that where the pool leaves all2all_backend to "auto" and runs
// expert parallelism.
type RunSettings struct {
	MaxNumSeqs              int
	MaxNumBatchedTokens     int
	BlockSize               int
	PrefixCachingDisabled   bool
	MaxModelLen             int
	GPUMemoryUtilization    float64
	EnableExpertParallel    bool
	MaxCUDAGraphCaptureSize *int
	EngineVersion           string
}

// PredatesExtensibleKVCache is whether the vLLM release named by version (a log's version string,
// such as "0.25.0" or "0.23.1rc1.dev231+g8b00f4123") is before v0.34.0, the first release with the
// extensible KV cache (vLLM 860da3dafd, #56492), which _resolve_extensible_kv_cache turns on where
// it is unset (vllm/config/vllm.py:3180-3260@v0.34.0). Such a release sized the KV pool from the
// profiling estimate, and its unstated gpu_memory_utilization was 0.92, not 1.0. A version that
// does not parse is not known to predate it: false.
func PredatesExtensibleKVCache(version string) bool {
	parts := strings.SplitN(version, ".", 3)
	if len(parts) < 2 {
		return false
	}
	major, err1 := strconv.Atoi(parts[0])
	minor, err2 := strconv.Atoi(parts[1])
	return err1 == nil && err2 == nil && major == 0 && minor < 34
}

// PredatesAutoAll2All is whether the vLLM release named by version (a log's version string, as
// PredatesExtensibleKVCache reads it) is before v0.34.1rc0, the first tag where an unstated
// all2all_backend is "auto" (vLLM cf0a516f95). "auto" runs flashinfer_nvlink_one_sided for expert
// parallelism on GB200, GB300, VR200 or one HGX B200 or B300 node (_resolve_all2all_backend,
// vllm/config/parallel.py:129-172, called at :708@3b3ffc97; the fallback at vllm/config/vllm.py:1195-1211,
// called at :2033@3b3ffc97). Every release before it defaulted to allgather_reducescatter
// (vllm/config/parallel.py:229@v0.34.0, :220@v0.33.0). A dev build of the v0.34.0 rc line from the
// main branch reads as v0.34.0 and is taken to predate it. A version that does not parse is not
// known to predate it: false.
func PredatesAutoAll2All(version string) bool {
	parts := strings.SplitN(version, ".", 4)
	if len(parts) < 2 {
		return false
	}
	major, err1 := strconv.Atoi(parts[0])
	minor, err2 := strconv.Atoi(parts[1])
	if err1 != nil || err2 != nil || major != 0 {
		return false
	}
	if minor != 34 {
		return minor < 34
	}
	patch := 0
	if len(parts) > 2 {
		// "1rc0" and "0+3b3ffc977c2a" are patch 1 and 0.
		digits := parts[2]
		if i := strings.IndexFunc(digits, func(r rune) bool { return r < '0' || r > '9' }); i >= 0 {
			digits = digits[:i]
		}
		p, err := strconv.Atoi(digits)
		if err != nil {
			return false
		}
		patch = p
	}
	return patch < 1
}

// predatesAll2AllDefault is the backend an unstated all2all_backend ran on a release before
// PredatesAutoAll2All's change.
const predatesAll2AllDefault = "allgather_reducescatter"

// StatedRunSettings are the run settings m's pool states, which a harness restates a point with
// where the run recorded nothing better: the engine block's caps, block size, context bound and
// memory utilization as written, prefix caching off only where the block disables it, and the
// expert parallelism the kernel resolved. It errors as Model.Engine does, for a pool that states no
// block size, sequence cap or token budget. MaxCUDAGraphCaptureSize is nil: a variant keeps the
// scenario's own ceiling unless a run passed one.
func StatedRunSettings(m *kernelmodel.Model) (RunSettings, error) {
	e, err := m.Engine()
	if err != nil {
		return RunSettings{}, err
	}
	d := m.Deployment()
	return RunSettings{
		MaxNumSeqs:            e.MaxNumSeqs,
		MaxNumBatchedTokens:   e.MaxNumBatchedTokens,
		BlockSize:             e.BlockSize,
		PrefixCachingDisabled: d.PrefixCachingDisabled,
		MaxModelLen:           int(e.MaxModelLen),
		GPUMemoryUtilization:  e.GPUMemoryUtilization,
		EnableExpertParallel:  d.ExpertParallel,
	}, nil
}

// BlockSizeStatement is what a pool says of its block_size, for a harness restating a run whose
// engine release is not the pin's (#2678).
type BlockSizeStatement struct {
	// Stated is whether the pool states block_size. When false the pin resolved the size
	// (RunSettings.BlockSize is that resolution).
	Stated bool
	// AsRecorded is the size an unstated block_size resolves to on the releases whose default was
	// 16, as the block-size oracle recorded it on such a release (kernelmodel.Model.BlockSizeAsRecorded);
	// zero when the pool states one, or that table does not resolve the deployment.
	AsRecorded int
}

// StatedBlockSize is m's pool's BlockSizeStatement.
func StatedBlockSize(m *kernelmodel.Model) BlockSizeStatement {
	// A release whose settings are returned as stated carries no source, and Engine refuses an
	// unstated block_size for it, so an absent source is a stated size.
	src, has := m.EngineSources()["block_size"]
	if !has || src == vllm.SourceStated {
		return BlockSizeStatement{Stated: true}
	}
	recorded, _ := m.BlockSizeAsRecorded()
	return BlockSizeStatement{AsRecorded: recorded}
}

// ScenarioVariant is the scenario file src with its single pool's run settings replaced by rs:
// max_num_seqs, max_num_batched_tokens, block_size, enable_prefix_caching, max_model_len,
// gpu_memory_utilization, parallel.enable_expert_parallel, when rs states one,
// max_cudagraph_capture_size and, for a run of a release before the extensible KV cache
// (RunSettings.EngineVersion), enable_extensible_kv_cache: false and, with expert parallelism and
// all2all_backend left to "auto", the release's all2all_backend (PredatesAutoAll2All). Everything else is carried over as the committed file states it.
//
// The file is decoded and re-encoded through the blis-schemas types (the kernel's own loader)
// rather than edited as text, so the variant is a well-formed Scenario + Deployment pair by
// construction and a field the schema does not know is refused rather than copied. Prefix caching
// is written in both directions, so the variant states the point's resolved value rather than
// leaving it to the tri-state's default.
//
// A scenario stating more than one pool is refused: the resolved settings describe one engine. A
// non-nil router becomes the variant's router block; a scenario that already states one is
// refused rather than overwritten.
func ScenarioVariant(src string, rs RunSettings, router *deployment.Router) ([]byte, error) {
	sc, dep, err := blisschemas.LoadBundle(src)
	if err != nil {
		return nil, err
	}
	if len(dep.Pools) != 1 {
		return nil, fmt.Errorf("%s states %d pools; the harness scores one aggregated pool", src, len(dep.Pools))
	}
	if err := applyRunSettings(&dep.Pools[0], rs); err != nil {
		return nil, fmt.Errorf("%s: %w", src, err)
	}
	if router != nil {
		if dep.Router != nil {
			return nil, fmt.Errorf("%s states a router block; the harness routes every point with its own", src)
		}
		dep.Router = router
	}
	var buf bytes.Buffer
	enc := yaml.NewEncoder(&buf)
	enc.SetIndent(2)
	if err := enc.Encode(sc); err != nil {
		return nil, fmt.Errorf("encoding scenario: %w", err)
	}
	if err := enc.Encode(dep); err != nil {
		return nil, fmt.Errorf("encoding deployment: %w", err)
	}
	if err := enc.Close(); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

// applyRunSettings writes a point's run settings onto a pool: its engine block decoded as vLLM's
// engine configuration, the settings written, and the block encoded back.
func applyRunSettings(pool *deployment.Pool, rs RunSettings) error {
	e, err := kernelmodel.DecodeEngine(*pool)
	if err != nil {
		return err
	}
	writeRunSettings(&e, rs)
	pool.Parallel.EnableExpertParallel = rs.EnableExpertParallel
	return kernelmodel.SetEngine(pool, e)
}

// writeRunSettings writes the run settings that live in the engine block.
func writeRunSettings(e *engineconfig.Engine, rs RunSettings) {
	e.MaxNumSeqs = rs.MaxNumSeqs
	e.MaxNumBatchedTokens = rs.MaxNumBatchedTokens
	e.BlockSize = rs.BlockSize
	enabled := !rs.PrefixCachingDisabled
	e.EnablePrefixCaching = &enabled
	e.MaxModelLen = engineconfig.MaxModelLen(rs.MaxModelLen)
	e.GPUMemoryUtilization = rs.GPUMemoryUtilization
	if rs.MaxCUDAGraphCaptureSize != nil {
		c := *rs.MaxCUDAGraphCaptureSize
		e.MaxCUDAGraphCaptureSize = &c
	}
	// The recorded release's sizing mode, unless the scenario states one (as a stated block_size
	// is kept).
	if e.EnableExtensibleKVCache == nil && PredatesExtensibleKVCache(rs.EngineVersion) {
		off := false
		e.EnableExtensibleKVCache = &off
	}
	// The recorded release's all-to-all backend, where the scenario leaves it to "auto" and the
	// run had expert parallelism: "auto" can only pick the one-sided backend with it.
	if (e.All2AllBackend == "" || e.All2AllBackend == "auto") && rs.EnableExpertParallel &&
		PredatesAutoAll2All(rs.EngineVersion) {
		e.All2AllBackend = predatesAll2AllDefault
	}
}

// PoolEngineValue is the value pool states for a setting named by its engine-block or parallel
// YAML key, decoded the way a JSON measurement is (so the two compare), after rs is written onto
// it, and whether either block has such a field at all. An unstated field reads as nil.
//
// A harness compares the settings a run passed with what its variant states through this, so it
// names no engine field itself.
func PoolEngineValue(pool deployment.Pool, rs *RunSettings, key string) (any, bool) {
	e, err := kernelmodel.DecodeEngine(pool)
	if err != nil {
		return nil, false
	}
	if rs != nil {
		writeRunSettings(&e, *rs)
		pool.Parallel.EnableExpertParallel = rs.EnableExpertParallel
	}
	for _, v := range []reflect.Value{reflect.ValueOf(e), reflect.ValueOf(pool.Parallel)} {
		t := v.Type()
		for i := 0; i < t.NumField(); i++ {
			tag := strings.Split(t.Field(i).Tag.Get("yaml"), ",")[0]
			if tag != key {
				continue
			}
			f := v.Field(i)
			if f.Kind() == reflect.Pointer && f.IsNil() {
				return nil, true
			}
			if f.IsZero() {
				return nil, true // omitempty: unstated
			}
			raw, err := json.Marshal(f.Interface())
			if err != nil {
				return nil, true
			}
			var out any
			if err := json.Unmarshal(raw, &out); err != nil {
				return string(raw), true
			}
			return out, true
		}
	}
	return nil, false
}
