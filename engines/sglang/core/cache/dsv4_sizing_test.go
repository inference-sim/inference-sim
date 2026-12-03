// Original to blis-sglang.

package cache

import (
	"encoding/json"
	"errors"
	"fmt"
	"path/filepath"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/engines/sglang/internal/testgz"
)

// The DeepSeek-V4 pool sizing is compared with SGLang's own DSV4PoolConfigurator, which
// oracle/run_pools.py builds from each entry of oracle/scenarios-pools/dsv4-sizing-*.json and asks
// for calculate_pool_sizes, calculate_pool_sizes_from_max_tokens and
// finalize_with_max_running_requests. The golden holds each entry's inputs and what SGLang
// answered, or the exception it raised; every integer and every float is compared exactly.

type dsv4Model struct {
	QKNopeHeadDim    int   `json:"qk_nope_head_dim"`
	QKRopeHeadDim    int   `json:"qk_rope_head_dim"`
	IndexHeadDim     int   `json:"index_head_dim"`
	ContextLen       int   `json:"context_len"`
	WindowSize       int   `json:"window_size"`
	CompressRatios   []int `json:"compress_ratios"`
	KVSourceLayerIDs []int `json:"kv_source_layer_ids"`
}

type dsv4Runtime struct {
	PageSize           int      `json:"page_size"`
	AttnDPSize         *int     `json:"attn_dp_size"`
	MaxRunningRequests *int     `json:"max_running_requests"`
	ChunkedPrefillSize *int     `json:"chunked_prefill_size"`
	DisableOverlap     bool     `json:"disable_overlap_schedule"`
	SWAFullTokensRatio *float64 `json:"swa_full_tokens_ratio"`
	SWAPrefixTails     *int     `json:"swa_prefix_tails"`
	DisableRadixCache  bool     `json:"disable_radix_cache"`
	SpecAlgorithm      *string  `json:"speculative_algorithm"`
	SpecNumSteps       *int     `json:"speculative_num_steps"`
	SpecEagleTopk      *int     `json:"speculative_eagle_topk"`
	SpecNumDraft       *int     `json:"speculative_num_draft_tokens"`
	DisaggMode         *string  `json:"disaggregation_mode"`
	DisaggExtraSlots   *int     `json:"disaggregation_decode_extra_slots"`
	DSV4AttnBackend    *string  `json:"dsv4_attn_backend"`
	StageStart         int      `json:"stage_start"`
	StageEnd           int      `json:"stage_end"`
	SlidingWindowSize  *int     `json:"sliding_window_size"`
}

type dsv4Refusal struct {
	Type    string `json:"type"`
	Message string `json:"message"`
}

type dsv4Config struct {
	MaxTotal      int  `json:"max_total_num_tokens"`
	Full          int  `json:"full_max_total_num_tokens"`
	SWA           int  `json:"swa_max_total_num_tokens"`
	C4            int  `json:"c4_max_total_num_tokens"`
	C128          int  `json:"c128_max_total_num_tokens"`
	C4State       int  `json:"c4_state_pool_size"`
	C128State     int  `json:"c128_state_pool_size"`
	MaxRunningReq *int `json:"max_running_requests"`
}

// dsv4Call is what one call answered: a config or a refusal.
type dsv4Call struct {
	Config  *dsv4Config  `json:"config"`
	Refused *dsv4Refusal `json:"refused"`
}

type dsv4Case struct {
	Name   string `json:"name"`
	Inputs struct {
		Model             string            `json:"model"`
		Env               map[string]string `json:"env"`
		AvailableBytes    *int              `json:"available_bytes"`
		MaxTotalNumTokens *int              `json:"max_total_num_tokens"`
		Runtime           json.RawMessage   `json:"runtime"`
	} `json:"inputs"`
	Published struct {
		MaxDraft *int `json:"max_speculative_num_draft_tokens"`
	} `json:"published"`
	InitType  string `json:"init_refused_type"`
	InitMsg   string `json:"init_refused_message"`
	Internals struct {
		KVBytes            int            `json:"kv_bytes"`
		IndexerBytes       int            `json:"indexer_bytes_per_token"`
		LowRatioIndexBytes int            `json:"low_ratio_index_bytes"`
		RingSizes          map[string]int `json:"ring_sizes"`
		OwnerLayers        map[string]int `json:"owner_layers"`
		NumLayersTotal     int            `json:"num_layers_total"`
		SWARatio           float64        `json:"swa_ratio"`
		SWAPrefixTails     int            `json:"swa_prefix_tails"`
		SWACapTokens       *int           `json:"swa_cap_tokens"`
		BytesPerSWAToken   float64        `json:"bytes_per_swa_token"`
		BytesPerFullToken  float64        `json:"bytes_per_full_token"`
		SpecInfl           float64        `json:"spec_infl"`
		RequestedMRR       *int           `json:"requested_max_running_requests_per_worker"`
	} `json:"internals"`
	ResolvedMRR *int `json:"resolved_max_running_requests"`
	FixedBytes  *struct {
		C128State int     `json:"c128_state"`
		C2State   int     `json:"c2_state"`
		SWA       float64 `json:"swa"`
	} `json:"fixed_bytes"`
	Calculate *dsv4Call `json:"calculate_pool_sizes"`
	FromMax   *dsv4Call `json:"calculate_pool_sizes_from_max_tokens"`
	Finalize  *dsv4Call `json:"finalize_with_max_running_requests"`
}

type dsv4Trace struct {
	Models map[string]dsv4Model `json:"dsv4_models"`
	Env    map[string]string    `json:"dsv4_env"`
	// IndexPageSize is DSV41_INDEX_PAGE_SIZE as SGLang's import computed it on the oracle's platform.
	IndexPageSize int        `json:"dsv4_index_page_size"`
	Cases         []dsv4Case `json:"dsv4_sizing"`
	Helpers       struct {
		RingSize []struct {
			Ratio        int    `json:"ratio"`
			NumDraft     int    `json:"num_draft_tokens"`
			Experimental bool   `json:"experimental"`
			Ring         int    `json:"ring"`
			Refused      string `json:"refused"`
		} `json:"ring_size"`
		WritePad []struct {
			Ratio, Ring, Pad int
		} `json:"write_pad"`
		PageBytes []struct {
			PageSize int `json:"page_size"`
			Bytes    int `json:"bytes"`
		} `json:"page_bytes"`
		IndexerBytes []struct {
			IndexHeadDim int  `json:"index_head_dim"`
			FP4          bool `json:"fp4"`
			Bytes        int  `json:"bytes"`
		} `json:"indexer_bytes"`
	} `json:"dsv4_helpers"`
}

func loadDSV4(t *testing.T) map[string]dsv4Trace {
	t.Helper()
	paths, err := testgz.Glob(filepath.Join(PoolsGoldenDir, "direct", "dsv4-sizing-*.trace.json"))
	if err != nil {
		t.Fatal(err)
	}
	out := map[string]dsv4Trace{}
	for _, p := range paths {
		raw, err := testgz.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		var tr dsv4Trace
		if err := json.Unmarshal(raw, &tr); err != nil {
			t.Fatalf("%s: %v", p, err)
		}
		out[strings.TrimSuffix(filepath.Base(p), ".trace.json")] = tr
	}
	if len(out) == 0 {
		t.Fatal("no dsv4-sizing golden")
	}
	return out
}

func strOr(p *string, def string) string {
	if p == nil {
		return def
	}
	return *p
}

// dsv4Input is the port's input for a case: the model's shape, the runtime settings and the
// environment, exactly as the scenario gave them to SGLang.
func dsv4Input(t *testing.T, tr dsv4Trace, c dsv4Case) DSV4SizingInput {
	t.Helper()
	m, ok := tr.Models[c.Inputs.Model]
	if !ok {
		t.Fatalf("%s: no model %q", c.Name, c.Inputs.Model)
	}
	var r dsv4Runtime
	if err := json.Unmarshal(c.Inputs.Runtime, &r); err != nil {
		t.Fatal(err)
	}
	env := DefaultDSV4Env()
	for k, v := range tr.Env {
		applyDSV4Env(t, &env, k, v)
	}
	for k, v := range c.Inputs.Env {
		applyDSV4Env(t, &env, k, v)
	}
	return DSV4SizingInput{
		QKNopeHeadDim: m.QKNopeHeadDim, QKRopeHeadDim: m.QKRopeHeadDim, IndexHeadDim: m.IndexHeadDim,
		ContextLen: m.ContextLen, WindowSize: m.WindowSize, CompressRatios: m.CompressRatios,
		KVSourceLayerIDs: m.KVSourceLayerIDs, StageStart: r.StageStart, StageEnd: r.StageEnd, IndexPageSize: tr.IndexPageSize,
		PageSize: r.PageSize, AttnDPSize: orInt(r.AttnDPSize, 1), SlidingWindowSize: r.SlidingWindowSize,
		DSV4AttnBackend: strOr(r.DSV4AttnBackend, "flashmla"), DisableRadixCache: r.DisableRadixCache,
		DisableOverlap: r.DisableOverlap, MaxRunningRequests: r.MaxRunningRequests, ChunkedPrefillSize: r.ChunkedPrefillSize,
		SWAFullTokensRatio: r.SWAFullTokensRatio, SWAPrefixTails: r.SWAPrefixTails,
		DisaggregationMode: strOr(r.DisaggMode, "null"), DecodeExtraSlots: r.DisaggExtraSlots,
		SpeculativeAlgo: strOr(r.SpecAlgorithm, ""), SpeculativeSteps: r.SpecNumSteps, SpeculativeTopk: r.SpecEagleTopk,
		SpeculativeDraft: r.SpecNumDraft, SpeculativeMaxDraft: c.Published.MaxDraft, Env: env,
	}
}

func applyDSV4Env(t *testing.T, e *DSV4Env, k, v string) {
	t.Helper()
	switch k {
	case "SGLANG_OPT_USE_ONLINE_COMPRESS":
		e.OnlineCompress = v == "1"
	case "SGLANG_EXPERIMENTAL_ONLINE_C128_MTP":
		e.ExperimentalOnlineC128MTP = v == "1"
	case "SGLANG_SWA_EVICTION_INTERVAL":
		n := 0
		for _, ch := range v {
			n = n*10 + int(ch-'0')
		}
		e.SWAEvictionInterval = n
	case "SGLANG_DSV4_COMPRESS_STATE_DTYPE":
		e.CompressStateDtype = v
	case "SGLANG_DSV4_KV_LAYOUT":
		e.KVLayout = v
	case "SGLANG_DSV4_COMPRESSED_KV_LAYOUT":
		e.CompressedKVLayout = v
	default:
		t.Fatalf("the test does not map SGLang's %s", k)
	}
}

// sameRefusal fails unless err is the exception SGLang raised, by type and message.
func sameRefusal(t *testing.T, where string, err error, want *dsv4Refusal) {
	t.Helper()
	var got *DSV4Error
	if !errors.As(err, &got) {
		t.Errorf("%s: SGLang raised %s(%q); the port gave %v", where, want.Type, want.Message, err)
		return
	}
	if got.Type != want.Type || got.Message != want.Message {
		t.Errorf("%s: SGLang raised %s(%q); the port raised %s(%q)", where, want.Type, want.Message, got.Type, got.Message)
	}
}

func sameConfig(t *testing.T, where string, got DSV4PoolConfig, want *dsv4Config) {
	t.Helper()
	w := DSV4PoolConfig{MaxTotalNumTokens: want.MaxTotal, MaxRunningRequests: want.MaxRunningReq,
		FullMaxTotalNumTokens: want.Full, SWAMaxTotalNumTokens: want.SWA, C4MaxTotalNumTokens: want.C4,
		C128MaxTotalNumTokens: want.C128, C4StatePoolSize: want.C4State, C128StatePoolSize: want.C128State}
	same := got.MaxTotalNumTokens == w.MaxTotalNumTokens && got.FullMaxTotalNumTokens == w.FullMaxTotalNumTokens &&
		got.SWAMaxTotalNumTokens == w.SWAMaxTotalNumTokens && got.C4MaxTotalNumTokens == w.C4MaxTotalNumTokens &&
		got.C128MaxTotalNumTokens == w.C128MaxTotalNumTokens && got.C4StatePoolSize == w.C4StatePoolSize &&
		got.C128StatePoolSize == w.C128StatePoolSize && (got.MaxRunningRequests == nil) == (w.MaxRunningRequests == nil) &&
		(got.MaxRunningRequests == nil || *got.MaxRunningRequests == *w.MaxRunningRequests)
	if !same {
		t.Errorf("%s: the port sizes %+v, SGLang %+v (max_running_requests %v)", where, got, w, want.MaxRunningReq)
	}
}

// Every case of the three scenarios (the DeepSeek-V4-Pro and V4.1-Flash shapes and an every-ratio
// shape, with the online c128 state off and on) is sized as SGLang sizes it: the constructor's
// derived quantities, the three calls' pool counts, the fixed bytes, and each refusal's type and
// message.
func TestDSV4PoolSizingIsSGLangs(t *testing.T) {
	var cases, refusedInit, refusedCall, sized, finalized int
	for file, tr := range loadDSV4(t) {
		for _, c := range tr.Cases {
			cases++
			where := file + "/" + c.Name
			in := dsv4Input(t, tr, c)
			cfg, err := NewDSV4Configurator(in)
			if c.InitType != "" {
				refusedInit++
				sameRefusal(t, where+" constructor", err, &dsv4Refusal{c.InitType, c.InitMsg})
				continue
			}
			if err != nil {
				t.Errorf("%s: the port refuses the constructor, SGLang does not: %v", where, err)
				continue
			}
			checkInternals(t, where, cfg, c)
			page := in.PageSize
			var sizing DSV4Sizing
			var full *int
			if c.Inputs.AvailableBytes != nil {
				sizing, err = cfg.CalculatePoolSizes(*c.Inputs.AvailableBytes, page)
				if c.Calculate.Refused != nil {
					refusedCall++
					sameRefusal(t, where+" calculate_pool_sizes", err, c.Calculate.Refused)
				} else if err != nil {
					t.Errorf("%s: calculate_pool_sizes: %v", where, err)
				} else {
					sized++
					sameConfig(t, where+" calculate_pool_sizes", sizing.Config, c.Calculate.Config)
					if sizing.ResolvedMaxRunningRequests != *c.ResolvedMRR {
						t.Errorf("%s: per-worker request count %d, SGLang %d", where, sizing.ResolvedMaxRunningRequests, *c.ResolvedMRR)
					}
					if sizing.C128StateFixedBytes != c.FixedBytes.C128State || sizing.C2StateFixedBytes != c.FixedBytes.C2State ||
						sizing.SWAFixedBytes != c.FixedBytes.SWA {
						t.Errorf("%s: fixed bytes c128 %d c2 %d swa %v, SGLang %d %d %v", where, sizing.C128StateFixedBytes,
							sizing.C2StateFixedBytes, sizing.SWAFixedBytes, c.FixedBytes.C128State, c.FixedBytes.C2State, c.FixedBytes.SWA)
					}
					wantFixed := float64(c.FixedBytes.C128State+c.FixedBytes.C2State) + c.FixedBytes.SWA
					if sizing.FixedBytes != wantFixed {
						t.Errorf("%s: fixed bytes %v, SGLang's three parts add to %v", where, sizing.FixedBytes, wantFixed)
					}
					full = &sizing.Config.FullMaxTotalNumTokens
					fin := sizing.Config
					mrr := *c.ResolvedMRR
					fin.MaxRunningRequests = &mrr
					got, err := cfg.FinalizeWithMaxRunningRequests(fin)
					if err != nil || c.Finalize == nil || c.Finalize.Config == nil {
						t.Errorf("%s: finalize: %v, SGLang's %+v", where, err, c.Finalize)
					} else {
						finalized++
						sameConfig(t, where+" finalize_with_max_running_requests", got, c.Finalize.Config)
					}
				}
			}
			if c.Inputs.MaxTotalNumTokens != nil {
				v := *c.Inputs.MaxTotalNumTokens
				full = &v
			}
			if c.FromMax != nil {
				got, err := cfg.CalculatePoolSizesFromMaxTokens(*full, page)
				if c.FromMax.Refused != nil {
					refusedCall++
					sameRefusal(t, where+" calculate_pool_sizes_from_max_tokens", err, c.FromMax.Refused)
				} else if err != nil {
					t.Errorf("%s: calculate_pool_sizes_from_max_tokens: %v", where, err)
				} else {
					sameConfig(t, where+" calculate_pool_sizes_from_max_tokens", got, c.FromMax.Config)
				}
			}
		}
	}
	// The scenarios must reach every kind of answer, or a comparison could pass by never running.
	if cases < 600 || sized < 300 || finalized < 300 || refusedInit < 40 || refusedCall < 20 {
		t.Errorf("%d cases, %d sized, %d finalized, %d refused by the constructor, %d refused by a call: the scenarios shrank", cases, sized, finalized, refusedInit, refusedCall)
	}
}

func checkInternals(t *testing.T, where string, cfg *DSV4Configurator, c dsv4Case) {
	t.Helper()
	w := c.Internals
	if cfg.kvBytes != w.KVBytes || cfg.indexerBytes != w.IndexerBytes || cfg.lowRatioIdxBytes != w.LowRatioIndexBytes ||
		cfg.numLayersTotal != w.NumLayersTotal || cfg.swaPrefixTails != w.SWAPrefixTails {
		t.Errorf("%s: kv %d indexer %d low-ratio indexer %d layers %d tails %d; SGLang %d %d %d %d %d", where, cfg.kvBytes,
			cfg.indexerBytes, cfg.lowRatioIdxBytes, cfg.numLayersTotal, cfg.swaPrefixTails, w.KVBytes, w.IndexerBytes,
			w.LowRatioIndexBytes, w.NumLayersTotal, w.SWAPrefixTails)
	}
	if cfg.bytesPerFull != w.BytesPerFullToken || cfg.bytesPerSWA != w.BytesPerSWAToken || cfg.specInfl != w.SpecInfl || cfg.swaRatio != w.SWARatio {
		t.Errorf("%s: bytes per full token %v, per SWA token %v, inflation %v, ratio %v; SGLang %v %v %v %v", where,
			cfg.bytesPerFull, cfg.bytesPerSWA, cfg.specInfl, cfg.swaRatio, w.BytesPerFullToken, w.BytesPerSWAToken, w.SpecInfl, w.SWARatio)
	}
	if (cfg.swaCapTokens == nil) != (w.SWACapTokens == nil) || (cfg.swaCapTokens != nil && *cfg.swaCapTokens != *w.SWACapTokens) {
		t.Errorf("%s: SWA cap %v tokens, SGLang %v", where, cfg.swaCapTokens, w.SWACapTokens)
	}
	if (cfg.perWorkerMRR == nil) != (w.RequestedMRR == nil) || (cfg.perWorkerMRR != nil && *cfg.perWorkerMRR != *w.RequestedMRR) {
		t.Errorf("%s: per-worker request cap %v, SGLang %v", where, cfg.perWorkerMRR, w.RequestedMRR)
	}
	if len(cfg.ringSizes) != len(w.RingSizes) || len(cfg.owners) != len(w.OwnerLayers) {
		t.Errorf("%s: rings %v owners %v; SGLang %v %v", where, cfg.ringSizes, cfg.owners, w.RingSizes, w.OwnerLayers)
	}
	for k, v := range w.RingSizes {
		if got := cfg.ringSizes[atoiRatio(t, k)]; got != v {
			t.Errorf("%s: ratio %s ring %d, SGLang %d", where, k, got, v)
		}
	}
	for k, v := range w.OwnerLayers {
		if got := cfg.numLayers(atoiRatio(t, k)); got != v {
			t.Errorf("%s: ratio %s owns %d layers, SGLang %d", where, k, got, v)
		}
	}
}

func atoiRatio(t *testing.T, s string) int {
	t.Helper()
	n := 0
	for _, ch := range s {
		if ch < '0' || ch > '9' {
			t.Fatalf("ratio %q", s)
		}
		n = n*10 + int(ch-'0')
	}
	return n
}

// What a V4.1 layout, HiSparse and encoder replay need is not sized: each is refused by the SGLang
// setting that selects it, and the refusal is not the one SGLang itself raises for a plain GPU.
func TestDSV4RefusesWhatItDoesNotSizeByName(t *testing.T) {
	ok := func() DSV4SizingInput {
		ratios := []int{128, 4, 128, 4}
		mrr, chunk := 8, 2048
		window := 128
		return DSV4SizingInput{QKNopeHeadDim: 448, QKRopeHeadDim: 64, IndexHeadDim: 128, ContextLen: 1 << 20, WindowSize: 128,
			CompressRatios: ratios, StageEnd: 4, PageSize: 256, IndexPageSize: 64, AttnDPSize: 1, SlidingWindowSize: &window,
			DSV4AttnBackend: "flashmla", MaxRunningRequests: &mrr, ChunkedPrefillSize: &chunk, DisaggregationMode: "null",
			Env: DefaultDSV4Env()}
	}
	base := ok()
	if _, err := SizeDSV4Pools(base, 64<<30); err != nil {
		t.Fatalf("the accepted partner is refused: %v", err)
	}
	for _, c := range []struct {
		name   string
		change func(*DSV4SizingInput)
		want   string
	}{
		{"HiSparse", func(in *DSV4SizingInput) { in.EnableHiSparse = true }, "--enable-hisparse"},
		{"encoder replay", func(in *DSV4SizingInput) { in.EncoderSWAReplay = true }, "enable_encoder_swa_bounded_replay"},
		{"V4.1 layout on SM100", func(in *DSV4SizingInput) { in.IsSM100 = true; in.Env.KVLayout = "v41" }, "SGLANG_DSV4_KV_LAYOUT=v41"},
		{"mega backend on SM100", func(in *DSV4SizingInput) { in.IsSM100 = true; in.DSV4AttnBackend = "flashmla_mega" }, "SGLANG_DSV4_KV_LAYOUT=v41"},
		{"NONE as a speculative algorithm", func(in *DSV4SizingInput) { in.SpeculativeAlgo = "NONE" }, "--speculative-algorithm NONE"},
	} {
		in := base
		c.change(&in)
		_, err := SizeDSV4Pools(in, 64<<30)
		var np *DSV4NotPorted
		if !errors.As(err, &np) || !strings.Contains(np.Setting, c.want) {
			t.Errorf("%s: %v; want a refusal naming %s", c.name, err, c.want)
		}
	}
}

// The request count a finalize call needs must be set, as SGLang asserts.
func TestDSV4FinalizeNeedsARequestCount(t *testing.T) {
	for _, tr := range loadDSV4(t) {
		for _, c := range tr.Cases {
			if c.InitType != "" {
				continue
			}
			cfg, err := NewDSV4Configurator(dsv4Input(t, tr, c))
			if err != nil {
				t.Fatal(err)
			}
			_, err = cfg.FinalizeWithMaxRunningRequests(DSV4PoolConfig{})
			var e *DSV4Error
			if !errors.As(err, &e) || e.Type != "AssertionError" {
				t.Errorf("a config with no request count: %v; want SGLang's AssertionError", err)
			}
			return
		}
	}
}

// The helpers the configurator calls, over the grids SGLang's own functions were asked: the ring a
// request keeps for a ratio and a draft count (with the online c128 state off and on, and the
// experimental draft path on and off), the draft count a ring serves, a V4 page's bytes and a
// token's indexer bytes.
func TestDSV4HelpersAreSGLangs(t *testing.T) {
	n := 0
	for file, tr := range loadDSV4(t) {
		env := DefaultDSV4Env()
		for k, v := range tr.Env {
			applyDSV4Env(t, &env, k, v)
		}
		for _, h := range tr.Helpers.RingSize {
			e := env
			e.ExperimentalOnlineC128MTP = h.Experimental
			got, err := compressStateRingSize(h.Ratio, h.NumDraft, e)
			if h.Refused != "" {
				sameRefusal(t, fmt.Sprintf("%s ring(ratio %d, %d drafts)", file, h.Ratio, h.NumDraft), err, &dsv4Refusal{"AssertionError", h.Refused})
			} else if err != nil || got != h.Ring {
				t.Errorf("%s: ring(ratio %d, %d drafts, experimental %v) = %d, %v; SGLang %d", file, h.Ratio, h.NumDraft, h.Experimental, got, err, h.Ring)
			}
			n++
		}
		for _, h := range tr.Helpers.WritePad {
			if got := compressStateWritePad(h.Ratio, h.Ring); got != h.Pad {
				t.Errorf("%s: write pad(ratio %d, ring %d) = %d; SGLang %d", file, h.Ratio, h.Ring, got, h.Pad)
			}
			n++
		}
		for _, h := range tr.Helpers.PageBytes {
			if got := v4PageBytes(h.PageSize); got != h.Bytes {
				t.Errorf("%s: a V4 page of %d tokens holds %d bytes; SGLang %d", file, h.PageSize, got, h.Bytes)
			}
			n++
		}
		for _, h := range tr.Helpers.IndexerBytes {
			if got := indexerBytesPerToken(h.IndexHeadDim, h.FP4); got != h.Bytes {
				t.Errorf("%s: indexer bytes(%d, fp4 %v) = %d; SGLang %d", file, h.IndexHeadDim, h.FP4, got, h.Bytes)
			}
			n++
		}
	}
	if n < 250 {
		t.Errorf("only %d helper answers compared", n)
	}
}

// Python 3.12's sum() of floats compensates its rounding error, as the oracle's does, so SGLang's
// per-token byte sum is reproduced bit for bit. The expected values are what CPython 3.12 gives
// for sum() of the same lists.
func TestPySumCompensatesLikeCPython(t *testing.T) {
	for _, c := range []struct {
		xs   []float64
		want float64
	}{
		{nil, 0},
		{[]float64{1e100, 1.0, -1e100}, 1.0},
		{[]float64{0.1, 0.2, 0.3}, 0.6},
		{[]float64{1.0, 1e-16, 1e-16, 1e-16}, 1.0000000000000002},
		{[]float64{5586.75, 0.25}, 5587},
	} {
		if got := pySum(c.xs); got != c.want {
			t.Errorf("sum(%v) = %v, CPython 3.12 gives %v", c.xs, got, c.want)
		}
	}
}

// A stage is a range of layers counted from zero. A range past the model's layers is SGLang's
// IndexError; an inverted range holds no layers.
func TestDSV4StageRanges(t *testing.T) {
	for _, tr := range loadDSV4(t) {
		for _, c := range tr.Cases {
			if c.InitType != "" || c.Inputs.AvailableBytes == nil {
				continue
			}
			in := dsv4Input(t, tr, c)
			in.StageStart = -1
			if _, err := NewDSV4Configurator(in); err == nil {
				t.Errorf("a stage starting at layer -1 is accepted")
			}
			in.StageStart, in.StageEnd = 5, 3
			cfg, err := NewDSV4Configurator(in)
			if err != nil {
				t.Fatalf("an inverted stage: %v", err)
			}
			if cfg.numLayersTotal != 0 || len(cfg.owners) != 0 {
				t.Errorf("an inverted stage holds %d layers, %d owner ratios", cfg.numLayersTotal, len(cfg.owners))
			}
			return
		}
	}
}

// DSV41_INDEX_PAGE_SIZE is 64 or 128 on every platform SGLang runs on, and the sizing divides by
// it, so an input that leaves it out is refused instead of sized with a guess.
func TestDSV4NeedsTheIndexPageSize(t *testing.T) {
	for _, tr := range loadDSV4(t) {
		for _, c := range tr.Cases {
			if c.InitType != "" || c.Inputs.AvailableBytes == nil {
				continue
			}
			in := dsv4Input(t, tr, c)
			for _, bad := range []int{0, -64} {
				in.IndexPageSize = bad
				if _, err := NewDSV4Configurator(in); err == nil {
					t.Errorf("an index page size of %d is accepted", bad)
				}
			}
			for _, good := range []int{1, 64, 128} {
				in.IndexPageSize = good
				if _, err := NewDSV4Configurator(in); err != nil {
					t.Errorf("an index page size of %d is refused: %v", good, err)
				}
			}
			return
		}
	}
}
