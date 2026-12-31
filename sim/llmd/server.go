package llmd

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"sort"
	"strconv"
	"strings"

	"github.com/inference-sim/inference-sim/sim"
	"github.com/inference-sim/inference-sim/sim/cluster"
)

// RoundTrip makes the runtime serve the router's outbound HTTP: the router's requests to model
// servers reach the simulated engines, never the network.
func (rt *desRuntime) RoundTrip(r *http.Request) (*http.Response, error) {
	if rt.server == nil {
		return nil, fmt.Errorf("llmd: no simulated model servers to serve %s %s", r.Method, r.URL)
	}
	return rt.server.serve(r)
}

// modelServers plays the HTTP endpoints of the simulated model servers that the router calls:
// the vLLM Prometheus endpoint and the vLLM render endpoint.
type modelServers struct {
	g *Gateway
	// rendered caches each instance's Prometheus text by the publication it was rendered from: the
	// time and the sequence number of every rank's published state (DEV-4).
	rendered map[cluster.InstanceID]renderedMetrics
}

type renderedMetrics struct {
	key  string
	text []byte
}

func (m *modelServers) serve(r *http.Request) (*http.Response, error) {
	if r.Method == http.MethodPost && isScaleOutPath(r.URL.Path) && !m.g.servesRender(r.URL.Host) {
		return respond(r, http.StatusForbidden, "application/json", scaleOutDisabled), nil
	}
	switch {
	case r.Method == http.MethodGet && r.URL.Path == "/metrics":
		inst := m.g.instanceAt(r.URL.Host)
		if m.g.observe != nil {
			m.g.observe("scrape", r.URL.Host)
		}
		if inst == nil {
			return respond(r, http.StatusServiceUnavailable, "text/plain", []byte("no such model server\n")), nil
		}
		return respond(r, http.StatusOK, "text/plain; version=0.0.4", m.metricsText(inst)), nil
	case r.Method == http.MethodPost && strings.HasSuffix(r.URL.Path, "/v1/completions/render"):
		return m.renderCompletions(r)
	case r.Method == http.MethodPost && strings.HasSuffix(r.URL.Path, "/v1/chat/completions/render"):
		return m.renderChat(r)
	case r.Method == http.MethodPost && strings.HasSuffix(r.URL.Path, "/render"):
		// BLIS requests are token-ID completions, or chat completions carrying media; it has no
		// tokenizer to render other prompts.
		return respond(r, http.StatusNotImplemented, "text/plain", []byte("the simulated renderer serves token-ID completions and BLIS's multimodal chat requests only\n")), nil
	default:
		return respond(r, http.StatusNotFound, "text/plain", []byte("not served by the simulated model server\n")), nil
	}
}

// scaleOutDisabled is vLLM's answer to a render or derender call when the server runs without
// --enable-scale-out: HTTP 403 with this ErrorResponse (register_scale_out_api_routers,
// vllm/entrypoints/scale_out/factories.py).
var scaleOutDisabled = []byte(`{"error":{"message":"Scale-out endpoints are disabled. Restart vllm serve with --enable-scale-out to enable them.","type":"PermissionDeniedError","param":null,"code":403}}`)

// isScaleOutPath is whether vLLM gates path behind --enable-scale-out among the routes the
// router calls: the render and derender routes.
func isScaleOutPath(path string) bool {
	return strings.HasSuffix(path, "/render") || strings.HasSuffix(path, "/derender")
}

// servesRender is whether the model server at host answers render calls. A host that is one of
// the instances is answered by that instance's engine. Any other host (a render URL the router
// config names) stands for the model servers: it serves them when every instance's engine does.
func (g *Gateway) servesRender(host string) bool {
	if inst := g.instanceAt(host); inst != nil {
		return inst.ServesRender()
	}
	for _, ep := range g.endpoints {
		if !ep.inst.ServesRender() {
			return false
		}
	}
	return true
}

// renderCompletions answers vLLM's /v1/completions/render for a token-ID prompt: the rendered
// prompt is the token IDs themselves.
func (m *modelServers) renderCompletions(r *http.Request) (*http.Response, error) {
	body, err := io.ReadAll(r.Body)
	if err != nil {
		return nil, err
	}
	var req struct {
		Prompt json.RawMessage `json:"prompt"`
	}
	if err := json.Unmarshal(body, &req); err != nil {
		return respond(r, http.StatusBadRequest, "text/plain", []byte(err.Error())), nil
	}
	var single []uint32
	var batch [][]uint32
	switch {
	case json.Unmarshal(req.Prompt, &single) == nil:
		batch = [][]uint32{single}
	case json.Unmarshal(req.Prompt, &batch) == nil:
	default:
		return respond(r, http.StatusNotImplemented, "text/plain", []byte("the simulated renderer serves token-ID prompts only\n")), nil
	}
	type rendered struct {
		TokenIDs []uint32 `json:"token_ids"`
	}
	out := make([]rendered, len(batch))
	for i, ids := range batch {
		out[i] = rendered{TokenIDs: ids}
	}
	b, _ := json.Marshal(out)
	return respond(r, http.StatusOK, "application/json", b), nil
}

// renderChat answers vLLM's /v1/chat/completions/render for a multimodal request BLIS sent
// (Gateway.requestBody): the request's tokens as the router sees them, and, as vLLM's renderer
// reports them, its media items: per modality the placeholder span its tokens occupy, after the
// text (as the workload lays them out), and a content hash of that span.
func (m *modelServers) renderChat(r *http.Request) (*http.Response, error) {
	body, err := io.ReadAll(r.Body)
	if err != nil {
		return nil, err
	}
	var req struct {
		Messages []struct {
			Content []struct {
				Type string `json:"type"`
				Text string `json:"text"`
			} `json:"content"`
		} `json:"messages"`
	}
	if err := json.Unmarshal(body, &req); err != nil {
		return respond(r, http.StatusBadRequest, "text/plain", []byte(err.Error())), nil
	}
	var f *flight
	for _, msg := range req.Messages {
		for _, part := range msg.Content {
			if id, ok := strings.CutPrefix(part.Text, renderID("")); ok && part.Type == "text" {
				f = m.g.flights[id]
			}
		}
	}
	if f == nil {
		return respond(r, http.StatusNotImplemented, "text/plain", []byte("the simulated renderer serves BLIS's own multimodal requests only\n")), nil
	}
	if m.g.observe != nil {
		m.g.observe("render", f.req.ID)
	}
	type placeholder struct {
		Offset int `json:"offset"`
		Length int `json:"length"`
	}
	hashes := map[string][]string{}
	spans := map[string][]placeholder{}
	offset := len(f.prompt) - f.req.ImageTokenCount - f.req.AudioTokenCount - f.req.VideoTokenCount
	if offset < 0 {
		return respond(r, http.StatusBadRequest, "text/plain", []byte(fmt.Sprintf("request %s: its media tokens exceed its %d-token prompt\n", f.req.ID, len(f.prompt)))), nil
	}
	for _, item := range []struct {
		modality string
		n        int
	}{{"image", f.req.ImageTokenCount}, {"audio", f.req.AudioTokenCount}, {"video", f.req.VideoTokenCount}} {
		if item.n <= 0 {
			continue
		}
		sum := sha256.New()
		for _, t := range f.prompt[offset : offset+item.n] {
			_ = binary.Write(sum, binary.LittleEndian, t)
		}
		hashes[item.modality] = []string{hex.EncodeToString(sum.Sum(nil))}
		spans[item.modality] = []placeholder{{Offset: offset, Length: item.n}}
		offset += item.n
	}
	b, _ := json.Marshal(map[string]any{
		"token_ids": f.prompt,
		"features":  map[string]any{"mm_hashes": hashes, "mm_placeholders": spans},
	})
	return respond(r, http.StatusOK, "application/json", b), nil
}

func respond(r *http.Request, code int, contentType string, body []byte) *http.Response {
	return &http.Response{
		Status:        fmt.Sprintf("%d %s", code, http.StatusText(code)),
		StatusCode:    code,
		Proto:         "HTTP/1.1",
		ProtoMajor:    1,
		ProtoMinor:    1,
		Header:        http.Header{"Content-Type": []string{contentType}},
		Body:          io.NopCloser(bytes.NewReader(body)),
		ContentLength: int64(len(body)),
		Request:       r,
	}
}

// publicationKey identifies the states an endpoint's engines published, for the rendered-text
// cache: each rank's publication time and sequence number (DEV-4). The time alone is not enough,
// because an engine can publish twice at one instant.
func publicationKey(ems []sim.EngineMetrics) string {
	var b strings.Builder
	for _, e := range ems {
		fmt.Fprintf(&b, "%d@%d;", e.Seq, e.PublishedAt)
	}
	return b.String()
}

// metricsText renders an instance's published engine metrics as vLLM's Prometheus exposition.
//
// A data-parallel replica endpoint (#1909) serves every rank's engine, and vLLM labels each
// engine's series with its index (vllm/v1/metrics/loggers.py:513-519, 541-641@3b3ffc97): the
// router's extractor sums the waiting and running series and takes the largest KV usage.
func (m *modelServers) metricsText(inst *cluster.InstanceSimulator) []byte {
	now := m.g.host.Now()
	ranks := m.g.host.EndpointRanks(inst.ID())
	if len(ranks) == 0 {
		ranks = []*cluster.InstanceSimulator{inst}
	}
	ems := make([]sim.EngineMetrics, len(ranks))
	for k, r := range ranks {
		ems[k] = r.EngineMetricsAt(now)
	}
	key := publicationKey(ems)
	em := ems[0]
	if c, ok := m.rendered[inst.ID()]; ok && c.key == key {
		return c.text
	}
	model := m.g.servedModel(inst)
	var b bytes.Buffer
	series := func(kind, name string, v func(sim.EngineMetrics) any) {
		fmt.Fprintf(&b, "# TYPE %s %s\n", name, kind)
		for k, e := range ems {
			if len(ems) == 1 {
				fmt.Fprintf(&b, "%s{model_name=%q} %v\n", name, model, v(e))
			} else {
				fmt.Fprintf(&b, "%s{engine=\"%d\",model_name=%q} %v\n", name, k, model, v(e))
			}
		}
	}
	series("gauge", "vllm:num_requests_waiting", func(e sim.EngineMetrics) any { return e.Waiting })
	series("gauge", "vllm:num_requests_running", func(e sim.EngineMetrics) any { return e.Running })
	series("gauge", "vllm:kv_cache_usage_perc", func(e sim.EngineMetrics) any { return e.KVUsage })
	series("counter", "vllm:num_preemptions_total", func(e sim.EngineMetrics) any { return e.Preemptions })
	fmt.Fprintf(&b, "# TYPE vllm:cache_config_info gauge\nvllm:cache_config_info{block_size=\"%d\",num_gpu_blocks=\"%d\"} 1\n",
		m.g.host.BlockSizeTokens(), inst.TotalKVBlocks())
	promptSeries(&b, ems, model)
	promptHistogramSeries(&b, ems, model)
	if tokens := offloadSeries(&b, ems, model); tokens > 0 {
		m.g.observeOffloadCapacity(inst.ID(), tokens)
	}
	tieringSeries(&b, ems, model)
	// vLLM reports max_loras here even when max_cpu_loras is larger (vllm/v1/metrics/loggers.py:1116@3b3ffc97).
	if maxLoRA := inst.AdapterBatchLimit(); maxLoRA > 0 {
		// vLLM stamps the series with the time of the update; the extractor keeps the newest.
		fmt.Fprintf(&b, "# TYPE vllm:lora_requests_info gauge\nvllm:lora_requests_info{max_lora=\"%d\",running_lora_adapters=%q,waiting_lora_adapters=%q} %v\n",
			maxLoRA, strings.Join(em.RunningAdapters, ","), strings.Join(em.WaitingAdapters, ","),
			float64(toTime(em.PublishedAt).UnixNano())/1e9)
	}
	text := b.Bytes()
	m.rendered[inst.ID()] = renderedMetrics{key: key, text: text}
	return text
}

// promptSeries renders each available rank's counters, including pre-registered
// sources with no hits (vllm/v1/metrics/loggers.py:675-693,771-810@3b3ffc97). The lookup
// and first-output counters can advance in different steps.
func promptSeries(b *bytes.Buffer, ems []sim.EngineMetrics, model string) {
	type sample struct {
		source string
		value  func(*sim.PromptCounters) int64
	}
	labels := make([]string, len(ems))
	for k := range ems {
		if ems[k].Prompt.Available {
			labels[k] = metricLabels(k, len(ems), model, nil)
		}
	}
	family := func(name string, samples ...sample) {
		declared := false
		for k, label := range labels {
			if label == "" {
				continue // this engine does not publish prompt counters
			}
			if !declared {
				fmt.Fprintf(b, "# TYPE %s counter\n", name)
				declared = true
			}
			for _, s := range samples {
				v := s.value(&ems[k].Prompt)
				if s.source == "" {
					fmt.Fprintf(b, "%s{%s} %d\n", name, label, v)
				} else {
					fmt.Fprintf(b, "%s{%s,source=%q} %d\n", name, label, s.source, v)
				}
			}
		}
	}
	family("vllm:prefix_cache_queries_total", sample{"", func(p *sim.PromptCounters) int64 { return p.PrefixCacheQueries }})
	family("vllm:prefix_cache_hits_total", sample{"", func(p *sim.PromptCounters) int64 { return p.PrefixCacheHits }})
	family("vllm:prompt_tokens_cached_total", sample{"", func(p *sim.PromptCounters) int64 { return p.Cached }})
	family("vllm:prompt_tokens_by_source_total",
		sample{"local_compute", func(p *sim.PromptCounters) int64 { return p.LocalCompute }},
		sample{"local_cache_hit", func(p *sim.PromptCounters) int64 { return p.LocalCacheHit }},
		sample{"external_kv_transfer", func(p *sim.PromptCounters) int64 { return p.ExternalKVTransfer }})
	family("vllm:prompt_tokens_cached_by_source_total",
		sample{"device", func(p *sim.PromptCounters) int64 { return p.CachedBySource.Device }},
		sample{"host", func(p *sim.PromptCounters) int64 { return p.CachedBySource.Host }},
		sample{"disk", func(p *sim.PromptCounters) int64 { return p.CachedBySource.Disk }},
		sample{"p2p", func(p *sim.PromptCounters) int64 { return p.CachedBySource.P2P }},
		sample{"external_unspecified", func(p *sim.PromptCounters) int64 { return p.CachedBySource.ExternalUnspecified }})
}

// promptHistogramSeries renders the vllm:request_prompt_tokens histogram the length-class
// scorer reads. The engine publishes the family with vLLM's buckets; the server adds its
// model_name (and engine index for a multi-engine endpoint) labels.
func promptHistogramSeries(b *bytes.Buffer, ems []sim.EngineMetrics, model string) {
	declared := false
	for k, e := range ems {
		f := e.PromptTokensHistogram
		if f == nil || len(f.Samples) == 0 {
			continue
		}
		if !declared {
			fmt.Fprintf(b, "# TYPE %s histogram\n", f.Name)
			declared = true
		}
		for _, s := range f.Samples {
			fmt.Fprintf(b, "%s{%s} %v\n", s.Name, metricLabels(k, len(ems), model, s.Labels), s.Value)
		}
	}
}

// offloadSeries renders the KV offload connector's two series the llm-d router reads, for the
// engines that run KV offload (OffloadInfoKeys set), as vLLM's OffloadPromMetrics exposes them:
// the deprecated vllm:kv_offload_total_bytes counter with its transfer_type label, both series
// registered at zero when the logger starts (vllm/distributed/kv_transfer/kv_connector/v1/offloading/
// metrics.py:149-160, 414-453@3b3ffc97), and vllm:kv_offload_config_info, value 1, one series per
// manager series with the spec's declared labels, from the engine's first step (:27-36, 555-579,
// 596-600@3b3ffc97). The router sizes an approximate prefix index from config_info's
// cpu_kv_cache_size_tokens and detects offload from the counter above zero (the fork's
// extractor/metrics/factories.go:129-142 at v1.1.0-blis.1). Return the largest reported
// token count across series, matching the router's metrics extractor.
func offloadSeries(b *bytes.Buffer, ems []sim.EngineMetrics, model string) int64 {
	labels := func(k int, extra string) string {
		if len(ems) == 1 {
			return fmt.Sprintf("model_name=%q%s", model, extra)
		}
		return fmt.Sprintf("engine=\"%d\",model_name=%q%s", k, model, extra)
	}
	var counter, info bool
	for _, e := range ems {
		counter = counter || e.OffloadInfoKeys != nil
		info = info || len(e.OffloadInfo) > 0
	}
	if counter {
		fmt.Fprintf(b, "# TYPE vllm:kv_offload_total_bytes_total counter\n")
		for k, e := range ems {
			if e.OffloadInfoKeys == nil {
				continue
			}
			// _TransferType (metrics.py:59-64@3b3ffc97): a load is CPU_to_GPU, a store GPU_to_CPU.
			fmt.Fprintf(b, "vllm:kv_offload_total_bytes_total{%s} %d\n", labels(k, `,transfer_type="CPU_to_GPU"`), e.OffloadLoadBytes)
			fmt.Fprintf(b, "vllm:kv_offload_total_bytes_total{%s} %d\n", labels(k, `,transfer_type="GPU_to_CPU"`), e.OffloadStoreBytes)
		}
	}
	var tokens int64
	if info {
		fmt.Fprintf(b, "# TYPE vllm:kv_offload_config_info gauge\n")
		for k, e := range ems {
			for _, series := range e.OffloadInfo {
				// Match maxValue in the router. Secondary tiers can leave
				// this label empty and an unknown capacity reads "None".
				if n, err := strconv.ParseInt(series["cpu_kv_cache_size_tokens"], 10, 64); err == nil {
					tokens = max(tokens, n)
				}
				var extra strings.Builder
				for _, key := range e.OffloadInfoKeys {
					fmt.Fprintf(&extra, ",%s=%q", key, series[key])
				}
				fmt.Fprintf(b, "vllm:kv_offload_config_info{%s} 1\n", labels(k, extra.String()))
			}
		}
	}
	return tokens
}

// tieringSeries renders the TieringOffloadingManager's own series the engine publishes beside the
// two offloadSeries renders, for the engines that run a tiering secondary tier (OffloadTiering set),
// as vLLM's OffloadingConnector logger exposes them: each family with vLLM's label names (the tier,
// and the promotion-latency histogram's result), one TYPE line then one sample per engine and label
// tuple. A clock histogram publishes only its observation count (the engine runs on virtual time);
// read_time and write_time, whose values are wall-clock, are published by neither (OffloadTiering
// drops them). The llm-d router reads none of these today; they make the simulated endpoint faithful.
func tieringSeries(b *bytes.Buffer, ems []sim.EngineMetrics, model string) {
	var order []string
	kind := map[string]string{}
	for _, e := range ems {
		for _, f := range e.OffloadTiering {
			if _, ok := kind[f.Name]; !ok {
				kind[f.Name] = string(f.Kind)
				order = append(order, f.Name)
			}
		}
	}
	for _, name := range order {
		// A counter's sample is <family>_total, so its TYPE line names the sample (with _total), as
		// vLLM's prometheus_client does and offloadSeries does for vllm:kv_offload_total_bytes_total;
		// naming the bare family would make a parser read the _total sample as UNTYPED. A gauge's
		// sample is the family itself and a clock histogram publishes <family>_count under a <family>
		// histogram TYPE line, both of which already match the sample a parser sees.
		typeName := name
		if kind[name] == "counter" {
			typeName += "_total"
		}
		fmt.Fprintf(b, "# TYPE %s %s\n", typeName, kind[name])
		for k, e := range ems {
			for _, f := range e.OffloadTiering {
				if f.Name != name {
					continue
				}
				for _, s := range f.Samples {
					fmt.Fprintf(b, "%s{%s} %v\n", s.Name, metricLabels(k, len(ems), model, s.Labels), s.Value)
				}
			}
		}
	}
}

// metricLabels renders a sample's labels: model_name (and engine for a multi-engine
// endpoint) first, then the sample's own labels in sorted order, as a Prometheus label set.
func metricLabels(engineIdx, engines int, model string, own map[string]string) string {
	var b strings.Builder
	if engines != 1 {
		fmt.Fprintf(&b, "engine=\"%d\",", engineIdx)
	}
	fmt.Fprintf(&b, "model_name=%q", model)
	keys := make([]string, 0, len(own))
	for k := range own {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		fmt.Fprintf(&b, ",%s=%q", k, own[k])
	}
	return b.String()
}

// publishedSeries are the engine series the simulated model servers expose. A configuration that
// requires another series is refused at startup. The KV offload series are exposed only by an
// engine that runs KV offload (offloadSeries), as vLLM registers them only with its offload connector.
var publishedSeries = []string{
	"vllm:num_requests_waiting", "vllm:num_requests_running", "vllm:kv_cache_usage_perc",
	"vllm:num_preemptions_total", "vllm:cache_config_info", "vllm:lora_requests_info",
	"vllm:prefix_cache_queries_total", "vllm:prefix_cache_hits_total", "vllm:prompt_tokens_cached_total",
	"vllm:prompt_tokens_by_source_total", "vllm:prompt_tokens_cached_by_source_total",
	"vllm:request_prompt_tokens",
	"vllm:kv_offload_config_info", "vllm:kv_offload_total_bytes_total",
	// The TieringOffloadingManager's own series an engine with a tiering secondary tier exposes
	// (tieringSeries): counters carry _total, gauges their bare name, the clock histograms their
	// _count alone. read_time and write_time are not here — they publish no honest value on virtual
	// time.
	"vllm:kv_offload_tiering_active_cascade_jobs", "vllm:kv_offload_tiering_active_promotion_jobs",
	"vllm:kv_offload_tiering_cascade_job_failures_total", "vllm:kv_offload_tiering_chunk_hits_total",
	"vllm:kv_offload_tiering_chunk_queries_total", "vllm:kv_offload_tiering_deferred_release_chunks",
	"vllm:kv_offload_tiering_deferred_release_hold_seconds_count",
	"vllm:kv_offload_tiering_lookup_async_delay_seconds_count",
	"vllm:kv_offload_tiering_lookup_sync_delay_seconds_count",
	"vllm:kv_offload_tiering_primary_read_usage_perc", "vllm:kv_offload_tiering_primary_write_usage_perc",
	"vllm:kv_offload_tiering_promotion_allocation_failures_total",
	"vllm:kv_offload_tiering_promotion_job_failures_total",
	"vllm:kv_offload_tiering_promotion_latency_seconds_count",
	"vllm:kv_offload_tiering_read_bytes_total", "vllm:kv_offload_tiering_write_bytes_total",
}

func isPublished(series string) bool {
	name := series
	if i := strings.IndexByte(series, '{'); i >= 0 {
		name = series[:i]
	}
	i := sort.SearchStrings(sortedSeries, name)
	return i < len(sortedSeries) && sortedSeries[i] == name
}

var sortedSeries = func() []string {
	s := append([]string(nil), publishedSeries...)
	sort.Strings(s)
	return s
}()
