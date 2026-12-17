package llmd

import (
	"fmt"
	"strings"
	"testing"

	"sigs.k8s.io/controller-runtime/pkg/metrics"
)

// renderFailures is the router's token-producer render-failure count (every backend, plugin and
// reason), read from the registry the router writes it to. It accumulates over the process, so a
// test reads the difference over its run.
func renderFailures(t *testing.T) float64 {
	t.Helper()
	families, err := metrics.Registry.Gather()
	if err != nil {
		t.Fatal(err)
	}
	var n float64
	for _, f := range families {
		if strings.HasSuffix(f.GetName(), "token_producer_render_failures_total") {
			for _, m := range f.GetMetric() {
				n += m.GetCounter().GetValue()
			}
		}
	}
	return n
}

// TestRenderCalls_AnswerAsTheEngineStatesEnableScaleOut: vLLM answers the router's render calls
// only when the server runs with --enable-scale-out; otherwise each is HTTP 403
// (register_scale_out_api_routers, vllm/entrypoints/scale_out/factories.py) (inference-sim#2129).
//
// llm-d v1.1.0's token-producer does not render a request that carries its prompt token IDs
// (#3806; tokenizer.go:522-529 and client_tokens.go:34-46 at the fork pin). BLIS's text-only
// requests are token-ID completions, so the router makes no render call for them: with the
// setting unset, false or true it gets the same token IDs, counts no render failure and routes
// on prefix alike. A chat request carrying an image still needs a render: with the setting unset
// or false the router counts render failures, and with it true none.
func TestRenderCalls_AnswerAsTheEngineStatesEnableScaleOut(t *testing.T) {
	run := func(stated string, multimodal bool) ([]string, float64) {
		dep := testDeployment(4)
		dep.NewEngine = compatEngineFactoryStating(false, pdTicks, stated)
		reqs := prefixGroups(3, 15, 256, 30000)
		if multimodal {
			for i, r := range reqs {
				if i%2 == 0 {
					r.ImageTokenCount = len(r.InputTokens) / 2
				}
			}
		}
		before := renderFailures(t)
		r := runPrecise(t, dep, reqs, preciseConfig(""), Options{})
		var at []string
		for _, q := range r.reqs {
			at = append(at, q.ID+"@"+q.AssignedInstance)
		}
		return at, renderFailures(t) - before
	}
	groupsKept := func(at []string) bool {
		where := map[string]map[string]bool{}
		for _, a := range at {
			id, inst, _ := strings.Cut(a, "@")
			g := id[:strings.Index(id, "_")]
			if where[g] == nil {
				where[g] = map[string]bool{}
			}
			where[g][inst] = true
		}
		for _, w := range where {
			if len(w) != 1 {
				return false
			}
		}
		return true
	}

	set, failed := run("enable_scale_out: true\n", false)
	if failed != 0 {
		t.Errorf("token-ID prompts, enable_scale_out true: %v render failures, want none", failed)
	}
	if !groupsKept(set) {
		t.Errorf("token-ID prompts, enable_scale_out true: prefix groups spread; the router routes on prefix: %v", set)
	}
	for _, stated := range []string{"", "enable_scale_out: false\n"} {
		at, failed := run(stated, false)
		if failed != 0 {
			t.Errorf("token-ID prompts, %q: %v render failures; the router renders no token-ID prompt", stated, failed)
		}
		if fmt.Sprint(at) != fmt.Sprint(set) {
			t.Errorf("token-ID prompts, %q: endpoint choices differ from enable_scale_out true\n got  %v\n want %v", stated, at, set)
		}
	}

	for _, stated := range []string{"", "enable_scale_out: false\n"} {
		if _, failed := run(stated, true); failed == 0 {
			t.Errorf("image requests, %q: the router counted no render failures; vLLM answers 403", stated)
		}
	}
	if _, failed := run("enable_scale_out: true\n", true); failed != 0 {
		t.Errorf("image requests, enable_scale_out true: %v render failures, want none", failed)
	}
}
