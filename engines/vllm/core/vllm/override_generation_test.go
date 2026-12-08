// Original to blis-vllm.

package vllm

import (
	"testing"
)

// override_generation_config {"max_new_tokens": N} caps every request's max_tokens, its own or the
// default max_model_len - prompt (get_max_tokens, vllm/entrypoints/serve/utils/api_utils.py:231-264;
// vllm/config/model.py:2171-2174@3b3ffc97): a request whose assigned output is longer finishes at N,
// one that states a smaller max_tokens keeps it, and without the override the default stands.
func TestMaxNewTokensCapsEveryRequest(t *testing.T) {
	for _, c := range []struct {
		name         string
		extra        string
		stated, want int
	}{
		{"cap, request states none", "override_generation_config: {max_new_tokens: 10}\n", 0, 10},
		{"cap below the request's", "override_generation_config: {max_new_tokens: 10}\n", 50, 10},
		{"request below the cap", "override_generation_config: {max_new_tokens: 10}\n", 5, 5},
		{"no override", "", 50, 50},
	} {
		eng, err := build(t, c.extra)()
		if err != nil {
			t.Fatalf("%s: %v", c.name, err)
		}
		e := eng.(*Engine)
		r := req("a", 16, 100)
		r.MaxOutputTokens = c.stated
		if err := e.Add(r, 0); err != nil {
			t.Fatalf("%s: %v", c.name, err)
		}
		if got := e.reqs["a"].maxTokens; got != c.want {
			t.Errorf("%s: max_tokens %d, want %d", c.name, got, c.want)
		}
	}
}
