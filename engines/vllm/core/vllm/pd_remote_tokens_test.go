// Original to blis-vllm.

package vllm

import (
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
)

// A P/D pair whose pools draft differently cut the prompt at different points: a three-module MTP
// drafter's lookahead of 3 backs a prefiller off 2 tokens (_prefill_backoff,
// nixl/base_scheduler.py:459-474@3b3ffc97), and a decoder that does not draft expects the whole
// prompt. The prefiller reports what it computed (remote_num_tokens, pull_scheduler.py:279@3b3ffc97),
// the handoff carries it, and the decoder handed it loads that, not its own cut
// (_get_remote_prefill_token_count, base_scheduler.py:502-552@3b3ffc97); it computes the rest.
func TestADecoderLoadsWhatADifferentlyDraftingPrefillerComputed(t *testing.T) {
	const prompt, output = 80, 4
	const mtp3 = "speculative_config: {method: mtp, num_speculative_tokens: 3}\nmtp_nextn_predict_layers: 3\n"
	p := mustEngine(t, producer+mtp3)
	r := req("a", prompt, 1)
	r.RemoteDecode = true
	if err := p.Add(r, 0); err != nil {
		t.Fatal(err)
	}
	results, _, _ := runOne(t, p, 0)
	var h []engine.Handoff
	for _, res := range results {
		h = append(h, res.Handoffs...)
	}
	if len(h) != 1 || h[0].Tokens != prompt-2 {
		t.Fatalf("handoffs %+v, want one of the %d tokens the prefiller computed", h, prompt-2)
	}

	for _, c := range []struct {
		name   string
		remote int
		want   int
	}{
		{"handed the prefiller's count", h[0].Tokens, prompt - 2},
		{"handed none: its own cut", 0, prompt},
	} {
		t.Run(c.name, func(t *testing.T) {
			d := mustEngine(t, consumer)
			q := req("a", prompt, output)
			q.RemotePrefill, q.Peer, q.RemoteTokens = true, peer, c.remote
			if err := d.Add(q, 0); err != nil {
				t.Fatal(err)
			}
			results, started, _ := runOne(t, d, 50)
			if len(started) != 1 || started[0].Tokens != c.want {
				t.Fatalf("the decoder started %+v, want one load of %d tokens", started, c.want)
			}
			got := 0
			for _, res := range results {
				got += res.Emitted["a"]
			}
			if got != output {
				t.Errorf("the decoder returned %d output tokens, want %d", got, output)
			}
		})
	}
}
