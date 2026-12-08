package cluster

import (
	"testing"

	"github.com/inference-sim/inference-sim/internal/vllmtest"
	"github.com/inference-sim/inference-sim/sim"
	"github.com/inference-sim/inference-sim/sim/internal/testutil"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/env"
)

// The decode engine of a P/D pair whose pools draft differently loads what the prefill engine
// computed, as a P/D proxy hands vLLM's decoder the prefiller's remote_num_tokens
// (_get_remote_prefill_token_count, vllm/distributed/kv_transfer/kv_connector/v1/nixl/
// base_scheduler.py:502-552@3b3ffc97): a prefill pool drafting with a three-module MTP drafter backs
// off 2 of a 161-token prompt and computes 159, 10 blocks of 16, where the decode pool, which does
// not draft, would load all 161, 11 blocks.
func TestPDRemoteTokens_TheDecoderLoadsWhatThePrefillComputed(t *testing.T) {
	const mtp3 = "speculative_config: {method: mtp, num_speculative_tokens: 3}\nmtp_nextn_predict_layers: 3\n"
	for _, c := range []struct {
		name       string
		prefill    string
		wantPulled int64
	}{
		{"the prefill drafts", mtp3, 10},
		{"neither drafts", "", 11},
	} {
		t.Run(c.name, func(t *testing.T) {
			cfg := holdConfig(true, 1000)
			const marker = 255 // the prefill role's max_num_seqs tells its engine apart
			editPrefill(&cfg, func(s *simConfig) { s.MaxNumSeqs = marker })
			cfg.NewEngine = func(index int, ic sim.InstanceConfig) (*sim.EngineDriver, error) {
				ec := engineConfigIn(ic)
				extra := ""
				if ec.MaxNumSeqs == marker {
					extra = c.prefill
				}
				eng, err := vllmtest.Engine(ec, vllmtest.Options{Connector: true, Index: index, Extra: extra})
				if err != nil {
					return nil, err
				}
				return sim.NewEngineDriver(eng, sim.EngineDriverConfig{Horizon: ec.Horizon,
					Environment: env.Environment(testutil.FixedPull(ec.BlockSizeTokens, testPDTransferTime))}), nil
			}
			cs := runHold(t, cfg, holdTestRequest("r", 1, 0, 161, 4))
			p := cs.ParentRequests()[0]
			if p.PulledKVBlocks != c.wantPulled {
				t.Errorf("the decoder pulled %d blocks, want %d", p.PulledKVBlocks, c.wantPulled)
			}
			if p.CompletionTime == 0 {
				t.Error("the request did not complete")
			}
		})
	}
}
