package sim

import (
	"errors"
	"fmt"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
)

// NewPrefillRule is the engine's prefill rule (engine.PrefillRule), read by running its scheduler:
// each question builds a fresh stub twin (engine.StubTwin), brings `decoding` requests into decode
// under the run's own EngineDriver, adds the waiting prompts, and reports the next step that carries
// them. The answers are the scheduler's own, whatever its budget, chunk, admission and mixing rules.
func NewPrefillRule(e engine.Engine) (engine.PrefillRule, error) {
	if _, ok := e.(engine.StubTwin); !ok {
		return nil, errors.New("the engine builds no stub twin, so its prefill rule cannot be read")
	}
	return &prefillRule{e: e.(engine.StubTwin)}, nil
}

type prefillRule struct{ e engine.StubTwin }

// probeSteps bounds the events a probe runs before it concludes the engine never forms the step.
const probeSteps = 100000

// recorder is an engine that remembers the batches its scheduler formed since it was armed.
type recorder struct {
	engine.Engine
	armed   bool
	batches []engine.Batch
}

func (r *recorder) Schedule(now engine.Time) (engine.Batch, error) {
	b, err := r.Engine.Schedule(now)
	if r.armed && err == nil && !b.Empty() {
		r.batches = append(r.batches, b)
	}
	return b, err
}

// probe returns the first batch formed after `waiting` is added to an engine whose `decoding` requests
// are in decode and that holds a waiting request, with the ids of the decoding requests.
func (p *prefillRule) probe(decoding int, waiting []int) (engine.Batch, map[string]bool, error) {
	twin, err := p.e.StubTwin()
	if err != nil {
		return engine.Batch{}, nil, err
	}
	rec := &recorder{Engine: twin}
	d := NewEngineDriver(rec, EngineDriverConfig{Horizon: 1 << 60})
	dec := map[string]bool{}
	emitting := 0
	d.OnFirstToken = func(r *Request, _ int64) {
		if dec[r.ID] {
			emitting++
		}
	}
	mk := func(id string, i, prompt, output int) *Request {
		in := make([]TokenID, prompt)
		for j := range in {
			in[j] = summaryToken(i, j)
		}
		out := make([]TokenID, output)
		for j := range out {
			out[j] = summaryToken(i, prompt+j)
		}
		return &Request{ID: id, InputTokens: in, OutputTokens: out}
	}
	for i := 0; i < decoding; i++ {
		id := fmt.Sprintf("decode-%d", i)
		dec[id] = true
		d.InjectArrival(mk(id, i, 16, 256))
	}
	steps := 0
	for emitting < decoding || (decoding > 0 && twin.Snapshot().Running < decoding) {
		if !d.HasPendingEvents() || steps > probeSteps {
			return engine.Batch{}, nil, fmt.Errorf("the engine does not bring %d requests into decode", decoding)
		}
		d.ProcessNextEvent()
		steps++
	}
	rec.armed = true
	ids := map[string]bool{}
	for i, n := range waiting {
		id := fmt.Sprintf("wait-%d", i)
		ids[id] = true
		d.InjectArrival(mk(id, decoding+i, n, 64))
	}
	for steps = 0; ; steps++ {
		if !d.HasPendingEvents() || steps > probeSteps {
			return engine.Batch{}, nil, errors.New("the engine forms no step for the waiting prompts")
		}
		d.ProcessNextEvent()
		for _, b := range rec.batches {
			for _, s := range b.Reqs {
				if ids[s.ID] {
					return b, dec, nil
				}
			}
		}
	}
}

// PrefillTokens implements engine.PrefillRule.
func (p *prefillRule) PrefillTokens(decoding int, waiting []int) (int, error) {
	if len(waiting) == 0 {
		return 0, nil
	}
	b, _, err := p.probe(decoding, waiting)
	if err != nil {
		return 0, err
	}
	n := 0
	for _, s := range b.Reqs {
		if len(s.ID) > 5 && s.ID[:5] == "wait-" {
			n += s.Tokens
		}
	}
	return n, nil
}

// MixesDecode implements engine.PrefillRule.
func (p *prefillRule) MixesDecode() (bool, error) {
	b, dec, err := p.probe(2, []int{64})
	if err != nil {
		return false, err
	}
	for _, s := range b.Reqs {
		if dec[s.ID] {
			return true, nil
		}
	}
	return false, nil
}
