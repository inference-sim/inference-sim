// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from vllm/v1/metrics/stats.py at vLLM v0.35.0+3b3ffc977c2a (3b3ffc977c2acdaebfd3b02ac61ad88584266408).
// Also vllm/v1/metrics/loggers.py (PrometheusStatLogger.record).

package metrics

import (
	"fmt"
	"slices"
	"strings"
)

// LoRAOutput is a request seen by the frontend, in scheduler output order.
// A request still waiting for its first output has not delivered its events
// (vllm/v1/metrics/stats.py:567-611@3b3ffc97).
type LoRAOutput struct {
	ID, Name string
	Finished bool
}

type loraActivity struct {
	limit     int
	requests  map[string]string
	counts    map[string]int
	order     []string
	names     string
	key       string // invalidated only when the set or order of names changes
	at        int64
	published bool
}

// WithLoRA enables the per-batch adapter gauge. It has no sample until the
// first scheduler report (vllm/v1/metrics/loggers.py:1106-1128,1241-1253@3b3ffc97).
func (m *Model) WithLoRA(maxLoRAs int) {
	if maxLoRAs > 0 {
		m.lora = &loraActivity{limit: maxLoRAs, requests: map[string]string{}, counts: map[string]int{}}
	}
}

// ForgetLoRA removes a cancelled request before the next scheduler report
// (vllm/v1/engine/output_processor.py:673@3b3ffc97).
func (m *Model) ForgetLoRA(id string) {
	l := m.lora
	if l == nil {
		return
	}
	name, ok := l.requests[id]
	if !ok {
		return
	}
	delete(l.requests, id)
	l.counts[name]--
	if l.counts[name] == 0 {
		delete(l.counts, name)
		l.key = ""
		i := slices.Index(l.order, name)
		l.order = slices.Delete(l.order, i, i+1)
	}
}

func (m *Model) recordLoRA(s Step) {
	l := m.lora
	for _, id := range s.Forgotten {
		m.ForgetLoRA(id)
	}
	// Engine abort outputs precede the batch, so the same adapter can
	// be reinserted at a different position during this step.
	for _, f := range s.Finished[:s.EngineAborts] {
		m.ForgetLoRA(f.ID)
	}
	// Both labels list the same keys, even when one count is zero. Keep
	// insertion order. The last finish removes the key immediately, so a
	// later request in this step can reinsert it at the end (stats.py:700-732,
	// loggers.py:1241-1253@3b3ffc97).
	for _, out := range s.LoRAOutputs {
		if out.Finished {
			m.ForgetLoRA(out.ID)
			continue
		}
		if _, ok := l.requests[out.ID]; ok || out.Name == "" {
			continue
		}
		l.requests[out.ID] = out.Name
		if l.counts[out.Name] == 0 {
			l.order = append(l.order, out.Name)
			l.key = ""
		}
		l.counts[out.Name]++
	}
	for _, f := range s.Finished {
		m.ForgetLoRA(f.ID)
	}
	// An abort alone carries no scheduler stats.
	if s.Scheduled == nil {
		return
	}
	if l.key == "" {
		l.names = strings.Join(l.order, ",")
		l.key = fmt.Sprintf("vllm:lora_requests_info{max_lora=%d,running_lora_adapters=%s,waiting_lora_adapters=%s}", l.limit, l.names, l.names)
	}
	l.at, l.published = s.At, true
	m.gauges[l.key] = float64(s.At) / 1e6
}

// PublishedLoRA returns the current sample separately from historical label
// sets. Two different updates can have the same virtual timestamp.
func (m *Model) PublishedLoRA() (names string, at int64, ok bool) {
	if m.lora == nil {
		return "", 0, false
	}
	return m.lora.names, m.lora.at, m.lora.published
}
