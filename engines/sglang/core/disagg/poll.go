// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2023-2024 SGLang Team
// Derived from python/sglang/srt/disaggregation/base/conn.py at SGLang v1.0.0+c4af57ff93f3 (c4af57ff93f301846fa1da4c31f8523c08c7510d).

// Package disagg is the transfer side of SGLang's prefill/decode disaggregation: the poll states a
// KV sender and receiver report, the sender and receiver the schedulers call, the metadata buffers
// and their index allocator, the decode node's request-row pool, and the scenario backend that
// stands for the transport in the oracle's runs. The queues and loops that drive them are in
// core/sched, which imports this package.
package disagg

import "fmt"

// KVPoll is KVPoll (disaggregation/base/conn.py:123-128@c4af57ff). The values are the ones a
// sender or receiver returns, and the MIN reduction across ranks relies on their order.
type KVPoll int

const (
	Failed          KVPoll = 0
	Bootstrapping   KVPoll = 1
	WaitingForInput KVPoll = 2
	Transferring    KVPoll = 3
	Success         KVPoll = 4
)

func (p KVPoll) String() string {
	switch p {
	case Failed:
		return "Failed"
	case Bootstrapping:
		return "Bootstrapping"
	case WaitingForInput:
		return "WaitingForInput"
	case Transferring:
		return "Transferring"
	case Success:
		return "Success"
	}
	return fmt.Sprintf("KVPoll(%d)", int(p))
}
