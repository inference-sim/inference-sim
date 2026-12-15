// Package controllooptest is the control-loop seam's conformance suite
// (inference-sim/inference-sim#2826, hole H1): the checks any control loop runs against itself,
// shipped with the contract (substrate/contracts/controlloop). It composes the base laws every
// seam's suite includes (substrate/contracts/conformance/plugintest, #2888 H5) with the laws of
// this seam.
//
// EXPERIMENTAL. This package is not yet stable API. Under #2888 H6 it is outside the
// API-compatibility check of the contracts/ packages against the last substrate tag (SUB-1,
// substrate/tools/prcheck) until a maintainer graduates the control-loop contract.
//
// A Case runs one loop, registered under controlloop.Seam, against a scripted cluster: a list of
// views, each from an instant on (Step). The loop names its first wake at the run's start and
// each next wake in its decision; at a wake at t it is handed the view of the last step at or
// before t, a copy of its own, until the case's horizon. Every scripted view is checked first
// (controlloop.Tracker), so the loop is only ever handed views the contract allows.
//
// The laws:
//
//   - The base laws (plugintest.Laws). Replayed views give identical outputs: the same case gives
//     the same decisions for fresh instances in one process, in other processes and against a
//     committed digest. The timer law holds a loop's next wakes to #2888 H4. A loop's only call
//     is its wake, so the contract leaves no order of calls open, and the unordered-calls law is
//     not checked.
//   - LawDecision: every decision is one the contract allows (controlloop.CheckDecision).
//   - LawStatus: the loop's Status never names held work, and after a wake reports that wake's
//     decision (controlloop.StatusOf).
//   - LawInput: input lists keep their order. The loop leaves every view it is handed as it was
//     handed, at that wake and later (a loop may keep a view), so every loop woken at an instant
//     sees the same lists in the same order.
//   - LawRecord: the loop states verified or validated evidence with a source
//     (pluginrecord.Evidenced), which a Result of a run with it records beside the upstream
//     controller its registration names (#2826 H4); a run of a loop that breaks it is refused at
//     its start. A registration with no upstream never gets this far: Register refuses it.
//
// Check and TestLaws check every law on a case. Suite is what `blis plugins check` runs: the
// standard cases (Standard) for each carried loop, with no settings, through the base laws. A
// broken control-loop law there ends the case's run, and the check reports the case as one that
// could not run, naming the law.
//
// This package registers Suite for the seam from its initializer, so the check runs it only in a
// binary that links this package. The contract cannot import its own suite, and stock blis
// imports neither. A loop's binary blank-imports this package beside its loop
// (import _ "github.com/inference-sim/inference-sim/substrate/contracts/conformance/controllooptest");
// without it, `blis plugins check` reports that seam control_loops ships no suite and checks
// none of its loops. The controlloop package doc shows a loop's main (#2826 H6).
package controllooptest
