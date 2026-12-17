// Package controlloop is the control-loop contract (inference-sim/inference-sim#2826, hole H1):
// what a control loop is, what it receives at a wake and what it may return, independent of any
// implementation. An autoscaler that lives outside this repository, such as a KEDA/HPA
// autoscaler, is a control loop. It is a seam of the shared plugin layer
// (substrate/contracts/plugin, #2888): a loop registers a factory under Seam, every run builds
// its own instance, and the simulator hosts it on its simulated clock (#2888 H4).
//
// EXPERIMENTAL. This contract is not yet stable API. Under #2888 H6 a new seam contract starts
// experimental: it is outside the API-compatibility check of the contracts/ packages against
// the last substrate tag (SUB-1, substrate/tools/prcheck), and it may change incompatibly in
// any release until a maintainer graduates it, once it has an implementation, its conformance
// suite (substrate/contracts/conformance/controllooptest) and a plugin from outside this
// repository built on it.
//
// # A loop
//
// A loop has a name, the one it registers under; its version comes from the binary's build
// information (#2888 H2), never from the loop. It registers the upstream controller it models
// and the version of that controller (Registration), and states its evidence, verified or
// validated, through pluginrecord.Evidenced; a Result of a run with the loop records both, with
// the loop's validation status in the list of control loops' terms (#2826 H4). It implements
// Loop. The simulator wakes it at the instants it asks for; at each wake it receives the current
// time and a View and returns a Decision: its actions and the time it next wants to wake, or
// none. Times are simulated microseconds from the start of the run.
//
// # The view
//
// A View holds only values the engines, the gateway and the router publish (DEV-1, DEV-4); it
// never holds an instance's internals, and never the sampled output lengths of requests
// (INV-9). Per pool, and within it per role, it holds each pod's stable ID, its State and its
// published metrics, and the role's counts of pods by state. Per pool it also holds the
// gateway's cumulative request counters for the pool and the router accessor values for it
// (FlowControlQueueLength). Every Metric carries the instant it was published, its unit, its
// kind (gauge or counter) and its scope (pod, pool or gateway).
//
// # The actions
//
// An Action sets the replica count of one role of one pool. The count is the number of the
// pool's pods for that role that are Pending, Loading or Ready. Draining pods are on their way
// out and do not count, as Kubernetes leaves a terminating pod out of a ReplicaSet's replicas.
// Turning a count into pods (placement, Pending, loading, readiness, drain and removal) is the
// simulator's, not the loop's.
//
// # The rules
//
//   - Determinism (INV-6). Given the same sequence of views, a loop returns the same actions and
//     wake times, in every process and on every platform. A loop reads no clock, starts no
//     goroutine and draws randomness only from the named streams it is handed
//     (plugin.Build.Streams), as #2888 requires of every plugin; #2888's static check and base
//     laws check it (H5).
//   - Fixed order. Every list in a view is in a fixed order: pools by name, a pool's roles by
//     name, a role's pods oldest first (in the order they were created), and every list of
//     metrics by name. View.Validate checks what one view can show; Tracker checks the order of
//     pods across views.
//   - Stable pod IDs. A pod's ID is assigned when the pod is created and never reused, and a pod
//     stays in the pool and role it was created in, so a loop can follow a pod across wakes and
//     tell a new pod from a returning one.
//   - Cumulative counters. A pod's counters are cumulative from its creation and never reset
//     under one ID; a new pod starts new counters under a new ID. The gateway's counters are
//     cumulative for the run.
//   - Read-only views. The simulator never changes a view after handing it to a loop, so a loop
//     may keep any part of it across wakes; a loop never changes a view it is handed, since the
//     simulator may hand the same view to every loop it wakes at an instant.
//   - Wake times. A next wake is strictly after the current time of the wake that names it. At
//     the run's start, before its first wake, a loop names its first wake through Status, no
//     earlier than the start.
//   - Liveness. A loop holds no work the run waits on: its Status never names held work, so a
//     loop that names no wake is simply not woken again, and its wakes never hold a run open
//     (#2888 H4).
//
// CheckDecision checks a decision against the view it answers, for the host that applies it
// (#2826 H2) and for the conformance suite.
//
// # The conformance suite
//
// The suite is substrate/contracts/conformance/controllooptest. It registers itself for the seam
// from its own initializer, and this package does not import it, so `blis plugins check` runs it
// only in a binary that links it: a loop's binary blank-imports controllooptest beside its loop.
//
// # A loop's binary
//
// A loop in another repository is built into a blis binary of its own (#2826 H6). Its main
// blank-imports the loop's package, the seam's host and the seam's suite, and calls
// blismain.Main, built as cmd/blismain says (#2888 H3):
//
//	import (
//		_ "example.com/yourloop"
//		_ "github.com/inference-sim/inference-sim/sim/cluster/controlloophost"
//		_ "github.com/inference-sim/inference-sim/substrate/contracts/conformance/controllooptest"
//
//		"github.com/inference-sim/inference-sim/cmd/blismain"
//	)
//
//	func main() { blismain.Main() }
//
// Without the host the binary refuses a deployment that names the loop; without the suite
// `blis plugins check` checks none of its loops. The blis built from this repository registers
// no loop under this seam (its built-in cluster-autoscaler and model-autoscaler are configured
// by the policy bundle, not through this seam) and refuses a deployment that names one.
// internal/bytegate/stubplugin_test.go builds such a binary from a module outside this
// repository and runs a scenario through its loop.
package controlloop
