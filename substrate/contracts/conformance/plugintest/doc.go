// Package plugintest holds the base conformance laws every seam's suite includes
// (inference-sim/inference-sim#2888, hole H5). A seam's suite composes them: it states, for a
// plugin registered under the seam, a Script (how to build a fresh instance, the calls to make
// at which simulated instants, and how to render each answer canonically) and runs TestLaws on
// it. Liveness and anything else that depends on what a seam's calls mean are that seam's own
// laws, not these.
//
// EXPERIMENTAL. This package is not yet stable API. Under #2888 H6 it is outside the
// API-compatibility check of the contracts/ packages against the last substrate tag (SUB-1,
// substrate/tools/prcheck) until a maintainer graduates it with the first seam built on it.
//
// The laws:
//
//  1. The same calls give the same outputs: for fresh instances built again and again in one
//     process (LawFreshInstances), in other processes at GOMAXPROCS 1 and 8 (LawProcesses, which
//     TestLaws runs by re-executing the test binary), and on every platform CI builds
//     (LawPlatforms, which compares the transcript's digest with one the suite commits). On one
//     platform LawPlatforms is a regression check against that digest; it compares platforms
//     only when the suite runs on each of them, as CI's platform matrix does.
//  2. Outputs at one instant do not depend on the order of calls the contract leaves unordered
//     (LawUnorderedCalls): the calls of each group a script marks unordered are made in every
//     order (up to six calls; beyond that the reversal and every rotation), and each call's
//     output, the Status after the group and everything after the instant must be the same.
//  3. The timer law of #2888 H4 (LawTimer), for a seam whose instance interface includes
//     plugin.Hosted: an instance is woken at most once per instant; after its own wake at t
//     every answer for the rest of t is strictly after t; a next wake is never before now; and
//     its progress counter never goes backwards. A script that never wakes the instance (no
//     Wake, or no wake that falls due) leaves it NotChecked, unless a breach was seen anyway.
//
// The driver here is a minimal host that follows H4's same-instant order. It reads the
// instance's Status at the run's start, instant 0, as the host does; then, at an instant, the
// script's calls run first, then the instance's wake if it names one for that instant, then the
// calls the script marks AfterWake (a call another sender makes later in the instant). A wake
// that one call of an unordered group makes due at its instant runs after the whole group.
//
// A verdict is only what this package established: a law it could not check is NotChecked,
// with the reason, never a pass. A child process that could not be started (ErrNoChild) leaves
// LawProcesses NotChecked; one that ran and failed breaks it. A Result records none of these verdicts: whether a plugin
// passed is evidence in the plugin's own repository (#2888 H2, H5).
package plugintest
