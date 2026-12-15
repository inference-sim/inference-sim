// Package pluginrec is the Result's record of the out-of-tree plugins a run used
// (inference-sim/inference-sim#2888, hole H2), under the Result's key plugins: the build that
// holds them, each instance's module, settings, modeled parameters and evidence, and which
// simulated sections depend on which instances. The Result holds it as an optional field
// (result.Result.Plugins), absent when the run used no plugin, and validates it with Validate.
// contracts/plugin/pluginrecord assembles it.
//
// EXPERIMENTAL. This contract is not yet stable API. Under #2888 H6 a new seam contract starts
// experimental: it is outside the API-compatibility check of the contracts/ packages against
// the last substrate tag (SUB-1, substrate/tools/prcheck), and it may change incompatibly in
// any release until a maintainer graduates it. The record's shape may change until then: a
// seam's own extension of the record (#2898), the grading table of the design (#2888 D0) and
// plugin versions among the Result's revisions are expected to reshape it.
package pluginrec
