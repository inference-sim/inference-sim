// Package pluginrecord assembles the Result's record of the plugins a run used
// (inference-sim/inference-sim#2888, hole H2): the build that holds them, each instance's module,
// settings, modeled parameters and evidence, and which simulated sections depend on which
// instances (pluginrec.Record).
//
// EXPERIMENTAL. This contract is not yet stable API. Under #2888 H6 a new seam contract starts
// experimental: it is outside the API-compatibility check of the contracts/ packages against
// the last substrate tag (SUB-1, substrate/tools/prcheck), and it may change incompatibly in
// any release until a maintainer graduates it.
//
// A seam's host uses it in three steps:
//
//   - At start-up, after building its instances (pluginconfig.Build), it reads each one for the
//     record (HostedOf) and starts the record (Start) with the binary's build information
//     (RunningBuild). Start refuses the run when a setting has no source, a modeled parameter
//     breaks the registry coefficient's rule or cites no source, the evidence breaks its rule,
//     or the build information does not name the module of a plugin's factory.
//   - During the run, it reports each instance that returned an action or priced a value
//     (Recorder.Acted).
//   - After the run's last event, it puts the record in the Result (Record.Attach), which then
//     lists every acted instance as a dependency of every simulated section.
//
// The rules:
//
//   - Versions come from the build information, never from a plugin's own claim. A plugin's
//     module is the module that holds its registered factory's package (plugin.Instance.Package),
//     the longest module path of the build that contains it. BLIS's own version is read from
//     BLIS's module entry whether BLIS is the main module or a dependency of a plugin binary,
//     and the binary's main module is recorded as such.
//   - A build is not_reproducible when its main module was built from a dirty tree, a module
//     the record names has no version, or any module of the build is replaced by a local
//     directory; the record then states each reason and the sha256 of the running executable.
//   - A plugin reports its modeled parameters and the evidence for its behaviour by
//     implementing Evidenced. It is optional: a plugin that does not implement it reports no
//     parameter and no evidence, which the record shows as none.
//   - A control loop's host gives each loop's upstream controller (Hosted.Upstream), and the
//     record adds its status, derived from its evidence: verified evidence gives verified, not
//     validated, and validated evidence gives validated (pluginrec.ControlLoopStatusOf). Start
//     refuses a loop that names no upstream controller or version, or states no evidence or
//     conformant evidence (SIM-14).
//   - A run with no plugin instance has no record (Start returns nil), and its Result is
//     unchanged.
package pluginrecord
