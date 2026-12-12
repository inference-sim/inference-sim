// Package plugin is the registration rule that every seam's registry shares: how a plugin is
// made available under its seam and name, how each run builds a fresh instance of it, how an
// instance is named, handed its settings and its random streams, and finished, and how a
// failure inside it becomes an error naming it (inference-sim/inference-sim#2888, hole H1).
//
// EXPERIMENTAL. This contract is not yet stable API. Under #2888 H6 a new seam contract starts
// experimental: it is outside the API-compatibility check of the contracts/ packages against
// the last substrate tag (SUB-1, substrate/tools/prcheck), and it may change incompatibly in
// any release until a maintainer graduates it, once it has an implementation, its conformance
// suite and a plugin from outside this repository built on it.
//
// A seam is one kind of plugin, such as a control loop or an external KV store. Each seam
// declares its registry once with NewSeam, naming the instance interface its plugins
// implement, the report an instance returns when it is finished, the registration data a
// plugin attaches and the host context its factories receive at build time (struct{} when
// the seam needs none). A plugin's package registers a
// Factory with Seam.Register from its initializer, at program start, and does nothing else
// there, so a binary that carries a plugin behaves as one without it until a run selects it.
//
// The rules:
//
//   - A factory is registered, never a shared instance, and every run builds its own
//     instances (Seam.New), so nothing carries over between runs or replications.
//   - An empty or malformed seam or plugin name, a nil factory, a duplicate name within one
//     seam, a refusal by the seam's own Validator and a registration after the seam's first
//     New (even one that failed) each panic, as engine.Register does for a duplicate kind: which plugin wins
//     never depends on import order, and the failure is at start-up, before any run.
//   - Seam.New refuses a name the seam does not have with an error listing the names it has,
//     sorted: a deployment naming an unknown plugin is an input error of the run.
//   - An instance's ID is its seam, its name and its position in the deployment's list for
//     that seam, so it is the same in every run of the same deployment.
//   - An instance never sees the run's seed. It draws only from the streams its Streams hands
//     it, which the simulator derives from the seed, the instance ID and the purpose the
//     plugin names (DEV-6). This package does not derive them; it imports nothing outside the
//     standard library.
//   - An instance's settings are the bytes of its settings block as the deployment gave it,
//     unread: the plugin decodes them itself, refusing unknown keys. Every instance reports
//     them back resolved (Configured): in canonical form, defaults included, each with its
//     source, which the host checks (contracts/plugin/pluginconfig) and the Result records
//     (#2888 H7, H2).
//   - An instance knows the package of the factory it was built from (Instance.Package), read
//     from the binary's symbol table, so the Result takes the plugin's module and version from
//     the build information, never from the plugin (contracts/plugin/pluginrecord, #2888 H2).
//   - An instance is finished once (Instance.Finish), after its run's last event, and what it
//     reports there is returned to the caller.
//   - A seam whose instances the simulator hosts on its simulated clock includes Hosted in its
//     instance interface: after every call the host reads the instance's next wake, the work it
//     holds and its progress counter (Status), and holds them to the rules Hosted states
//     (#2888 H4).
//   - An error or a panic from a factory, or from any call into an instance through
//     Instance.Call, Instance.Finish or Guard, is returned as a *CallError naming the plugin
//     instance and the call. A panic never escapes into the simulator, which never
//     terminates the process.
//   - A seam's contract package declares its Seam (Declare) so the binary can list the seams
//     and plugins it carries, sorted by name (Declared); `blis plugins` reads that list and runs
//     each seam's conformance suite (#2888 H5). A plugin never declares a seam.
//
// An Instance is not safe for concurrent use: the simulator calls a plugin at a simulated
// instant, from the one goroutine that runs the event loop. A Seam is safe for concurrent
// use.
package plugin
