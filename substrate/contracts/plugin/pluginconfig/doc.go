// Package pluginconfig is the configuration rule every seam shares (inference-sim/inference-sim#2888,
// hole H7): how a deployment names a seam's plugins and their settings, how BLIS reads that
// list, and how it checks the settings each plugin reports back.
//
// EXPERIMENTAL. This contract is not yet stable API. Under #2888 H6 a new seam contract starts
// experimental: it is outside the API-compatibility check of the contracts/ packages against
// the last substrate tag (SUB-1, substrate/tools/prcheck), and it may change incompatibly in
// any release until a maintainer graduates it.
//
// The rule:
//
//   - A plugin is a choice made against a fixed Scenario, so it is named in the Deployment and
//     never in the Scenario (SIM-19). Each seam has one block of the Deployment, keyed by the
//     seam's name, and that block may carry a list under the key plugins, as in the example
//     below. A seam declares its block in Blocks.
//   - An entry's position in the list is its instance's position (plugin.InstanceID), so two
//     entries can never share one and the same deployment always gives the same IDs.
//   - BLIS parses the list strictly (Parse): an entry has the keys name and settings, and the
//     keys its seam declares (Block.EntryKeys, such as the pools a control loop controls), which
//     the seam reads from the entry's nodes (Entry.Keys); any other key is refused. name is a
//     string, settings a mapping, and an alias anywhere in the list is refused,
//     each naming the entry's place and line. The settings are not decoded: the plugin gets
//     the entry's settings node as written (every key in its order, every scalar's text and
//     tag), and decodes it strictly itself, refusing a key it does not take (R10).
//   - Each name is resolved in the seam's registry when the run builds its instances (Build):
//     an unknown name is refused, listing the registered ones (plugin.Seam.New).
//   - Every instance reports its settings resolved (plugin.Configured): its canonical form,
//     defaults included, each setting with its source in the input-source kinds of SIM-20.
//     Resolve holds the report to the rule and turns it into the record the Result keeps
//     (Resolved, H2): every setting has exactly one source; a setting sourced to the document
//     is one the deployment states, and a default is one it leaves out; and every setting the
//     deployment states is in the canonical form.
//   - blis replay refuses a deployment that names a plugin of a seam that does not state
//     replay parity (Block.ReplayParity, INV-13).
//
// A deployment with no plugins list in any block names no plugin, and nothing here changes
// how it is read, validated or recorded.
//
// An example, in the control loops' block:
//
//	control_loops:
//	  plugins:
//	    - name: hpa        # the plugin's registered name in the seam
//	      pools:           # a key the seam declares: the pools and roles the loop controls
//	        - name: llama-70b-pd
//	          roles: [decode]
//	      settings:        # the plugin's own settings; optional
//	        target: 0.8
package pluginconfig
