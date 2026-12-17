// Package controlloopconfig reads the control loops a deployment names (inference-sim/inference-sim#2826,
// hole H5): the control-loop seam's entries of the Deployment's control_loops.plugins list, each
// with the pool roles it controls, checked against the deployment and the loops the binary
// carries.
//
// EXPERIMENTAL. This contract is not yet stable API. Under #2888 H6 a new seam contract starts
// experimental: it is outside the API-compatibility check of the contracts/ packages against
// the last substrate tag (SUB-1, substrate/tools/prcheck), and it may change incompatibly in
// any release until a maintainer graduates it.
//
// The list itself is #2888 H7's (substrate/contracts/plugin/pluginconfig): it sits under the key
// plugins of the control_loops block, beside the policy bundle's keys and outside the bundle's
// strict parsing; pluginconfig parses it strictly, hands each entry's settings to its loop as
// written, and holds the settings the loop reports back to SIM-20. What this package adds is
// the one key a control loop's entry states beside name and settings, pools: the pools it
// controls, each with the roles it controls in it.
//
//	control_loops:
//	  plugins:
//	    - name: hpa                  # the loop's registered name in the seam
//	      pools:                     # what the loop controls
//	        - name: llama-70b-pd     # a pool: the deployment's name
//	          roles: [decode]        # roles of that pool
//	      settings:                  # the loop's own settings; optional
//	        target: 0.8
//
// A pool is what the control-loop contract calls one (substrate/contracts/controlloop's View):
// the pods that serve the deployment's model, one InferencePool. A Deployment serves one model
// through one pool, so it has one pool, named by the Deployment's name (Pools). The name of the
// InferencePool the router reads (its manifest, or the router's --pool-name flag) is not used: it
// is optional in a Deployment, and the Deployment's name is required. The pool's roles
// are the contract's role names, which are the llm-d.ai/role values of the deployment's pools
// (deployment.Role.RoleLabelValue): prefill-decode for a colocated pool, prefill and decode for
// a disaggregated one.
//
// Parse refuses, naming the entry's place and line:
//
//   - a loop the binary does not carry, listing the loops it does (stock blis carries none; a
//     loop is built into a plugin binary, #2826 H6);
//   - an entry without pools, a pools value that is not a non-empty list of mappings, a pool
//     key other than name and roles, a key given twice, a name that is not a non-empty string,
//     and roles that are not a non-empty list of strings (R10);
//   - a pool the deployment does not have, a role the contract does not name and a role the
//     pool does not have, each naming it and listing what there is;
//   - a pool or a role listed twice in one entry;
//   - a role that more than one of the deployment's pools serves, naming their indexes: a
//     replica count for it would not say which pool's pods it sets;
//   - two entries that control one role of one pool, naming both: one loop controls each pool
//     role (H2 refuses a loop beside the built-in model autoscaler on one pool).
//
// Every value of pools is stated by the deployment, and none has a default, so each comes from
// the document (SIM-20) and nothing here is resolved. A deployment whose control_loops block has
// no plugins list names no loop, and nothing here changes how it is read.
//
// The package does not import the control-loop contract: a binary that reads the list (stock
// blis) then declares no seam it does not host, and the contract's role names and seam name are
// held equal to this package's by its tests.
package controlloopconfig
