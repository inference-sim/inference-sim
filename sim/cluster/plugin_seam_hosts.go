package cluster

// The hosts of plugin seams a run can host (#2888 H4, H7). A seam's host is a package of its
// own that imports the seam's contract, which declares the seam (plugin.Declare); it registers
// here from its initializer. The command hosts a deployment's plugins of a seam only when the
// binary links that seam's host, and refuses them otherwise, so stock blis, which links no seam
// contract, hosts none and declares none. A plugin binary blank-imports the host of its seam
// beside its plugin, as it does the seam's conformance suite.

import (
	"fmt"

	"github.com/inference-sim/inference-sim/substrate/contracts/plugin/pluginconfig"
	"github.com/inference-sim/inference-sim/substrate/contracts/plugin/pluginrecord"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
)

// PluginRun is what a seam's host is handed to host a deployment's plugins of its seam on a
// cluster before its run.
type PluginRun struct {
	// List is the deployment's plugins lists, every seam's (pluginconfig.ParseBundle); the host
	// reads its own seam's entries (List.Of).
	List pluginconfig.List
	// Deployment is the deployment the lists are in, one its own validation accepts.
	Deployment *deployment.Deployment
	// Seed is the run's seed, from which each instance's random streams come (PluginStreams).
	Seed int64
}

// HostedSeam is what a seam's host returns once it has hosted its instances on a cluster.
type HostedSeam struct {
	// Hosted are the instances, as the run's plugin record reads them (pluginrecord.HostedOf).
	Hosted []pluginrecord.Hosted
	// Record hands the host the run's plugin record, before the run, for it to report each
	// instance that acted (pluginrecord.Recorder).
	Record func(pluginrecord.Recorder)
	// Finish finishes every instance, once, after the run's last event.
	Finish func() error
}

// PluginSeamHost hosts run's plugins of its seam on cs, before cs runs. It returns an error,
// naming the plugin, for a plugin it cannot host on this deployment.
type PluginSeamHost func(cs *ClusterSimulator, run PluginRun) (HostedSeam, error)

// seamHosts are the registered seam hosts, by seam name. Written only by initializers
// (RegisterPluginSeamHost) and read by name, never ranged over.
var seamHosts = map[string]PluginSeamHost{}

// RegisterPluginSeamHost registers h as the host of seam's plugins. A seam host's package calls
// it from its initializer. It panics on an empty seam name, a nil host and a second host of one
// seam.
func RegisterPluginSeamHost(seam string, h PluginSeamHost) {
	if seam == "" || h == nil {
		panic("RegisterPluginSeamHost: a seam host needs a seam name and a host")
	}
	if _, dup := seamHosts[seam]; dup {
		panic(fmt.Sprintf("RegisterPluginSeamHost: seam %q already has a host", seam))
	}
	seamHosts[seam] = h
}

// PluginSeamHostOf is the host of seam's plugins the binary links, and whether it links one.
func PluginSeamHostOf(seam string) (PluginSeamHost, bool) {
	h, ok := seamHosts[seam]
	return h, ok
}
