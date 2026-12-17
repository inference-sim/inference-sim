package cmd

// The plugins a deployment names (#2888 H7). A seam's block of the deployment may carry a
// plugins list (pluginconfig); the run refuses, at start-up, a list this command cannot host.

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"

	"github.com/sirupsen/logrus"

	"github.com/inference-sim/inference-sim/sim/cluster"
	"github.com/inference-sim/inference-sim/substrate/contracts"
	"github.com/inference-sim/inference-sim/substrate/contracts/controlloop/controlloopconfig"
	"github.com/inference-sim/inference-sim/substrate/contracts/plugin"
	"github.com/inference-sim/inference-sim/substrate/contracts/plugin/pluginconfig"
	"github.com/inference-sim/inference-sim/substrate/contracts/plugin/pluginrecord"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/result"
)

// seamHosted reports whether a run hosts plugins of seam: whether the binary links the seam's
// host (cluster.PluginSeamHostOf), which a plugin binary blank-imports beside its plugin (the
// control loops' is sim/cluster/controlloophost, #2826 H2). Stock blis links none, and a run
// refuses a deployment that names a plugin of a seam it does not host rather than run without
// it. A variable so a test can stand in a host.
var seamHosted = func(seam string) bool {
	_, ok := cluster.PluginSeamHostOf(seam)
	return ok
}

// scenarioPlugins are the scenario deployment's plugins lists, as checkScenarioPlugins read
// them, and scenarioPluginsDeployment the deployment, when the loader decodes it and its own
// validation passes (nil otherwise): what hostScenarioPlugins hosts.
var (
	scenarioPlugins           pluginconfig.List
	scenarioPluginsDeployment *deployment.Deployment
)

// controlLoopNames are the control loops this binary carries: the plugins registered under the
// control-loop seam, read from the binary's declared seams (plugin.Declared). cmd does not import
// the control-loop contract, so stock blis declares no seam and carries no loop; a plugin binary
// links the contract with its loop (#2826 H6).
var controlLoopNames = func() []string { return carriedLoops(plugin.Declared()) }

// carriedLoops are the plugins of the control-loop seam among seams, or none.
func carriedLoops(seams []plugin.Carried) []string {
	for _, s := range seams {
		if s.Name() == controlloopconfig.Seam {
			return s.Names()
		}
	}
	return nil
}

// replayRefusal is why a replay cannot run a deployment with the plugins lists l, or "": a
// plugin of a seam that does not state replay parity (INV-13).
func replayRefusal(command string, l pluginconfig.List) string {
	for _, e := range l {
		if b, ok := pluginconfig.BlockOf(e.Seam); ok && !b.ReplayParity {
			return fmt.Sprintf("blis %s does not support plugins of seam %q: the deployment names plugin %q at %s (line %d), and the seam does not state replay parity (INV-13), so a replay of it is not shown to reproduce its run; remove %s.%s from the deployment",
				command, e.Seam, e.Name, e.At(), e.Line, e.Seam, pluginconfig.Key)
		}
	}
	return ""
}

// pluginRefusal is why command cannot run a deployment with the plugins lists l, or "" when it
// can. A replay (replay is set) refuses first a plugin of a seam that does not state replay
// parity (INV-13); any command refuses a plugin of a seam whose host the binary does not link.
func pluginRefusal(command string, replay bool, l pluginconfig.List) string {
	if replay {
		if why := replayRefusal(command, l); why != "" {
			return why
		}
	}
	for _, e := range l {
		if _, ok := pluginconfig.BlockOf(e.Seam); !ok {
			return fmt.Sprintf("the deployment names plugin %q at %s (line %d), in a block no seam declares", e.Name, e.At(), e.Line)
		}
		if !seamHosted(e.Seam) {
			return fmt.Sprintf("blis %s does not host plugins of seam %q in this binary, which links no host of the seam: the deployment names plugin %q at %s (line %d); "+
				"remove %s.%s from the deployment, or run a plugin binary that links the seam's host",
				command, e.Seam, e.Name, e.At(), e.Line, e.Seam, pluginconfig.Key)
		}
	}
	return ""
}

// checkScenarioPlugins reads the plugins lists of the scenario's deployment and refuses, at
// start-up, in this order: a malformed list (#2888 H7); in a replay, a plugin of a seam without
// replay parity, which is every control loop (INV-13); a control-loop list that names a loop
// this binary does not carry, or pools and roles the deployment does not have, or one pool role
// twice (#2826 H5, controlloopconfig); and a plugin of a seam the binary hosts none of, which in
// stock blis is every seam (pluginRefusal). It keeps the lists for hostScenarioPlugins. A scenario it cannot read, or that is
// not YAML, is left to the code that reads it and reports (contracts.LoadBundle, whose message
// names the document and the file).
func checkScenarioPlugins(command string, replay bool) {
	// Nothing of an earlier scenario is kept: what follows sets each for this one.
	scenarioPlugins, scenarioPluginsDeployment, runPlugins = nil, nil, nil
	if kernelScenario == "" || kernelScenarioDir == "" {
		return
	}
	path := filepath.Join(kernelScenarioDir, kernelScenario)
	data, err := os.ReadFile(path)
	if err != nil {
		return
	}
	l, err := pluginconfig.ParseBundle(kernelScenario, data)
	if errors.Is(err, pluginconfig.ErrNotYAML) {
		return
	}
	if err != nil {
		logrus.Fatalf("%v", err)
	}
	scenarioPlugins = l
	if len(l) > 0 {
		if _, dep, err := contracts.LoadBundle(path); err == nil && dep.Validate().OK() {
			scenarioPluginsDeployment = dep
		}
	}
	if replay {
		if why := replayRefusal(command, l); why != "" {
			logrus.Fatalf("scenario %s: %s", kernelScenario, why)
		}
	}
	if len(l.Of(controlloopconfig.Seam)) > 0 {
		// The list is checked against a deployment the run accepts: one the loader decodes and
		// its own validation passes. Any other is not checked here, and the hosting refusal
		// below still refuses the list.
		if dep := scenarioPluginsDeployment; dep != nil {
			if _, err := controlloopconfig.Parse(l, dep, controlLoopNames()); err != nil {
				logrus.Fatalf("the deployment in %s: %v", kernelScenario, err)
			}
		}
	}
	if why := pluginRefusal(command, replay, l); why != "" {
		logrus.Fatalf("scenario %s: %s", kernelScenario, why)
	}
}

// scenarioPluginRun is the plugins a run hosts: the record the Result states (#2888 H2) and
// the hosts' finishers.
type scenarioPluginRun struct {
	rec    *pluginrecord.Record
	finish []func() error
}

// runPlugins is the run's hosted plugins (hostScenarioPlugins); nil when it hosts none.
var runPlugins *scenarioPluginRun

// hostScenarioPlugins hosts the scenario deployment's plugins on cs, before its run, through each
// seam's host, in seam-name order, and starts the run's plugin record. It returns nil when the
// deployment names no plugin. checkScenarioPlugins has refused a list no host takes. A host's
// refusal is fatal, naming the plugin.
func hostScenarioPlugins(cs *cluster.ClusterSimulator, seed int64) *scenarioPluginRun {
	if len(scenarioPlugins) == 0 {
		return nil
	}
	if scenarioPluginsDeployment == nil {
		logrus.Fatalf("scenario %s: its deployment does not pass its own validation, so the plugins it names cannot be hosted", kernelScenario)
	}
	var seams []string
	for _, e := range scenarioPlugins {
		if !slices.Contains(seams, e.Seam) {
			seams = append(seams, e.Seam)
		}
	}
	slices.Sort(seams)
	run := &scenarioPluginRun{}
	var hosted []pluginrecord.Hosted
	var records []func(pluginrecord.Recorder)
	for _, seam := range seams {
		h, ok := cluster.PluginSeamHostOf(seam)
		if !ok {
			logrus.Fatalf("scenario %s: no host of seam %q is linked", kernelScenario, seam) // pluginRefusal refused it first
		}
		hs, err := h(cs, cluster.PluginRun{List: scenarioPlugins, Deployment: scenarioPluginsDeployment, Seed: seed})
		if err != nil {
			logrus.Fatalf("the deployment in %s: %v", kernelScenario, err)
		}
		hosted = append(hosted, hs.Hosted...)
		if hs.Record != nil {
			records = append(records, hs.Record)
		}
		if hs.Finish != nil {
			run.finish = append(run.finish, hs.Finish)
		}
	}
	rec, err := pluginrecord.Start(pluginrecord.RunningBuild(), hosted)
	if err != nil {
		logrus.Fatalf("%v", err)
	}
	run.rec = rec
	for _, r := range records {
		r(rec)
	}
	return run
}

// finished finishes every hosted plugin, after the run's last event; a failure is fatal.
func (r *scenarioPluginRun) finished() {
	if r == nil {
		return
	}
	for _, f := range r.finish {
		if err := f(); err != nil {
			logrus.Fatalf("Simulation failed: %v", err)
		}
	}
}

// attach puts the run's plugin record in res (pluginrecord.Record.Attach); a run that hosts no
// plugin leaves res unchanged.
func (r *scenarioPluginRun) attach(res *result.Result) {
	if r == nil {
		return
	}
	if err := r.rec.Attach(res); err != nil {
		logrus.Fatalf("%v", err)
	}
}
