package cmd

// The plugins a deployment names (#2888 H7). A seam's block of the deployment may carry a
// plugins list (pluginconfig); the run refuses, at start-up, a list this command cannot host.

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"

	"github.com/sirupsen/logrus"

	"github.com/inference-sim/inference-sim/substrate/contracts"
	"github.com/inference-sim/inference-sim/substrate/contracts/controlloop/controlloopconfig"
	"github.com/inference-sim/inference-sim/substrate/contracts/plugin"
	"github.com/inference-sim/inference-sim/substrate/contracts/plugin/pluginconfig"
)

// hostedPluginSeams are the seams whose plugins a run hosts. None does yet: a seam's host adds
// its seam here when it lands (the control loops' with #2826), and until then a run refuses a
// deployment that names a plugin of it rather than run without it.
var hostedPluginSeams = map[string]bool{}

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
// parity (INV-13); any command refuses a plugin of a seam no run hosts.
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
		if !hostedPluginSeams[e.Seam] {
			return fmt.Sprintf("blis %s does not host plugins of seam %q yet: the deployment names plugin %q at %s (line %d); remove %s.%s from the deployment",
				command, e.Seam, e.Name, e.At(), e.Line, e.Seam, pluginconfig.Key)
		}
	}
	return ""
}

// checkScenarioPlugins reads the plugins lists of the scenario's deployment and refuses, at
// start-up, in this order: a malformed list (#2888 H7); in a replay, a plugin of a seam without
// replay parity, which is every control loop (INV-13); a control-loop list that names a loop
// this binary does not carry, or pools and roles the deployment does not have, or one pool role
// twice (#2826 H5, controlloopconfig); and a plugin of a seam no run hosts, which until the host
// lands (#2826 H2) is every control loop (pluginRefusal). A scenario it cannot read, or that is
// not YAML, is left to the code that reads it and reports (contracts.LoadBundle, whose message
// names the document and the file).
func checkScenarioPlugins(command string, replay bool) {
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
	if replay {
		if why := replayRefusal(command, l); why != "" {
			logrus.Fatalf("scenario %s: %s", kernelScenario, why)
		}
	}
	if len(l.Of(controlloopconfig.Seam)) > 0 {
		// The list is checked against a deployment the run accepts: one the loader decodes and
		// its own validation passes. Any other is not checked here, and the hosting refusal
		// below still refuses the list.
		if _, dep, err := contracts.LoadBundle(path); err == nil && dep.Validate().OK() {
			if _, err := controlloopconfig.Parse(l, dep, controlLoopNames()); err != nil {
				logrus.Fatalf("the deployment in %s: %v", kernelScenario, err)
			}
		}
	}
	if why := pluginRefusal(command, replay, l); why != "" {
		logrus.Fatalf("scenario %s: %s", kernelScenario, why)
	}
}
