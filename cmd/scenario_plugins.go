package cmd

// The plugins a deployment names (#2888 H7). A seam's block of the deployment may carry a
// plugins list (pluginconfig); the run refuses, at start-up, a list this command cannot host.

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"

	"github.com/sirupsen/logrus"

	"github.com/inference-sim/inference-sim/substrate/contracts/plugin/pluginconfig"
)

// hostedPluginSeams are the seams whose plugins a run hosts. None does yet: a seam's host adds
// its seam here when it lands (the control loops' with #2826), and until then a run refuses a
// deployment that names a plugin of it rather than run without it.
var hostedPluginSeams = map[string]bool{}

// pluginRefusal is why command cannot run a deployment with the plugins lists l, or "" when it
// can. A replay (replay is set) refuses first a plugin of a seam that does not state replay
// parity (INV-13); any command refuses a plugin of a seam no run hosts.
func pluginRefusal(command string, replay bool, l pluginconfig.List) string {
	for _, e := range l {
		b, ok := pluginconfig.BlockOf(e.Seam)
		if !ok {
			return fmt.Sprintf("the deployment names plugin %q at %s (line %d), in a block no seam declares", e.Name, e.At(), e.Line)
		}
		if replay && !b.ReplayParity {
			return fmt.Sprintf("blis %s does not support plugins of seam %q: the deployment names plugin %q at %s (line %d), and the seam does not state replay parity (INV-13), so a replay of it is not shown to reproduce its run; remove %s.%s from the deployment",
				command, e.Seam, e.Name, e.At(), e.Line, e.Seam, pluginconfig.Key)
		}
		if !hostedPluginSeams[e.Seam] {
			return fmt.Sprintf("blis %s does not host plugins of seam %q yet: the deployment names plugin %q at %s (line %d); remove %s.%s from the deployment",
				command, e.Seam, e.Name, e.At(), e.Line, e.Seam, pluginconfig.Key)
		}
	}
	return ""
}

// checkScenarioPlugins reads the plugins lists of the scenario's deployment and refuses, at
// start-up, a malformed list and one command cannot host (pluginRefusal). A scenario it cannot
// read, or that is not YAML, is left to the code that reads it and reports (contracts.LoadBundle,
// whose message names the document and the file).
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
	if why := pluginRefusal(command, replay, l); why != "" {
		logrus.Fatalf("scenario %s: %s", kernelScenario, why)
	}
}
