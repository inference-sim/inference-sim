package cmd

// The scenario's homes for what serves (design SIM-19): each pool's instance count, the router's
// environment, the cluster's control loops and the LoRA adapters. Until their options are refused,
// a run may state each in the deployment or by its option; a field stated by both is refused,
// naming both. The deployment is applied by setting the options it states, as the frame document
// is, so the rest of the command reads one value per field.

import (
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/sirupsen/logrus"
	"github.com/spf13/cobra"
	"gopkg.in/yaml.v3"

	"github.com/inference-sim/inference-sim/sim/check"
	"github.com/inference-sim/inference-sim/substrate/contracts"
	"github.com/inference-sim/inference-sim/substrate/contracts/plugin/pluginconfig"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
)

// scenarioHomeFlags are the options whose field the deployment states: they are recorded in
// input.deployment, which is the whole document, and not as options.
var scenarioHomeFlags = map[string]string{
	"num-instances": "pools.instances", "prefill-instances": "pools.instances", "decode-instances": "pools.instances",
	"gateway-latency":               "router.environment.gateway_latency_us",
	"gateway-latency-per-1k-tokens": "router.environment.gateway_latency_per_1k_tokens_us",
	"epp-scrape-jitter":             "router.environment.scrape_jitter_us",
	"kv-event-delay":                "router.environment.kv_event_delay_us",
	"policy-config":                 "control_loops", "lora-config": "adapters",
}

// scenarioStatement is one option the deployment sets.
type scenarioStatement struct{ flag, field, value string }

// scenarioStatements are the options a deployment states, in field order.
func scenarioStatements(d *deployment.Deployment, writeFile func(name string, v any) (string, error)) ([]scenarioStatement, error) {
	var out []scenarioStatement
	add := func(flag, field, value string) { out = append(out, scenarioStatement{flag, field, value}) }
	byRole := map[deployment.Role]int{}
	stated := map[deployment.Role]bool{}
	for i, p := range d.Pools {
		if p.Instances == nil {
			continue
		}
		if stated[p.Role] {
			return nil, fmt.Errorf("pools[%d].instances: two pools of role %s state their instances, and the run counts instances by role", i, p.Role)
		}
		stated[p.Role], byRole[p.Role] = true, *p.Instances
	}
	switch {
	case stated[deployment.RoleColocated] && (stated[deployment.RolePrefill] || stated[deployment.RoleDecode]):
		return nil, fmt.Errorf("pools.instances: a colocated pool and a prefill or decode pool both state instances; a deployment is one or the other")
	case stated[deployment.RoleColocated]:
		add("num-instances", "pools.instances (colocated)", strconv.Itoa(byRole[deployment.RoleColocated]))
	case stated[deployment.RolePrefill] || stated[deployment.RoleDecode]:
		if !stated[deployment.RolePrefill] || !stated[deployment.RoleDecode] {
			return nil, fmt.Errorf("pools.instances: a disaggregated deployment states the instances of both its prefill and its decode pool")
		}
		add("num-instances", "pools.instances (prefill + decode)", strconv.Itoa(byRole[deployment.RolePrefill]+byRole[deployment.RoleDecode]))
		add("prefill-instances", "pools.instances (prefill)", strconv.Itoa(byRole[deployment.RolePrefill]))
		add("decode-instances", "pools.instances (decode)", strconv.Itoa(byRole[deployment.RoleDecode]))
	}
	if r := d.Router; r != nil && r.Environment != nil {
		e := r.Environment
		for _, f := range []struct {
			flag string
			v    *int64
		}{
			{"gateway-latency", e.GatewayLatencyUs},
			{"gateway-latency-per-1k-tokens", e.GatewayLatencyPer1KTokensUs},
			{"epp-scrape-jitter", e.ScrapeJitterUs},
			{"kv-event-delay", e.KVEventDelayUs},
		} {
			if f.v != nil {
				field := scenarioHomeFlags[f.flag]
				if err := check.DurationUs(field, *f.v); err != nil {
					return nil, err
				}
				add(f.flag, field, strconv.FormatInt(*f.v, 10))
			}
		}
	}
	// Any control_loops block is the home of the policy bundle, a block holding only its
	// plugins list included (an empty bundle then), so --policy-config beside it is refused and
	// the control loops are never split across two documents (SIM-19).
	if len(d.ControlLoops) > 0 {
		p, err := writeFile("policy.yaml", withoutPlugins(d.ControlLoops))
		if err != nil {
			return nil, err
		}
		add("policy-config", "control_loops", p)
	}
	if len(d.Adapters) > 0 {
		p, err := writeFile("lora.yaml", map[string]any{"lora": d.Adapters})
		if err != nil {
			return nil, err
		}
		add("lora-config", "adapters", p)
	}
	return out, nil
}

// withoutPlugins is a control_loops block without its plugins list (#2888 H7): the policy bundle
// --policy-config reads, which parses strictly and has no plugins key. A block with no plugins
// list is returned as it is.
func withoutPlugins(block map[string]any) map[string]any {
	if _, ok := block[pluginconfig.Key]; !ok {
		return block
	}
	out := make(map[string]any, len(block)-1)
	for k, v := range block {
		if k != pluginconfig.Key {
			out[k] = v
		}
	}
	return out
}

// applyScenarioHomes reads the scenario's deployment and sets the options it states, refusing a
// field the command line also states. It returns a cleanup for the files it wrote. A scenario it
// cannot read is left to the code that reads it and reports.
func applyScenarioHomes(cmd *cobra.Command) func() {
	if kernelScenario == "" || kernelScenarioDir == "" {
		return func() {}
	}
	_, dep, err := contracts.LoadBundle(filepath.Join(kernelScenarioDir, kernelScenario))
	if err != nil {
		return func() {}
	}
	var tmp string
	write := func(name string, v any) (string, error) {
		if tmp == "" {
			var err error
			if tmp, err = os.MkdirTemp("", "blis-scenario-homes-"); err != nil {
				return "", err
			}
		}
		data, err := yaml.Marshal(v)
		if err != nil {
			return "", err
		}
		p := filepath.Join(tmp, name)
		return p, os.WriteFile(p, data, 0o644)
	}
	cleanup := func() {
		if tmp != "" {
			_ = os.RemoveAll(tmp)
		}
	}
	stmts, err := scenarioStatements(dep, write)
	if err != nil {
		cleanup()
		logrus.Fatalf("scenario %s: %v", kernelScenario, err)
	}
	var conflicts []string
	for _, s := range stmts {
		if f := cmd.Flags().Lookup(s.flag); f != nil && f.Changed {
			conflicts = append(conflicts, fmt.Sprintf("--%s and the scenario's %s both state it: a field has one home, the scenario (SIM-19); remove --%s, or remove the field from %s",
				s.flag, s.field, s.flag, kernelScenario))
		}
	}
	if len(conflicts) > 0 {
		cleanup()
		logrus.Fatalf("scenario %s:\n  %s", kernelScenario, strings.Join(conflicts, "\n  "))
	}
	for _, s := range stmts {
		if err := cmd.Flags().Set(s.flag, s.value); err != nil {
			cleanup()
			logrus.Fatalf("scenario %s: %s: %v", kernelScenario, s.field, err)
		}
	}
	return cleanup
}
