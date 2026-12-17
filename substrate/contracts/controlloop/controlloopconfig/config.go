package controlloopconfig

import (
	"fmt"
	"slices"
	"sort"
	"strings"

	"gopkg.in/yaml.v3"

	"github.com/inference-sim/inference-sim/substrate/contracts/plugin/pluginconfig"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
)

// Seam is the control-loop seam's name, the key of its block in the Deployment
// (controlloop.SeamName, held equal by this package's tests).
const Seam = "control_loops"

// PoolsKey is the key of a control loop's entry that names what the loop controls, the one key
// the seam declares beside name and settings (pluginconfig.Block.EntryKeys).
const PoolsKey = "pools"

// A pool of PoolsKey states these keys, and no other.
const (
	poolNameKey  = "name"
	poolRolesKey = "roles"
)

// Pool is a pool a deployment has, as the control-loop contract names it.
type Pool struct {
	// Name is the pool's name: the Deployment's name.
	Name string
	// Roles are the pool's roles, by name: the contract's role names (controlloop.Role).
	Roles []string
}

// Pools returns the pools of d, by name: one pool named d.Name, whose roles are the
// llm-d.ai/role values of d's pools (prefill-decode for a colocated pool, else prefill and
// decode), each once and by name, even when two of d's pools have one role (Parse refuses a
// loop that controls such a role). A deployment with no pools has none. d is a deployment its
// own validation accepts (deployment.Deployment.Validate), as blis checks it before it calls
// Parse: a deployment without a name gives a pool named "".
func Pools(d *deployment.Deployment) []Pool {
	if d == nil || len(d.Pools) == 0 {
		return nil
	}
	var roles []string
	for _, p := range d.Pools {
		if r := p.Role.RoleLabelValue(); !slices.Contains(roles, r) {
			roles = append(roles, r)
		}
	}
	sort.Strings(roles)
	return []Pool{{Name: d.Name, Roles: roles}}
}

// roleNames are the role names a loop may state, in the order messages list them: the
// llm-d.ai/role values of the deployment's roles, which are the contract's role names.
func roleNames() []string {
	return []string{deployment.RoleColocated.RoleLabelValue(), deployment.RolePrefill.RoleLabelValue(), deployment.RoleDecode.RoleLabelValue()}
}

// Control is one role of one pool a loop controls.
type Control struct {
	Pool string
	Role string
}

// Loop is one control loop a deployment names: its entry of the plugins list and what it
// controls.
type Loop struct {
	Entry pluginconfig.Entry
	// Controls are the pool roles the loop controls, in the order the entry states them.
	Controls []Control
}

// Parse reads the control loops of l (the entries of the control_loops block) for deployment d,
// in a binary that carries the loops registered (the control-loop seam's registered names). It
// refuses, naming the entry's place and line, what the package documentation lists. No entry
// gives no loop.
func Parse(l pluginconfig.List, d *deployment.Deployment, registered []string) ([]Loop, error) {
	entries := l.Of(Seam)
	if len(entries) == 0 {
		return nil, nil
	}
	pools := Pools(d)
	byRole := map[string][]int{} // the deployment's pools of each role, by index
	if d != nil {
		for i, p := range d.Pools {
			r := p.Role.RoleLabelValue()
			byRole[r] = append(byRole[r], i)
		}
	}
	out := make([]Loop, 0, len(entries))
	owner := map[Control]pluginconfig.Entry{}
	for _, e := range entries {
		if !slices.Contains(registered, e.Name) {
			return nil, fmt.Errorf("line %d: %s: this binary carries no control loop %q; the loops it carries are %s (a loop is built into a plugin binary, #2826 H6)",
				e.Line, e.At(), e.Name, listOrNone(registered))
		}
		cs, err := parseControls(e, pools, byRole)
		if err != nil {
			return nil, err
		}
		for _, c := range cs {
			if o, ok := owner[c]; ok {
				return nil, fmt.Errorf("line %d: %s (loop %q) and %s (loop %q, line %d) both control pool %q role %q; one loop controls each role of a pool",
					e.Line, e.At(), e.Name, o.At(), o.Name, o.Line, c.Pool, c.Role)
			}
			owner[c] = e
		}
		out = append(out, Loop{Entry: e, Controls: cs})
	}
	return out, nil
}

// parseControls reads the pools node of entry e against the deployment's pools; byRole are the
// indexes of the deployment's pools of each role.
func parseControls(e pluginconfig.Entry, pools []Pool, byRole map[string][]int) ([]Control, error) {
	at := e.At() + "." + PoolsKey
	n, ok := e.Keys[PoolsKey]
	if !ok || n == nil {
		return nil, fmt.Errorf("line %d: %s: an entry names the pools it controls under %s, each with its %s and %s; the deployment's pools are %s",
			e.Line, e.At(), PoolsKey, poolNameKey, poolRolesKey, describe(pools))
	}
	if n.Kind != yaml.SequenceNode || len(n.Content) == 0 {
		return nil, fmt.Errorf("line %d: %s is a non-empty list of pools, each a mapping with the keys %s and %s", n.Line, at, poolNameKey, poolRolesKey)
	}
	var out []Control
	seenPool := map[string]bool{}
	for i, pn := range n.Content {
		pat := fmt.Sprintf("%s[%d]", at, i)
		name, roles, err := poolKeys(pn, pat)
		if err != nil {
			return nil, err
		}
		var pool *Pool
		for j := range pools {
			if pools[j].Name == name.Value {
				pool = &pools[j]
			}
		}
		if pool == nil {
			return nil, fmt.Errorf("line %d: %s.%s: the deployment has no pool %q; its pools are %s (a deployment has one pool, named by its name)",
				name.Line, pat, poolNameKey, name.Value, describe(pools))
		}
		if seenPool[pool.Name] {
			return nil, fmt.Errorf("line %d: %s.%s: pool %q is listed twice in the entry; list its roles once", name.Line, pat, poolNameKey, pool.Name)
		}
		seenPool[pool.Name] = true
		if roles.Kind != yaml.SequenceNode || len(roles.Content) == 0 {
			return nil, fmt.Errorf("line %d: %s.%s is a non-empty list of the pool's roles, of %s", roles.Line, pat, poolRolesKey, strings.Join(roleNames(), ", "))
		}
		seenRole := map[string]bool{}
		for k, rn := range roles.Content {
			rat := fmt.Sprintf("%s.%s[%d]", pat, poolRolesKey, k)
			if rn.Kind != yaml.ScalarNode || rn.ShortTag() != "!!str" {
				return nil, fmt.Errorf("line %d: %s is a role name, one of %s", rn.Line, rat, strings.Join(roleNames(), ", "))
			}
			r := rn.Value
			if !slices.Contains(roleNames(), r) {
				return nil, fmt.Errorf("line %d: %s: %q is not a control-loop role; the roles are %s", rn.Line, rat, r, strings.Join(roleNames(), ", "))
			}
			if !slices.Contains(pool.Roles, r) {
				return nil, fmt.Errorf("line %d: %s: pool %q has no role %q; its roles are [%s]", rn.Line, rat, pool.Name, r, strings.Join(pool.Roles, ", "))
			}
			if seenRole[r] {
				return nil, fmt.Errorf("line %d: %s: role %q of pool %q is listed twice", rn.Line, rat, r, pool.Name)
			}
			if idx := byRole[r]; len(idx) > 1 {
				at := make([]string, len(idx))
				for j, i := range idx {
					at[j] = fmt.Sprintf("pools[%d]", i)
				}
				return nil, fmt.Errorf("line %d: %s: role %q of pool %q is served by %d of the deployment's pools (%s), so a replica count for it does not say which grows; a loop controls a role one deployment pool serves",
					rn.Line, rat, r, pool.Name, len(idx), strings.Join(at, ", "))
			}
			seenRole[r] = true
			out = append(out, Control{Pool: pool.Name, Role: r})
		}
	}
	return out, nil
}

// poolKeys returns the name and roles nodes of one pool of the list, refusing any other key, a
// key given twice and a name that is not a non-empty string.
func poolKeys(pn *yaml.Node, at string) (name, roles *yaml.Node, err error) {
	if pn.Kind != yaml.MappingNode {
		return nil, nil, fmt.Errorf("line %d: %s is a mapping with the keys %s and %s", pn.Line, at, poolNameKey, poolRolesKey)
	}
	var unknown []string
	seen := map[string]bool{}
	for i := 0; i+1 < len(pn.Content); i += 2 {
		k, v := pn.Content[i], pn.Content[i+1]
		if seen[k.Value] {
			return nil, nil, fmt.Errorf("line %d: %s: the key %q is given twice", k.Line, at, k.Value)
		}
		seen[k.Value] = true
		switch k.Value {
		case poolNameKey:
			name = v
		case poolRolesKey:
			roles = v
		default:
			unknown = append(unknown, k.Value)
		}
	}
	if len(unknown) > 0 {
		sort.Strings(unknown)
		return nil, nil, fmt.Errorf("line %d: %s: unknown key(s) %q; a pool has the keys %s and %s only", pn.Line, at, unknown, poolNameKey, poolRolesKey)
	}
	if name == nil || name.Kind != yaml.ScalarNode || name.ShortTag() != "!!str" || name.Value == "" {
		return nil, nil, fmt.Errorf("line %d: %s.%s: a pool is named with a non-empty string, the deployment's name", pn.Line, at, poolNameKey)
	}
	if roles == nil {
		return nil, nil, fmt.Errorf("line %d: %s: a pool lists the roles the loop controls in it under %s", pn.Line, at, poolRolesKey)
	}
	return name, roles, nil
}

// describe lists pools with their roles, for messages.
func describe(pools []Pool) string {
	if len(pools) == 0 {
		return "none"
	}
	parts := make([]string, len(pools))
	for i, p := range pools {
		parts[i] = fmt.Sprintf("%q (roles %s)", p.Name, strings.Join(p.Roles, ", "))
	}
	return strings.Join(parts, ", ")
}

func listOrNone(names []string) string {
	if len(names) == 0 {
		return "none"
	}
	s := slices.Clone(names)
	sort.Strings(s)
	return "[" + strings.Join(s, ", ") + "]"
}
