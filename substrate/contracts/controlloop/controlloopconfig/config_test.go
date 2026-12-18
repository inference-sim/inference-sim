package controlloopconfig_test

import (
	"reflect"
	"slices"
	"strings"
	"testing"

	"gopkg.in/yaml.v3"

	"github.com/inference-sim/inference-sim/substrate/contracts/controlloop"
	"github.com/inference-sim/inference-sim/substrate/contracts/controlloop/controlloopconfig"
	"github.com/inference-sim/inference-sim/substrate/contracts/plugin/pluginconfig"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
)

// The deployments the tests read: a colocated one and a prefill/decode one.
var (
	colocated = &deployment.Deployment{Kind: "Deployment", Name: "llama", Pools: []deployment.Pool{{Role: deployment.RoleColocated}}}
	pd        = &deployment.Deployment{Kind: "Deployment", Name: "llama-pd", Pools: []deployment.Pool{{Role: deployment.RolePrefill}, {Role: deployment.RoleDecode}}}
)

var carried = []string{"hpa", "keda"}

// parse reads the control loops of a control_loops.plugins list given as its entries' text.
func parse(t *testing.T, d *deployment.Deployment, entries string) ([]controlloopconfig.Loop, error) {
	t.Helper()
	var n yaml.Node
	if err := yaml.Unmarshal([]byte("kind: Deployment\ncontrol_loops:\n  plugins:\n"+entries), &n); err != nil {
		t.Fatalf("test document: %v", err)
	}
	l, err := pluginconfig.Parse(&n)
	if err != nil {
		t.Fatalf("pluginconfig.Parse: %v", err)
	}
	return controlloopconfig.Parse(l, d, carried)
}

// The names this package uses are the contract's: the seam's, and its role names.
func TestNamesAreTheContracts(t *testing.T) {
	if controlloopconfig.Seam != controlloop.SeamName {
		t.Errorf("Seam = %q, the contract's seam is %q", controlloopconfig.Seam, controlloop.SeamName)
	}
	for r, want := range map[deployment.Role]controlloop.Role{
		deployment.RoleColocated: controlloop.RolePrefillDecode, deployment.RolePrefill: controlloop.RolePrefill, deployment.RoleDecode: controlloop.RoleDecode,
	} {
		if got := controlloopconfig.Pools(&deployment.Deployment{Name: "p", Pools: []deployment.Pool{{Role: r}}})[0].Roles; !slices.Equal(got, []string{string(want)}) {
			t.Errorf("a %s pool has roles %v, want the contract's %q", r, got, want)
		}
	}
	b, ok := pluginconfig.BlockOf(controlloopconfig.Seam)
	if !ok || !slices.Equal(b.EntryKeys, []string{controlloopconfig.PoolsKey}) {
		t.Errorf("the control loops' block declares entry keys %v (block %v), want [%s]", b.EntryKeys, ok, controlloopconfig.PoolsKey)
	}
}

// A deployment has one pool, named by its name, with its pools' roles by name, each once.
func TestPools(t *testing.T) {
	for name, c := range map[string]struct {
		d    *deployment.Deployment
		want []controlloopconfig.Pool
	}{
		"colocated":        {colocated, []controlloopconfig.Pool{{Name: "llama", Roles: []string{"prefill-decode"}}}},
		"prefill/decode":   {pd, []controlloopconfig.Pool{{Name: "llama-pd", Roles: []string{"decode", "prefill"}}}},
		"two decode pools": {&deployment.Deployment{Name: "x", Pools: []deployment.Pool{{Role: deployment.RoleDecode}, {Role: deployment.RolePrefill}, {Role: deployment.RoleDecode}}}, []controlloopconfig.Pool{{Name: "x", Roles: []string{"decode", "prefill"}}}},
		"no pools":         {&deployment.Deployment{Name: "x"}, nil},
		"no deployment":    {nil, nil},
	} {
		if got := controlloopconfig.Pools(c.d); !reflect.DeepEqual(got, c.want) {
			t.Errorf("%s: Pools = %+v, want %+v", name, got, c.want)
		}
	}
}

// No-op default: no list, an empty one, or another block's entries, name no loop.
func TestParse_NoListNamesNoLoop(t *testing.T) {
	for name, l := range map[string]pluginconfig.List{
		"no list":         nil,
		"another block's": {{Seam: "other_seam", Name: "x"}},
	} {
		got, err := controlloopconfig.Parse(l, colocated, carried)
		if err != nil || got != nil {
			t.Errorf("%s: got %v, %v; want no loop and no error", name, got, err)
		}
	}
	for name, entries := range map[string]string{"null list": "", "empty list": "    []\n"} {
		if got, err := parse(t, colocated, entries); err != nil || got != nil {
			t.Errorf("%s: got %v, %v; want no loop and no error", name, got, err)
		}
	}
}

// A valid list: each loop with the pool roles it controls, in the order written; one loop may
// control several roles, and two loops different roles of one pool.
func TestParse_Controls(t *testing.T) {
	got, err := parse(t, pd, ""+
		"    - name: hpa\n      pools:\n        - name: llama-pd\n          roles: [prefill]\n      settings: {target: 0.8}\n"+
		"    - name: hpa\n      pools: [{name: llama-pd, roles: [decode]}]\n")
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 2 {
		t.Fatalf("got %d loops, want 2", len(got))
	}
	for i, want := range [][]controlloopconfig.Control{{{Pool: "llama-pd", Role: "prefill"}}, {{Pool: "llama-pd", Role: "decode"}}} {
		if !reflect.DeepEqual(got[i].Controls, want) {
			t.Errorf("loop %d controls %+v, want %+v", i, got[i].Controls, want)
		}
		if got[i].Entry.Position != i || got[i].Entry.Name != "hpa" {
			t.Errorf("loop %d is entry %+v", i, got[i].Entry)
		}
	}
	if string(got[0].Entry.Settings) != "{target: 0.8}\n" {
		t.Errorf("settings %q reach the loop as written", got[0].Entry.Settings)
	}
	both, err := parse(t, pd, "    - name: keda\n      pools: [{name: llama-pd, roles: [decode, prefill]}]\n")
	if err != nil || !reflect.DeepEqual(both[0].Controls, []controlloopconfig.Control{{"llama-pd", "decode"}, {"llama-pd", "prefill"}}) {
		t.Errorf("one loop on both roles: got %+v, %v", both, err)
	}
	co, err := parse(t, colocated, "    - name: hpa\n      pools: [{name: llama, roles: [prefill-decode]}]\n")
	if err != nil || !reflect.DeepEqual(co[0].Controls, []controlloopconfig.Control{{"llama", "prefill-decode"}}) {
		t.Errorf("a colocated pool: got %+v, %v", co, err)
	}
}

// Each refusal names the entry's place and line and what is wrong; each case fails without its
// rule (R10 for the strict keys).
func TestParse_Refusals(t *testing.T) {
	const e = "    - name: hpa\n"
	for name, c := range map[string]struct {
		d       *deployment.Deployment
		entries string
		want    []string
	}{
		"loop not carried": {colocated, "    - name: vpa\n      pools: [{name: llama, roles: [prefill-decode]}]\n",
			[]string{"line 4", "control_loops.plugins[0]", `no control loop "vpa"`, "[hpa, keda]"}},
		"no pools":          {colocated, e, []string{"control_loops.plugins[0]", "names the pools it controls", `"llama" (roles prefill-decode)`}},
		"pools null":        {colocated, e + "      pools:\n", []string{"control_loops.plugins[0].pools is a non-empty list"}},
		"pools empty":       {colocated, e + "      pools: []\n", []string{"control_loops.plugins[0].pools is a non-empty list"}},
		"pools a mapping":   {colocated, e + "      pools: {name: llama}\n", []string{"control_loops.plugins[0].pools is a non-empty list"}},
		"pool a scalar":     {colocated, e + "      pools: [llama]\n", []string{"control_loops.plugins[0].pools[0] is a mapping"}},
		"pool unknown key":  {colocated, e + "      pools: [{name: llama, roles: [prefill-decode], role: x, min: 1}]\n", []string{"pools[0]", `unknown key(s) ["min" "role"]`, "name and roles only"}},
		"pool key twice":    {colocated, e + "      pools: [{name: llama, name: llama, roles: [prefill-decode]}]\n", []string{"pools[0]", `"name" is given twice`}},
		"pool no name":      {colocated, e + "      pools: [{roles: [prefill-decode]}]\n", []string{"pools[0].name", "non-empty string"}},
		"pool name empty":   {colocated, e + "      pools: [{name: \"\", roles: [prefill-decode]}]\n", []string{"pools[0].name", "non-empty string"}},
		"pool name number":  {colocated, e + "      pools: [{name: 7, roles: [prefill-decode]}]\n", []string{"pools[0].name", "non-empty string"}},
		"pool no roles":     {colocated, e + "      pools: [{name: llama}]\n", []string{"pools[0]", "under roles"}},
		"roles empty":       {colocated, e + "      pools: [{name: llama, roles: []}]\n", []string{"pools[0].roles is a non-empty list"}},
		"roles a scalar":    {colocated, e + "      pools: [{name: llama, roles: prefill-decode}]\n", []string{"pools[0].roles is a non-empty list"}},
		"roles a mapping":   {colocated, e + "      pools: [{name: llama, roles: {prefill-decode: x}}]\n", []string{"pools[0].roles is a non-empty list"}},
		"role not a string": {colocated, e + "      pools: [{name: llama, roles: [[prefill-decode]]}]\n", []string{"pools[0].roles[0] is a role name"}},
		"unknown pool": {colocated, e + "      pools: [{name: mistral, roles: [prefill-decode]}]\n",
			[]string{"line 5", "pools[0].name", `no pool "mistral"`, `"llama" (roles prefill-decode)`}},
		"no pools in the deployment": {&deployment.Deployment{Name: "llama"}, e + "      pools: [{name: llama, roles: [prefill-decode]}]\n", []string{`no pool "llama"`, "its pools are none"}},
		"pool twice": {colocated, e + "      pools: [{name: llama, roles: [prefill-decode]}, {name: llama, roles: [prefill-decode]}]\n",
			[]string{"pools[1].name", `pool "llama" is listed twice`}},
		"unknown role": {colocated, e + "      pools: [{name: llama, roles: [colocated]}]\n",
			[]string{"pools[0].roles[0]", `"colocated" is not a control-loop role`, "prefill-decode, prefill, decode"}},
		"role the pool lacks": {pd, e + "      pools: [{name: llama-pd, roles: [prefill-decode]}]\n",
			[]string{"pools[0].roles[0]", `pool "llama-pd" has no role "prefill-decode"`, "[decode, prefill]"}},
		"P/D role on a colocated pool": {colocated, e + "      pools: [{name: llama, roles: [decode]}]\n", []string{`pool "llama" has no role "decode"`}},
		"role two deployment pools serve": {&deployment.Deployment{Name: "x", Pools: []deployment.Pool{{Role: deployment.RolePrefill}, {Role: deployment.RoleDecode}, {Role: deployment.RoleDecode}}},
			e + "      pools: [{name: x, roles: [prefill, decode]}]\n", []string{"pools[0].roles[1]", `role "decode" of pool "x" is served by 2 of the deployment's pools (pools[1], pools[2])`}},
		"role a number": {colocated, e + "      pools: [{name: llama, roles: [7]}]\n", []string{"pools[0].roles[0] is a role name"}},
		"role twice":    {pd, e + "      pools: [{name: llama-pd, roles: [decode, decode]}]\n", []string{"pools[0].roles[1]", `role "decode" of pool "llama-pd" is listed twice`}},
		"two loops, one role": {pd, "    - name: hpa\n      pools: [{name: llama-pd, roles: [prefill, decode]}]\n    - name: keda\n      pools: [{name: llama-pd, roles: [decode]}]\n",
			[]string{"line 6", "control_loops.plugins[1]", `loop "keda"`, `control_loops.plugins[0] (loop "hpa", line 4)`, `pool "llama-pd" role "decode"`}},
		"one loop named twice, one role": {colocated, "    - name: hpa\n      pools: [{name: llama, roles: [prefill-decode]}]\n    - name: hpa\n      pools: [{name: llama, roles: [prefill-decode]}]\n",
			[]string{"control_loops.plugins[1]", "control_loops.plugins[0]", "both control"}},
	} {
		got, err := parse(t, c.d, c.entries)
		if err == nil {
			t.Errorf("%s: accepted, got %+v", name, got)
			continue
		}
		for _, w := range c.want {
			if !strings.Contains(err.Error(), w) {
				t.Errorf("%s: refusal %q does not say %q", name, err, w)
			}
		}
	}
}

// Stock blis carries no loop: every loop is refused, saying the binary carries none.
func TestParse_ABinaryWithNoLoop(t *testing.T) {
	var n yaml.Node
	if err := yaml.Unmarshal([]byte("control_loops:\n  plugins:\n    - name: hpa\n      pools: [{name: llama, roles: [prefill-decode]}]\n"), &n); err != nil {
		t.Fatal(err)
	}
	l, err := pluginconfig.Parse(&n)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := controlloopconfig.Parse(l, colocated, nil); err == nil || !strings.Contains(err.Error(), "the loops it carries are none") {
		t.Errorf("got %v, want a refusal saying the binary carries no loop", err)
	}
}
