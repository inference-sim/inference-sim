package pluginconfig_test

import (
	"bytes"
	"errors"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"gopkg.in/yaml.v3"

	"github.com/inference-sim/inference-sim/substrate/contracts/plugin"
	"github.com/inference-sim/inference-sim/substrate/contracts/plugin/pluginconfig"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/result"
)

// parse reads a deployment document from text.
func parse(t *testing.T, doc string) (pluginconfig.List, error) {
	t.Helper()
	var n yaml.Node
	if err := yaml.Unmarshal([]byte(doc), &n); err != nil {
		t.Fatalf("test document: %v", err)
	}
	return pluginconfig.Parse(&n)
}

const head = "kind: Deployment\nname: d\npools: []\n"

// No-op default (INV-PL1): a deployment with no plugins list, or an empty one, names no plugin.
func TestParse_NoListNamesNoPlugin(t *testing.T) {
	for name, doc := range map[string]string{
		"no block":          head,
		"null block":        head + "control_loops:\n",
		"block, no list":    head + "control_loops:\n  autoscaler:\n    interval_us: 1\n",
		"empty list":        head + "control_loops:\n  plugins: []\n",
		"null list":         head + "control_loops:\n  plugins:\n",
		"another block's":   head + "adapters:\n  plugins:\n    - name: x\n",
		"not a mapping":     "- 1\n",
		"block not a map":   head + "control_loops: 3\n",
		"quoted << key":     head + "control_loops:\n  \"<<\": {plugins: [{name: a}]}\n",
		"merge, no plugins": head + "x: &b {autoscaler: {interval_us: 1}}\ncontrol_loops:\n  <<: *b\n",
		"empty document":    "",
	} {
		l, err := parse(t, doc)
		if err != nil || len(l) != 0 {
			t.Errorf("%s: got %v, %v; want no entries and no error", name, l, err)
		}
	}
}

// R10: BLIS refuses an unknown entry key, naming it, and a position is never an entry's own
// key: it is where the entry sits.
func TestParse_RefusesUnknownEntryKeys(t *testing.T) {
	_, err := parse(t, head+"control_loops:\n  plugins:\n    - name: hpa\n      position: 0\n      setings: {}\n")
	if err == nil {
		t.Fatal("want a refusal")
	}
	for _, want := range []string{`["position" "setings"]`, "control_loops.plugins[0]", "line 6", "has the keys name, settings, pools only"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("refusal %q does not say %q", err, want)
		}
	}
}

func TestParse_RefusesAMalformedList(t *testing.T) {
	cl := head + "control_loops:\n  plugins:\n"
	for name, c := range map[string]struct{ doc, want string }{
		"list is a mapping":      {cl + "    name: hpa\n", "control_loops.plugins is a list"},
		"entry is a scalar":      {cl + "    - hpa\n", "control_loops.plugins[0] is a mapping"},
		"no name":                {cl + "    - settings: {}\n", "control_loops.plugins[0].name"},
		"name not a string":      {cl + "    - name: 5\n", "control_loops.plugins[0].name"},
		"empty name":             {cl + "    - name: \"\"\n", "control_loops.plugins[0].name"},
		"name a list":            {cl + "    - name: [a]\n", "control_loops.plugins[0].name"},
		"settings a scalar":      {cl + "    - name: a\n    - name: b\n      settings: 3\n", "control_loops.plugins[1].settings is a mapping"},
		"settings a list":        {cl + "    - name: a\n      settings: [1]\n", "control_loops.plugins[0].settings is a mapping"},
		"key twice":              {cl + "    - name: a\n      name: b\n", `"name" is given twice`},
		"alias in settings":      {head + "x: &v {a: 1}\ncontrol_loops:\n  plugins:\n    - name: a\n      settings: *v\n", "alias *v"},
		"alias for the list":     {head + "x: &v []\ncontrol_loops:\n  plugins: *v\n", "alias *v"},
		"alias deep in settings": {cl + "    - name: a\n      settings:\n        b: &q 1\n        c: *q\n", "alias *q"},
		"key twice in settings":  {cl + "    - name: a\n      settings:\n        w: {s: 1, s: 2}\n", `settings: the key "s" is given twice`},
		"merged block":           {head + "x: &b {plugins: [{name: a}]}\ncontrol_loops:\n  <<: *b\n", "a merge key brings control_loops.plugins"},
		"merged deployment":      {"x: &c {control_loops: {plugins: [{name: a}]}}\n<<: *c\n" + head, "a merge key brings control_loops into"},
		"merged, nested":         {head + "x: &a {plugins: [{name: a}]}\ny: &b {<<: *a}\ncontrol_loops:\n  <<: *b\n", "a merge key brings control_loops.plugins"},
		"merged, in a sequence":  {head + "x: &b {plugins: []}\ny: &z {}\ncontrol_loops:\n  <<: [*z, *b]\n", "a merge key brings control_loops.plugins"},
	} {
		_, err := parse(t, c.doc)
		if err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: got %v, want a refusal saying %q", name, err, c.want)
		}
	}
}

// The settings reach the plugin as written: a block in the two-space layout byte for byte,
// every scalar with its text (1.50, 0x1E, a 20-digit integer, a quoted string), keys in their
// order, and comments.
func TestParse_SettingsAreHandedOverAsWritten(t *testing.T) {
	settings := "zeta: 1.50\nalpha:\n  seconds: 0x1E\n  big: 18446744073709551617\nmode: \"fast\" # quoted\nlist:\n  - b\n  - a\n"
	var indented strings.Builder
	for _, line := range strings.SplitAfter(settings, "\n") {
		if line != "" {
			indented.WriteString("        " + line)
		}
	}
	doc := head + "control_loops:\n  plugins:\n    - name: hpa\n      settings:\n" + indented.String() +
		"    - name: flow\n      settings: {b: 2, a: 1.0}\n    - name: bare\n"
	l, err := parse(t, doc)
	if err != nil {
		t.Fatal(err)
	}
	if len(l) != 3 {
		t.Fatalf("got %d entries, want 3", len(l))
	}
	if got := string(l[0].Settings); got != settings {
		t.Errorf("block settings:\n got %q\nwant %q", got, settings)
	}
	if got, want := string(l[1].Settings), "{b: 2, a: 1.0}\n"; got != want {
		t.Errorf("flow settings: got %q, want %q", got, want)
	}
	if l[2].Settings != nil {
		t.Errorf("an entry without settings has settings %q", l[2].Settings)
	}
}

// Positions are list indices, so two entries never share an instance ID, even when they name
// the same plugin; the ID and the field path are fixed by the deployment.
func TestParse_PositionsAreListIndices(t *testing.T) {
	l, err := parse(t, head+"control_loops:\n  plugins:\n    - name: hpa\n    - name: hpa\n    - name: keda\n")
	if err != nil {
		t.Fatal(err)
	}
	var ids, ats []string
	for _, e := range l {
		ids, ats = append(ids, e.ID().String()), append(ats, e.At())
	}
	if want := []string{"control_loops/hpa#0", "control_loops/hpa#1", "control_loops/keda#2"}; !slices.Equal(ids, want) {
		t.Errorf("IDs %v, want %v", ids, want)
	}
	if want := []string{"control_loops.plugins[0]", "control_loops.plugins[1]", "control_loops.plugins[2]"}; !slices.Equal(ats, want) {
		t.Errorf("paths %v, want %v", ats, want)
	}
	if got := len(l.Of("control_loops")); got != 3 {
		t.Errorf("Of(control_loops) has %d entries, want 3", got)
	}
	if got := l.Of("kv_stores"); got != nil {
		t.Errorf("Of(kv_stores) = %v, want none", got)
	}
}

func TestParseBundle_ReadsTheSecondDocument(t *testing.T) {
	bundle := "kind: Scenario\ncontrol_loops:\n  plugins:\n    - name: ignored\n---\n" + head +
		"control_loops:\n  plugins:\n    - name: hpa\n"
	l, err := pluginconfig.ParseBundle("s.yaml", []byte(bundle))
	if err != nil {
		t.Fatal(err)
	}
	if len(l) != 1 || l[0].Name != "hpa" || l[0].Line != 11 {
		t.Errorf("got %+v, want the deployment's one entry, hpa at its file line, 11", l)
	}
	if l, err := pluginconfig.ParseBundle("s.yaml", []byte("kind: Scenario\n")); err != nil || l != nil {
		t.Errorf("a bundle with no deployment: got %v, %v; want nothing", l, err)
	}
	if _, err := pluginconfig.ParseBundle("s.yaml", []byte("a: [\n")); err == nil || !strings.Contains(err.Error(), "s.yaml") || !errors.Is(err, pluginconfig.ErrNotYAML) {
		t.Errorf("a file that is not YAML: got %v, want an error naming the file and wrapping ErrNotYAML", err)
	}
	_, err = pluginconfig.ParseBundle("s.yaml", []byte("a: 1\n---\n"+head+"control_loops:\n  plugins: 3\n"))
	if err == nil || !strings.Contains(err.Error(), "the deployment in s.yaml") || errors.Is(err, pluginconfig.ErrNotYAML) {
		t.Errorf("a malformed list: got %v, want a refusal naming the file", err)
	}
}

// Every seam's block is declared once, sorted, and the declarations cannot be changed from
// outside (R8). No seam states replay parity yet.
func TestBlocks(t *testing.T) {
	b := pluginconfig.Blocks()
	if len(b) == 0 || b[0].Seam != "control_loops" {
		t.Fatalf("Blocks() = %v, want the control loops' block", b)
	}
	if !slices.IsSortedFunc(b, func(x, y pluginconfig.Block) int { return strings.Compare(x.Seam, y.Seam) }) {
		t.Errorf("Blocks() = %v is not sorted by seam", b)
	}
	b[0].ReplayParity = true
	if got, _ := pluginconfig.BlockOf("control_loops"); got.ReplayParity {
		t.Error("changing the slice Blocks returned changed the declaration")
	}
	if _, ok := pluginconfig.BlockOf("kv_stores"); ok {
		t.Error("BlockOf(kv_stores): no such block is declared yet")
	}
}

// The plugin's source kinds are the Result's (SIM-20), so a setting's source reads as every
// other resolved input's.
func TestSourceKindsAreTheResults(t *testing.T) {
	for p, r := range map[plugin.SourceKind]result.SourceKind{
		plugin.SourceDocument:        result.SourceDocument,
		plugin.SourceSchemaDefault:   result.SourceSchemaDefault,
		plugin.SourceUpstreamDefault: result.SourceUpstreamDefault,
	} {
		if string(p) != string(r) {
			t.Errorf("plugin source %q is not the Result's %q", p, r)
		}
	}
}

// No-op default: every deployment the repository holds names no plugin and parses without a
// refusal, so the configuration rule changes nothing for them.
func TestEveryDeploymentInTheRepositoryNamesNoPlugin(t *testing.T) {
	root := filepath.Join("..", "..", "..", "..")
	n := 0
	err := filepath.WalkDir(root, func(path string, d os.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			if name := d.Name(); path != root && (strings.HasPrefix(name, ".") || name == "node_modules") {
				return filepath.SkipDir
			}
			return nil
		}
		if ext := filepath.Ext(path); ext != ".yaml" && ext != ".yml" {
			return nil
		}
		data, err := os.ReadFile(path)
		if err != nil || !bytes.Contains(data, []byte("kind: Deployment")) {
			return err
		}
		dec := yaml.NewDecoder(bytes.NewReader(data))
		for {
			var doc yaml.Node
			if err := dec.Decode(&doc); err != nil {
				if !errors.Is(err, io.EOF) {
					t.Logf("%s: not YAML the test reads (%v); skipped", path, err)
				}
				return nil
			}
			if !isDeployment(&doc) {
				continue
			}
			n++
			if l, err := pluginconfig.Parse(&doc); err != nil || len(l) != 0 {
				t.Errorf("%s: got %v, %v; want no plugin", path, l, err)
			}
		}
	})
	if err != nil {
		t.Fatal(err)
	}
	if n < 100 {
		t.Fatalf("read %d deployments; the repository holds well over a hundred (X22)", n)
	}
}

func isDeployment(doc *yaml.Node) bool {
	m := doc
	if m.Kind == yaml.DocumentNode && len(m.Content) == 1 {
		m = m.Content[0]
	}
	if m.Kind != yaml.MappingNode {
		return false
	}
	for i := 0; i+1 < len(m.Content); i += 2 {
		if m.Content[i].Value == "kind" && m.Content[i+1].Value == "Deployment" {
			return true
		}
	}
	return false
}

// A seam may declare keys of its own beside name and settings: each stated one reaches the seam
// as its node, and a key no one declares is still refused, the message listing the declared
// ones. name and settings are never a seam's own.
func TestParse_ASeamsOwnEntryKeys(t *testing.T) {
	defer pluginconfig.SetBlocks([]pluginconfig.Block{{Seam: "control_loops"}, {Seam: "test_seam", EntryKeys: []string{"pools", "roles"}}})()
	l, err := parse(t, head+"test_seam:\n  plugins:\n    - name: a\n      pools: [p0, p1]\n      roles: {decode: true}\n    - name: b\n")
	if err != nil {
		t.Fatal(err)
	}
	if len(l) != 2 || len(l[0].Keys) != 2 || l[1].Keys != nil {
		t.Fatalf("got %+v, want the first entry's pools and roles, the second's none", l)
	}
	var pools []string
	if err := l[0].Keys["pools"].Decode(&pools); err != nil || !slices.Equal(pools, []string{"p0", "p1"}) {
		t.Errorf("pools node decodes to %v, %v", pools, err)
	}
	if l[0].Keys["roles"].Kind != yaml.MappingNode {
		t.Errorf("roles is handed over as its node, got kind %v", l[0].Keys["roles"].Kind)
	}
	_, err = parse(t, head+"test_seam:\n  plugins:\n    - name: a\n      pool: p0\n")
	if err == nil || !strings.Contains(err.Error(), `["pool"]`) || !strings.Contains(err.Error(), "name, settings, pools, roles") {
		t.Errorf("an undeclared key: got %v, want a refusal listing the declared keys", err)
	}
	_, err = parse(t, head+"control_loops:\n  plugins:\n    - name: a\n      pools: [p0]\n")
	if err == nil || !strings.Contains(err.Error(), `["pools"]`) {
		t.Errorf("another seam's key: got %v, want it refused in control_loops", err)
	}
}

// The declared blocks: no seam declares name or settings as its own key, and the declarations
// are copied out whole.
func TestBlocks_EntryKeys(t *testing.T) {
	for _, b := range pluginconfig.Blocks() {
		for _, k := range b.EntryKeys {
			if k == "name" || k == "settings" || k == "" {
				t.Errorf("seam %q declares the entry key %q", b.Seam, k)
			}
		}
		if !slices.IsSorted(b.EntryKeys) {
			t.Errorf("seam %q: entry keys %v are not sorted", b.Seam, b.EntryKeys)
		}
	}
	defer pluginconfig.SetBlocks([]pluginconfig.Block{{Seam: "test_seam", EntryKeys: []string{"pools"}}})()
	b := pluginconfig.Blocks()
	b[0].EntryKeys[0] = "x"
	if got, _ := pluginconfig.BlockOf("test_seam"); got.EntryKeys[0] != "pools" {
		t.Error("changing the keys Blocks returned changed the declaration")
	}
}
