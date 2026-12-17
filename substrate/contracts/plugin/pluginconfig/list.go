package pluginconfig

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"sort"
	"strings"

	"gopkg.in/yaml.v3"

	"github.com/inference-sim/inference-sim/substrate/contracts/plugin"
)

// Key is the key of a seam block's plugins list. A seam block keeps it for the list, so no
// setting of the block itself may take the name.
const Key = "plugins"

// Entry keys: an entry names its plugin and carries its settings, and states nothing else. Its
// position is where it sits in the list, never a key of its own.
const (
	nameKey     = "name"
	settingsKey = "settings"
)

// Block is a seam's block of the Deployment, as the seam declares it.
type Block struct {
	// Seam is the seam's name (plugin.Seam.Name), which is also the block's key in the
	// Deployment, so an instance ID such as control_loops/hpa#0 names the block its entry is in.
	Seam string
	// ReplayParity states that blis replay hosts the seam's plugins as blis run does, so the
	// replay of a run that names them reproduces it (INV-13). A seam states it only with a
	// run/replay parity test of its own; until then replay refuses a deployment that names any
	// of its plugins, naming the seam and the plugin.
	ReplayParity bool
	// EntryKeys are the keys an entry of the seam's list may state beside name and settings,
	// sorted: what the seam itself reads from an entry, such as the pools and roles a control
	// loop controls (#2826 H5). Parse hands each stated one to the seam as its YAML node
	// (Entry.Keys), for the seam to decode strictly, and still refuses every key no one declares.
	// A key here is never name or settings.
	EntryKeys []string
}

// blocks are the seams' blocks, sorted by seam. The control loops' block (#2826) is the
// Deployment's control_loops, whose entries also name the pools and roles each loop controls
// (pools, read by substrate/contracts/controlloop/controlloopconfig, #2826 H5); a seam adds its
// block here when it adds its contract.
var blocks = []Block{
	{Seam: "control_loops", EntryKeys: []string{"pools"}},
}

// Blocks returns the seams' blocks, sorted by seam; the slice is the caller's.
func Blocks() []Block {
	out := make([]Block, len(blocks))
	for i, b := range blocks {
		out[i] = b.clone()
	}
	return out
}

func (b Block) clone() Block {
	b.EntryKeys = append([]string(nil), b.EntryKeys...)
	return b
}

// takes reports whether the block's entries may state key beside name and settings.
func (b Block) takes(key string) bool {
	for _, k := range b.EntryKeys {
		if k == key {
			return true
		}
	}
	return false
}

// entryKeys are the keys an entry of the block may state, in the order messages list them.
func (b Block) entryKeys() string {
	return strings.Join(append([]string{nameKey, settingsKey}, b.EntryKeys...), ", ")
}

// BlockOf returns the block of seam, and whether the seam has one.
func BlockOf(seam string) (Block, bool) {
	for _, b := range blocks {
		if b.Seam == seam {
			return b.clone(), true
		}
	}
	return Block{}, false
}

// Entry is one entry of a seam block's plugins list.
type Entry struct {
	// Seam is the block the entry is in.
	Seam string
	// Position is the entry's zero-based index in the block's list: its instance's position.
	Position int
	// Name is the plugin's registered name in the seam.
	Name string
	// Settings are the entry's settings node as the deployment wrote it, encoded as YAML: every
	// key in its order, every scalar with its text, tag and style, and its comments; nil when the
	// entry has no settings. A settings block written in YAML's two-space block layout is
	// handed over byte for byte. The plugin decodes it, strictly, itself.
	Settings []byte
	// Keys are the entry's other keys, those its seam declares (Block.EntryKeys), each as the
	// YAML node the deployment wrote; nil when it states none. The seam decodes them strictly.
	Keys map[string]*yaml.Node
	// Line is the entry's line in the document, for messages.
	Line int
}

// ID is the ID of the entry's instance.
func (e Entry) ID() plugin.InstanceID {
	return plugin.InstanceID{Seam: e.Seam, Name: e.Name, Position: e.Position}
}

// At is the entry's field path in the Deployment, such as "control_loops.plugins[0]".
func (e Entry) At() string { return fmt.Sprintf("%s.%s[%d]", e.Seam, Key, e.Position) }

// List is every plugins entry a deployment states: the blocks in seam order, each block's
// entries in list order.
type List []Entry

// Of returns the entries of seam's block, in list order.
func (l List) Of(seam string) []Entry {
	var out []Entry
	for _, e := range l {
		if e.Seam == seam {
			out = append(out, e)
		}
	}
	return out
}

// Parse reads the plugins list of every seam block of a deployment document (a document node
// or its top-level mapping). A block that is absent, null or not a mapping, and a block with
// no plugins key, give no entries: the deployment's own decoding refuses a block of the wrong
// shape. A null or empty list gives none either. It refuses, naming the entry's place and
// line: a list that is not a sequence, an entry that is not a mapping, an entry key other than
// name and settings, a key given twice, a name that is missing or not a non-empty string,
// settings that are not a mapping or that give a key twice, an alias anywhere in the list, and
// a merge key (<<) that would bring a seam's block, or a block's plugins list, from elsewhere:
// the list is read where it is written, so none is decoded that Parse did not read.
func Parse(deployment *yaml.Node) (List, error) {
	n := deployment
	if n != nil && n.Kind == yaml.DocumentNode && len(n.Content) == 1 {
		n = n.Content[0]
	}
	if n == nil || n.Kind != yaml.MappingNode {
		return nil, nil
	}
	var out List
	for _, b := range blocks {
		if m := mergedKey(n, b.Seam); m != nil {
			return nil, fmt.Errorf("line %d: a merge key brings %s into the deployment; write the block out, since its %s list is read where it is written", m.Line, b.Seam, Key)
		}
		bn := valueOf(n, b.Seam)
		bn = resolve(bn) // a block written as an alias is read where it is anchored
		if bn == nil || bn.Kind != yaml.MappingNode {
			continue
		}
		if m := mergedKey(bn, Key); m != nil {
			return nil, fmt.Errorf("line %d: a merge key brings %s.%s into the deployment; write the list out where it is read", m.Line, b.Seam, Key)
		}
		ln := valueOf(bn, Key)
		if ln == nil {
			continue
		}
		entries, err := parseList(b, ln)
		if err != nil {
			return nil, err
		}
		out = append(out, entries...)
	}
	return out, nil
}

// ErrNotYAML marks a ParseBundle error for a file that is not YAML at all, as against a plugins
// list Parse refuses: a caller that also loads the bundle (contracts.LoadBundle) leaves that
// error to the loader, which names the document and the file.
var ErrNotYAML = errors.New("not YAML")

// ParseBundle reads the plugins lists of the deployment in a scenario bundle: the second of
// its two YAML documents (contracts.LoadBundle). name is the file, for messages. A bundle
// without a second document gives no entries; contracts.LoadBundle refuses it. A file that does
// not decode as YAML is an error that wraps ErrNotYAML.
func ParseBundle(name string, data []byte) (List, error) {
	dec := yaml.NewDecoder(bytes.NewReader(data))
	for i := 0; i < 2; i++ {
		var doc yaml.Node
		if err := dec.Decode(&doc); err != nil {
			if errors.Is(err, io.EOF) {
				return nil, nil
			}
			return nil, fmt.Errorf("%s: %w: %w", name, ErrNotYAML, err)
		}
		if i == 1 {
			l, err := Parse(&doc)
			if err != nil {
				return nil, fmt.Errorf("the deployment in %s: %w", name, err)
			}
			return l, nil
		}
	}
	return nil, nil
}

func parseList(b Block, ln *yaml.Node) ([]Entry, error) {
	at := b.Seam + "." + Key
	if alias := findAlias(ln); alias != nil {
		return nil, fmt.Errorf("line %d: %s: the alias *%s is refused in a plugins list; write the value out, since settings reach the plugin as written", alias.Line, at, alias.Value)
	}
	if ln.Kind == yaml.ScalarNode && ln.ShortTag() == "!!null" {
		return nil, nil
	}
	if ln.Kind != yaml.SequenceNode {
		return nil, fmt.Errorf("line %d: %s is a list of entries, each with a name and its settings", ln.Line, at)
	}
	out := make([]Entry, 0, len(ln.Content))
	for i, en := range ln.Content {
		e, err := parseEntry(b, i, en)
		if err != nil {
			return nil, err
		}
		out = append(out, e)
	}
	return out, nil
}

func parseEntry(b Block, pos int, en *yaml.Node) (Entry, error) {
	e := Entry{Seam: b.Seam, Position: pos, Line: en.Line}
	at := e.At()
	if en.Kind != yaml.MappingNode {
		return Entry{}, fmt.Errorf("line %d: %s is a mapping with the keys %s", en.Line, at, b.entryKeys())
	}
	var unknown []string
	seen := map[string]bool{}
	var name, settings *yaml.Node
	for i := 0; i+1 < len(en.Content); i += 2 {
		k, v := en.Content[i], en.Content[i+1]
		if seen[k.Value] {
			return Entry{}, fmt.Errorf("line %d: %s: the key %q is given twice", k.Line, at, k.Value)
		}
		seen[k.Value] = true
		switch k.Value {
		case nameKey:
			name = v
		case settingsKey:
			settings = v
		default:
			if b.takes(k.Value) {
				if e.Keys == nil {
					e.Keys = map[string]*yaml.Node{}
				}
				e.Keys[k.Value] = v
				continue
			}
			unknown = append(unknown, k.Value)
		}
	}
	if len(unknown) > 0 {
		sort.Strings(unknown)
		return Entry{}, fmt.Errorf("line %d: %s: unknown key(s) %q; an entry of %s has the keys %s only, and its position in the list is its instance's position",
			en.Line, at, unknown, b.Seam, b.entryKeys())
	}
	if name == nil || name.Kind != yaml.ScalarNode || name.ShortTag() != "!!str" || name.Value == "" {
		return Entry{}, fmt.Errorf("line %d: %s.%s: an entry names its plugin with a non-empty string, the name it is registered under in the seam", en.Line, at, nameKey)
	}
	e.Name = name.Value
	if settings == nil || (settings.Kind == yaml.ScalarNode && settings.ShortTag() == "!!null") {
		return e, nil
	}
	if settings.Kind != yaml.MappingNode {
		return Entry{}, fmt.Errorf("line %d: %s.%s is a mapping of the plugin's own settings", settings.Line, at, settingsKey)
	}
	if k := repeatedKey(settings); k != nil {
		return Entry{}, fmt.Errorf("line %d: %s.%s: the key %q is given twice", k.Line, at, settingsKey, k.Value)
	}
	enc, err := encode(settings)
	if err != nil {
		return Entry{}, fmt.Errorf("line %d: %s.%s: %w", settings.Line, at, settingsKey, err)
	}
	e.Settings = enc
	return e, nil
}

// encode writes n as YAML in the two-space block layout.
func encode(n *yaml.Node) ([]byte, error) {
	var buf bytes.Buffer
	enc := yaml.NewEncoder(&buf)
	enc.SetIndent(2)
	if err := enc.Encode(n); err != nil {
		return nil, err
	}
	if err := enc.Close(); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

// valueOf returns the value of key in mapping m, or nil.
func valueOf(m *yaml.Node, key string) *yaml.Node {
	for i := 0; i+1 < len(m.Content); i += 2 {
		if m.Content[i].Value == key {
			return m.Content[i+1]
		}
	}
	return nil
}

// mergedKey returns the merge key (<<) of mapping m whose merged mappings hold key, or nil.
func mergedKey(m *yaml.Node, key string) *yaml.Node {
	for i := 0; i+1 < len(m.Content); i += 2 {
		k := m.Content[i]
		if k.Kind != yaml.ScalarNode || k.Value != "<<" || (k.Tag != "" && k.Tag != "!!merge") {
			continue
		}
		v := m.Content[i+1]
		members := []*yaml.Node{v}
		if r := resolve(v); r != nil && r.Kind == yaml.SequenceNode {
			members = r.Content
		}
		for _, mem := range members {
			mm := resolve(mem)
			if mm != nil && mm.Kind == yaml.MappingNode && (valueOf(mm, key) != nil || mergedKey(mm, key) != nil) {
				return k
			}
		}
	}
	return nil
}

// resolve follows aliases.
func resolve(n *yaml.Node) *yaml.Node {
	for n != nil && n.Kind == yaml.AliasNode {
		n = n.Alias
	}
	return n
}

// repeatedKey returns the first key given twice in a mapping anywhere in n, or nil.
func repeatedKey(n *yaml.Node) *yaml.Node {
	if n.Kind == yaml.MappingNode {
		seen := map[string]bool{}
		for i := 0; i+1 < len(n.Content); i += 2 {
			k := n.Content[i]
			if seen[k.Value] {
				return k
			}
			seen[k.Value] = true
		}
	}
	for _, c := range n.Content {
		if k := repeatedKey(c); k != nil {
			return k
		}
	}
	return nil
}

// findAlias returns the first alias node in n, or nil.
func findAlias(n *yaml.Node) *yaml.Node {
	if n == nil {
		return nil
	}
	if n.Kind == yaml.AliasNode {
		return n
	}
	for _, c := range n.Content {
		if a := findAlias(c); a != nil {
			return a
		}
	}
	return nil
}

// joinPath joins setting keys with '.'.
func joinPath(keys []string) string { return strings.Join(keys, ".") }
