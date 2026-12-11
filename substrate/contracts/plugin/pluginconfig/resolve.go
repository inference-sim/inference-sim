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
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/result"
)

// Resolved is one plugin instance's settings as it resolved them, in the form the Result
// records (#2888 H2): its canonical settings and every setting as a resolved input with its
// source (SIM-20).
type Resolved struct {
	// ID is the instance.
	ID plugin.InstanceID
	// Canonical is the plugin's canonical settings, as it reported them; empty when it takes
	// none.
	Canonical []byte
	// Inputs are the instance's settings, one per setting, sorted by field. A field is the
	// setting's path in the scenario file, which holds the deployment, as every resolved input
	// of a deployment field is named (scenario.pools.<pool>.engine.<setting>): such as
	// "scenario.control_loops.plugins[0].settings.target", with a source naming the document
	// "scenario" and the field "control_loops.plugins[0].settings.target". Its value is the
	// canonical value as text (a scalar as written, a list or a mapping in YAML flow form).
	Inputs []result.ResolvedInput
}

// resolvedDocument is the document a resolved input of a deployment field names: the scenario
// file, which holds the deployment beside the scenario (SIM-20, as for an engine setting).
const resolvedDocument = "scenario"

// Instance is one plugin instance a run built from its deployment entry, with its resolved
// settings.
type Instance[I plugin.Finisher[R], R any] struct {
	*plugin.Instance[I, R]
	Resolved Resolved
}

// Build builds a fresh instance of each entry, in list order, through the seam's registry, and
// resolves each instance's settings (Resolve). entries are the seam's own (List.Of); streams
// gives each instance its random streams and host is the seam's host context for the run. It
// refuses, naming the entry: a seam with no block (Blocks), an entry of another seam, a name
// the seam has not registered (listing the ones it has, plugin.Seam.New), a factory that
// fails, and settings that break the rule Resolve holds. On a refusal no instance is
// returned; none has been called but to build it and report its settings.
func Build[I plugin.Finisher[R], R, D, C any](s *plugin.Seam[I, R, D, C], entries []Entry, streams func(plugin.InstanceID) plugin.Streams, host C) ([]Instance[I, R], error) {
	if _, ok := BlockOf(s.Name()); !ok {
		return nil, fmt.Errorf("plugin seam %q has no block in the deployment; a seam declares its block in pluginconfig's Blocks", s.Name())
	}
	out := make([]Instance[I, R], 0, len(entries))
	for _, e := range entries {
		if e.Seam != s.Name() {
			return nil, fmt.Errorf("deployment %s (line %d): the entry is in seam %q's block, not seam %q's", e.At(), e.Line, e.Seam, s.Name())
		}
		in, err := s.New(e.Name, e.Position, e.Settings, streams(e.ID()), host)
		if err != nil {
			return nil, fmt.Errorf("deployment %s (line %d): %w", e.At(), e.Line, err)
		}
		reported, err := in.Settings()
		if err != nil {
			return nil, fmt.Errorf("deployment %s (line %d): %w", e.At(), e.Line, err)
		}
		r, err := Resolve(e, reported)
		if err != nil {
			return nil, fmt.Errorf("deployment %s (line %d): plugin %s: %w", e.At(), e.Line, e.ID(), err)
		}
		out = append(out, Instance[I, R]{Instance: in, Resolved: r})
	}
	return out, nil
}

// Resolve holds the settings an instance reported for entry e to the configuration rule and
// returns them as the Result records them. It refuses canonical settings that are not one
// YAML mapping with plain-name keys (non-empty strings without '.'), no key given twice and no alias; a source of a kind
// other than document, schema_default and upstream_default; a source that names no setting of
// the canonical form, and two sources for one setting; a setting with no source; a setting
// sourced to the document that e's settings do not state, and one sourced to a default that
// they do; and a setting e's settings state that the canonical form leaves out.
func Resolve(e Entry, s plugin.Settings) (Resolved, error) {
	given, err := mapping(e.Settings)
	if err != nil {
		return Resolved{}, fmt.Errorf("the deployment's settings: %w", err)
	}
	canon, err := mapping(s.Canonical)
	if err != nil {
		return Resolved{}, fmt.Errorf("the canonical settings it reported: %w", err)
	}
	if err := checkKeys(canon, nil); err != nil {
		return Resolved{}, fmt.Errorf("the canonical settings it reported: %w", err)
	}
	if missing := statedNotKept(given, canon, nil); missing != "" {
		return Resolved{}, fmt.Errorf("the deployment states settings.%s, which its canonical settings leave out; a plugin refuses a setting it does not take (R10) and reports every one it does", missing)
	}
	// Each setting (a leaf of the canonical mapping) is covered by the one source at it or at
	// a mapping above it.
	leaves := map[*yaml.Node]string{}
	collectLeaves(canon, nil, leaves)
	covered := map[*yaml.Node]string{}
	prefix := resolvedDocument + "." + e.At() + ".settings."
	inputs := make([]result.ResolvedInput, 0, len(s.Sources))
	for _, src := range s.Sources {
		switch src.Kind {
		case plugin.SourceDocument, plugin.SourceSchemaDefault, plugin.SourceUpstreamDefault:
		default:
			return Resolved{}, fmt.Errorf("setting %q: source %q is not one of %s, %s, %s", src.Setting, src.Kind,
				plugin.SourceDocument, plugin.SourceSchemaDefault, plugin.SourceUpstreamDefault)
		}
		path := strings.Split(src.Setting, ".")
		node := lookup(canon, path)
		if src.Setting == "" || node == nil {
			return Resolved{}, fmt.Errorf("setting %q has a source but names no setting of its canonical settings", src.Setting)
		}
		stated := lookup(given, path) != nil
		switch {
		case src.Kind == plugin.SourceDocument && !stated:
			return Resolved{}, fmt.Errorf("setting %q is sourced to the deployment, which does not state it", src.Setting)
		case src.Kind != plugin.SourceDocument && stated:
			return Resolved{}, fmt.Errorf("setting %q is sourced to a default (%s), but the deployment states it", src.Setting, src.Kind)
		}
		nodes := map[*yaml.Node]string{node: src.Setting}
		if node.Kind == yaml.MappingNode && len(node.Content) > 0 {
			nodes = map[*yaml.Node]string{}
			collectLeaves(node, path, nodes)
		}
		for _, leaf := range sortedLeaves(nodes) {
			p := nodes[leaf]
			if other, dup := covered[leaf]; dup {
				return Resolved{}, fmt.Errorf("setting %q has two sources, %q and %q", p, other, src.Setting)
			}
			// A mapping sourced to the document is stated whole: a default under it has a
			// source of its own.
			if src.Kind == plugin.SourceDocument && lookup(given, strings.Split(p, ".")) == nil {
				return Resolved{}, fmt.Errorf("setting %q is sourced to the deployment, which does not state %q under it; name each setting under it with its own source", src.Setting, p)
			}
			covered[leaf] = src.Setting
		}
		value, err := text(node)
		if err != nil {
			return Resolved{}, fmt.Errorf("setting %q: %w", src.Setting, err)
		}
		field := e.At() + ".settings." + src.Setting
		inputs = append(inputs, result.ResolvedInput{
			Field:  prefix + src.Setting,
			Value:  value,
			Source: result.InputSource{Kind: result.SourceKind(src.Kind), Document: resolvedDocument, Field: field},
		})
	}
	var unsourced []string
	for leaf, p := range leaves {
		if _, ok := covered[leaf]; !ok {
			unsourced = append(unsourced, p)
		}
	}
	if len(unsourced) > 0 {
		sort.Strings(unsourced)
		return Resolved{}, fmt.Errorf("setting(s) %q have no source; every setting reports where its value came from (SIM-20)", unsourced)
	}
	sort.Slice(inputs, func(i, j int) bool { return inputs[i].Field < inputs[j].Field })
	return Resolved{ID: e.ID(), Canonical: bytes.Clone(s.Canonical), Inputs: inputs}, nil
}

// mapping parses data as one YAML document holding a mapping; empty or null data is an empty
// mapping. An alias anywhere is refused.
func mapping(data []byte) (*yaml.Node, error) {
	empty := &yaml.Node{Kind: yaml.MappingNode, Tag: "!!map"}
	if len(bytes.TrimSpace(data)) == 0 {
		return empty, nil
	}
	dec := yaml.NewDecoder(bytes.NewReader(data))
	var doc yaml.Node
	if err := dec.Decode(&doc); err != nil {
		return nil, err
	}
	if err := dec.Decode(&yaml.Node{}); !errors.Is(err, io.EOF) {
		return nil, errors.New("hold more than one YAML document")
	}
	n := &doc
	if n.Kind == yaml.DocumentNode && len(n.Content) == 1 {
		n = n.Content[0]
	}
	if n.Kind == yaml.ScalarNode && n.ShortTag() == "!!null" {
		return empty, nil
	}
	if n.Kind != yaml.MappingNode {
		return nil, errors.New("are not a YAML mapping")
	}
	if a := findAlias(n); a != nil {
		return nil, fmt.Errorf("line %d: the alias *%s is refused; settings are written out", a.Line, a.Value)
	}
	return n, nil
}

// checkKeys refuses, in a canonical mapping, a key that is not a non-empty string free of '.',
// which a setting's path could not name, and a key given twice.
func checkKeys(m *yaml.Node, path []string) error {
	seen := map[string]bool{}
	for i := 0; i+1 < len(m.Content); i += 2 {
		k, v := m.Content[i], m.Content[i+1]
		if k.Kind != yaml.ScalarNode || k.ShortTag() != "!!str" || k.Value == "" || strings.Contains(k.Value, ".") {
			return fmt.Errorf("line %d: the key %q under %q is not a plain name; a setting's path joins plain names with '.', so a key holds no '.' (a map keyed by such names is a list of entries instead)", k.Line, k.Value, joinPath(path))
		}
		if seen[k.Value] {
			return fmt.Errorf("line %d: the key %q is given twice", k.Line, joinPath(append(path, k.Value)))
		}
		seen[k.Value] = true
		if v.Kind == yaml.MappingNode {
			if err := checkKeys(v, append(path, k.Value)); err != nil {
				return err
			}
		}
	}
	return nil
}

// statedNotKept returns the path of the first key given states that canon does not have, or
// "". It descends where both hold a mapping.
func statedNotKept(given, canon *yaml.Node, path []string) string {
	for i := 0; i+1 < len(given.Content); i += 2 {
		k, v := given.Content[i], given.Content[i+1]
		p := append(append([]string(nil), path...), k.Value)
		c := valueOf(canon, k.Value)
		if c == nil {
			return joinPath(p)
		}
		if v.Kind == yaml.MappingNode && c.Kind == yaml.MappingNode {
			if m := statedNotKept(v, c, p); m != "" {
				return m
			}
		}
	}
	return ""
}

// collectLeaves adds each setting under m, a node that is not a mapping or is an empty one,
// with its path.
func collectLeaves(m *yaml.Node, path []string, out map[*yaml.Node]string) {
	for i := 0; i+1 < len(m.Content); i += 2 {
		k, v := m.Content[i], m.Content[i+1]
		p := append(append([]string(nil), path...), k.Value)
		if v.Kind == yaml.MappingNode && len(v.Content) > 0 {
			collectLeaves(v, p, out)
			continue
		}
		out[v] = joinPath(p)
	}
}

// sortedLeaves returns the leaves of nodes ordered by their paths.
func sortedLeaves(nodes map[*yaml.Node]string) []*yaml.Node {
	out := make([]*yaml.Node, 0, len(nodes))
	for n := range nodes {
		out = append(out, n)
	}
	sort.Slice(out, func(i, j int) bool { return nodes[out[i]] < nodes[out[j]] })
	return out
}

// lookup returns the node at path in mapping m, or nil.
func lookup(m *yaml.Node, path []string) *yaml.Node {
	n := m
	for _, k := range path {
		if n == nil || n.Kind != yaml.MappingNode {
			return nil
		}
		n = valueOf(n, k)
	}
	return n
}

// text is a setting's value as text: a scalar as written, anything else in YAML flow form.
func text(n *yaml.Node) (string, error) {
	if n.Kind == yaml.ScalarNode {
		return n.Value, nil
	}
	b, err := encode(flow(n))
	if err != nil {
		return "", err
	}
	return strings.TrimSpace(string(b)), nil
}

// flow returns a copy of n in YAML flow style, without comments.
func flow(n *yaml.Node) *yaml.Node {
	c := *n
	if n.Kind == yaml.MappingNode || n.Kind == yaml.SequenceNode {
		c.Style |= yaml.FlowStyle
	}
	c.HeadComment, c.LineComment, c.FootComment = "", "", ""
	c.Content = make([]*yaml.Node, len(n.Content))
	for i, ch := range n.Content {
		c.Content[i] = flow(ch)
	}
	return &c
}
