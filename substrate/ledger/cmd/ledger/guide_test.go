package main

import (
	"encoding/json"
	"os"
	"regexp"
	"sort"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/schema"
)

// schemaFields returns each field of the document's schema as the guide names it, with whether
// it is required: the root type's fields, and those of each nested object the guide opens.
// Configuration, layout and fingerprint are the space's types, which the guide names whole.
func schemaFields(t *testing.T, document string, open map[string]string) map[string]bool {
	t.Helper()
	raw, err := schema.Published(document)
	if err != nil {
		t.Fatal(err)
	}
	var s struct {
		Ref  string `json:"$ref"`
		Defs map[string]struct {
			Properties map[string]json.RawMessage `json:"properties"`
			Required   []string                   `json:"required"`
		} `json:"$defs"`
	}
	if err := json.Unmarshal(raw, &s); err != nil {
		t.Fatal(err)
	}
	out := map[string]bool{}
	var walk func(def, prefix string)
	walk = func(def, prefix string) {
		d, ok := s.Defs[def]
		if !ok {
			t.Fatalf("%s: no $defs %s", document, def)
		}
		req := map[string]bool{}
		for _, r := range d.Required {
			req[r] = true
		}
		for k := range d.Properties {
			out[prefix+k] = req[k]
			if sub, ok := open[prefix+k]; ok {
				walk(sub, prefix+k+".")
			}
		}
	}
	walk(strings.TrimPrefix(s.Ref, "#/$defs/"), "")
	return out
}

var guideRow = regexp.MustCompile("^\\| `([a-z0-9_.\\[\\]]+)` \\| (yes|no) \\|")

// guideFields returns the rows of the field table under heading.
func guideFields(t *testing.T, guide, heading string) map[string]bool {
	t.Helper()
	_, rest, ok := strings.Cut(guide, "\n"+heading+"\n")
	if !ok {
		t.Fatalf("the guide has no %q", heading)
	}
	out := map[string]bool{}
	for _, line := range strings.Split(rest, "\n") {
		if strings.HasPrefix(line, "#") {
			break
		}
		if m := guideRow.FindStringSubmatch(line); m != nil {
			out[m[1]] = m[2] == "yes"
		}
	}
	return out
}

// The steward's guide states every field of the grid and attempts schemas, and whether each is
// required, and no field the schemas do not have.
func TestTheStewardsGuideStatesEveryField(t *testing.T) {
	raw, err := os.ReadFile("../../templates/README.md")
	if err != nil {
		t.Fatal(err)
	}
	guide := string(raw)
	for _, c := range []struct {
		heading, document string
		open              map[string]string
	}{
		{"### Grid fields", "stewardship-grid", nil},
		{"### Attempt fields", "stewardship-attempts", map[string]string{"attempts": "stewardship.Attempt", "attempts.data": "stewardship.Data"}},
	} {
		want := schemaFields(t, c.document, c.open)
		got := map[string]bool{}
		for k, v := range guideFields(t, guide, c.heading) {
			got[strings.ReplaceAll(k, "[]", "")] = v
		}
		var keys []string
		for k := range want {
			keys = append(keys, k)
		}
		for k := range got {
			if _, ok := want[k]; !ok {
				keys = append(keys, k)
			}
		}
		sort.Strings(keys)
		for _, k := range keys {
			w, inSchema := want[k]
			g, inGuide := got[k]
			switch {
			case !inGuide:
				t.Errorf("%s: the guide does not state %s", c.heading, k)
			case !inSchema:
				t.Errorf("%s: the guide states %s, which the %s schema does not have", c.heading, k, c.document)
			case w != g:
				t.Errorf("%s: %s is required %v in the schema, %v in the guide", c.heading, k, w, g)
			}
		}
	}
}
