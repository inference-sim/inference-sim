package cataloglist

import (
	"fmt"
	"os"

	validate "github.com/inference-sim/inference-sim/substrate/contracts/check"
)

// Decode reads the catalog listing at path strictly, without validating it. A caller that
// reports the listing's findings itself (the schema command) uses it.
func Decode(path string) (*Listing, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var l Listing
	if err := validate.DecodeStrict(path, data, &l); err != nil {
		return nil, err
	}
	return &l, nil
}

// Load reads and validates the catalog listing at path.
func Load(path string) (*Listing, error) {
	l, err := Decode(path)
	if err != nil {
		return nil, err
	}
	if p := l.Validate(); !p.OK() {
		return nil, fmt.Errorf("%s: %w", path, p)
	}
	return l, nil
}

// Parse reads a listing strictly and validates it. The listing is JSON, and it is decoded as
// every BLIS document is (check.DecodeStrict, and JSON is YAML): an unknown key, a key that
// appears twice, a second document or a number that does not convert is refused. name is the
// file or source, for messages.
func Parse(name string, data []byte) (*Listing, error) {
	var l Listing
	if err := validate.DecodeStrict(name, data, &l); err != nil {
		return nil, err
	}
	if p := l.Validate(); !p.OK() {
		return nil, fmt.Errorf("%s: %w", name, p)
	}
	return &l, nil
}

// Validate checks a listing on its own: each class names every record once, the records are
// sorted by name as `catalog list` writes them, and a stated packaging count is a positive count.
func (l *Listing) Validate() *validate.Problems {
	p := &validate.Problems{}
	names := func(class string, n int, name func(i int) string) {
		seen := map[string]bool{}
		prev := ""
		for i := 0; i < n; i++ {
			at := fmt.Sprintf("%s[%d]", class, i)
			nm := name(i)
			if nm == "" {
				p.Field(at, "required: every record is named")
				continue
			}
			if seen[nm] {
				p.Field(at, "appears twice: every record is named once")
			}
			seen[nm] = true
			if i > 0 && nm < prev {
				p.Field(at, "out of order: %q must sort after %q", nm, prev)
			}
			prev = nm
		}
	}
	names("models", len(l.Models), func(i int) string { return l.Models[i].Name })
	names("chips", len(l.Chips), func(i int) string { return l.Chips[i].Name })
	names("fabrics", len(l.Fabrics), func(i int) string { return l.Fabrics[i].Name })
	for i := range l.Models {
		m := &l.Models[i]
		for j := range m.Drafters {
			if m.Drafters[j].Name == "" {
				p.Field(fmt.Sprintf("models[%d].drafters[%d]", i, j), "required: the speculator or the drafter checkpoint's name")
			}
		}
	}
	for i := range l.Chips {
		pkg := &l.Chips[i].Packaging
		for _, c := range []struct {
			name  string
			count *int
		}{
			{"gpus_per_node", pkg.GPUsPerNode},
			{"gpus_per_rack", pkg.GPUsPerRack},
		} {
			if c.count != nil && *c.count < 1 {
				p.Field(fmt.Sprintf("chips[%d].packaging.%s", i, c.name),
					"must be at least 1, or null where the entry leaves the count to the scenario; got %d", *c.count)
			}
		}
	}
	return p
}
