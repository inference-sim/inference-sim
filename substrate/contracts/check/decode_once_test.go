package validate

import (
	"math/rand"
	"reflect"
	"strings"
	"testing"

	"gopkg.in/yaml.v3"
)

type onceInner struct {
	Name  string  `yaml:"name"`
	Count int     `yaml:"count"`
	Rate  float64 `yaml:"rate"`
}

type onceDoc struct {
	Title  string               `yaml:"title"`
	Items  []onceInner          `yaml:"items"`
	ByName map[string]onceInner `yaml:"by_name"`
	Ptr    *onceInner           `yaml:"ptr"`
	Any    any                  `yaml:"any"`
	Limit  float64              `yaml:"limit" infinity:"allowed"`
}

const onceValid = `title: t
items:
  - {name: a, count: 1, rate: 0.5}
  - {name: b, count: 2, rate: 1.5}
by_name:
  x: {name: x, count: 3, rate: 2}
ptr: {name: p, count: 4, rate: 3}
limit: .inf
`

func twiceAndOnce(t *testing.T, doc string) (errOnce, errTwice error, gotOnce, gotTwice onceDoc, usedOnce bool) {
	raw := []byte(doc)
	usedOnce = decodedOnce(raw, &onceDoc{})
	errOnce = DecodeStrict("doc", raw, &gotOnce)
	errTwice = decodeStrictTwice("doc", raw, &gotTwice)
	return
}

func sameError(a, b error) bool {
	if (a == nil) != (b == nil) {
		return false
	}
	return a == nil || a.Error() == b.Error()
}

// DecodeStrict, which parses a plain document once, gives the value and the error that the
// first version, which parsed it twice, gives, for valid documents and for the documents a strict
// loader refuses: unknown keys, wrong types, fractions in integer fields, repeated keys, a second
// document, an empty one, bad syntax, aliases, merge keys and non-finite numbers.
func TestDecodeStrictParsesOnceAndAgreesWithTheTwoPassVersion(t *testing.T) {
	cases := map[string]string{
		"valid":            onceValid,
		"unknown key":      onceValid + "surprise: 1\n",
		"unknown nested":   strings.Replace(onceValid, "{name: a,", "{extra: 1, name: a,", 1),
		"wrong type":       strings.Replace(onceValid, "count: 1", "count: one", 1),
		"fraction in int":  strings.Replace(onceValid, "count: 1", "count: 1.5", 1),
		"repeated key":     onceValid + "title: again\n",
		"second document":  onceValid + "---\ntitle: other\n",
		"empty":            "",
		"comment only":     "# nothing\n",
		"bad syntax":       "title: [unterminated\n",
		"alias":            "title: &a t\nptr: &p {name: p, count: 1, rate: 1}\nby_name:\n  y: *p\n",
		"recursive alias":  "ptr: &p {name: *p}\n",
		"merge key":        "base: &b {name: m, count: 1, rate: 1}\nptr:\n  <<: *b\n  count: 9\n",
		"nan":              "limit: .nan\n",
		"negative inf":     "limit: -.inf\n",
		"inf in int":       "items:\n  - {name: a, count: .inf, rate: 1}\n",
		"interface value":  "any: {a: [1, 2, {b: c}]}\n",
		"null document":    "~\n",
		"scalar document":  "just a string\n",
		"sequence at root": "- 1\n- 2\n",
	}
	for name, doc := range cases {
		eo, et, go1, go2, _ := twiceAndOnce(t, doc)
		if !sameError(eo, et) {
			t.Errorf("%s: error %v, the two-pass version %v", name, eo, et)
			continue
		}
		if eo == nil && !reflect.DeepEqual(go1, go2) {
			t.Errorf("%s: value %+v, the two-pass version %+v", name, go1, go2)
		}
	}
	// Plain documents take the single parse; documents with a key the type does not name do not.
	if !decodedOnce([]byte(onceValid), &onceDoc{}) {
		t.Error("a plain valid document was not decoded from one parse")
	}
	if decodedOnce([]byte(onceValid+"surprise: 1\n"), &onceDoc{}) {
		t.Error("a document with an unknown key was decoded from one parse")
	}
}

// A value pre-set in the target and absent from the document is kept, as with the decoder.
func TestDecodeStrictKeepsPresetFields(t *testing.T) {
	a := onceDoc{Title: "preset", Items: []onceInner{{Name: "old"}}}
	b := a
	if err := DecodeStrict("d", []byte("ptr: {name: p, count: 1, rate: 1}\n"), &a); err != nil {
		t.Fatal(err)
	}
	if err := decodeStrictTwice("d", []byte("ptr: {name: p, count: 1, rate: 1}\n"), &b); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(a, b) || a.Title != "preset" {
		t.Fatalf("preset fields differ: %+v against %+v", a, b)
	}
}

// Random edits of a valid document (a line dropped, repeated, mangled or a key renamed) get the
// same error text and the same value from both versions.
func TestDecodeStrictAgreesOnRandomEdits(t *testing.T) {
	lines := strings.SplitAfter(onceValid, "\n")
	rng := rand.New(rand.NewSource(1))
	for i := 0; i < 600; i++ {
		ls := append([]string(nil), lines...)
		for e := 0; e < 1+rng.Intn(3); e++ {
			j := rng.Intn(len(ls))
			switch rng.Intn(5) {
			case 0:
				ls = append(ls[:j], ls[j+1:]...)
			case 1:
				ls = append(ls[:j+1], ls[j:]...)
			case 2:
				ls[j] = strings.Replace(ls[j], ":", " :", 1)
			case 3:
				ls[j] = strings.Replace(ls[j], "name", "nam", 1)
			default:
				ls[j] = strings.Replace(ls[j], "1", "x", 1)
			}
			if len(ls) == 0 {
				ls = []string{"\n"}
			}
		}
		doc := strings.Join(ls, "")
		eo, et, a, b, _ := twiceAndOnce(t, doc)
		if !sameError(eo, et) || (eo == nil && !reflect.DeepEqual(a, b)) {
			t.Fatalf("edit %d: %v / %v differ on\n%s", i, eo, et, doc)
		}
	}
	var _ yaml.Node
}
