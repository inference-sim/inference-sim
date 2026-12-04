// Package homes states which document owns each input of a run (design SIM-19). A run has three
// documents: the scenario (with its deployment), which states what serves; the workload, which
// states what arrives; and the frame document, which states how the run is measured. Every input
// that changes what is simulated is a field of exactly one of them. A field placed in another
// document is refused, naming the document it belongs in: this package builds that answer from
// the documents' own types, so a field added to a schema has its home the moment it exists.
package homes

import (
	"fmt"
	"reflect"
	"regexp"
	"sort"
	"strings"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/frame"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/scenario"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/workload"
)

// Document names a document of a run.
type Document string

const (
	Scenario   Document = "scenario"
	Deployment Document = "deployment"
	Workload   Document = "workload"
	Frame      Document = "frame"
)

// Documents are the documents of a run, in the order messages list them.
var Documents = []Document{Scenario, Deployment, Workload, Frame}

var roots = map[Document]reflect.Type{
	Scenario:   reflect.TypeOf(scenario.Scenario{}),
	Deployment: reflect.TypeOf(deployment.Deployment{}),
	Workload:   reflect.TypeOf(workload.Spec{}),
	Frame:      reflect.TypeOf(frame.Document{}),
}

// simTypes are the names of the simulator's own types that read a document the contracts
// define: sim/workload.WorkloadSpec reads the workload document.
var simTypes = map[Document]string{Workload: "workload.WorkloadSpec"}

// Shared are the keys every document carries as its own identity: they say what the document is,
// and state no input of the run.
var Shared = map[string]bool{"kind": true, "name": true, "version": true, "schema_version": true, "description": true}

// Transitional are the keys a document still carries that another document owns. The owner is
// the home; the carrier keeps the key until the options and documents that state it twice are
// refused (design SIM-19, issue #1602): each entry is a place the one-home rule is not yet kept,
// with where the value belongs. TestNoNewField... holds the list from growing.
var Transitional = map[Document]map[string]Home{
	// A workload specification states its own seed, horizon and goodput targets today.
	Workload: {
		"seed":                {Frame, "seed"},
		"horizon":             {Frame, "stop.horizon_s"},
		"goodput_slo_targets": {Frame, "metrics.goodput"},
	},
}

// Home is where an input belongs: the document and the field's path in it.
type Home struct {
	Document Document
	Field    string
}

// DocumentOf is the document a decode target is the root of.
func DocumentOf(v any) (Document, bool) {
	t := reflect.TypeOf(v)
	for t != nil && t.Kind() == reflect.Pointer {
		t = t.Elem()
	}
	for _, d := range Documents {
		if roots[d] == t {
			return d, true
		}
	}
	return "", false
}

func (d Document) String() string { return string(d) }

// Fields are the top-level keys of a document, in declaration order.
func Fields(d Document) []string {
	t := roots[d]
	var out []string
	for i := 0; i < t.NumField(); i++ {
		tag := strings.Split(t.Field(i).Tag.Get("yaml"), ",")[0]
		if tag != "" && tag != "-" {
			out = append(out, tag)
		}
	}
	return out
}

// Owner is the home of the input a top-level key states, and false when no document has the key
// or two own it. A shared key (kind, name, ...) is no input and has no owner. A key a document
// carries only transitionally is owned where Transitional says.
func Owner(key string) (Home, bool) {
	if Shared[key] {
		return Home{}, false
	}
	var owners []Home
	for _, d := range Documents {
		if !has(Fields(d), key) {
			continue
		}
		if h, ok := Transitional[d][key]; ok {
			owners = append(owners, h)
			continue
		}
		owners = append(owners, Home{d, key})
	}
	// Two documents that carry the key transitionally name one owner.
	for _, o := range owners[min(1, len(owners)):] {
		if o != owners[0] {
			return Home{}, false
		}
	}
	if len(owners) == 0 {
		return Home{}, false
	}
	return owners[0], true
}

func has(list []string, s string) bool {
	for _, x := range list {
		if x == s {
			return true
		}
	}
	return false
}

// Collisions are the keys two documents both own, outside Shared and Transitional: a field with
// two homes. A correct schema has none.
func Collisions() map[string][]Document {
	owners := map[string][]Document{}
	for _, d := range Documents {
		for _, k := range Fields(d) {
			if Shared[k] {
				continue
			}
			if _, ok := Transitional[d][k]; ok {
				continue
			}
			owners[k] = append(owners[k], d)
		}
	}
	for k, o := range owners {
		if len(o) < 2 {
			delete(owners, k)
		}
	}
	return owners
}

var unknownKey = regexp.MustCompile(`line \d+: field (\S+) not found in type (\S+)`)

// Annotate adds to a strict decoder's refusal of a top-level key the document the key belongs
// in. in is the document being read. An error that names no such key is returned as it is.
func Annotate(err error, in Document) error {
	if err == nil {
		return nil
	}
	root := roots[in]
	var notes []string
	for _, m := range unknownKey.FindAllStringSubmatch(err.Error(), -1) {
		key, typ := m[1], m[2]
		if typ != root.String() && typ != simTypes[in] {
			continue // a nested key: the decoder's message is the whole answer
		}
		if owner, ok := Owner(key); ok && owner.Document != in {
			where := owner.Document.String()
			if owner.Field != key {
				where += " document as " + owner.Field
			} else {
				where += " document"
			}
			notes = append(notes, fmt.Sprintf("%s belongs in the %s, not the %s document: a field has one home (SIM-19)", key, where, in))
		}
	}
	if len(notes) == 0 {
		return err
	}
	sort.Strings(notes)
	return fmt.Errorf("%w\n  %s", err, strings.Join(notes, "\n  "))
}
