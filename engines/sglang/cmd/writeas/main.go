// Original to blis-sglang.

// Command writeas writes the write_as document: for every field fields/status.json names, where a
// scenario states its value (fields.WriteAs). gen_fields.py merges it into fields.json
// (--write-as), so `blis fields` tells a tool that writes scenarios how to write each field, and
// the tool keeps no copy of the engine block's rules (inference-sim/inference-sim#3012).
//
// The document is written to standard output and piped into gen_fields.py, not committed:
// fields.json is the one checked list, and TestFieldsJSONStatesTheGeneratorsPlacement holds its
// write_as to this generator's output.
//
// The placement comes from the code that reads a scenario, not from a table per field:
//
//   - engine: a ServerArgs field Resolve takes away from its default (config.AcceptedFields), which
//     an SGLang engine block states by its own name at the top level. A field whose accepted
//     values are a list (config.AcceptsValue) is placed engine too; whether one value is taken is
//     the verdict of a check run on the scenario, not of the placement;
//   - engine.env: a variable the engine block's env takes (core/sglang TakesEnv, from EnvFrom);
//   - pool.parallel and derived: the short tables below, the ServerArgs fields the lowering sets
//     from the pool (lower/pool.go Args). TestTheTablesAreTheCodes holds each against the code;
//   - none: every other name: a value written for it is refused. The pool lowering pins the
//     ServerArgs fields of pinnedNames to their default and refuses another value, so they are
//     none though Resolve takes them. Resolve refuses a name that is no
//     ServerArgs field (UnknownField, a removed flag first by CheckRemoved) and a ServerArgs field
//     outside AcceptedFields set away from its default (checkAccepted, NotModelled), and EnvFrom an
//     unread variable (UnreadEnvError). Such a field stated at its default is taken, as vLLM's
//     not-modelled keys are, but a tool gains nothing by writing it.
//
// Usage, from engines/sglang:
//
//	go run ./cmd/writeas [-status fields/status.json] | python3 -I fields/gen_fields.py <source> fields/status.json \
//	    --value-classes fields/value_classes.json --write-as /dev/stdin | python3 -I oracle/goldengz.py store fields.json
package main

import (
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"reflect"
	"slices"
	"sort"
	"strings"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/fields"

	"github.com/inference-sim/inference-sim/engines/sglang/config"
	"github.com/inference-sim/inference-sim/engines/sglang/core/sglang"
)

// parallelNames are the ServerArgs fields whose home is the pool's parallel block: the lowering
// sets pp_size from parallel.pp and attn_dp_size from parallel.dp, and refuses a block that states
// another ("state the stages as the pool's pp", "state the groups as the pool's dp",
// lower/pool.go:97-114).
var parallelNames = map[string]string{
	"pp_size":      "pp",
	"attn_dp_size": "dp",
}

// derivedNames are ServerArgs fields the lowering derives from the deployment, named as a dotted
// path of the Deployment in which "pool" is the pool's block: tp_size spans every GPU of the pool,
// parallel.tp x parallel.dp (lower/pool.go:76-96); ep_size spans the same width when the pool
// enables expert parallelism (lower/pool.go:84-95); disaggregation_mode is the pool's role
// (lower/pool.go:63-71). A block that states one must agree with the pool.
var derivedNames = map[string]string{
	"tp_size":             "pool.parallel.tp",
	"ep_size":             "pool.parallel.enable_expert_parallel",
	"disaggregation_mode": "pool.role",
}

// pinnedNames are ServerArgs fields Resolve takes that the pool lowering pins to their default and
// refuses away from it: dp_size, the replica count of SGLang's data-parallel controller, is one on
// every pool, and a block that states another is refused ("they must agree", lower/pool.go:96,
// :116-119). A pool's data parallelism is its parallel.dp, written as attn_dp_size. They are placed
// none: a value written for one away from its default is refused.
var pinnedNames = map[string]bool{
	"dp_size": true,
}

// Document is the write_as document.
type Document struct {
	Generator string `json:"generator"`
	// Fields maps each "<source>:<name>" of status.json to its placement.
	Fields map[string]fields.WriteAs `json:"fields"`
}

const generator = "engines/sglang/cmd/writeas"

// Build places every field status.json names.
func Build(status []byte) (*Document, error) {
	var st struct {
		Fields map[string]json.RawMessage `json:"fields"`
	}
	if err := json.Unmarshal(status, &st); err != nil {
		return nil, fmt.Errorf("writeas: status.json: %w", err)
	}
	if len(st.Fields) == 0 {
		return nil, fmt.Errorf("writeas: status.json names no field")
	}
	if err := checkTables(); err != nil {
		return nil, err
	}
	accepted := map[string]bool{}
	for _, n := range config.AcceptedFields() {
		accepted[n] = true
	}
	doc := &Document{Generator: generator, Fields: map[string]fields.WriteAs{}}
	for k := range st.Fields {
		src, name, ok := strings.Cut(k, ":")
		if !ok || name == "" {
			return nil, fmt.Errorf("writeas: status.json key %q is not <source>:<name>", k)
		}
		var w fields.WriteAs
		switch fields.Source(src) {
		case fields.SourceEnv:
			w = fields.WriteAs{In: fields.PlacementNone}
			if sglang.TakesEnv(name) {
				w = fields.WriteAs{In: fields.PlacementEngineEnv, Path: name}
			}
		case fields.SourceConfig:
			w = placeConfig(name, accepted)
		default:
			return nil, fmt.Errorf("writeas: status.json key %q has source %q, not config or env", k, src)
		}
		doc.Fields[k] = w
	}
	return doc, nil
}

func placeConfig(name string, accepted map[string]bool) fields.WriteAs {
	if p, ok := parallelNames[name]; ok {
		return fields.WriteAs{In: fields.PlacementPoolParallel, Path: p}
	}
	if from, ok := derivedNames[name]; ok {
		return fields.WriteAs{In: fields.PlacementDerived, From: from}
	}
	if config.IsField(name) && accepted[name] && !pinnedNames[name] {
		return fields.WriteAs{In: fields.PlacementEngine, Path: name}
	}
	return fields.WriteAs{In: fields.PlacementNone}
}

// checkTables refuses a table entry that is not a ServerArgs field, or whose target is not a key
// of the deployment, and a pinned name the other tables also place.
func checkTables() error {
	var errs []string
	for i, t := range []map[string]string{parallelNames, derivedNames} {
		for name, target := range t {
			if !config.IsField(name) {
				errs = append(errs, fmt.Sprintf("%s: not a ServerArgs field", name))
			} else if !slices.Contains(config.AcceptedFields(), name) {
				errs = append(errs, fmt.Sprintf("%s: Resolve does not take it away from its default", name))
			}
			if i == 0 {
				target = "pool.parallel." + target
			}
			if !DeploymentPath(target) {
				errs = append(errs, fmt.Sprintf("%s: %s is not a key of the Deployment", name, target))
			}
		}
	}
	for name := range pinnedNames {
		if !config.IsField(name) {
			errs = append(errs, fmt.Sprintf("%s: not a ServerArgs field", name))
		}
		if _, ok := parallelNames[name]; ok {
			errs = append(errs, fmt.Sprintf("%s: pinned and placed pool.parallel", name))
		}
		if _, ok := derivedNames[name]; ok {
			errs = append(errs, fmt.Sprintf("%s: pinned and placed derived", name))
		}
	}
	if len(errs) > 0 {
		sort.Strings(errs)
		return fmt.Errorf("writeas: the tables do not match the code:\n  %s", strings.Join(errs, "\n  "))
	}
	return nil
}

// DeploymentPath reports whether path names a key of the Deployment document by its yaml names,
// where a leading "pool" is one of its pools.
func DeploymentPath(path string) bool {
	t := reflect.TypeOf(deployment.Deployment{})
	parts := strings.Split(path, ".")
	if parts[0] == "pool" {
		t, parts = reflect.TypeOf(deployment.Pool{}), parts[1:]
	}
	for _, p := range parts {
		for t.Kind() == reflect.Pointer || t.Kind() == reflect.Slice {
			t = t.Elem()
		}
		if t.Kind() != reflect.Struct {
			return false
		}
		found := false
		for i := 0; i < t.NumField(); i++ {
			if name, _, _ := strings.Cut(t.Field(i).Tag.Get("yaml"), ","); name == p {
				t, found = t.Field(i).Type, true
				break
			}
		}
		if !found {
			return false
		}
	}
	return len(parts) > 0
}

// Marshal writes the document's canonical bytes: two-space indents, keys sorted, a final newline.
func (d *Document) Marshal() ([]byte, error) {
	var b bytes.Buffer
	enc := json.NewEncoder(&b)
	enc.SetEscapeHTML(false)
	enc.SetIndent("", "  ")
	if err := enc.Encode(d); err != nil {
		return nil, err
	}
	return b.Bytes(), nil
}

func main() {
	statusPath := flag.String("status", "fields/status.json", "fields/status.json, which names every field")
	flag.Parse()
	status, err := os.ReadFile(*statusPath)
	if err != nil {
		fail(err)
	}
	doc, err := Build(status)
	if err != nil {
		fail(err)
	}
	b, err := doc.Marshal()
	if err != nil {
		fail(err)
	}
	if _, err := os.Stdout.Write(b); err != nil {
		fail(err)
	}
}

func fail(err error) {
	fmt.Fprintln(os.Stderr, "writeas:", err)
	os.Exit(1)
}
