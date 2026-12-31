// Original to blis-vllm.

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
//   - engine: a name the engine block takes (engineconfig.BlockNames, from VLLMKeys and the
//     Engine struct's yaml names), at the same dotted path;
//   - engine.env: a variable the engine reads or knows inert (core/vllm TakesEnv), or one the
//     block translates (engineconfig.TranslatedEnv: VLLM_USE_RUST_FRONTEND, the front end);
//   - pool.parallel, flag and derived: the short tables below, each name a setting the engine
//     takes from the deployment's parallel block, from a command-line option, or from another
//     scenario setting. TestTheTablesAreTheCodes holds each against the code it names;
//   - none: every other name. The block's strict decoder, or the engine's env check, refuses it
//     at its name.
//
// Usage, from engines/vllm:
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
	"sort"
	"strings"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/fields"

	"github.com/inference-sim/inference-sim/engines/vllm/core/engineconfig"
	"github.com/inference-sim/inference-sim/engines/vllm/core/vllm"
)

// parallelNames are vLLM's names for the sizes a pool's parallel block states, with the block's
// key (deployment.Parallelism's yaml names). The engine hands each to vLLM under that name:
// pipeline_parallel_size, decode_context_parallel_size and data_parallel_size are completed from
// the block (vllmengine complete, vllmengine.go:725-733), tensor_parallel_size is the TP the
// lowering and the kernel read (kernelmodel engine_settings.go:252), prefill_context_parallel_size
// is the pcp the rules pack refuses by that name (rulepack/v0_35 pack.go:964-965),
// data_parallel_size_local is the dp_local vLLM places ranks by (kernelmodel.go:1679-1689), and
// enable_expert_parallel is the block's own key.
var parallelNames = map[string]string{
	"tensor_parallel_size":          "tp",
	"pipeline_parallel_size":        "pp",
	"data_parallel_size":            "dp",
	"data_parallel_size_local":      "dp_local",
	"enable_expert_parallel":        "enable_expert_parallel",
	"prefill_context_parallel_size": "pcp",
	"decode_context_parallel_size":  "dcp",
}

// flagNames are vLLM settings the simulator takes as command-line options of run and replay
// (cmd/frontend.go:12-27: --api-server-count is vLLM --api-server-count, --renderer-num-workers is
// vLLM renderer_num_workers). The cmd package's
// TestFieldsCommand_EveryFieldSaysWhereItIsWritten holds each against the registered option.
var flagNames = map[string]string{
	"api_server_count":     "--api-server-count",
	"renderer_num_workers": "--renderer-num-workers",
}

// derivedNames are vLLM settings no scenario key states: the engine derives each from the
// deployment setting named, as a dotted path of the Deployment in which "pool" is the pool's block.
//
//   - kv_transfer_config: a P/D pool's connector is the deployment's pd_transfer.connector and its
//     kv_role is the pool's role (vllmengine.go:756-763);
//   - the three load-balancing flags are the pool's parallel.data_parallel_load_balancing, the
//     engine's three launch modes (deployment.go:402-412; vllmengine.go:733-739 states external).
var derivedNames = map[string]string{
	"kv_transfer_config.kv_connector":      "pd_transfer.connector",
	"kv_transfer_config.kv_role":           "pool.role",
	"data_parallel_external_lb":            "pool.parallel.data_parallel_load_balancing",
	"data_parallel_hybrid_lb":              "pool.parallel.data_parallel_load_balancing",
	"data_parallel_multi_port_external_lb": "pool.parallel.data_parallel_load_balancing",
}

// Document is the write_as document.
type Document struct {
	Generator string `json:"generator"`
	// Fields maps each "<source>:<name>" of status.json to its placement.
	Fields map[string]fields.WriteAs `json:"fields"`
}

// generator names the command in the file it writes.
const generator = "engines/vllm/cmd/writeas"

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
	config := map[string]bool{}
	for k := range st.Fields {
		if src, name, ok := strings.Cut(k, ":"); ok && src == string(fields.SourceConfig) {
			config[name] = true
		}
	}
	if err := checkTables(config); err != nil {
		return nil, err
	}
	block := map[string]bool{}
	for _, n := range engineconfig.BlockNames() {
		block[n] = true
	}
	translated := map[string]bool{}
	for _, n := range engineconfig.TranslatedEnv() {
		translated[n] = true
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
			if vllm.TakesEnv(name) || translated[name] {
				w = fields.WriteAs{In: fields.PlacementEngineEnv, Path: name}
			} else {
				w = fields.WriteAs{In: fields.PlacementNone}
			}
		case fields.SourceConfig:
			w = placeConfig(name, block)
		default:
			return nil, fmt.Errorf("writeas: status.json key %q has source %q, not config or env", k, src)
		}
		doc.Fields[k] = w
	}
	return doc, nil
}

func placeConfig(name string, block map[string]bool) fields.WriteAs {
	if block[name] {
		return fields.WriteAs{In: fields.PlacementEngine, Path: name}
	}
	if p, ok := parallelNames[name]; ok {
		return fields.WriteAs{In: fields.PlacementPoolParallel, Path: p}
	}
	if f, ok := flagNames[name]; ok {
		return fields.WriteAs{In: fields.PlacementFlag, Path: f}
	}
	if from, ok := derivedNames[name]; ok {
		return fields.WriteAs{In: fields.PlacementDerived, From: from}
	}
	return fields.WriteAs{In: fields.PlacementNone}
}

// checkTables refuses a table entry that is not a configuration field of status.json, that the
// engine block also takes (the block would then be a second home), or whose target is not a key of
// the deployment.
func checkTables(config map[string]bool) error {
	block := map[string]bool{}
	for _, n := range engineconfig.BlockNames() {
		block[n] = true
	}
	var errs []string
	tables := []map[string]string{parallelNames, flagNames, derivedNames}
	for i, t := range tables {
		for name, target := range t {
			if !config[name] {
				errs = append(errs, fmt.Sprintf("%s: not a configuration field of status.json", name))
			}
			if block[name] {
				errs = append(errs, fmt.Sprintf("%s: the engine block takes it, so it has no other home", name))
			}
			for j := i + 1; j < len(tables); j++ {
				if _, ok := tables[j][name]; ok {
					errs = append(errs, fmt.Sprintf("%s: in two tables", name))
				}
			}
			switch i {
			case 0:
				if !DeploymentPath("pool.parallel." + target) {
					errs = append(errs, fmt.Sprintf("%s: parallel.%s is not a key of deployment.Parallelism", name, target))
				}
			case 1:
				if !strings.HasPrefix(target, "--") {
					errs = append(errs, fmt.Sprintf("%s: %q is not an option", name, target))
				}
			case 2:
				if !DeploymentPath(target) {
					errs = append(errs, fmt.Sprintf("%s: %s is not a key of the Deployment", name, target))
				}
			}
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
