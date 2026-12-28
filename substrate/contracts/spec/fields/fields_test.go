package fields

import (
	"bytes"
	"compress/gzip"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// valid is a list that exercises every status, both sources and every estimation rule, and
// write_as both stated and left out.
const valid = `{
  "kind": "FieldList",
  "engine": {
    "kind": "vllm",
    "version": "0.35.0"
  },
  "fields": [
    {
      "name": "VLLM_USE_V2_MODEL_RUNNER",
      "source": "env",
      "write_as": {
        "in": "engine.env",
        "path": "VLLM_USE_V2_MODEL_RUNNER"
      },
      "status": "inert_unproven",
      "evidence": {
        "note": "the dashboard's table marked it inert"
      },
      "estimation": {
        "rule": "none"
      }
    },
    {
      "name": "kv_cache_dtype",
      "source": "config",
      "write_as": {
        "in": "engine",
        "path": "kv_cache_dtype"
      },
      "status": "not_modelled",
      "evidence": {
        "issue": "a/b#5"
      },
      "estimation": {
        "rule": "substitute",
        "setting": {
          "kv_cache_dtype": "auto",
          "max_num_seqs": 256
        },
        "reason": "an fp8 cache is priced as the model's own dtype"
      }
    },
    {
      "name": "max_num_seqs",
      "source": "config",
      "write_as": {
        "in": "derived",
        "from": "pool.role"
      },
      "status": "modelled",
      "evidence": {
        "traces": [
          "oracle/traces/t2-basic.json"
        ]
      },
      "value_classes": {
        "type": "numeric",
        "thresholds": [
          {
            "value": 1,
            "closed": "above"
          },
          {
            "value": 256,
            "closed": "below"
          }
        ],
        "covered_classes": [
          1
        ]
      },
      "estimation": {
        "rule": "leave_unset"
      }
    },
    {
      "name": "max_num_seqs",
      "source": "env",
      "status": "proven_inert",
      "evidence": {
        "proof": "TestMaxNumSeqsEnvIsInert"
      },
      "value_classes": {
        "type": "boolean",
        "covered": [
          "false",
          "true"
        ]
      },
      "estimation": {
        "rule": "leave_unset"
      }
    }
  ]
}
`

func TestAValidListParsesAndMarshalsToItsOwnBytes(t *testing.T) {
	l, err := Parse([]byte(valid))
	if err != nil {
		t.Fatal(err)
	}
	if len(l.Fields) != 4 || l.Engine != (Engine{Kind: "vllm", Version: "0.35.0"}) {
		t.Fatalf("parsed %+v", l)
	}
	if got := l.Fields[1].Estimation.Setting["max_num_seqs"]; got != json.Number("256") {
		t.Errorf("a setting's number reads as %#v, want json.Number(\"256\")", got)
	}
	out, err := l.Marshal()
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(out, []byte(valid)) {
		t.Errorf("Marshal is not the canonical form:\n%s", out)
	}
}

func TestLoadNamesTheFile(t *testing.T) {
	path := filepath.Join(t.TempDir(), "fields.json")
	if err := os.WriteFile(path, []byte(`{"kind": "FieldList", "x": 1}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := Load(path); err == nil || !strings.Contains(err.Error(), path) {
		t.Errorf("Load = %v, want an error naming %s", err, path)
	}
	path = filepath.Join(t.TempDir(), "ok.json")
	if err := os.WriteFile(path, []byte(valid), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := Load(path); err != nil {
		t.Errorf("Load(valid) = %v", err)
	}
}

// An engine commits fields.json as fields.json.gz (SUB-13); Load, named the plain path, reads it.
func TestLoadReadsTheGzippedForm(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "fields.json")
	var z bytes.Buffer
	w := gzip.NewWriter(&z)
	if _, err := w.Write([]byte(valid)); err != nil {
		t.Fatal(err)
	}
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path+".gz", z.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
	l, err := Load(path)
	if err != nil {
		t.Fatalf("Load of the gzipped form = %v", err)
	}
	if len(l.Fields) == 0 {
		t.Error("Load of the gzipped form read no fields")
	}
	if err := os.WriteFile(path+".gz", []byte(valid), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := Load(path); err == nil || !strings.Contains(err.Error(), path+".gz") {
		t.Errorf("Load of a corrupt .gz = %v, want an error naming %s.gz", err, path)
	}
	if _, err := Load(filepath.Join(dir, "absent.json")); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("Load of a missing file = %v, want fs.ErrNotExist", err)
	}
}

// edit returns valid with old replaced by new, once; the test fails if old is absent.
func edit(t *testing.T, old, new string) []byte {
	t.Helper()
	if strings.Count(valid, old) != 1 {
		t.Fatalf("%q occurs %d times in the valid list", old, strings.Count(valid, old))
	}
	return []byte(strings.Replace(valid, old, new, 1))
}

// Each way a list can be wrong, one malformed document each (SUB-2, SUB-12). want is text the
// error must contain: the rule and, for a field, its index and name.
func TestEveryMalformedListIsRefusedNamingWhatIsWrong(t *testing.T) {
	for _, c := range []struct {
		name string
		doc  []byte
		want []string
	}{
		// The loader: SUB-12.
		{"unknown top-level key", edit(t, `"kind": "FieldList",`, `"kind": "FieldList", "extra": 1,`),
			[]string{"unknown key \"extra\"", "the top level"}},
		{"key differing only in case", edit(t, `"kind": "FieldList",`, `"Kind": "FieldList",`),
			[]string{"unknown key \"Kind\""}},
		{"unknown engine key", edit(t, `"version": "0.35.0"`, `"version": "0.35.0", "commit": "x"`),
			[]string{"engine", "unknown key \"commit\""}},
		{"unknown field key", edit(t, `"name": "max_num_seqs",
      "source": "config",`, `"name": "max_num_seqs",
      "source": "config", "default": 256,`),
			[]string{"fields[2](max_num_seqs)", "unknown key \"default\""}},
		{"unknown evidence key", edit(t, `"proof": "TestMaxNumSeqsEnvIsInert"`, `"proof": "TestMaxNumSeqsEnvIsInert", "url": "x"`),
			[]string{"fields[3](max_num_seqs).evidence", "unknown key \"url\""}},
		{"unknown estimation key", edit(t, `"rule": "none"`, `"rule": "none", "value": 1`),
			[]string{"fields[0](VLLM_USE_V2_MODEL_RUNNER).estimation", "unknown key \"value\""}},
		{"duplicate top-level key", edit(t, `"kind": "FieldList",`, `"kind": "FieldList", "kind": "FieldList",`),
			[]string{"key \"kind\" appears twice"}},
		{"duplicate key inside a setting", edit(t, `"kv_cache_dtype": "auto",`, `"kv_cache_dtype": "auto", "kv_cache_dtype": "fp8",`),
			[]string{"setting", "key \"kv_cache_dtype\" appears twice"}},
		{"trailing data", []byte(valid + "{}"), []string{"data after the document"}},
		{"integer that does not fit", edit(t, `"max_num_seqs": 256`, `"max_num_seqs": 99999999999999999999`),
			[]string{"setting.max_num_seqs", "does not fit in 64 bits"}},
		{"decimal that overflows", edit(t, `"max_num_seqs": 256`, `"max_num_seqs": 1e400`),
			[]string{"outside the range"}},
		{"decimal that underflows", edit(t, `"max_num_seqs": 256`, `"max_num_seqs": 1e-400`),
			[]string{"outside the range"}},
		{"a non-finite number", edit(t, `"max_num_seqs": 256`, `"max_num_seqs": NaN`),
			[]string{"invalid character"}},
		{"wrong type", edit(t, `"version": "0.35.0"`, `"version": 32`), []string{"version"}},

		// The validator.
		{"wrong kind", edit(t, `"kind": "FieldList"`, `"kind": "Fields"`), []string{"kind", "must be \"FieldList\""}},
		{"no engine kind", edit(t, `"kind": "vllm",`, `"kind": "",`), []string{"engine.kind", "required"}},
		{"no engine version", edit(t, `"version": "0.35.0"`, `"version": ""`), []string{"engine.version", "required"}},
		{"empty name", edit(t, `"name": "VLLM_USE_V2_MODEL_RUNNER"`, `"name": ""`), []string{"fields[0].name", "required"}},
		{"unknown source", edit(t, `"source": "env",
      "write_as"`, `"source": "cli",
      "write_as"`), []string{"fields[0](VLLM_USE_V2_MODEL_RUNNER).source", "\"cli\""}},
		{"unknown status", edit(t, `"status": "inert_unproven"`, `"status": "inert"`), []string{"status", "\"inert\""}},
		{"modelled without traces", edit(t, `"traces": [
          "oracle/traces/t2-basic.json"
        ]`, `"note": "x"`), []string{"fields[2](max_num_seqs).evidence.traces", "required for status \"modelled\"", "evidence.note"}},
		{"modelled with an empty trace list", edit(t, `"traces": [
          "oracle/traces/t2-basic.json"
        ]`, `"traces": []`), []string{"evidence.traces", "at least one trace"}},
		{"modelled with an empty trace path", edit(t, `"oracle/traces/t2-basic.json"`, `""`), []string{"traces[0]", "empty string"}},
		{"modelled with a trace named twice", edit(t, `"oracle/traces/t2-basic.json"`, `"a.json", "a.json"`), []string{"traces[1]", "twice"}},
		{"proven inert without a proof", edit(t, `"proof": "TestMaxNumSeqsEnvIsInert"`, `"proof": ""`), []string{"evidence.proof", "required for status \"proven_inert\""}},
		{"proven inert with a second key", edit(t, `"proof": "TestMaxNumSeqsEnvIsInert"`, `"proof": "TestMaxNumSeqsEnvIsInert", "issue": "a/b#1"`), []string{"evidence.issue", "not allowed for status \"proven_inert\""}},
		{"not modelled without an issue", edit(t, `"issue": "a/b#5"`, `"proof": "x"`), []string{"evidence.issue", "required for status \"not_modelled\""}},
		{"not modelled with a malformed issue", edit(t, `"issue": "a/b#5"`, `"issue": "blis-vllm#5"`), []string{"evidence.issue", "<owner>/<repo>#<n>"}},
		{"not modelled with issue zero", edit(t, `"issue": "a/b#5"`, `"issue": "a/b#0"`), []string{"evidence.issue"}},
		{"inert unproven without a note", edit(t, `"note": "the dashboard's table marked it inert"`, `"note": ""`), []string{"evidence.note", "required for status \"inert_unproven\""}},
		{"unknown rule", edit(t, `"rule": "none"`, `"rule": "guess"`), []string{"estimation.rule", "\"guess\""}},
		{"substitute without a setting", edit(t, `"setting": {
          "kv_cache_dtype": "auto",
          "max_num_seqs": 256
        },`, ``), []string{"estimation.setting", "required for rule \"substitute\""}},
		{"substitute with an empty setting", edit(t, `"setting": {
          "kv_cache_dtype": "auto",
          "max_num_seqs": 256
        },`, `"setting": {},`), []string{"estimation.setting", "required for rule \"substitute\""}},
		{"substitute with an empty setting name", edit(t, `"kv_cache_dtype": "auto",`, `"": "auto",`), []string{"estimation.setting", "empty key"}},
		{"substitute without a reason", edit(t, `,
        "reason": "an fp8 cache is priced as the model's own dtype"`, ``), []string{"estimation.reason", "required for rule \"substitute\""}},
		{"a setting without substitute", edit(t, `"rule": "none"`, `"rule": "none", "setting": {"a": 1}`), []string{"estimation.setting", "only with rule \"substitute\""}},
		{"a reason without substitute", edit(t, `"rule": "none"`, `"rule": "none", "reason": "x"`), []string{"estimation.reason", "only with rule \"substitute\""}},
		{"unknown write_as key", edit(t, `"in": "engine",`, `"in": "engine", "shape": "x",`),
			[]string{"fields[1](kv_cache_dtype).write_as", "unknown key \"shape\""}},
		{"unknown placement", edit(t, `"in": "engine",`, `"in": "cli",`),
			[]string{"fields[1](kv_cache_dtype).write_as.in", "\"cli\""}},
		{"a placement without a path", edit(t, `"path": "kv_cache_dtype"`, `"path": ""`),
			[]string{"write_as.path", "required with in \"engine\""}},
		{"a path with an empty key", edit(t, `"path": "kv_cache_dtype"`, `"path": "quantization_config..weight"`),
			[]string{"write_as.path", "none empty"}},
		{"a dotted environment variable", edit(t, `"path": "VLLM_USE_V2_MODEL_RUNNER"`, `"path": "env.VLLM_USE_V2_MODEL_RUNNER"`),
			[]string{"fields[0](VLLM_USE_V2_MODEL_RUNNER).write_as.path", "one environment variable"}},
		{"a flag that is not an option", edit(t, `"in": "engine",
        "path": "kv_cache_dtype"`, `"in": "flag",
        "path": "kv-cache-dtype"`), []string{"write_as.path", "starting --"}},
		{"a placement with a from", edit(t, `"path": "kv_cache_dtype"`, `"path": "kv_cache_dtype", "from": "pool.role"`),
			[]string{"write_as.from", "only with in \"derived\""}},
		{"derived without a from", edit(t, `"from": "pool.role"`, `"from": ""`),
			[]string{"fields[2](max_num_seqs).write_as.from", "required with in \"derived\""}},
		{"derived with a path", edit(t, `"from": "pool.role"`, `"from": "pool.role", "path": "max_num_seqs"`),
			[]string{"write_as.path", "not allowed with in \"derived\""}},
		{"derived from an empty key", edit(t, `"from": "pool.role"`, `"from": "pool."`),
			[]string{"write_as.from", "none empty"}},
		{"none with a path", edit(t, `"in": "engine",`, `"in": "none",`),
			[]string{"write_as.path", "not allowed with in \"none\""}},
		{"none with a from", edit(t, `"in": "derived",`, `"in": "none",`),
			[]string{"write_as.from", "only with in \"derived\""}},
		{"fields out of order", edit(t, `"name": "VLLM_USE_V2_MODEL_RUNNER"`, `"name": "zz"`), []string{"fields[1](kv_cache_dtype)", "out of order"}},
		{"sources out of order", bytes.Replace(edit(t, `"name": "max_num_seqs",
      "source": "config",`, `"name": "max_num_seqs",
      "source": "env_",`), []byte(`"source": "env",
      "status": "proven_inert"`), []byte(`"source": "config",
      "status": "proven_inert"`), 1), []string{"fields[3](max_num_seqs)", "out of order"}},
		{"a field listed twice", edit(t, `"name": "max_num_seqs",
      "source": "env",`, `"name": "max_num_seqs",
      "source": "config",`), []string{"fields[3](max_num_seqs)", "appear once"}},
	} {
		t.Run(c.name, func(t *testing.T) {
			_, err := Parse(c.doc)
			if err == nil {
				t.Fatal("Parse accepted it")
			}
			for _, w := range c.want {
				if !strings.Contains(err.Error(), w) {
					t.Errorf("error does not mention %q:\n%v", w, err)
				}
			}
		})
	}
}

// Validate reports every problem in one pass, not the first.
func TestValidateReportsEveryProblem(t *testing.T) {
	l := &FieldList{Kind: "x", Fields: []Field{{Name: "a", Source: "y", Status: "z",
		Estimation: Estimation{Rule: "w"}}}}
	err := l.Validate()
	if err == nil {
		t.Fatal("accepted")
	}
	for _, w := range []string{"kind", "engine.kind", "engine.version", "fields[0](a).source",
		"fields[0](a).status", "fields[0](a).estimation.rule"} {
		if !strings.Contains(err.Error(), w+":") {
			t.Errorf("error does not report %s:\n%v", w, err)
		}
	}
}

// Every placement parses, and a list written before write_as (no entry states it) still parses:
// the key is optional (SUB-1).
func TestEveryPlacementParses(t *testing.T) {
	for _, w := range []WriteAs{
		{In: PlacementEngine, Path: "quantization_config.moe.weight"},
		{In: PlacementEngineEnv, Path: "VLLM_USE_RUST_FRONTEND"},
		{In: PlacementPoolParallel, Path: "tp"},
		{In: PlacementFlag, Path: "--api-server-count"},
		{In: PlacementDerived, From: "pd_transfer.connector"},
		{In: PlacementNone},
	} {
		l, err := Parse([]byte(valid))
		if err != nil {
			t.Fatal(err)
		}
		l.Fields[1].WriteAs = &w
		b, err := l.Marshal()
		if err != nil {
			t.Fatal(err)
		}
		back, err := Parse(b)
		if err != nil {
			t.Errorf("%+v: %v", w, err)
			continue
		}
		if got := *back.Fields[1].WriteAs; got != w {
			t.Errorf("read back %+v, want %+v", got, w)
		}
	}
	old := []byte(valid)
	for _, cut := range []string{`
      "write_as": {
        "in": "engine.env",
        "path": "VLLM_USE_V2_MODEL_RUNNER"
      },`, `
      "write_as": {
        "in": "engine",
        "path": "kv_cache_dtype"
      },`, `
      "write_as": {
        "in": "derived",
        "from": "pool.role"
      },`} {
		old = bytes.Replace(old, []byte(cut), nil, 1)
	}
	if bytes.Contains(old, []byte("write_as")) {
		t.Fatal("the list still states write_as")
	}
	if _, err := Parse(old); err != nil {
		t.Errorf("a list without write_as: %v", err)
	}
}

func ExampleParse() {
	l, err := Parse([]byte(`{
  "kind": "FieldList",
  "engine": {"kind": "vllm", "version": "0.35.0"},
  "fields": [
    {"name": "max_num_seqs", "source": "config", "status": "modelled",
     "evidence": {"traces": ["oracle/traces/t2-basic.json"]},
     "value_classes": {"type": "numeric", "thresholds": [{"value": 1, "closed": "above"}], "covered_classes": [1]},
     "estimation": {"rule": "leave_unset"}}
  ]
}`))
	if err != nil {
		fmt.Println(err)
		return
	}
	for _, f := range l.Fields {
		fmt.Println(f.Name, f.Source, f.Status, f.Estimation.Rule)
	}
	// Output: max_num_seqs config modelled leave_unset
}
