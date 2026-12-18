package main

import (
	"bytes"
	"compress/gzip"
	"crypto/sha256"
	"encoding/hex"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// exercise runs the validator against a root and returns its exit code and the two
// streams, so a test can assert both the scriptable code and the human-readable report.
func exercise(t *testing.T, root string) (int, string, string) {
	t.Helper()
	var out, errb bytes.Buffer
	code := run([]string{root}, &out, &errb)
	return code, out.String(), errb.String()
}

// catalogWith builds a throwaway catalog from a path->contents map and returns its root.
// An empty contents string creates the directory alone, which is how a test sets up a
// model entry that is missing its model.yaml.
func catalogWith(t *testing.T, files map[string]string) string {
	t.Helper()
	root := t.TempDir()
	for rel, body := range files {
		full := filepath.Join(root, rel)
		if body == "" {
			if err := os.MkdirAll(full, 0o700); err != nil {
				t.Fatalf("mkdir %s: %v", rel, err)
			}
			continue
		}
		if err := os.MkdirAll(filepath.Dir(full), 0o700); err != nil {
			t.Fatalf("mkdir for %s: %v", rel, err)
		}
		if err := os.WriteFile(full, []byte(body), 0o600); err != nil {
			t.Fatalf("write %s: %v", rel, err)
		}
	}
	return root
}

// Shared minimal fixtures for tests that build a model entry and want to isolate one
// failure: a well-formed model.yaml and a non-empty config.json object, so a test that is
// not about those files does not also trip their required-presence checks.
const (
	validModelYAML = `name: tiny-llm
source:
  provider: huggingface
  repo: example/Tiny-LLM
  revision: deadbeef
licence:
  id: Apache-2.0
  evidence: https://huggingface.co/example/Tiny-LLM/raw/deadbeef/README.md
`
	validConfigJSON = `{"hidden_size": 2048}
`
)

// TestRunValidCatalogValidatesEveryKind is the headline: the committed fixture catalog
// holds one of every artifact kind — a graph, a config.json, a model.yaml, a chip, a
// fabric, two storage tiers, a NESTED workload shape, and a licence registry with one
// measured run — and all of them must validate,
// with a zero exit and nothing on stderr. The workload fixture is deliberately the nested
// form; the live catalog's workloads are still flat (catalog #16), so this path is covered
// by a local fixture rather than the live tree.
func TestRunValidCatalogValidatesEveryKind(t *testing.T) {
	code, out, errb := exercise(t, filepath.Join("testdata", "catalog-ok"))
	if code != 0 {
		t.Fatalf("exit = %d, want 0\nstdout:\n%s\nstderr:\n%s", code, out, errb)
	}
	if errb != "" {
		t.Errorf("a clean catalog wrote to stderr:\n%s", errb)
	}
	// Every artifact kind must appear in the report, named, so a kind silently dropped
	// from the walk is caught here rather than by its absence going unnoticed. The two
	// model-dir files (config.json and model.yaml) and the graph all count, so a complete
	// entry contributes three artifacts.
	for _, want := range []string{
		"tiny-llm", "config.json", "h100", "ib-400g", "cpu_dram", "nvme_gen4", "chatbot",
		"measurements/sources.yaml", "EXACT/RESOLVED", "tiny-llm licence", "all 11 artifact(s) validate",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("report does not mention %q:\n%s", want, out)
		}
	}
}

// TestRunMissingArgument: the CLI takes exactly one root. No argument (or more than one)
// is a usage error, exit 2, distinct from a validation failure.
func TestRunMissingArgument(t *testing.T) {
	var out, errb bytes.Buffer
	if code := run(nil, &out, &errb); code != 2 {
		t.Fatalf("exit = %d, want 2", code)
	}
	if !strings.Contains(errb.String(), "usage") {
		t.Errorf("stderr should carry usage, got: %s", errb.String())
	}
}

// TestRunRootDoesNotExist: a mistyped path is a usage-level error (exit 2), not a report
// that zero artifacts validated.
func TestRunRootDoesNotExist(t *testing.T) {
	code, _, errb := exercise(t, filepath.Join(t.TempDir(), "nope"))
	if code != 2 {
		t.Fatalf("exit = %d, want 2", code)
	}
	if !strings.Contains(errb, "does not exist") {
		t.Errorf("stderr should explain the missing root, got: %s", errb)
	}
}

// TestRunNotACatalog: an existing directory with none of the catalog namespaces must fail
// loudly (exit 2) rather than report "all 0 artifacts validate" — the hole a mistyped but
// existing root would otherwise open.
func TestRunNotACatalog(t *testing.T) {
	code, _, errb := exercise(t, t.TempDir())
	if code != 2 {
		t.Fatalf("exit = %d, want 2", code)
	}
	if !strings.Contains(errb, "not a catalog") {
		t.Errorf("stderr should say it is not a catalog, got: %s", errb)
	}
}

// TestRunNamespacePresentButNoArtifacts: a directory that satisfies the namespace gate
// with only an empty (or optional) namespace — here an empty devices/ — validates nothing,
// and reporting "all 0 validate" with exit 0 would pass a non-catalog. A run that finds no
// artifact at all is a structural error (exit 2), not a success.
func TestRunNamespacePresentButNoArtifacts(t *testing.T) {
	root := catalogWith(t, map[string]string{
		"devices": "", // an empty devices/ directory: catalog-shaped, holds nothing
	})
	code, out, errb := exercise(t, root)
	if code != 2 {
		t.Fatalf("exit = %d, want 2\nstdout:\n%s\nstderr:\n%s", code, out, errb)
	}
	if !strings.Contains(errb, "no catalog artifacts") {
		t.Errorf("stderr should say nothing was found to validate, got: %s", errb)
	}
	if strings.Contains(out, "validate") {
		t.Errorf("stdout must not claim anything validated:\n%s", out)
	}
}

// TestRunModelNameMismatch: a model.yaml whose name disagrees with its directory is the
// identity failure the Python gate catches too; the Go gate must report it and exit 1.
func TestRunModelNameMismatch(t *testing.T) {
	root := catalogWith(t, map[string]string{
		"models/tiny-llm/config.json": validConfigJSON,
		"models/tiny-llm/model.yaml": `name: not-tiny
source:
  provider: huggingface
  repo: example/Tiny-LLM
  revision: deadbeef
licence:
  id: Apache-2.0
  evidence: https://huggingface.co/example/Tiny-LLM/raw/deadbeef/README.md
`,
	})
	code, _, errb := exercise(t, root)
	if code != 1 {
		t.Fatalf("exit = %d, want 1\nstderr:\n%s", code, errb)
	}
	if !strings.Contains(errb, "not-tiny") || !strings.Contains(errb, "tiny-llm") {
		t.Errorf("stderr should name both the claimed name and the directory, got: %s", errb)
	}
}

// TestRunMissingModelYaml: a model directory with its config.json but no model.yaml is an
// incomplete entry; the walk must report the absent model.yaml and exit 1, mirroring
// validate_models. (config.json is present here so the failure isolates to model.yaml.)
func TestRunMissingModelYaml(t *testing.T) {
	root := catalogWith(t, map[string]string{
		"models/orphan/config.json": validConfigJSON,
	})
	code, _, errb := exercise(t, root)
	if code != 1 {
		t.Fatalf("exit = %d, want 1\nstderr:\n%s", code, errb)
	}
	if !strings.Contains(errb, "orphan") || !strings.Contains(errb, "model.yaml") {
		t.Errorf("stderr should report the missing model.yaml, got: %s", errb)
	}
}

// TestRunMissingConfigJson: a model directory with its model.yaml but no config.json is an
// incomplete entry too — the verbatim vendor file is required, mirroring validate_models —
// so the walk reports the absence and exits 1.
func TestRunMissingConfigJson(t *testing.T) {
	root := catalogWith(t, map[string]string{
		"models/tiny-llm/model.yaml": validModelYAML,
	})
	code, _, errb := exercise(t, root)
	if code != 1 {
		t.Fatalf("exit = %d, want 1\nstderr:\n%s", code, errb)
	}
	if !strings.Contains(errb, "config.json") || !strings.Contains(errb, "needs config.json") {
		t.Errorf("stderr should report the missing config.json, got: %s", errb)
	}
}

// gzipped is body, gzip-compressed, as a string a catalog fixture can hold.
func gzipped(body string) string {
	var b bytes.Buffer
	w := gzip.NewWriter(&b)
	_, _ = w.Write([]byte(body))
	_ = w.Close()
	return b.String()
}

// A config.json over 1 MB is committed as config.json.gz (SUB-13). The entry passes when the
// gunzipped bytes are a valid config, fails when they are not, and fails when both forms are
// committed, so a plain copy cannot sit beside the compressed one unnoticed.
func TestRunConfigJsonCommittedGzipped(t *testing.T) {
	gz := gzipped
	for _, c := range []struct {
		name  string
		files map[string]string
		want  int
		msg   string
	}{
		{"valid", map[string]string{"models/tiny-llm/config.json.gz": gz(validConfigJSON)}, 0, ""},
		{"empty object", map[string]string{"models/tiny-llm/config.json.gz": gz("{}")}, 1, "non-empty JSON object"},
		{"not gzip", map[string]string{"models/tiny-llm/config.json.gz": "plain text"}, 1, "gzip"},
		{"both forms", map[string]string{"models/tiny-llm/config.json.gz": gz(validConfigJSON),
			"models/tiny-llm/config.json": validConfigJSON}, 1, "both plain and as config.json.gz"},
	} {
		t.Run(c.name, func(t *testing.T) {
			c.files["models/tiny-llm/model.yaml"] = validModelYAML
			code, out, errb := exercise(t, catalogWith(t, c.files))
			if code != c.want || !strings.Contains(out+errb, c.msg) {
				t.Fatalf("exit %d, want %d with %q in:\n%s\n%s", code, c.want, c.msg, out, errb)
			}
		})
	}
}

// TestRunMalformedConfigJson covers validate_models' structural config.json failure modes:
// an empty object and a valid-JSON-but-not-an-object both fail as "not a non-empty JSON
// object", and malformed JSON fails as a parse error. All exit 1.
func TestRunMalformedConfigJson(t *testing.T) {
	cases := []struct {
		name string
		body string
		want string
	}{
		{"empty object", "{}\n", "non-empty JSON object"},
		{"valid JSON but not an object", "[1, 2, 3]\n", "non-empty JSON object"},
		{"malformed JSON", "{not json\n", "invalid JSON"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			root := catalogWith(t, map[string]string{
				"models/tiny-llm/model.yaml":  validModelYAML,
				"models/tiny-llm/config.json": c.body,
			})
			code, _, errb := exercise(t, root)
			if code != 1 {
				t.Fatalf("exit = %d, want 1\nstderr:\n%s", code, errb)
			}
			if !strings.Contains(errb, "config.json") || !strings.Contains(errb, c.want) {
				t.Errorf("stderr should report the config.json fault %q, got: %s", c.want, errb)
			}
		})
	}
}

// TestRunMalformedChip: a chip that loads but fails validation (a non-positive datasheet
// figure) must be reported with its field and exit 1 — the coverage this CLI adds over a
// graph-only gate.
func TestRunMalformedChip(t *testing.T) {
	root := catalogWith(t, map[string]string{
		"hardware/h100.yaml": `Provenance: vendor_spec
TFlopsPeak: 0
BwPeakTBs: 3.35
MemoryGiB: 80.0
IntraNodeBwGBps: 450
`,
	})
	code, _, errb := exercise(t, root)
	if code != 1 {
		t.Fatalf("exit = %d, want 1\nstderr:\n%s", code, errb)
	}
	if !strings.Contains(errb, "TFlopsPeak") {
		t.Errorf("stderr should name the offending field, got: %s", errb)
	}
}

// TestRunHardwareInvariants pins the schema-structural hardware/networks invariants
// restored in #32 — the dimensionless-field ban, required/positive SMCount, and the
// non-finite check on chips and fabrics — each a malformed edit the deleted blis-catalog
// validate_catalog.py rejected and the Go gate once silently accepted. (The fourth gap in
// #32, the SM-count citation, is a catalog-provenance policy deliberately not enforced
// here; see spec/hardware/hardware.go and the README.) Each case applies one mutation to
// an otherwise-clean chip or fabric and asserts the run fails (exit 1) and names the
// offending field.
func TestRunHardwareInvariants(t *testing.T) {
	// cleanChip is a well-formed h100 the cases mutate one line at a time. Kept consistent
	// with cleanChipYAML in spec/hardware/validate_test.go (its unit-level counterpart);
	// the two are in different packages and so cannot share one literal, and both must
	// gain any field this schema makes newly required.
	const cleanChip = `Provenance: vendor_spec
TFlopsPeak: 989.5
TFlopsFP8: 1979.0
BwPeakTBs: 3.35
MemoryGiB: 80.0
IntraNodeBwGBps: 450
SMCount: 132
`
	cases := []struct {
		name string
		file string // "hardware/h100.yaml" or "networks/ib-400g.yaml"
		body string
		want string // a substring the stderr report must contain
	}{
		// A dimensionless factor hidden under an underscore must fail as an unknown
		// field, not be stripped as a comment. (A bare `mfu` already failed; the gap was
		// specifically the underscore-hidden form.)
		{"underscore-hidden dimensionless field", "hardware/h100.yaml",
			cleanChip + "_mfu: 0.85\n", "_mfu"},
		// A chip with no SMCount at all is rejected: the field is required and positive.
		{"missing SMCount", "hardware/h100.yaml", `Provenance: vendor_spec
TFlopsPeak: 989.5
TFlopsFP8: 1979.0
BwPeakTBs: 3.35
MemoryGiB: 80.0
IntraNodeBwGBps: 450
`, "SMCount"},
		// A non-finite datasheet figure on a chip is refused when the file is decoded,
		// naming the field (SUB-12).
		{"NaN chip bandwidth", "hardware/h100.yaml", `Provenance: vendor_spec
TFlopsPeak: 989.5
TFlopsFP8: 1979.0
BwPeakTBs: .nan
MemoryGiB: 80.0
IntraNodeBwGBps: 450
SMCount: 132
`, "BwPeakTBs"},
		// A non-finite inter-node bandwidth on a fabric is refused the same way.
		{"NaN fabric bandwidth", "networks/ib-400g.yaml",
			"Provenance: vendor_spec\nInterNodeBwGBps: .nan\n", "InterNodeBwGBps"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			root := catalogWith(t, map[string]string{c.file: c.body})
			code, _, errb := exercise(t, root)
			if code != 1 {
				t.Fatalf("exit = %d, want 1\nstderr:\n%s", code, errb)
			}
			if !strings.Contains(errb, c.want) {
				t.Errorf("stderr should name %q, got: %s", c.want, errb)
			}
		})
	}
}

// TestRunMalformedFabric: a fabric that loads but fails validation (a non-positive
// inter-node bandwidth) must be reported with its field and exit 1 — the networks path is
// new coverage, so a negative test pins that its failures bubble up.
func TestRunMalformedFabric(t *testing.T) {
	root := catalogWith(t, map[string]string{
		"networks/ib-400g.yaml": `Provenance: vendor_spec
InterNodeBwGBps: 0
`,
	})
	code, _, errb := exercise(t, root)
	if code != 1 {
		t.Fatalf("exit = %d, want 1\nstderr:\n%s", code, errb)
	}
	if !strings.Contains(errb, "InterNodeBwGBps") {
		t.Errorf("stderr should name the offending field, got: %s", errb)
	}
}

// TestRunStorageTierWithARateIsRefused: a tier that states a rate or a latency is refused,
// named by tier and by key, and the message says where the value goes (SUB-18): a fitted or
// assumed value is a coefficient, so the catalog does not hold it.
func TestRunStorageTierWithARateIsRefused(t *testing.T) {
	for _, key := range []string{"read_bandwidth_mb_s", "write_bandwidth_mb_s", "base_latency_us"} {
		root := catalogWith(t, map[string]string{
			"devices/storage.yaml": "cpu_dram: {" + key + ": 2.0e4}\n",
		})
		code, _, errb := exercise(t, root)
		if code != 1 {
			t.Fatalf("%s: exit = %d, want 1\nstderr:\n%s", key, code, errb)
		}
		if !strings.Contains(errb, key) || !strings.Contains(errb, "coefficient registry") {
			t.Errorf("%s: stderr should name the key and say the value belongs in the registry, got: %s", key, errb)
		}
	}
}

// TestRunMalformedStorageDevice: a storage tier whose name cannot be the middle of a
// coefficient name must be reported, named by tier, and exit 1.
func TestRunMalformedStorageDevice(t *testing.T) {
	root := catalogWith(t, map[string]string{
		"devices/storage.yaml": "Bad-Tier: {_comment: x}\n",
	})
	code, _, errb := exercise(t, root)
	if code != 1 {
		t.Fatalf("exit = %d, want 1\nstderr:\n%s", code, errb)
	}
	if !strings.Contains(errb, "Bad-Tier") || !strings.Contains(errb, "lower-case") {
		t.Errorf("stderr should name the tier and the rule, got: %s", errb)
	}
}

// TestRunFlatWorkloadIsRejected pins the behaviour the task calls out: the live catalog's
// workloads are still FLAT, and a flat file is not a Shape, so the strict loader rejects
// it and the run exits 1. This is EXPECTED until catalog #16 migrates the workloads to the
// nested form; it is pinned so the rejection is a known, tested state rather than a
// surprise.
//
// Cross-repo ordering (this schema-side change does not and cannot enforce it; issue #22's
// scope note leaves wiring to blis-catalog): the nested-workload migration (catalog #16)
// must land BEFORE this binary is wired into blis-catalog's CI (blis-catalog #14), so the
// gate never runs against the flat workloads it is designed to reject. Running the
// validator over today's live catalog therefore exits 1 on exactly these four workload
// files and nothing else — the expected pre-#16 state.
func TestRunFlatWorkloadIsRejected(t *testing.T) {
	root := catalogWith(t, map[string]string{
		"workloads/chatbot.yaml": `prefix_tokens: 0
prompt_tokens: 256
output_tokens: 256
`,
	})
	code, _, errb := exercise(t, root)
	if code != 1 {
		t.Fatalf("exit = %d, want 1\nstderr:\n%s", code, errb)
	}
	if !strings.Contains(errb, "chatbot") {
		t.Errorf("stderr should name the rejected workload file, got: %s", errb)
	}
}

// TestRunUnreadableNamespaceIsReported: an existing but unreadable namespace directory
// must not pass silently. filepath.Glob swallows a directory read error and returns no
// paths, which would let the run report "all N validate" with the namespace unchecked; the
// os.ReadDir-based discovery surfaces the error as a failure and exits 1.
func TestRunUnreadableNamespaceIsReported(t *testing.T) {
	if os.Geteuid() == 0 {
		t.Skip("running as root bypasses directory permissions, so an unreadable dir cannot be exercised")
	}
	root := catalogWith(t, map[string]string{
		"hardware/h100.yaml": `Provenance: vendor_spec
TFlopsPeak: 989.5
BwPeakTBs: 3.35
MemoryGiB: 80.0
IntraNodeBwGBps: 450
`,
		"networks/ib-400g.yaml": `Provenance: vendor_spec
InterNodeBwGBps: 50
`,
	})
	nsdir := filepath.Join(root, "networks")
	if err := os.Chmod(nsdir, 0o000); err != nil {
		t.Fatalf("chmod: %v", err)
	}
	// Restore read/exec before TempDir's RemoveAll runs (LIFO: this fires first).
	t.Cleanup(func() { _ = os.Chmod(nsdir, 0o700) })

	code, out, errb := exercise(t, root)
	if code != 1 {
		t.Fatalf("exit = %d, want 1 (an unreadable namespace must not pass)\nstdout:\n%s\nstderr:\n%s", code, out, errb)
	}
	if !strings.Contains(errb, "networks") {
		t.Errorf("stderr should report the unreadable namespace, got: %s", errb)
	}
}

// TestRunInvalidGraph: a graph that parses but fails schema validation (here, a cyclic
// layer DAG) must be reported and exit 1 — the original coverage, still working after the
// walk was broadened.
func TestRunInvalidGraph(t *testing.T) {
	root := catalogWith(t, map[string]string{
		"models/tiny-llm/config.json": validConfigJSON,
		"models/tiny-llm/model.yaml":  validModelYAML,
		"models/tiny-llm/graph.yaml": `kind: ModelGraph
name: tiny-llm
derived_from:
  format: hf_config_json
  path: config.json
  sha256: dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd
  deriver_version: 1
global:
  hidden_size: 2048
  vocab_size: 32000
  weight_dtype: bf16
layer_kinds:
  - id: dense
    nodes:
      - {op: Elementwise, role: a}
      - {op: Elementwise, role: b}
    edges: [[0, 1], [1, 0]]
stack:
  pattern: [dense]
  repeat: 1
`,
	})
	code, _, errb := exercise(t, root)
	if code != 1 {
		t.Fatalf("exit = %d, want 1\nstderr:\n%s", code, errb)
	}
	if !strings.Contains(errb, "cyclic") {
		t.Errorf("stderr should report the cycle, got: %s", errb)
	}
}

const replayWorkload = `_comment: the 256k AgentX corpus
replay:
  scenario: inferencex-agentx-mvp
  harness_version: 0.12.0
  corpus:
    loader: semianalysis_cc_traces_weka_062126_256k
    format: weka-trace-v7
    encoding: jsonl
    source: {huggingface: semianalysisai/cc-traces-weka-062126-256k, revision: 8fecd2fc}
    sha256: e39cd2ff3eba21d4a3664be51da743ac3d2149a1933898cafc7bfeac8147eeef
  category: coding
  thinking: "on"
`

// A workloads/ file whose top-level key is replay: is validated as a replay workload, and
// one the scenario's validator would refuse fails the run.
func TestRunReplayWorkload(t *testing.T) {
	code, out, errb := exercise(t, catalogWith(t, map[string]string{"workloads/agentx.yaml": replayWorkload}))
	if code != 0 || !strings.Contains(out, "replay inferencex-agentx-mvp") {
		t.Fatalf("exit = %d\nstdout:\n%s\nstderr:\n%s", code, out, errb)
	}
	bad := strings.Replace(replayWorkload, "  category: coding\n", "  cache_bust: every_turn\n", 1)
	code, _, errb = exercise(t, catalogWith(t, map[string]string{"workloads/agentx.yaml": bad}))
	if code != 1 || !strings.Contains(errb, "cache_bust") {
		t.Fatalf("exit = %d, want 1 for a refused cache_bust\nstderr:\n%s", code, errb)
	}
	lanes := strings.Replace(replayWorkload, "  category: coding\n", "  concurrency: 8\n", 1)
	code, _, errb = exercise(t, catalogWith(t, map[string]string{"workloads/agentx.yaml": lanes}))
	if code != 1 || !strings.Contains(errb, "concurrency") {
		t.Fatalf("exit = %d, want 1 for a catalog entry stating concurrency\nstderr:\n%s", code, errb)
	}
}

// A catalog's committed measurements must be redistributable: a run whose licence is
// unverified fails the catalog even though it is well formed.
func TestRunRefusesAnUnredistributableMeasurement(t *testing.T) {
	ok := filepath.Join("testdata", "catalog-ok", "measurements")
	sources, err := os.ReadFile(filepath.Join(ok, "sources.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	runBody, err := os.ReadFile(filepath.Join(ok, "synthetic-fixture", "synthetic-h100-tp4.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	moved := strings.Replace(string(runBody), "license_ref: synthetic-fixture", "license_ref: hud", 1)
	moved = strings.Replace(moved, "verdict: EXACT\nresolution: RESOLVED\n", "verdict: PARTIAL\n", 1)
	root := catalogWith(t, map[string]string{
		"measurements/sources.yaml":                string(sources),
		"measurements/hud/synthetic-h100-tp4.yaml": moved,
	})
	code, _, errb := exercise(t, root)
	if code != 1 || !strings.Contains(errb, "does not permit redistribution") {
		t.Fatalf("exit = %d, want 1 with a redistribution refusal; stderr:\n%s", code, errb)
	}
}

// X12: a committed config.json needs an allow-listed licence, and, unless its licence is
// the repository's own Apache-2.0, an entry in licences/index.yaml whose texts are committed
// with the hashes recorded and whose notice sentence NOTICE carries; a model pinned by hash
// commits no config.json. Each failing case is a known-bad catalog (X18).
func TestRunLicenceCheck(t *testing.T) {
	model := func(lic string, extra string) string {
		return "name: tiny-llm\nsource:\n  provider: huggingface\n  repo: example/Tiny-LLM\n  revision: deadbeef\n" +
			"licence:\n  id: " + lic + "\n  evidence: https://huggingface.co/example/Tiny-LLM/raw/deadbeef/README.md\n" + extra
	}
	const (
		text     = "Example Licence\n\nKeep this notice: \"Tiny is licensed under the\nExample Licence.\"\n"
		notice   = "Tiny is licensed under the Example Licence."
		pin      = "config:\n  sha256: " + "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef" + "\n"
		source   = "https://huggingface.co/example/Tiny-LLM/raw/deadbeef/LICENSE"
		licences = "licences/"
	)
	sum := sha256.Sum256([]byte(text))
	sha := hex.EncodeToString(sum[:])
	index := func(model, lic, file, src, hash, note string) string {
		s := "models:\n  - model: " + model + "\n    licence: " + lic + "\n    texts:\n      - file: " + file +
			"\n        source: " + src + "\n        sha256: " + hash + "\n"
		if note != "" {
			s += "    notice: \"" + note + "\"\n"
		}
		return s
	}
	good := func() map[string]string {
		return map[string]string{
			"models/tiny-llm/config.json":      validConfigJSON,
			"models/tiny-llm/model.yaml":       model("LicenseRef-llama2", ""),
			licences + "index.yaml":            index("tiny-llm", "LicenseRef-llama2", "LicenseRef-llama2.txt", source, sha, notice),
			licences + "LicenseRef-llama2.txt": text,
			"NOTICE":                           "Third-party files.\n\n" + notice + "\n",
		}
	}
	with := func(edit func(map[string]string)) map[string]string {
		f := good()
		edit(f)
		return f
	}
	cases := []struct {
		name  string
		files map[string]string
		code  int
		want  string
	}{
		{"own licence, no entry", map[string]string{"models/tiny-llm/config.json": validConfigJSON, "models/tiny-llm/model.yaml": model("Apache-2.0", "")}, 0, "tiny-llm licence"},
		{"listed with text and notice", good(), 0, "LicenseRef-llama2, text LicenseRef-llama2.txt"},
		{"not allowed", map[string]string{"models/tiny-llm/config.json": validConfigJSON, "models/tiny-llm/model.yaml": model("LicenseRef-proprietary", "")}, 1, "take the derived-only path"},
		{"allowed, no entry", with(func(f map[string]string) {
			delete(f, licences+"index.yaml")
			delete(f, licences+"LicenseRef-llama2.txt")
		}), 1, "has no entry in licences/index.yaml"},
		// A config.json committed gzipped (SUB-13) is as committed as the plain file: the licence rule applies.
		{"gzipped, not allowed", map[string]string{"models/tiny-llm/config.json.gz": gzipped(validConfigJSON), "models/tiny-llm/model.yaml": model("LicenseRef-proprietary", "")}, 1, "take the derived-only path"},
		{"gzipped, MIT, no entry", map[string]string{"models/tiny-llm/config.json.gz": gzipped(validConfigJSON), "models/tiny-llm/model.yaml": model("MIT", "")}, 1, "has no entry in licences/index.yaml"},
		{"MIT, no entry", map[string]string{"models/tiny-llm/config.json": validConfigJSON, "models/tiny-llm/model.yaml": model("MIT", "")}, 1, "has no entry in licences/index.yaml"},
		{"entry under another licence", with(func(f map[string]string) {
			f[licences+"index.yaml"] = index("tiny-llm", "LicenseRef-llama3.1", "LicenseRef-llama2.txt", source, sha, notice)
		}), 1, "lists LicenseRef-llama3.1"},
		{"text missing", with(func(f map[string]string) { delete(f, licences+"LicenseRef-llama2.txt") }), 1, "licences/LicenseRef-llama2.txt is missing"},
		{"text hashes wrong", with(func(f map[string]string) { f[licences+"LicenseRef-llama2.txt"] = text + "edited\n" }), 1, "but the index records " + sha},
		{"source not at the pinned revision", with(func(f map[string]string) {
			f[licences+"index.yaml"] = index("tiny-llm", "LicenseRef-llama2", "LicenseRef-llama2.txt", "https://huggingface.co/example/Tiny-LLM/raw/main/LICENSE", sha, notice)
		}), 1, "does not name the pinned revision"},
		{"notice not in NOTICE", with(func(f map[string]string) { f["NOTICE"] = "Third-party files.\n" }), 1, "is not in NOTICE"},
		{"notice not in its text", with(func(f map[string]string) {
			f[licences+"index.yaml"] = index("tiny-llm", "LicenseRef-llama2", "LicenseRef-llama2.txt", source, sha, "Something else.")
			f["NOTICE"] += "Something else.\n"
		}), 1, "is not in its licence text"},
		{"entry names no model", with(func(f map[string]string) {
			f[licences+"index.yaml"] += strings.TrimPrefix(index("gone", "MIT", "LicenseRef-llama2.txt", source, sha, ""), "models:\n")
		}), 1, "lists gone, which is not a model"},
		{"entry for a model that commits no config.json", with(func(f map[string]string) {
			delete(f, "models/tiny-llm/config.json")
			f["models/tiny-llm/model.yaml"] = model("LicenseRef-llama2", pin)
		}), 1, "commits no config.json; remove the entry"},
		{"text no entry names", with(func(f map[string]string) { f[licences+"stray.txt"] = "x\n" }), 1, "no entry in licences/index.yaml names this file"},
		{"unknown index key", with(func(f map[string]string) { f[licences+"index.yaml"] = "pending: []\n" }), 1, "field pending not found"},
		{"pinned by hash", map[string]string{"models/tiny-llm/model.yaml": model("LicenseRef-proprietary", pin)}, 0, "not committed; pinned by sha256"},
		{"pinned and committed", map[string]string{"models/tiny-llm/config.json": validConfigJSON, "models/tiny-llm/model.yaml": model("LicenseRef-proprietary", pin)}, 1, "commit one or the other"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			code, out, errb := exercise(t, catalogWith(t, c.files))
			if code != c.code || !strings.Contains(out+errb, c.want) {
				t.Fatalf("exit %d (want %d), want %q in:\n%s\n%s", code, c.code, c.want, out, errb)
			}
		})
	}
}

// X12: the licence rule lives here, not in the loader. A model.yaml with no licence record, or
// with an invalid or placeholder one, fails the validator, which names the licence and X12.
func TestRunRequiresALicenceRecord(t *testing.T) {
	const head = "name: tiny-llm\nsource:\n  provider: huggingface\n  repo: example/Tiny-LLM\n  revision: deadbeef\n"
	const ev = "  evidence: https://huggingface.co/example/Tiny-LLM/raw/deadbeef/README.md\n"
	for _, c := range []struct{ name, tail, want string }{
		{"no licence", "", "licence: required: a model entry records its config.json's licence (X12)"},
		{"placeholder", "licence:\n  id: LicenseRef-other\n" + ev, "names no licence text"},
		{"bad id", "licence:\n  id: Llama 2\n" + ev, "is not an SPDX identifier"},
		{"unpinned", "licence:\n  id: Apache-2.0\n  evidence: https://huggingface.co/example/Tiny-LLM/raw/main/README.md\n", "does not name the pinned revision"},
	} {
		t.Run(c.name, func(t *testing.T) {
			root := catalogWith(t, map[string]string{
				"models/tiny-llm/config.json": validConfigJSON,
				"models/tiny-llm/model.yaml":  head + c.tail,
			})
			code, out, errb := exercise(t, root)
			if code != 1 || !strings.Contains(out+errb, c.want) {
				t.Fatalf("exit %d, want 1 with %q in:\n%s\n%s", code, c.want, out, errb)
			}
		})
	}
}

// X12: the project's own committed catalog passes the validator, licence rule included.
func TestRunTheCommittedCatalogPasses(t *testing.T) {
	code, out, errb := exercise(t, filepath.Join("..", "..", "..", "catalog"))
	if code != 0 {
		t.Fatalf("the committed catalog fails validate-catalog (exit %d):\n%s\n%s", code, out, errb)
	}
}

const routerEntry = `kind: RouterMapping
router: acme
mode: round-robin
revisions: [aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa]
policy: round-robin
reason: both rotate over the workers
difference:
  - {aspect: counter, text: x, evidence: [0, 2]}
bound:
  evidence: {file: registry/docs/x.csv, sha256: cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc, producer: acme/sim, commit: dddddddddddddddddddddddddddddddddddddddd, command: run}
  ratios:
    - metric: ttft_p50_ms
      against: [random-picker]
      regime: {workload: balanced, concurrencies: [16, 64], model: m, hardware: h, engine_version: "0.35.0", fabric: ib-400g, prefill: {tp: 1, pp: 1, dp: 1, expert_parallel: false}, decode: {tp: 4, pp: 1, dp: 1, expert_parallel: true}, shapes: [1P1D]}
      max_ratio: 1.1
  not_measured: [x]
evidence:
  - {side: router, field: mode, repository: acme/router, commit: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa, path: a.go, lines: "1-2", claim: x}
  - {side: router, field: policy, repository: acme/router, commit: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa, path: a.go, lines: "3", claim: x}
  - {side: llm-d, field: policy, repository: inference-sim/llm-d-router, commit: bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb, path: pkg/epp/framework/plugins/scheduling/picker/maxscore/picker.go, lines: "5", claim: x}
`

// The router table is checked: an entry with evidence passes, one without evidence or with a
// policy llm-d's router does not offer is refused, and so is one router mode mapped twice.
func TestRouterEntriesAreChecked(t *testing.T) {
	code, out, errb := exercise(t, catalogWith(t, map[string]string{"routers/acme-round-robin.yaml": routerEntry}))
	if code != 0 || !strings.Contains(out, "acme-round-robin") {
		t.Fatalf("a valid entry: code %d\n%s\n%s", code, out, errb)
	}
	noEvidence := routerEntry[:strings.LastIndex(routerEntry, "\nevidence:\n")+1] + "evidence: []\n"
	code, _, errb = exercise(t, catalogWith(t, map[string]string{"routers/acme-round-robin.yaml": noEvidence}))
	if code != 1 || !strings.Contains(errb, "added only with evidence") {
		t.Errorf("no evidence: code %d, want 1 naming the rule:\n%s", code, errb)
	}
	noBound := strings.Replace(routerEntry, "bound:", "unbound:", 1)
	code, _, errb = exercise(t, catalogWith(t, map[string]string{"routers/acme-round-robin.yaml": noBound}))
	if code != 1 || !strings.Contains(errb, "unbound") {
		t.Errorf("a key the entry does not have: code %d\n%s", code, errb)
	}
	badPolicy := strings.Replace(routerEntry, "policy: round-robin\nreason", "policy: kv-aware\nreason", 1)
	code, _, errb = exercise(t, catalogWith(t, map[string]string{"routers/acme-round-robin.yaml": badPolicy}))
	if code != 1 || !strings.Contains(errb, "not a policy llm-d's router offers") {
		t.Errorf("a policy llm-d does not offer: code %d\n%s", code, errb)
	}
	code, _, errb = exercise(t, catalogWith(t, map[string]string{
		"routers/acme-round-robin.yaml": routerEntry, "routers/acme-rr-again.yaml": routerEntry}))
	if code != 1 || !strings.Contains(errb, "acme-rr-again") || !strings.Contains(errb, `make its name "acme-round-robin"`) {
		t.Errorf("one router mode mapped twice: code %d\n%s", code, errb)
	}
	unknownKey := strings.Replace(routerEntry, "mode: round-robin\n", "mode: round-robin\ncolour: red\n", 1)
	code, _, errb = exercise(t, catalogWith(t, map[string]string{"routers/acme-round-robin.yaml": unknownKey}))
	if code != 1 || !strings.Contains(errb, "colour") {
		t.Errorf("an unknown key: code %d\n%s", code, errb)
	}
}
