// Original to blis-vllm.

package lowering

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"flag"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
)

var updateAttentionDomain = flag.Bool("update-attention-domain", false,
	"rewrite oracle/attnbackend/domain.json from the catalog")

// attentionDomainPath is the oracle's input, written from the catalog by this package's test.
var attentionDomainPath = filepath.Join("..", "..", "oracle", "attnbackend", "domain.json")

// The domain the oracle records: every attention layer kind of every catalog model (its target and
// speculator layers, and each drafter's), on each catalog chip's compute capability, at the
// tensor-parallel widths the agreement cases use, under every cache dtype one of the three modelled
// backends lists (or "auto"), at every stated block size the agreement cases use and none, with
// each modelled backend stated and none (the automatic selection, for a non-latent layer).
var (
	attnDomainTP         = []int{1, 2, 4, 8, 16}
	attnDomainCacheDType = []string{"auto", "float16", "bfloat16", "fp8", "fp8_e4m3", "fp8_e5m2", "nvfp4"}
	attnDomainBlockSize  = []int{0, 16, 32, 64, 128, 256}
	// A sparse-MLA layer adds the packed DeepSeek layouts its backends list.
	attnDomainSparseCacheDType = append(append([]string{}, attnDomainCacheDType...), "fp8_ds_mla", "nvfp4_ds_mla")
)

// attentionQueryDomain is the domain the table must answer, and its queries sorted by key.
func attentionQueryDomain(t *testing.T) (attnDomain, []attnQuery) {
	t.Helper()
	caps := map[string]bool{}
	for _, name := range data.Chips() {
		ch, err := data.Chip(name)
		if err != nil {
			t.Fatal(err)
		}
		if ch.ComputeCapability != "" {
			caps[ch.ComputeCapability] = true
		}
	}
	nodes := map[string]model.Node{}
	sparse := map[string]model.Node{}
	mla := map[string]model.Node{}
	// byConfig is the models of each model-keyed config: the backends read the config, not the model,
	// so the domain records each config once (attnShape.ConfigSHA256).
	byConfig := map[string][]string{}
	for _, name := range data.Models() {
		g, err := data.Model(name)
		if err != nil {
			t.Fatal(err)
		}
		for _, fam := range []int{0, 8, 9, 10, 12} {
			gc, err := g.ForCapability(fam)
			if err != nil {
				continue
			}
			selectorSparse := selectorSparseMLA(gc)
			for _, lk := range gc.LayerKinds {
				for _, n := range lk.Nodes {
					if selectorSparse && n.ReadsEngineKV() && n.AttentionKind == model.AttentionSparseMLA {
						s := attnShape{HeadSize: n.HeadDim, NumQHeads: n.NumQHeads, NumKVHeads: n.NumKVHeads,
							UseMLA: true, ConfigSHA256: configKey(g)}
						k, _ := json.Marshal(s)
						sparse[string(k)] = n
						byConfig[s.ConfigSHA256] = append(byConfig[s.ConfigSHA256], name)
						continue
					}
					if !n.ReadsEngineKV() || n.AttentionKind.Sparse() {
						continue
					}
					if n.AttentionKind.LatentKV() {
						s := attnShape{HeadSize: n.HeadDim, NumQHeads: n.NumQHeads, NumKVHeads: n.NumKVHeads,
							UseMLA: true, ConfigSHA256: configKey(g)}
						k, _ := json.Marshal(s)
						mla[string(k)] = n
						byConfig[s.ConfigSHA256] = append(byConfig[s.ConfigSHA256], name)
					}
					s := attnShape{HeadSize: n.HeadDim, NumQHeads: n.NumQHeads, NumKVHeads: n.NumKVHeads,
						HasSink: n.Sinks, SlidingWindow: n.AttentionKind == model.AttentionSWA,
						UseMLA: n.AttentionKind.LatentKV()}
					k, _ := json.Marshal(s)
					nodes[string(k)] = n
					// A non-causal drafter's dense layer is also built non-causal, with and without
					// adaptive verification (knownDrafterCausality, attnQuery).
					if c, ok := knownDrafterCausality[name]; ok && !c.Causal && !s.UseMLA {
						for _, adaptive := range []bool{false, true} {
							nc := s
							nc.NonCausal, nc.Adaptive = true, adaptive
							k, _ := json.Marshal(nc)
							nodes[string(k)] = n
						}
					}
				}
			}
		}
	}
	d := attnDomain{TP: attnDomainTP, KVCacheDTypes: attnDomainCacheDType, BlockSizes: attnDomainBlockSize,
		Backends: append([]string{""}, modelledAttentionBackends...)}
	for c := range caps {
		d.Capabilities = append(d.Capabilities, c)
	}
	sort.Strings(d.Capabilities)
	shapes := func(m map[string]model.Node) []attnShape {
		keys := make([]string, 0, len(m))
		for k := range m {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		out := make([]attnShape, 0, len(keys))
		for _, k := range keys {
			var s attnShape
			_ = json.Unmarshal([]byte(k), &s)
			out = append(out, s)
		}
		return out
	}
	d.Shapes = shapes(nodes)
	d.SparseKVCacheDTypes = attnDomainSparseCacheDType
	d.SparseBackends = append(append([]string{}, modelledAttentionBackends...), modelledSparseBackends...)
	recordedUnder := representativeModels(t, byConfig)
	keyed := func(m map[string]model.Node) []attnShape {
		out := shapes(m)
		for i := range out {
			out[i].Model = recordedUnder[out[i].ConfigSHA256]
		}
		return out
	}
	d.SparseShapes = keyed(sparse)
	d.MLABackends = []string{backendTokenSpeedMLA}
	d.MLAShapes = keyed(mla)
	return d, attentionQueries(d)
}

// configKey is the digest of the config.json g was derived from, or its name for a graph that states
// none, so a config is never shared by accident.
func configKey(g *model.Graph) string {
	if g.DerivedFrom.SHA256 != "" {
		return g.DerivedFrom.SHA256
	}
	return "model:" + g.Name
}

// representativeModels names the model each model-keyed config is recorded under: the one domain.json
// already names, while it is still a catalog model with that config, else the first by name. So adding a
// model whose config is in the catalog leaves the domain, and the table that answers it, unchanged.
func representativeModels(t *testing.T, byConfig map[string][]string) map[string]string {
	t.Helper()
	committed := map[string]string{}
	if raw, err := os.ReadFile(attentionDomainPath); err == nil {
		var d attnDomain
		if err := json.Unmarshal(raw, &d); err != nil {
			t.Fatal(err)
		}
		for _, s := range append(append([]attnShape{}, d.SparseShapes...), d.MLAShapes...) {
			committed[s.ConfigSHA256] = s.Model
		}
	}
	out := map[string]string{}
	for sha, models := range byConfig {
		sort.Strings(models)
		out[sha] = models[0]
		if c, ok := committed[sha]; ok && slices.Contains(models, c) {
			out[sha] = c
		}
	}
	return out
}

// The oracle's input is the catalog's domain, and the table answers exactly it: a model, chip or
// shape added to the catalog without re-running the oracle fails here, naming the command.
func TestAttentionBackendTableCoversTheCatalog(t *testing.T) {
	d, qs := attentionQueryDomain(t)
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetIndent("", " ")
	if err := enc.Encode(d); err != nil {
		t.Fatal(err)
	}
	if *updateAttentionDomain {
		if err := os.WriteFile(attentionDomainPath, buf.Bytes(), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	committed, err := os.ReadFile(attentionDomainPath)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(committed, buf.Bytes()) {
		t.Fatalf("%s is not the catalog's domain: run go test ./engines/vllm/core/lowering -run "+
			"TestAttentionBackendTableCoversTheCatalog -update-attention-domain, then the oracle "+
			"(oracle/attnbackend/oracle.py)", attentionDomainPath)
	}
	tab, err := readAttentionTable()
	if err != nil {
		t.Fatal(err)
	}
	if got, _ := json.Marshal(tab.Domain); !bytes.Equal(got, mustJSON(t, d)) {
		t.Fatal("attention_backends.json.gz holds another domain than the catalog's: re-run the oracle")
	}
	sum := sha256.Sum256(committed)
	if got := hex.EncodeToString(sum[:]); tab.DomainSHA256 != got {
		t.Fatalf("attention_backends.json.gz answers the domain of sha256 %s, and domain.json is %s: re-run the oracle",
			tab.DomainSHA256, got)
	}
	rows, err := attentionBackends()
	if err != nil {
		t.Fatal(err)
	}
	for _, q := range qs {
		if _, ok := rows[q.key()]; !ok {
			t.Fatalf("the table does not answer %s", q.key())
		}
	}
	if len(rows) != len(qs) {
		t.Errorf("the table holds %d rows for %d queries", len(rows), len(qs))
	}
}

func mustJSON(t *testing.T, v any) []byte {
	t.Helper()
	b, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

// Every catalog model's model-keyed layer (sparse-MLA, or latent for the backends of modelKeyed) reads
// a recorded row, under the model its config is recorded under, which shares its config.
func TestEveryModelKeyedLayerReadsARecordedRow(t *testing.T) {
	d, _ := attentionQueryDomain(t)
	rows, err := attentionBackends()
	if err != nil {
		t.Fatal(err)
	}
	checked := 0
	for _, name := range data.Models() {
		g, err := data.Model(name)
		if err != nil {
			t.Fatal(err)
		}
		for _, fam := range []int{0, 8, 9, 10, 12} {
			gc, err := g.ForCapability(fam)
			if err != nil {
				continue
			}
			selectorSparse := selectorSparseMLA(gc)
			for _, lk := range gc.LayerKinds {
				for _, n := range lk.Nodes {
					var backend string
					switch {
					case !n.ReadsEngineKV():
						continue
					case selectorSparse && n.AttentionKind == model.AttentionSparseMLA:
						backend = d.SparseBackends[0]
					case !n.AttentionKind.Sparse() && n.AttentionKind.LatentKV():
						backend = d.MLABackends[0]
					default:
						continue
					}
					rep := attentionConfigModel(g)
					if r, err := data.Model(rep); err != nil || configKey(r) != configKey(g) {
						t.Fatalf("%s reads the rows of %s, whose config is not its own", name, rep)
					}
					q := attnQueryFor(n, d.Capabilities[0], 1, "auto", 0, backend)
					q.Model = rep
					if _, ok := rows[q.key()]; !ok {
						t.Errorf("%s %s: the table does not answer %s", name, lk.ID, q.key())
					}
					checked++
				}
			}
		}
	}
	if checked == 0 {
		t.Fatal("no model-keyed layer was checked")
	}
}

// A model added with a config the domain already records leaves its row under the committed model,
// even when the new name sorts first, so the domain and the table that answers it are unchanged.
func TestRepresentativeModelStaysTheCommittedOne(t *testing.T) {
	raw, err := os.ReadFile(attentionDomainPath)
	if err != nil {
		t.Fatal(err)
	}
	var d attnDomain
	if err := json.Unmarshal(raw, &d); err != nil {
		t.Fatal(err)
	}
	s := d.MLAShapes[0]
	got := representativeModels(t, map[string][]string{s.ConfigSHA256: {s.Model, "0-sorts-first"},
		"fresh": {"b", "a"}})
	if got[s.ConfigSHA256] != s.Model {
		t.Errorf("the committed model %s was replaced by %s", s.Model, got[s.ConfigSHA256])
	}
	if got["fresh"] != "a" {
		t.Errorf("a config new to the domain is recorded under %s, want the first by name", got["fresh"])
	}
}
