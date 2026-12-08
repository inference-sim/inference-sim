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
	"sort"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
)

var updateAttentionDomain = flag.Bool("update-attention-domain", false,
	"rewrite oracle/attnbackend/domain.json from the catalog")

// attentionDomainPath is the oracle's input, written from the catalog by this package's test.
var attentionDomainPath = filepath.Join("..", "..", "oracle", "attnbackend", "domain.json")

// attnShape is one attention layer shape of the domain: what attnQueryFor reads of a node.
type attnShape struct {
	HeadSize      int  `json:"head_size"`
	NumQHeads     int  `json:"num_q_heads"`
	NumKVHeads    int  `json:"num_kv_heads"`
	HasSink       bool `json:"has_sink"`
	SlidingWindow bool `json:"has_sliding_window"`
	UseMLA        bool `json:"use_mla"`
}

// attnDomain is domain.json: the shapes and the lists the oracle crosses them with.
type attnDomain struct {
	Shapes        []attnShape `json:"shapes"`
	Capabilities  []string    `json:"capabilities"`
	TP            []int       `json:"tp"`
	KVCacheDTypes []string    `json:"kv_cache_dtypes"`
	BlockSizes    []int       `json:"block_sizes"`
	Backends      []string    `json:"backends"`
}

// The domain the oracle records: every attention layer kind of every catalog model (its target and
// speculator layers, and each drafter's), on each catalog chip's compute capability, at the
// tensor-parallel widths the agreement cases use, under every cache dtype one of the three modelled
// backends lists (or "auto"), at every stated block size the agreement cases use and none, with
// each modelled backend stated and none (the automatic selection, for a non-latent layer).
var (
	attnDomainTP         = []int{1, 2, 4, 8, 16}
	attnDomainCacheDType = []string{"auto", "float16", "bfloat16", "fp8", "fp8_e4m3", "fp8_e5m2", "nvfp4"}
	attnDomainBlockSize  = []int{0, 16, 32, 64, 128, 256}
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
			for _, lk := range gc.LayerKinds {
				for _, n := range lk.Nodes {
					if !n.ReadsEngineKV() || n.AttentionKind.Sparse() {
						continue
					}
					s := attnShape{HeadSize: n.HeadDim, NumQHeads: n.NumQHeads, NumKVHeads: n.NumKVHeads,
						HasSink: n.Sinks, SlidingWindow: n.AttentionKind == model.AttentionSWA,
						UseMLA: n.AttentionKind.LatentKV()}
					k, _ := json.Marshal(s)
					nodes[string(k)] = n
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
	keys := make([]string, 0, len(nodes))
	for k := range nodes {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	seen := map[string]bool{}
	var out []attnQuery
	for _, k := range keys {
		n := nodes[k]
		var s attnShape
		_ = json.Unmarshal([]byte(k), &s)
		d.Shapes = append(d.Shapes, s)
		for _, c := range d.Capabilities {
			for _, tp := range d.TP {
				for _, kv := range d.KVCacheDTypes {
					for _, bs := range d.BlockSizes {
						for _, b := range d.Backends {
							q := attnQueryFor(n, c, tp, kv, bs, b)
							if b == "" && q.UseMLA {
								continue
							}
							if k := q.key(); !seen[k] {
								seen[k] = true
								out = append(out, q)
							}
						}
					}
				}
			}
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i].key() < out[j].key() })
	return d, out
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
