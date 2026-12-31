package cmd

import (
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// p2pRun runs pd-p2p.yaml (two prefill nodes, one decode node, six requests) with the prefill pool at
// prefillTP and the decode pool at decodeTP, and returns the Result and stderr. variant "v1" runs the
// V1 model runner (enable_dbo makes the V2 runner unsupported), which vLLM has removed at 3b3ffc97
// (no vllm/v1/worker/gpu_model_runner.py) and which makes no layout agnostic; "mla" runs an MLA model, whose latent is replicated
// across the tensor-parallel ranks.
func p2pRun(t *testing.T, prefillTP, decodeTP, variant string, extra ...string) (capDoc, string) {
	t.Helper()
	dir := exampleVariant(t, "pd-p2p.yaml", "tp: 8", "tp: "+prefillTP)
	path := filepath.Join(dir, "pd-p2p.yaml")
	raw := readFile(t, path)
	i := strings.Index(raw, "  - role: decode")
	raw = raw[:i] + strings.Replace(raw[i:], "tp: 8", "tp: "+decodeTP, 1)
	switch variant {
	case "v1":
		raw = strings.ReplaceAll(raw, "      block_size: 16\n", "      block_size: 16\n      enable_dbo: true\n")
	case "mla":
		raw = strings.Replace(raw, "model: llama-3.1-70b-instruct", "model: deepseek-v2-lite", 1)
	}
	if err := os.WriteFile(path, []byte(raw), 0o644); err != nil {
		t.Fatal(err)
	}
	args := []string{"run", "--scenario", "pd-p2p.yaml", "--num-instances", "3", "--prefill-instances", "2",
		"--decode-instances", "1", "--rate", "2", "--num-requests", "6", "--seed", "1", "--scenarios", dir}
	stdout, stderr, err := runKernelCLI(t, append(args, extra...)...)
	if err != nil {
		t.Fatalf("p2p run tp %s/%s: %v\n%s", prefillTP, decodeTP, err, lastLines(stderr, 6))
	}
	return capDoc{t: t, stdout: stdout, doc: resultDoc(t, stdout)}, stderr
}

func pdLinks(d capDoc) map[string]bool {
	links := map[string]bool{}
	keysWithPrefix(d.doc, "link_peak_concurrent_transfers_", links)
	return links
}

// The Result's kv_transfer figures of a p2p run are the WRITEs that moved the prompts: the handoff
// itself is not a pull of the cluster's, so they were all zero (inference-sim#2220). Their sum is the
// WRITEs' summed duration, which the Result states beside them.
func TestP2PHandoffKVTransferReportsTheWrites(t *testing.T) {
	d, stderr := p2pRun(t, "4", "4", "", "--pd-transfer-contention")
	n := d.num("breakdowns.pd.kv_transfers")
	mean := d.num("breakdowns.pd.kv_transfer_mean_ms")
	if mean <= 0 {
		t.Fatalf("kv_transfer_mean_ms = %v, want the WRITEs' time", mean)
	}
	if total := d.num("breakdowns.pd.p2p_write_total_ms"); math.Abs(mean*n-total) > 0.01*total {
		t.Errorf("kv_transfer_mean_ms x kv_transfers = %.4f ms, the WRITEs' summed duration is %.4f ms", mean*n, total)
	}
	if w, h := d.num("breakdowns.pd.p2p_writes"), d.num("breakdowns.pd.p2p_handoffs"); w != h || h != 6 || d.num("breakdowns.pd.p2p_handoffs_without_write") != 0 {
		t.Errorf("%v WRITEs for %v handoffs (%v without), want one each of 6", w, h, d.num("breakdowns.pd.p2p_handoffs_without_write"))
	}
	if !pdLinks(d)["link_peak_concurrent_transfers_nic-egress-node-0"] {
		t.Errorf("the WRITE did not cross the prefill node's NIC: %v", pdLinks(d))
	}
	for link := range pdLinks(d) {
		if strings.Contains(link, "_nic-") {
			if peak := d.num("breakdowns.pd." + link); peak != 1 {
				t.Fatalf("%s: peak %v, want one WRITE at a time", link, peak)
			}
		}
	}
	if delay := d.num("breakdowns.pd.kv_transfer_queue_delay_mean_ms"); delay != 0 {
		t.Errorf("uncontended WRITEs report %v ms of queueing delay", delay)
	}
	if strings.Contains(stderr, "moved no KV") {
		t.Errorf("a run whose handoffs all moved KV warned: %s", lastLines(stderr, 3))
	}
}

func TestP2PWriteQueueDelayReportsWithoutPDPullContention(t *testing.T) {
	d, _ := p2pRun(t, "8", "8", "", "--rate", "100000")
	if d.num("breakdowns.pd.p2p_writes") != 6 {
		t.Fatal("fixture must complete six peer writes using the default flags")
	}
	if peak := d.num("breakdowns.pd.link_peak_concurrent_transfers_nic-ingress-node-2"); peak < 2 {
		t.Fatalf("fixture must share the decoder's NIC, got peak %v", peak)
	}
	if delay, ok := pdFigure(t, d.stdout, "kv_transfer_queue_delay_mean_ms"); !ok || delay <= 0 {
		t.Errorf("contending peer writes should report positive queueing delay, got %v (reported %t)", delay, ok)
	}
}

func TestP2PHandoffCutOffDuringWriteDoesNotWarnNoKV(t *testing.T) {
	// The first request has started its peer WRITE, but the horizon comes
	// before the write lands. Its NIC concurrency distinguishes this from
	// a handshake rejection where no write is started. The horizon is the write's start in this fixture's
	// timeline: 604 ms with vLLM's assumed 40 ms admission delay, 556 ms with the measured 16 ms (the
	// first handoff and its write both wait on the host, so the window moves by twice the 24 ms).
	d, stderr := p2pRun(t, "8", "8", "", "--horizon", "556000")
	if d.num("breakdowns.pd.p2p_handoffs") != 1 || d.num("breakdowns.pd.p2p_writes") != 0 {
		t.Fatal("fixture must stop one peer handoff before its write lands")
	}
	if !pdLinks(d)["link_peak_concurrent_transfers_nic-ingress-node-2"] {
		t.Fatal("fixture must stop after the write reaches the NIC")
	}
	if n := d.num("breakdowns.pd.p2p_handoffs_without_write"); n != 0 {
		t.Errorf("counted an unfinished peer write as a no-write handoff: %v", n)
	}
	if strings.Contains(stderr, "moved no KV") {
		t.Errorf("warned that no KV moved during an unfinished write: %s", lastLines(stderr, 5))
	}
}

// With pools of unequal tensor parallelism and a model that is not MLA, the p2p tier's connect
// handshake rejects the peer (its run config names the tensor-parallel size: at vLLM 3b3ffc97
// only canonical_layout makes a layout agnostic, offloading/config.py:200-247@3b3ffc97, and the
// engine does not model it), so vLLM, and the engine that reproduces it, go on without the prefill engine's KV: no WRITE is
// made and none can be priced. vLLM does not refuse the deployment, so neither does BLIS: the run
// says so (inference-sim#2214, #2220) instead of reporting an unpriced success. The V1 model runner,
// which once made the layout agnostic, is removed at the pin and makes no difference.
func TestP2PUnequalTPOfANonMLAModelSaysNoKVMoved(t *testing.T) {
	for _, variant := range []string{"", "v1"} {
		d, stderr := p2pRun(t, "4", "8", variant, "--pd-transfer-contention")
		if n, h := d.num("breakdowns.pd.p2p_handoffs_without_write"), d.num("breakdowns.pd.p2p_handoffs"); h != 6 || n != h {
			t.Errorf("%q: %v of %v p2p handoffs without a WRITE, want all 6", variant, n, h)
		}
		if d.num("breakdowns.pd.p2p_writes") != 0 {
			t.Errorf("%q: a rejected peer made %v WRITEs", variant, d.num("breakdowns.pd.p2p_writes"))
		}
		if n := d.num("breakdowns.pd.kv_transfers"); n != 0 {
			t.Errorf("%q: a run with no WRITEs reported %v KV transfers", variant, n)
		}
		if mean, ok := resultValue(d.doc, "breakdowns.pd.kv_transfer_mean_ms"); ok {
			t.Errorf("%q: a run with no WRITEs reported a transfer latency sample: %v", variant, mean)
		}
		if len(pdLinks(d)) == 0 {
			t.Errorf("%q: local CPU tier copies should still report peak link use", variant)
		}
		if hit := d.num("engine.cluster.p2p_tier_hit_rate"); hit != 0 {
			t.Errorf("%q: the decode engine reported a peer hit rate of %.3f although no KV moved", variant, hit)
		}
		if hit := d.num("breakdowns.pd.cpu_tier_hit_rate_decode"); hit != 0 {
			t.Errorf("%q: the decode engine reported a host hit rate of %.3f although no KV moved", variant, hit)
		}
		for _, want := range []string{"6 of 6 p2p handoffs moved no KV", "tp 4", "tp 8", "inference-sim#2214"} {
			if !strings.Contains(stderr, want) {
				t.Errorf("%q: stderr lacks %q: %s", variant, want, lastLines(stderr, 4))
			}
		}
	}
}

// Where the handshake succeeds (an MLA model on tensor-parallel-only pools: vLLM's replicated_layout,
// whose run config names no parallel size), the WRITE is priced over the NIC from the prefill node to
// the decode node whatever the tensor parallelism of either pool: unequal pools show the NIC links, a
// decode-side tier load and a transfer time, as equal pools do.
func TestP2PUnequalTPOfAnMLAModelPricesTheNICWrite(t *testing.T) {
	d, stderr := p2pRun(t, "4", "8", "mla")
	links := pdLinks(d)
	for _, l := range []string{"nic-egress-node-0", "nic-ingress-node-2", "tier-cpu_dram-from-node-2"} {
		if !links["link_peak_concurrent_transfers_"+l] {
			t.Errorf("unequal-TP p2p run has no %s link: %v", l, links)
		}
	}
	if d.num("breakdowns.pd.p2p_handoffs_without_write") != 0 || d.num("breakdowns.pd.kv_transfer_mean_ms") <= 0 {
		t.Errorf("handoffs without a WRITE: %v, kv_transfer_mean_ms %v", d.num("breakdowns.pd.p2p_handoffs_without_write"), d.num("breakdowns.pd.kv_transfer_mean_ms"))
	}
	// The peer supplies these blocks even though the decoder stages them in host memory.
	// The cluster counts lookups in both pools. Compare with the decode prompts alone.
	var prompt float64
	for _, row := range d.rows() {
		prompt += rowNum(row, "prompt_tokens")
		if rowNum(row, "cached_external_tokens") != 0 {
			t.Fatalf("a decode transfer leaked into the parent prefill row: %v", row)
		}
	}
	if peer := d.num("engine.cluster.prompt_tokens_cached_by_source.p2p"); prompt == 0 || peer < 0.9*prompt || peer > prompt {
		t.Errorf("the peer supplied %v of %v decode prompt tokens, want nearly all", peer, prompt)
	}
	if hit := d.num("breakdowns.pd.cpu_tier_hit_rate_decode"); hit != 0 {
		t.Errorf("the decode pool counted peer transfers as host hits: %v", hit)
	}
	if strings.Contains(stderr, "moved no KV") {
		t.Errorf("a run whose handoffs all moved KV warned: %s", lastLines(stderr, 3))
	}
}
