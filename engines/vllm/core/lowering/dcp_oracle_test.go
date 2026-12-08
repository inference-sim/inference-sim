package lowering

import (
	"encoding/json"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"

	"github.com/inference-sim/inference-sim/engines/vllm/core/vllmsettings"
	"github.com/inference-sim/inference-sim/engines/vllm/internal/testgz"
	"github.com/inference-sim/inference-sim/engines/vllm/internal/upstream"
)

// dcpOracle is vLLM's own start-up resolution of decode context parallelism at the engine's pinned
// commit (testdata/vllm_dcp.json, written by oracle/dcp/oracle.py, which runs vLLM's
// set_dcp_defaults, the models' configuration hooks, adjust_dcp_kv_cache_interleave_size,
// and validate_block_size unmodified; CI regenerates and compares it).
type dcpOracle struct {
	Commit   string `json:"commit"`
	Defaults []struct {
		Architecture  string  `json:"architecture"`
		TextModelType *string `json:"text_model_type"`
		Backend       *string `json:"dcp_comm_backend"`
		QReplicate    *bool   `json:"dcp_q_replicate"`
		PCP           int     `json:"pcp"`
		GotBackend    string  `json:"backend"`
		GotQReplicate bool    `json:"q_replicate"`
	} `json:"defaults"`
	Interleave []struct {
		DCP        int  `json:"dcp"`
		BlockSize  int  `json:"block_size"`
		Stated     *int `json:"stated_interleave"`
		Deprecated int  `json:"dcp_kv_cache_interleave_size"`
		Connector  struct {
			Name     *string  `json:"kv_connector"`
			Role     *string  `json:"kv_role"`
			Children []string `json:"children"`
		} `json:"connector"`
		Interleave int     `json:"interleave"`
		Refused    *string `json:"refused"`
	} `json:"interleave"`
}

func loadDCPOracle(t *testing.T) dcpOracle {
	t.Helper()
	raw, err := testgz.ReadFile("testdata/vllm_dcp.json")
	if err != nil {
		t.Fatal(err)
	}
	var o dcpOracle
	if err := json.Unmarshal(raw, &o); err != nil {
		t.Fatal(err)
	}
	if o.Commit != upstream.OracleCommit || len(o.Defaults) == 0 || len(o.Interleave) == 0 {
		t.Fatalf("testdata/vllm_dcp.json is not the DCP oracle's table at the engine's commit: %q", o.Commit)
	}
	return o
}

// The combine backend and query replication an engine runs are vLLM's: a model's hook chooses
// first, the stock defaults fill what is left, and a stated value is never replaced.
func TestDecodeContextDefaultsAreVLLMs(t *testing.T) {
	for _, c := range loadDCPOracle(t).Defaults {
		// The graph carries the architecture and whether its attention is latent; the Pixtral
		// wrapper's hook reads its text model's type, which only Mistral Large 4's latent text has.
		latent := c.TextModelType != nil && *c.TextModelType == "mistral_large_4"
		backend, q := dcpModelDefaults(c.Architecture, latent, c.PCP)
		if c.Backend != nil {
			backend = *c.Backend
		}
		if c.QReplicate != nil {
			q = *c.QReplicate
		}
		if backend != c.GotBackend || q != c.GotQReplicate {
			t.Errorf("%s (text %v) pcp %d, stated %v/%v: resolved %s/%v, vLLM resolves %s/%v",
				c.Architecture, deref(c.TextModelType), c.PCP, deref(c.Backend), c.QReplicate, backend, q, c.GotBackend, c.GotQReplicate)
		}
	}
}

// The interleave a deployment's engine runs, and whether it starts, are vLLM's, on every
// connector a deployment can state for a pool: no connector, a NIXL connector on a prefill or
// decode pool, an offload tier, and a MultiConnector pairing the two.
func TestDecodeContextInterleaveIsVLLMs(t *testing.T) {
	o := loadDCPOracle(t)
	cpu := &deployment.Offload{Connector: "OffloadingConnector", Tiers: []deployment.Tier{{Device: "cpu_dram", Bytes: 1}}}
	compared := 0
	for _, c := range o.Interleave {
		var pool deployment.Pool
		name, role := strOf(c.Connector.Name), strOf(c.Connector.Role)
		switch {
		case c.Connector.Name == nil:
			pool = deployment.Pool{Role: deployment.RoleColocated}
		case (name == "NixlConnector" || name == "NixlPullConnector") && role == "kv_producer":
			pool = deployment.Pool{Role: deployment.RolePrefill, PDTransfer: &deployment.PDTransfer{Connector: name}}
		case (name == "NixlConnector" || name == "NixlPullConnector") && role == "kv_consumer":
			pool = deployment.Pool{Role: deployment.RoleDecode, PDTransfer: &deployment.PDTransfer{Connector: name}}
		case name == "OffloadingConnector" && role == "kv_both":
			pool = deployment.Pool{Role: deployment.RoleColocated, Offload: cpu}
		case name == "MultiConnector" && len(c.Connector.Children) == 2:
			pool = deployment.Pool{Role: deployment.RolePrefill, Offload: cpu, PDTransfer: &deployment.PDTransfer{Connector: name}}
		default:
			continue // a combination a deployment cannot state (a role beside no deployment role, a push connector)
		}
		pool.Parallel.DCP = c.DCP
		dep := &deployment.Deployment{Pools: []deployment.Pool{pool}}
		s := vllmsettings.Settings{DCPKVCacheInterleaveSize: c.Deprecated}
		if c.Stated != nil {
			s.CPKVCacheInterleaveSize = *c.Stated
		}
		dc, _, err := resolveDecodeContext(decodeContextInput{pool: pool, settings: s, dep: dep, blockSize: c.BlockSize,
			blockFinal: true, architecture: "LlamaForCausalLM"})
		compared++
		if (err != nil) != (c.Refused != nil) {
			t.Errorf("dcp %d block %d stated %v deprecated %d on %s/%s: refused %v (%v), vLLM refuses %v (%s)",
				c.DCP, c.BlockSize, deref(c.Stated), c.Deprecated, name, role, err != nil, err, c.Refused != nil, deref(c.Refused))
			continue
		}
		if err == nil && c.DCP > 1 && dc.Interleave != c.Interleave {
			t.Errorf("dcp %d block %d stated %v deprecated %d on %s/%s: interleave %d, vLLM runs %d",
				c.DCP, c.BlockSize, deref(c.Stated), c.Deprecated, name, role, dc.Interleave, c.Interleave)
		}
	}
	if compared < 200 {
		t.Fatalf("compared %d interleave cases with vLLM's, want many more", compared)
	}
}

func strOf(p *string) string {
	if p == nil {
		return ""
	}
	return *p
}

func deref[T any](p *T) any {
	if p == nil {
		return nil
	}
	return *p
}
