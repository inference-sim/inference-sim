// Original to blis-vllm.

package lower

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

// EngramTable prices a row as head_dim FP8 bytes. At the pin a checkpoint can also store its
// Engram tables as packed MXFP4, head_dim / 2 bytes a row (engram_embed_quant,
// vllm/models/deepseek_v41/common/engram.py:219-233@3b3ffc97), which a deployment cannot state: it
// is the checkpoint's. LAW, the premise of pricing FP8 rows: no catalog checkpoint states an
// engram_embed_quant other than fp8. A catalog entry that breaks it fails here, and EngramTable
// must then take the row width.
func TestNoCatalogCheckpointStoresItsEngramTablesInAnotherFormat(t *testing.T) {
	files, err := filepath.Glob("../../../../substrate/catalog/models/*/config.json")
	if err != nil || len(files) == 0 {
		t.Fatalf("no catalog config.json found (%v)", err)
	}
	var walk func(path string, v any)
	walk = func(path string, v any) {
		switch x := v.(type) {
		case map[string]any:
			for k, e := range x {
				if k == "engram_embed_quant" && e != "fp8" {
					t.Errorf("%s states engram_embed_quant %v: EngramTable prices FP8 rows", path, e)
				}
				walk(path, e)
			}
		case []any:
			for _, e := range x {
				walk(path, e)
			}
		}
	}
	for _, f := range files {
		raw, err := os.ReadFile(f)
		if err != nil {
			t.Fatal(err)
		}
		var v any
		if err := json.Unmarshal(raw, &v); err != nil {
			t.Fatalf("%s: %v", f, err)
		}
		walk(f, v)
	}
}
