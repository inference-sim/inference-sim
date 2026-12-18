// Original to blis-vllm.

package vllm

import (
	"strings"
	"testing"
)

// A secondary tier's access_mode (9ae9c15c56) is parsed as OffloadAccessMode.from_config parses it
// (vllm/v1/kv_offload/config.py:26-43@3b3ffc97): unstated, null or readwrite in any case and
// spacing is the tier the engine runs, which loads and stores; read and write are refused as not
// modelled, and any other value is refused with vLLM's message. Each tier type takes the key.
func TestASecondaryTiersAccessModeIsReadAsVLLMReadsIt(t *testing.T) {
	for kind, tier := range map[string]func(string) string{
		"fs": func(k string) string {
			return strings.Replace(fsTier, "device_class: nvme_gen4", "device_class: nvme_gen4"+k, 1)
		},
		"obj": func(k string) string {
			return strings.Replace(objTier, "device_class: s3_store", "device_class: s3_store"+k, 1)
		},
		"p2p": func(k string) string { return p2pTier(5711, k) },
	} {
		for _, c := range []struct {
			extra, want string // want "" builds
		}{
			{"", ""},
			{", access_mode: null", ""},
			{", access_mode: readwrite", ""},
			{", access_mode: ' ReadWrite '", ""},
			{", access_mode: read", "not modelled"},
			{", access_mode: WRITE", "not modelled"},
			{", access_mode: both", "invalid access_mode"},
			{", access_mode: 5", "must be a string"},
		} {
			_, err := build(t, tier(c.extra))()
			switch {
			case c.want == "" && err != nil:
				t.Errorf("%s%s: refused: %v", kind, c.extra, err)
			case c.want != "" && (err == nil || !strings.Contains(err.Error(), c.want)):
				t.Errorf("%s%s: err %v, want one naming %q", kind, c.extra, err, c.want)
			}
		}
	}
}
