package lower

import (
	"errors"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/engines/sglang/config"
)

// SGLang validates removed options first (validate_removed_options is the first step of its pipeline,
// before the model is read): a launch naming a removed choice is refused with SGLang's own message
// whatever the model or the parallelism, so the refusal a scenario gets names the removed option and
// not a gap of the lowering behind it.
func TestRemovedOptionIsRefusedBeforeTheModelIsRead(t *testing.T) {
	block := "mem_fraction_static: 0.85\nattention_backend: tokenspeed_mla\n"
	unread := graph(t, "glm-5")
	unread.Global.Architecture = "AnArchitectureNoLoweringReads"
	cases := map[string]PoolInput{
		"an architecture the lowering does not read": {Deployment: pool(t, 8, block), Model: unread, Chip: h200(t)},
		"a model the lowering reads":                 {Deployment: pool(t, 8, block), Model: graph(t, "glm-5"), Chip: h200(t)},
	}
	pp := pool(t, 4, block)
	pp.Pools[0].Parallel.PP = 2
	cases["a parallelism the lowering does not read"] = PoolInput{Deployment: pp, Model: unread, Chip: h200(t)}
	for name, in := range cases {
		_, err := Resolve(in)
		var up *config.UpstreamRefusal
		if !errors.As(err, &up) || !strings.Contains(err.Error(), "tokenspeed_mla was removed in SGLang 1.0") {
			t.Errorf("%s: got %v, want SGLang's removed-option refusal", name, err)
		}
	}
}
