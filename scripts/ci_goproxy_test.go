package scripts_test

import (
	"testing"

	"gopkg.in/yaml.v3"
)

// Reusable workflows do not inherit the caller's env. Each needs the pipe to
// fall back to the module origin even when the proxy drops the connection (#3018).
func TestCIGoProxyFallback(t *testing.T) {
	t.Parallel()
	const want = "https://proxy.golang.org|direct"
	for _, name := range []string{"ci.yml", "shared-pr-checks.yml", "oracle-vllm.yml", "oracle-sglang.yml"} {
		t.Run(name, func(t *testing.T) {
			var wf struct {
				Env map[string]string `yaml:"env"`
			}
			if err := yaml.Unmarshal([]byte(readWorkflow(t, name)), &wf); err != nil {
				t.Fatal(err)
			}
			if got := wf.Env["GOPROXY"]; got != want {
				t.Errorf("workflow env.GOPROXY = %q, want %q", got, want)
			}
		})
	}
}
