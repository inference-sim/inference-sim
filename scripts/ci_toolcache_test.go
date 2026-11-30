package scripts

import (
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

// A scale set that seeds the tool cache with Go seeds the toolchain substrate/contracts/toolchain
// names: any other version is one setup-go does not find, so every job downloads it again.
func TestToolCacheGoMatchesTheToolchain(t *testing.T) {
	raw, err := os.ReadFile(filepath.Join("..", "substrate", "contracts", "toolchain"))
	if err != nil {
		t.Fatal(err)
	}
	want := strings.TrimPrefix(strings.TrimSpace(string(raw)), "go")
	image := regexp.MustCompile(`image: docker\.io/library/golang:([0-9.]+)-[a-z]+@sha256:[0-9a-f]{64}`)
	seeded := 0
	for _, f := range []string{"values-small.yaml", "values-large.yaml"} {
		body, err := os.ReadFile(filepath.Join("..", "k8s", "ci", f))
		if err != nil {
			t.Fatal(err)
		}
		m := image.FindAllStringSubmatch(string(body), -1)
		if len(m) != 1 {
			t.Errorf("k8s/ci/%s: %d golang images pinned by digest, want 1", f, len(m))
			continue
		}
		seeded++
		if m[0][1] != want {
			t.Errorf("k8s/ci/%s: the tool cache holds Go %s; substrate/contracts/toolchain names %s", f, m[0][1], want)
		}
	}
	if seeded == 0 {
		t.Fatal("no scale set seeds Go")
	}
}
