package scripts

import (
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

// The golang image the toolchain init containers copy Go from: the values files pin it by digest
// alone, so the version it holds is stated here (test files are outside X23's scope).
const (
	toolCacheGoVersion = "1.27.2"
	toolCacheGoDigest  = "sha256:5cf287a799e6b94384bad13d16b14904c531f51ba65792237e122ce42b392f61"
)

// A scale set that seeds the tool cache with Go seeds the toolchain substrate/contracts/toolchain
// names: any other version is one setup-go does not find, so every job downloads it again.
func TestToolCacheGoMatchesTheToolchain(t *testing.T) {
	t.Parallel()
	raw, err := os.ReadFile(filepath.Join("..", "substrate", "contracts", "toolchain"))
	if err != nil {
		t.Fatal(err)
	}
	if want := strings.TrimPrefix(strings.TrimSpace(string(raw)), "go"); want != toolCacheGoVersion {
		t.Fatalf("substrate/contracts/toolchain names Go %s; the pinned golang image holds %s: pin the image for %s and update the pair here",
			want, toolCacheGoVersion, want)
	}
	image := regexp.MustCompile(`image: docker\.io/library/golang@(sha256:[0-9a-f]{64})`)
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
		if m[0][1] != toolCacheGoDigest {
			t.Errorf("k8s/ci/%s: the golang image is %s; the image for Go %s is %s", f, m[0][1], toolCacheGoVersion, toolCacheGoDigest)
		}
	}
	if seeded == 0 {
		t.Fatal("no scale set seeds Go")
	}
}
