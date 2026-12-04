package scripts_test

import (
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// No line of an agent prompt ends in a space or a tab, so `git diff --check` stays clean on a
// change that moves or edits one (#2245). The scripts job runs on every change under
// .github/agent-prompts/ (scripts/ci-changes.sh), so this is the prompts' whitespace check.
func TestAgentPrompts_NoTrailingWhitespace(t *testing.T) {
	root := filepath.Join("..", ".github", "agent-prompts")
	seen := 0
	err := filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() || filepath.Ext(path) != ".md" {
			return err
		}
		seen++
		raw, err := os.ReadFile(path)
		if err != nil {
			return err
		}
		for i, line := range strings.Split(string(raw), "\n") {
			if strings.TrimRight(line, " \t\r") != line {
				t.Errorf("%s:%d: trailing whitespace", path, i+1)
			}
		}
		return nil
	})
	if err != nil {
		t.Fatalf("walk %s: %v", root, err)
	}
	if seen == 0 {
		t.Fatalf("no .md file under %s: the check would pass on nothing", root)
	}
}
