package ratchetcheck

import (
	"fmt"
	"strings"
	"testing"
)

const vllm = "engines/vllm/oracle/agreement/known_causes.json"
const list = "substrate/kernel/testdata/nodes_without_a_launch.list"

type tree map[string]string

func (t tree) read(p string) ([]byte, bool, error) {
	s, ok := t[p]
	return []byte(s), ok, nil
}

func causes(rows string, unenrolled string) string {
	return fmt.Sprintf(`{"causes":[%s],"unenrolled":[%s]}`, rows, unenrolled)
}

func row(class, cause string, cases, pr int) string {
	return fmt.Sprintf(`{"class":%q,"cause":%q,"cases":%d,"pr_cases":%d}`, class, cause, cases, pr)
}

func run(t *testing.T, base, head tree) []string {
	t.Helper()
	got, err := Check(base.read, head.read)
	if err != nil {
		t.Fatal(err)
	}
	return got
}

func TestRatchetsMayOnlyFall(t *testing.T) {
	baseJSON := causes(row("a", "x", 10, 2)+","+row("b", "y", 5, 0), `"m1"`)
	baseList := "# header\nm1 swa rope # why\nm2 swa rope # why\n"
	base := tree{vllm: baseJSON, list: baseList}
	for _, c := range []struct {
		name string
		head tree
		want string // substring of the failure; "" passes
	}{
		{"unchanged", base, ""},
		{"cases fall", tree{vllm: causes(row("a", "x", 9, 2)+","+row("b", "y", 5, 0), `"m1"`), list: baseList}, ""},
		{"cause removed", tree{vllm: causes(row("a", "x", 10, 2), `"m1"`), list: baseList}, ""},
		{"cases rise", tree{vllm: causes(row("a", "x", 60, 2)+","+row("b", "y", 5, 0), `"m1"`), list: baseList}, "cases rose 10 -> 60"},
		{"pr_cases rise", tree{vllm: causes(row("a", "x", 10, 52)+","+row("b", "y", 5, 0), `"m1"`), list: baseList}, "pr_cases rose 2 -> 52"},
		{"new cause in an old class", tree{vllm: causes(row("a", "x", 10, 2)+","+row("b", "y", 5, 0)+","+row("a", "z", 1, 0), `"m1"`), list: baseList}, "new cause"},
		{"new class", tree{vllm: causes(row("a", "x", 10, 2)+","+row("b", "y", 5, 0)+","+row("c", "x", 0, 0), `"m1"`), list: baseList}, "new cause"},
		{"unenrolled grows", tree{vllm: causes(row("a", "x", 10, 2)+","+row("b", "y", 5, 0), `"m1","m2"`), list: baseList}, "newly unenrolled"},
		{"unenrolled shrinks", tree{vllm: causes(row("a", "x", 10, 2)+","+row("b", "y", 5, 0), ``), list: baseList}, ""},
		{"list line added", tree{vllm: baseJSON, list: baseList + "m3 swa rope # why\n"}, "new entry"},
		{"list line removed", tree{vllm: baseJSON, list: "m1 swa rope # why\n"}, ""},
		{"list note reworded", tree{vllm: baseJSON, list: "m1 swa rope # other words\nm2 swa rope\n"}, ""},
		{"file removed", tree{list: baseList}, ""},
	} {
		t.Run(c.name, func(t *testing.T) {
			got := strings.Join(run(t, base, c.head), "\n")
			if c.want == "" && got != "" {
				t.Errorf("want pass, got %s", got)
			}
			if c.want != "" && !strings.Contains(got, c.want) {
				t.Errorf("want failure containing %q, got %q", c.want, got)
			}
		})
	}
}

// A file the base lacks is new in the change: it passes and is the baseline for the next one.
func TestNewFilePasses(t *testing.T) {
	head := tree{vllm: causes(row("a", "x", 99, 9), `"m1"`), list: "m1 a b\n"}
	if got := run(t, tree{}, head); len(got) != 0 {
		t.Errorf("new files must pass, got %v", got)
	}
}

// Duplicate keys in a file add up, so splitting a cause across two rows cannot hide a rise.
func TestDuplicateRowsAdd(t *testing.T) {
	base := tree{vllm: causes(row("a", "x", 10, 0), ``)}
	head := tree{vllm: causes(row("a", "x", 10, 0)+","+row("a", "x", 5, 0), ``)}
	if got := run(t, base, head); len(got) != 1 {
		t.Errorf("got %v", got)
	}
}
