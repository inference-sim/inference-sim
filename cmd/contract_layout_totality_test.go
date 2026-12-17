package cmd

import (
	"fmt"
	"os"
	"sort"
	"strings"
	"sync"
	"testing"
)

// Contract T-M2 (design §12.1): each layout below either completes a run or is refused with an
// error that names it.
// The recorded matrix holds each model at one tensor-parallel width; this test asks each engine for
// the other layouts a deployment states (pipeline stages, data-parallel replicas, expert parallelism
// beside data parallelism, a wider tensor-parallel group) at that width, and requires each to run to
// completion with every price carrying a method, or to be refused for a reason a class of
// matrixClasses names. An unnamed refusal (a panic, an internal error, a message no class reads) is
// a defect of the simulator, whatever the layout.
//
// Whether a layout ought to run, against the pinned engine's own verdict, is a separate check; this
// one holds only that no layout falls outside the named outcomes.

// layoutVariants are the layouts tried at a recorded cell's width.
var layoutVariants = []struct {
	name string
	set  func(c *matrixCell)
}{
	{"pp2", func(c *matrixCell) { c.PP = 2 }},
	{"dp2", func(c *matrixCell) { c.DP = 2 }},
	{"dp2-ep", func(c *matrixCell) { c.DP, c.EP = 2, true }},
	{"tp-wider", func(c *matrixCell) { c.TP *= 2 }},
}

// layoutCells are the recorded cells the variants start from: aggregated serving over InfiniBand on
// h200 and gb200-nvl72, the two chips that stand for the 8-GPU boards and the NVL72 racks, for every
// eighth model and each engine, where the recorded cell runs. BLIS_MATRIX_FULL=1 takes every model
// on every chip.
func layoutCells(t *testing.T) []matrixCell {
	t.Helper()
	full := os.Getenv("BLIS_MATRIX_FULL") == "1"
	models := matrixCatalogModels(t)
	pick := map[string]bool{}
	for i, m := range models {
		if full || i%matrixSampleEvery == 0 {
			pick[m] = true
		}
	}
	var out []matrixCell
	for _, c := range readMatrixTSV(t) {
		if c.Outcome != "runs" || c.Mode != "agg" || c.isRoCE() || !pick[c.Model] {
			continue
		}
		if full || c.Chip == "h200" || c.Chip == "gb200-nvl72" {
			out = append(out, c)
		}
	}
	return out
}

// layoutUnnamedFile lists the layouts known to fail with an unnamed refusal, one per line as
// "<cell key> <variant> # <reason>". It is a ratchet: a layout not on it fails the test, and so does a
// listed layout that no longer fails unnamed, so the list only shrinks. A line is removed in the change
// that fixes the cause or names it.
const layoutUnnamedFile = "testdata/layout-unnamed-refusals.list"

func readLayoutUnnamed(t *testing.T) map[string]bool {
	t.Helper()
	b, err := os.ReadFile(layoutUnnamedFile)
	if err != nil {
		t.Fatal(err)
	}
	out := map[string]bool{}
	for _, line := range strings.Split(string(b), "\n") {
		if line = strings.TrimSpace(line); line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		key, _, _ := strings.Cut(line, " # ")
		out[strings.TrimSpace(key)] = true
	}
	return out
}

func TestContract_EveryLayoutRunsOrIsRefusedByName(t *testing.T) {
	if testing.Short() {
		t.Skip("simulates each layout of a sample of the support matrix")
	}
	type job struct {
		cell    matrixCell
		variant string
	}
	var jobs []job
	for _, c := range layoutCells(t) {
		for _, v := range layoutVariants {
			cc := c
			v.set(&cc)
			if cc.TP > matrixTPs[len(matrixTPs)-1] {
				continue
			}
			jobs = append(jobs, job{cc, v.name})
		}
	}
	if len(jobs) == 0 {
		t.Fatal("no recorded cell to vary")
	}
	listed := readLayoutUnnamed(t)
	seenUnnamed := map[string]bool{}
	r := newMatrixRunner(t)
	var mu sync.Mutex
	tally := map[string]int{}
	next := make(chan job)
	var wg sync.WaitGroup
	for w, workers := 0, clusterMatrixWorkers(t); w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := range next {
				o := r.run(t, j.cell)
				outcome := "runs"
				switch {
				case o.ok && o.err != "":
					t.Errorf("%s %s: %s", j.cell.key(), j.variant, o.err)
					outcome = "malformed"
				case !o.ok:
					cls, _, named := classify(o.reason)
					if !named {
						outcome = "unnamed"
						id := j.cell.key() + " " + j.variant
						mu.Lock()
						seenUnnamed[id] = true
						mu.Unlock()
						if !listed[id] {
							t.Errorf("%s (tp %d pp %d dp %d ep %t): an unnamed refusal: %s",
								id, j.cell.TP, max(j.cell.PP, 1), max(j.cell.DP, 1), j.cell.EP, o.reason)
						}
					} else {
						outcome = "refused:" + cls.id
					}
				}
				mu.Lock()
				tally[j.cell.Engine+" "+j.variant+" "+outcome]++
				mu.Unlock()
			}
		}()
	}
	for _, j := range jobs {
		next <- j
	}
	close(next)
	wg.Wait()
	ran := map[string]bool{}
	for _, j := range jobs {
		ran[j.cell.key()+" "+j.variant] = true
	}
	for id := range listed {
		if ran[id] && !seenUnnamed[id] {
			t.Errorf("%s is listed in %s but is no longer refused without a name; delete its line", id, layoutUnnamedFile)
		}
	}
	var lines []string
	for k, n := range tally {
		lines = append(lines, fmt.Sprintf("%s: %d", k, n))
	}
	sort.Strings(lines)
	t.Logf("%d layouts:\n  %s", len(jobs), strings.Join(lines, "\n  "))
}
