// Original to blis-vllm.

package blisvllm

import (
	_ "embed"
	"sync"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/codepaths"
)

// CodePathsJSON is code_paths.json, the code-path table this build publishes (design §9.2, §12.4,
// Table DC): for the vLLM release this build models (Upstream), the functions its host, scheduler
// and graph-launch costs depend on, with a hash of each and the CodeID that follows. Its type is
// blis-substrate's contracts/spec/codepaths; substrate/tools/codepaths/regen.py writes it from the
// release's source, and a Go test and CI check it is current. The functions are named in code_paths/spec.json.
//
//go:embed code_paths.json
var CodePathsJSON []byte

// codePaths parses the embedded table once, on its first use.
var codePaths = sync.OnceValues(func() (*codepaths.Table, error) {
	return codepaths.Parse("code_paths.json", CodePathsJSON)
})

// CodePaths returns the table, loaded through the substrate's strict loader, which recomputes
// every path's CodeID.
func CodePaths() (*codepaths.Table, error) { return codePaths() }

// CodeIDOf returns the CodeID of one code path of this release (coefficient.CodePathHost,
// coefficient.CodePathGraphs). It is what the lowering puts in plan.HostPlan.CodeID and
// plan.GraphPolicy.CodeID, so the cost model's lookup matches an engine-path coefficient only for
// the code that runs. It panics when the embedded table is unreadable or lists no such path: the
// build is wrong, and TestTheCodePathTableLoadsAndNamesThisRelease fails first.
func CodeIDOf(path string) string {
	table, err := codePaths()
	if err != nil {
		panic("blis-vllm: code_paths.json does not load: " + err.Error())
	}
	id, ok := table.CodeIDOf(path)
	if !ok {
		panic("blis-vllm: code_paths.json lists no path " + path)
	}
	return id
}
