// Original to blis-vllm.

package upstream

import "testing"

// The oracle recordings are taken at the release the engine models: a golden a Go replay equals
// is that release's own output, not an older one's (#2807).
func TestTheOracleIsThePin(t *testing.T) {
	if OracleCommit != Commit || OracleTag != Tag || OracleVersion != Version {
		t.Fatalf("oracle %s %s %s, pin %s %s %s", OracleVersion, OracleTag, OracleCommit, Version, Tag, Commit)
	}
}
