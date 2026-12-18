// Original to blis-vllm.

// Package upstream names the vLLM release this build models, in one place. provenance.go's
// Upstream record, the engine factory's Version and every oracle diff test read it, so moving
// the build to another release (design §12.4) changes these constants and nothing else.
package upstream

const (
	// Version is the release's version, as stack.json and the Result's engine.version state it.
	Version = "0.35.0+3b3ffc977c2a"
	// Tag names the release in a ported file's provenance header. vLLM has cut no release at this
	// commit (it is 438 commits past v0.35.0rc0; vLLM's own wheel calls it 0.35.0rc1.dev438+g3b3ffc977),
	// so the tag is the next release's number with the commit's first 12 digits as its build label,
	// not a git tag.
	Tag = "v0.35.0+3b3ffc977c2a"
	// Commit is the full commit the tag names; every golden trace records it.
	Commit = "3b3ffc977c2acdaebfd3b02ac61ad88584266408"

	// OracleVersion and OracleCommit are the release the committed oracle recordings (golden
	// traces under core/*/testdata/golden*, oracle/metrics) were taken at. They equal the pin: every
	// recording is re-recorded at Commit (oracle/README.md), so a Go replay that equals a golden
	// equals the release the engine models (a test holds them equal). A golden that was derived from the pinned source instead
	// says derived_from_source and is held to Tag and Commit.
	OracleVersion = "0.35.0+3b3ffc977c2a"
	OracleTag     = "v0.35.0+3b3ffc977c2a"
	OracleCommit  = "3b3ffc977c2acdaebfd3b02ac61ad88584266408"

	// OracleWheelVersion is the version vLLM's own wheel of OracleCommit states (its
	// vllm/_version.py, the CI wheel oracle/requirements.txt installs), which every recording
	// records as vllm_version.
	OracleWheelVersion = "0.35.0rc1.dev438+g3b3ffc977"
)
