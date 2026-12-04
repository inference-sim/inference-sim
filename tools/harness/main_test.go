package harness

import (
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/core/kernelmodel"
	"github.com/inference-sim/inference-sim/tools/harness/internal/artifacts"
)

// TestMain reads the block-size oracle's table as recorded: the build models a vLLM commit the
// oracle has not been re-run at, so the engine refuses an unstated block_size (core/vllm.BlockSizeIssue)
// and these tests, which run the shipped scenarios that leave it unstated, would test that refusal
// instead of the harness. engines/vllm/vllmengine holds the refusal.
// restorePinBlockSizes puts the pin's table back, for a test that scores a point as a run does.
var restorePinBlockSizes func()

func TestMain(m *testing.M) {
	restorePinBlockSizes = kernelmodel.ReadBlockSizeTableAsRecorded()
	artifacts.Main(m)
}
