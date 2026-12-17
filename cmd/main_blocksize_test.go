package cmd

import (
	"os"
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/core/kernelmodel"
)

// TestMain reads the block-size oracle's table as recorded. The build models a vLLM commit the
// oracle has not been re-run at, so the engine refuses an unstated block_size (core/vllm.BlockSizeIssue,
// engines/vllm/vllmengine's TestAnUnstatedBlockSizeIsRefusedWhileTheOracleTableIsFromAnotherCommit
// holds that refusal); the tests here exercise the CLI on the shipped scenarios, which leave it
// unstated, and not the block size, until a maintainer re-records the oracle at the pin.
//
// With pluginsChildEnv set, the test binary is the child half of `blis plugins check` instead:
// it runs the command its arguments name, as a blis binary does when the check re-executes it
// (TestPluginsCheckReexecutesTheBinaryForTheProcessLaw).
func TestMain(m *testing.M) {
	if os.Getenv(pluginsChildEnv) != "" {
		rootCmd.SetArgs(os.Args[1:])
		if err := rootCmd.Execute(); err != nil {
			os.Exit(1)
		}
		os.Exit(0)
	}
	kernelmodel.ReadBlockSizeTableAsRecorded()
	os.Exit(m.Run())
}
