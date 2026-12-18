// Command plugincheck runs the plugin static check (package plugincheck) over the packages its
// arguments name, as a plugin module's build and CI do (inference-sim/inference-sim#2888 H5):
//
//	go run github.com/inference-sim/inference-sim/substrate/contracts/conformance/plugincheck/cmd/plugincheck ./...
//
// It prints each finding to standard error and exits 3 when there is one, as every go/analysis
// command does. It also runs as `go vet -vettool=$(which plugincheck) ./...`.
//
// EXPERIMENTAL, as package plugincheck is (#2888 H6).
package main

import (
	"golang.org/x/tools/go/analysis/singlechecker"

	"github.com/inference-sim/inference-sim/substrate/contracts/conformance/plugincheck"
)

func main() { singlechecker.Main(plugincheck.Analyzer) }
