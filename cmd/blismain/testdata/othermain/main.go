// Command othermain stands in for the main of a binary that adds a plugin (#2888, H3): it calls
// blismain.Main as stock blis does, with its own main package. It lives under testdata so the
// module's ./... patterns never build it.
package main

import "github.com/inference-sim/inference-sim/cmd/blismain"

func main() {
	blismain.Main()
}
