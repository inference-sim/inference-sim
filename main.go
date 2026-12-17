// Command blis is the BLIS simulator. Its whole main is blismain.Main, which a binary built in
// another module (one that adds a plugin) calls too, so both run with the same compiled-in
// defaults and stack record.
package main

import "github.com/inference-sim/inference-sim/cmd/blismain"

func main() {
	blismain.Main()
}
