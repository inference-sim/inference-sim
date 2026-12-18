package contracts

import (
	_ "embed"
	"strings"
)

// toolchain is the Go toolchain version of LIF-2, as the go command writes it, go1.N.M.
// CI jobs set GOTOOLCHAIN=local and install this version. The file is
// contracts/toolchain; it is the only place the version is written (X23).
//
//go:embed toolchain
var toolchain string

// Toolchain returns the Go toolchain version named in contracts/toolchain.
func Toolchain() string { return strings.TrimSpace(toolchain) }
