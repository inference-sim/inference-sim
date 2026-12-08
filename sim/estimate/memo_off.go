//go:build blis_nomemo

package estimate

// memoOn is false in a build with -tags blis_nomemo: every memo of this package recomputes (see
// memo_on.go).
const memoOn = false
