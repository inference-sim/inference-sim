// Original to blis-vllm.

//go:build !blis_nomemo

package offloading

// memoOn is whether this package's memos answer repeated work from what they remember. Every memo
// here is exact, so a build with -tags blis_nomemo, where memoOn is false, gives the same Results;
// cmd's memo-transparency contract test compares the two builds.
const memoOn = true
