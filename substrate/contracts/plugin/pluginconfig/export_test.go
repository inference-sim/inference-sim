package pluginconfig

// SetBlocks replaces the seams' blocks for one test, so a test-only seam can exercise what no
// declared seam uses yet; the returned function restores them.
func SetBlocks(b []Block) (restore func()) {
	old := blocks
	blocks = b
	return func() { blocks = old }
}
