//go:build !unix

package cmd

import (
	"errors"
	"os"
)

// Open an existing trace for writing without truncating it. checkTracePath
// supplies the original output path on failure, even for a symlink target.
func traceFileAccess(path string) error {
	f, err := os.OpenFile(path, os.O_WRONLY, 0)
	if err != nil {
		return errors.Unwrap(err)
	}
	return f.Close()
}

// Probe creation with a unique sibling so the trace itself stays absent.
func traceDirAccess(dir string) error {
	f, err := os.CreateTemp(dir, ".blis-check-*")
	if err != nil {
		return errors.Unwrap(err)
	}
	closeErr := f.Close()
	return errors.Join(closeErr, os.Remove(f.Name()))
}
