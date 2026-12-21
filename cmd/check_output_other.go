//go:build !unix

package cmd

import (
	"errors"
	"os"
)

// Open an existing file for writing without truncating it. checkOutputPath
// supplies the original output path on failure, even for a symlink target.
func outputFileAccess(path string) error {
	f, err := os.OpenFile(path, os.O_WRONLY, 0)
	if err != nil {
		return errors.Unwrap(err)
	}
	return f.Close()
}

// Probe creation with a unique sibling so the output itself stays absent.
func outputDirAccess(dir string) error {
	f, err := os.CreateTemp(dir, ".blis-check-*")
	if err != nil {
		return errors.Unwrap(err)
	}
	closeErr := f.Close()
	return errors.Join(closeErr, os.Remove(f.Name()))
}
