//go:build unix

package cmd

import "syscall"

// Check permissions without opening a possible FIFO or changing the directory.
func outputFileAccess(path string) error {
	return syscall.Access(path, 2) // W_OK
}

func outputDirAccess(dir string) error {
	return syscall.Access(dir, 2|1) // W_OK | X_OK
}
