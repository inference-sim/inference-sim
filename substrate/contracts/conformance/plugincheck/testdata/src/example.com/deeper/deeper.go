// Package deeper is two imports below a plugin.
package deeper

func Later() { go func() {}() }
