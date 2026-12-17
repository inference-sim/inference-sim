// Package plugin stands in for the registration contract, with only what the check reads.
package plugin

type Seam[I, R, D, C any] struct{}

func (s *Seam[I, R, D, C]) Register(name string, f func() (I, error), d D) {}
