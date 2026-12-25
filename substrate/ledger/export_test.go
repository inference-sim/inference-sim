package ledger

import "testing"

// SealingAssigner is an Assigner under a test secret, for the external tests that seal and
// verify the seed-holding jobs' documents.
func SealingAssigner(t *testing.T) *Assigner { return gridAssigner(t, "") }
