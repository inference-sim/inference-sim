package good

import (
	"os"
	"testing"
	"time"
)

// A test file is not linked into a plugin binary, so it is not checked.
func TestGolden(t *testing.T) { _, _ = os.ReadFile("golden"); _ = time.Now() }
