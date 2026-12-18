// Package thirdparty is reached only through this repository, so it is not scanned.
package thirdparty

import "time"

func Late() time.Duration { return time.Until(time.Now()) }
