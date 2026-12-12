package hostenv // want package:"[)] checked[}]"

import (
	"flag"
	"os"
	"time"

	"github.com/inference-sim/inference-sim/sim/loops"
)

type loop struct{}

func (loop) Decide(int64) int { // want Decide:"reaches .*os.Getenv"
	n := len(os.Getenv("HOME"))                             // want `host environment: os.Getenv reads or changes the host's environment`
	_, ok := os.LookupEnv("HOME")                           // want `host environment: os.LookupEnv`
	n += len(os.Environ())                                  // want `host environment: os.Environ`
	h, _ := os.Hostname()                                   // want `host environment: os.Hostname`
	_, _ = time.LoadLocation("Europe/Paris")                // want `host environment: time.LoadLocation uses the host's local time zone`
	_ = time.Unix(0, 0)                                     // want `host environment: time.Unix`
	_ = time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC).Local() // want `host environment: \(time.Time\).Local`
	flag.Parse()                                            // want `standard library: flag.Parse is in flag, which is not among the standard-library packages the check allows`
	if ok {
		n++
	}
	return n + len(h)
}

func init() {
	loops.Seam.Register("hostenv", func() (loops.Loop, error) { return loop{}, nil }, struct{}{})
}
