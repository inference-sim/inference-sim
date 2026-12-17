package good // want package:"[)] checked[}]"

// good registers a plugin that keeps every rule, and calls net.ParseIP and helper.Pure, which
// reach nothing refused, beside packages of this repository and the router fork that break them.

import (
	"errors"
	"fmt"
	"math/rand"
	"net"
	"net/http"
	"os"
	"time"

	"example.com/helper"
	"github.com/inference-sim/inference-sim/sim/loops"
	"github.com/llm-d/llm-d-router/pkg/spawn"
)

var (
	ErrRefused = errors.New("refused")
	defaults   = map[string]int{"window": 3}
	_          = spawn.Spawn
	_          = loops.Elapsed
	period     = 2 * time.Second
	limits     = [...]int{len("abc"), max(1, 2)}
)

type loop struct{ r *rand.Rand }

func (l *loop) Decide(now int64) int {
	ip, _, _ := net.ParseCIDR("10.0.0.0/8")
	fmt.Fprintln(os.Stderr, "deciding at", now, period, limits, ip, net.ParseIP("::1"), http.StatusText(http.StatusOK))
	return l.r.Intn(defaults["window"]) + int(rand.NewZipf(l.r, 1.5, 1, 9).Uint64()) + helper.Pure(1)
}

func init() {
	loops.Seam.Register("good", func() (loops.Loop, error) { return &loop{}, nil }, struct{}{})
}
