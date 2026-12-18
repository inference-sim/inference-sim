package cmd

import (
	"fmt"
	"os"
	"regexp"
	"strconv"
	"testing"

	"github.com/inference-sim/inference-sim/sim/cluster"
	"github.com/inference-sim/inference-sim/substrate/contracts/plugin"
)

// The idle-plugin differential of #2888 H4 through a real `blis run`: the embedded llm-d router,
// its daemon background loops and its idle fast-forward, the full Result. No configuration can
// name a plugin yet (H7), so a leg run with idlePluginEnv set hosts idle stub plugins on the
// run's cluster through the event-loop seam (clusterEventLoop) before the loop runs.

// idlePluginEnv, set in a leg's environment, hosts the idle stub plugins.
const idlePluginEnv = "BLIS_IDLE_PLUGIN_STUB"

// idleStub is a stub plugin that holds no work, returns no action and asks to be woken every
// period µs.
type idleStub struct {
	period int64
	wakes  *int
}

func (s *idleStub) Wake(int64) error { *s.wakes++; return nil }
func (s *idleStub) Status(now int64) plugin.Status {
	return plugin.Status{NextWake: (now/s.period + 1) * s.period, HasWake: true}
}
func (s *idleStub) Finish() (struct{}, error) { return struct{}{}, nil }

type idleStubPlugin interface {
	plugin.Finisher[struct{}]
	plugin.Hosted
	Wake(now int64) error
}

func init() {
	if os.Getenv(idlePluginEnv) == "" {
		return
	}
	wakes := 0
	seams := []cluster.PluginSeam{
		{Name: "control_loops", WakeClass: 8, WakeCall: "Wake", Senders: cluster.SendersAfterAutoscaler},
		{Name: "kv_stores", WakeClass: 7, WakeCall: "Wake", Senders: cluster.SendersAfterAutoscaler},
	}
	clusterEventLoop = func(cs *cluster.ClusterSimulator) error {
		for i, seam := range seams {
			period := int64(700 + 300*i)
			reg := plugin.NewSeam[idleStubPlugin, struct{}, struct{}, struct{}](seam.Name, nil)
			reg.Register("idle", func(plugin.Build[struct{}]) (idleStubPlugin, error) {
				return &idleStub{period: period, wakes: &wakes}, nil
			}, struct{}{})
			id := plugin.InstanceID{Seam: seam.Name, Name: "idle", Position: 0}
			in, err := reg.New("idle", 0, nil, cluster.PluginStreams(cs.Seed(), id), struct{}{})
			if err != nil {
				return err
			}
			wake := func(hp *cluster.HostedPlugin[idleStubPlugin, struct{}], now int64) (bool, error) {
				return false, hp.Call("Wake", func(p idleStubPlugin) error { return p.Wake(now) })
			}
			if _, err := cluster.HostPlugin(cs, seam, in, wake); err != nil {
				return err
			}
		}
		err := cs.Run()
		fmt.Fprintf(os.Stderr, "idle plugin stub wakes=%d\n", wakes)
		return err
	}
}

var idleWakesLine = regexp.MustCompile(`idle plugin stub wakes=(\d+)`)

// BC-2 through blis run: idle stub plugins in two seams, waking every 700 µs and 1000 µs with no
// held work, leave the Result of a stock run byte-identical outside runtime, with an unbounded
// and with an explicit horizon.
func TestPluginHost_IdleStubLeavesTheResultOfARealRunUnchanged(t *testing.T) {
	cases := map[string][]string{
		"unbounded": {"--scenario", estDenseScenario, "--rate", "20", "--num-requests", "24", "--seed", "7"},
		"horizon":   {"--scenario", estDenseScenario, "--rate", "20", "--num-requests", "40", "--seed", "7", "--horizon", "1500000"},
	}
	for name, args := range cases {
		t.Run(name, func(t *testing.T) {
			stockOut, stockErr, err := blisLeg(t, "run", args...)
			if err != nil {
				t.Fatalf("stock run: %v\n%s", err, stockErr)
			}
			out, errs, err := blisLegEnv(t, []string{idlePluginEnv + "=1"}, "run", args...)
			if err != nil {
				t.Fatalf("run with idle plugins: %v\n%s", err, errs)
			}
			m := idleWakesLine.FindStringSubmatch(errs)
			if m == nil {
				t.Fatalf("non-vacuity: the leg did not host the stubs\n%s", errs)
			}
			n, _ := strconv.Atoi(m[1])
			t.Logf("idle stub wakes: %d", n)
			if n == 0 {
				t.Fatal("non-vacuity: the idle stubs were never woken")
			}
			if a, b := withoutRuntime(t, stockOut), withoutRuntime(t, out); a != b {
				t.Fatalf("idle plugins changed the Result outside runtime:\nstock %d bytes, with plugins %d bytes", len(a), len(b))
			}
		})
	}
}
