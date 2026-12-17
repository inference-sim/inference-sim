package cmd

import (
	"bytes"
	"fmt"
	"os"
	"os/exec"
	"regexp"
	"strconv"
	"strings"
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

// smallDenseScenario is a small dense vLLM scenario the run legs here drive.
const smallDenseScenario = "gpt-oss-120b-h100-fp4-vllm-tp2.yaml"

// eventLoopStubEnv, set in a leg's environment, replaces run's event loop with a stub that panics,
// so a test can prove whether a command reached the loop.
const eventLoopStubEnv = "BLIS_EVENT_LOOP_STUB"

// eventLoopStubPanic is the stub's panic text.
const eventLoopStubPanic = "event loop reached"

func init() {
	if os.Getenv(eventLoopStubEnv) != "" {
		clusterEventLoop = func(*cluster.ClusterSimulator) error { panic(eventLoopStubPanic) }
	}
}

// blisLegEnvVar carries the command line of a re-exec leg.
const blisLegEnvVar = "BLIS_CMD_LEG"

// TestBlisLeg is the re-exec target: it runs the command line the parent put in the environment
// and exits with the command's status. Each leg re-execs this test binary as a `blis` invocation,
// as kernel_backend_cli_test.go does, so a logrus.Fatalf is a non-zero exit with its cause on stderr.
func TestBlisLeg(t *testing.T) {
	line := os.Getenv(blisLegEnvVar)
	if line == "" {
		t.Skip("a re-exec leg")
	}
	rootCmd.SetArgs(strings.Split(line, "\x1f"))
	if err := rootCmd.Execute(); err != nil {
		os.Exit(1)
	}
	os.Exit(0)
}

// blisLeg runs `blis <command> <args...>` and returns its stdout, stderr and exit error.
func blisLeg(t *testing.T, command string, args ...string) (string, string, error) {
	t.Helper()
	return blisLegEnv(t, nil, command, args...)
}

// blisLegEnv is blisLeg with env added to the leg's environment.
func blisLegEnv(t *testing.T, env []string, command string, args ...string) (string, string, error) {
	t.Helper()
	scenarios, catalog, registry := kernelRepos(t)
	all := append([]string{command, "--scenarios", scenarios, "--catalog", catalog, "--registry", registry,
		"--defaults-filepath", "../defaults.yaml"}, args...)
	c := exec.Command(os.Args[0], "-test.run=^TestBlisLeg$")
	c.Env = append(append(os.Environ(), env...), blisLegEnvVar+"="+strings.Join(all, "\x1f"))
	var out, errb bytes.Buffer
	c.Stdout, c.Stderr = &out, &errb
	err := c.Run()
	return out.String(), errb.String(), err
}

// BC-2 through blis run: idle stub plugins in two seams, waking every 700 µs and 1000 µs with no
// held work, leave the Result of a stock run byte-identical outside runtime, with an unbounded
// and with an explicit horizon.
func TestPluginHost_IdleStubLeavesTheResultOfARealRunUnchanged(t *testing.T) {
	cases := map[string][]string{
		"unbounded": {"--scenario", smallDenseScenario, "--rate", "20", "--num-requests", "24", "--seed", "7"},
		"horizon":   {"--scenario", smallDenseScenario, "--rate", "20", "--num-requests", "40", "--seed", "7", "--horizon", "1500000"},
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
