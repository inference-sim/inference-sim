package blismain

import (
	"bytes"
	"os"
	"os/exec"
	"runtime/debug"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/internal/stack"
)

const (
	pluginModule = "example.com/scaler"
	pinnedGo     = "go1.27.2"
	pinnedFork   = "v1.0.0-blis.6"
)

// pins is a stack record that pins the toolchain and the router fork as stack.json does.
func pins() *stack.Stack {
	return &stack.Stack{Kind: stack.Kind, Toolchain: pinnedGo, Modules: []stack.Module{
		{Path: stack.RouterFork, Version: pinnedFork, Replaces: stack.RouterModule}}}
}

// router is the router's entry in the build information of a binary on the pins.
func router() *debug.Module {
	return &debug.Module{Path: stack.RouterModule, Version: "v1.0.0",
		Replace: &debug.Module{Path: stack.RouterFork, Version: pinnedFork}}
}

// pluginBinary is the build information of a plugin binary on the pins: the plugin's own
// module is the main module at a tag, and BLIS and the router fork are dependencies.
func pluginBinary() *debug.BuildInfo {
	return &debug.BuildInfo{GoVersion: pinnedGo, Main: debug.Module{Path: pluginModule, Version: "v1.2.0"},
		Deps: []*debug.Module{
			{Path: "example.com/helpers", Version: "v0.3.0"},
			{Path: stack.SimulatorModule, Version: "v0.26.0"},
			router(),
		}}
}

// stockBinary is the build information of stock blis: BLIS is the main module.
func stockBinary() *debug.BuildInfo {
	return &debug.BuildInfo{GoVersion: pinnedGo, Main: debug.Module{Path: stack.SimulatorModule, Version: "(devel)"},
		Deps: []*debug.Module{router()}}
}

// dep returns the dependency of info with path p.
func dep(t *testing.T, info *debug.BuildInfo, p string) *debug.Module {
	t.Helper()
	for _, m := range info.Deps {
		if m.Path == p {
			return m
		}
	}
	t.Fatalf("no dependency %s", p)
	return nil
}

func without(info *debug.BuildInfo, p string) *debug.BuildInfo {
	var deps []*debug.Module
	for _, m := range info.Deps {
		if m.Path != p {
			deps = append(deps, m)
		}
	}
	info.Deps = deps
	return info
}

// A plugin binary is refused when its BLIS module, its toolchain or its router fork differs
// from the pins of the stack.json it carries, and the refusal names each difference. A local
// replacement of the plugin's own modules is allowed, and stock blis is never refused.
func TestCheckPins(t *testing.T) {
	forkPin := "stack.json pins " + stack.RouterFork + " " + pinnedFork + " replacing " + stack.RouterModule
	cases := []struct {
		name string
		info func(t *testing.T) *debug.BuildInfo
		s    func() *stack.Stack
		want []string // substrings of the error; none: no error
	}{
		{name: "plugin binary on the pins", info: func(*testing.T) *debug.BuildInfo { return pluginBinary() }},
		{name: "plugin's own main module from a dirty tree", info: func(*testing.T) *debug.BuildInfo {
			i := pluginBinary()
			i.Main.Version = "v1.2.1-0.20261201000000-abcdefabcdef+dirty"
			return i
		}},
		{name: "plugin's own helper module replaced by a local directory", info: func(t *testing.T) *debug.BuildInfo {
			i := pluginBinary()
			dep(t, i, "example.com/helpers").Replace = &debug.Module{Path: "../helpers"}
			return i
		}},
		{name: "plugin's own helper module replaced by another version", info: func(t *testing.T) *debug.BuildInfo {
			i := pluginBinary()
			dep(t, i, "example.com/helpers").Replace = &debug.Module{Path: "example.com/helpers2", Version: "v0.4.0"}
			return i
		}},
		{name: "BLIS at another release", info: func(t *testing.T) *debug.BuildInfo {
			i := pluginBinary()
			dep(t, i, stack.SimulatorModule).Version = "v0.27.0"
			return i
		}},
		{name: "BLIS at a pseudo-version, served by a module proxy", info: func(t *testing.T) *debug.BuildInfo {
			i := pluginBinary()
			dep(t, i, stack.SimulatorModule).Version = "v0.26.1-0.20261212000000-ca9f1d598bba"
			return i
		}},
		{name: "stock blis", info: func(*testing.T) *debug.BuildInfo { return stockBinary() }},
		{name: "stock blis at another toolchain, without a router replace", info: func(*testing.T) *debug.BuildInfo {
			i := without(stockBinary(), stack.RouterModule)
			i.GoVersion = "go1.26.0"
			return i
		}},

		{name: "no build information", info: func(*testing.T) *debug.BuildInfo { return nil },
			want: []string{"no module build information"}},
		{name: "build information without a main module", info: func(*testing.T) *debug.BuildInfo {
			return &debug.BuildInfo{GoVersion: pinnedGo}
		}, want: []string{"no module build information"}},
		{name: "no stack record", info: func(*testing.T) *debug.BuildInfo { return pluginBinary() },
			s: func() *stack.Stack { return nil }, want: []string{"carries no stack.json"}},
		{name: "BLIS absent from the build", info: func(*testing.T) *debug.BuildInfo {
			return without(pluginBinary(), stack.SimulatorModule)
		}, want: []string{"BLIS module: the build information names no module holding BLIS's packages"}},
		{name: "BLIS replaced by a local directory", info: func(t *testing.T) *debug.BuildInfo {
			i := pluginBinary()
			dep(t, i, stack.SimulatorModule).Replace = &debug.Module{Path: "../inference-sim"}
			return i
		}, want: []string{"BLIS module: built with a local directory in place of " + stack.SimulatorModule + " v0.26.0"}},
		{name: "BLIS replaced by a local directory, (devel)", info: func(t *testing.T) *debug.BuildInfo {
			i := pluginBinary()
			dep(t, i, stack.SimulatorModule).Replace = &debug.Module{Path: "../inference-sim", Version: "(devel)"}
			return i
		}, want: []string{"BLIS module: built with a local directory in place of " + stack.SimulatorModule}},
		{name: "BLIS replaced by another module", info: func(t *testing.T) *debug.BuildInfo {
			i := pluginBinary()
			dep(t, i, stack.SimulatorModule).Replace = &debug.Module{Path: "example.com/blisfork", Version: "v0.26.1"}
			return i
		}, want: []string{"BLIS module: built with example.com/blisfork v0.26.1 in place of " + stack.SimulatorModule + " v0.26.0"}},
		{name: "BLIS from a Go workspace", info: func(t *testing.T) *debug.BuildInfo {
			i := pluginBinary()
			dep(t, i, stack.SimulatorModule).Version = "(devel)"
			return i
		}, want: []string{"BLIS module: built from a Go workspace or an unversioned " + stack.SimulatorModule}},
		{name: "BLIS with no version and no replacement", info: func(t *testing.T) *debug.BuildInfo {
			i := pluginBinary()
			dep(t, i, stack.SimulatorModule).Version = ""
			return i
		}, want: []string{"BLIS module: built from a Go workspace or an unversioned " + stack.SimulatorModule}},
		{name: "another inference-sim module as the main module is checked", info: func(*testing.T) *debug.BuildInfo {
			i := pluginBinary()
			i.Main = debug.Module{Path: stack.SimulatorModule + "-other", Version: "v0.1.0"}
			i.GoVersion = "go1.27.1"
			return i
		}, want: []string{"toolchain: built with go1.27.1"}},
		{name: "a module under the inference-sim organisation as the main module is checked", info: func(*testing.T) *debug.BuildInfo {
			i := pluginBinary()
			i.Main = debug.Module{Path: "github.com/inference-sim/other", Version: "v0.1.0"}
			i.GoVersion = "go1.27.1"
			return i
		}, want: []string{"toolchain: built with go1.27.1"}},
		{name: "toolchain differs", info: func(*testing.T) *debug.BuildInfo {
			i := pluginBinary()
			i.GoVersion = "go1.27.1"
			return i
		}, want: []string{"toolchain: built with go1.27.1, stack.json pins " + pinnedGo + " (set GOTOOLCHAIN=" + pinnedGo + " or add `toolchain " + pinnedGo + "` to the plugin's go.mod)"}},
		{name: "toolchain remedy names stack.json's toolchain", info: func(*testing.T) *debug.BuildInfo { return pluginBinary() },
			s:    func() *stack.Stack { s := pins(); s.Toolchain = "go1.28.0"; return s },
			want: []string{"stack.json pins go1.28.0 (set GOTOOLCHAIN=go1.28.0 or add `toolchain go1.28.0` to the plugin's go.mod)"}},
		{name: "toolchain with an experiment differs", info: func(*testing.T) *debug.BuildInfo {
			i := pluginBinary()
			i.GoVersion = pinnedGo + " X:boringcrypto"
			return i
		}, want: []string{"toolchain: built with " + pinnedGo + " X:boringcrypto, stack.json pins " + pinnedGo}},
		{name: "router fork missing its replace", info: func(t *testing.T) *debug.BuildInfo {
			i := pluginBinary()
			dep(t, i, stack.RouterModule).Replace = nil
			return i
		}, want: []string{"router fork: built with " + stack.RouterModule + " v1.0.0 and no replacement, " + forkPin}},
		{name: "router fork at another version", info: func(t *testing.T) *debug.BuildInfo {
			i := pluginBinary()
			dep(t, i, stack.RouterModule).Replace.Version = "v1.0.0-blis.5"
			return i
		}, want: []string{"router fork: built with " + stack.RouterFork + " v1.0.0-blis.5 replacing " + stack.RouterModule + ", " + forkPin}},
		{name: "router replaced by another fork", info: func(t *testing.T) *debug.BuildInfo {
			i := pluginBinary()
			dep(t, i, stack.RouterModule).Replace = &debug.Module{Path: "example.com/llm-d-router", Version: pinnedFork}
			return i
		}, want: []string{"router fork: built with example.com/llm-d-router " + pinnedFork + " replacing " + stack.RouterModule + ", " + forkPin}},
		{name: "router replaced by a local directory", info: func(t *testing.T) *debug.BuildInfo {
			i := pluginBinary()
			dep(t, i, stack.RouterModule).Replace = &debug.Module{Path: "../llm-d-router"}
			return i
		}, want: []string{"router fork: built with a local directory replacing " + stack.RouterModule + ", " + forkPin}},
		{name: "router absent from the build", info: func(*testing.T) *debug.BuildInfo {
			return without(pluginBinary(), stack.RouterModule)
		}, want: []string{"router fork: built with no " + stack.RouterModule + ", " + forkPin}},
		{name: "stack record pins no router fork", info: func(*testing.T) *debug.BuildInfo { return pluginBinary() },
			s:    func() *stack.Stack { s := pins(); s.Modules = nil; return s },
			want: []string{"router fork: stack.json pins no module replacing " + stack.RouterModule}},
		{name: "every difference at once", info: func(t *testing.T) *debug.BuildInfo {
			i := pluginBinary()
			i.GoVersion = "go1.27.1"
			dep(t, i, stack.SimulatorModule).Replace = &debug.Module{Path: "../inference-sim"}
			dep(t, i, stack.RouterModule).Replace = nil
			return i
		}, want: []string{"BLIS module: built with a local directory", "toolchain: built with go1.27.1", "router fork: built with " + stack.RouterModule + " v1.0.0 and no replacement"}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			s := pins()
			if c.s != nil {
				s = c.s()
			}
			err := checkPins(c.info(t), s)
			if len(c.want) == 0 {
				if err != nil {
					t.Fatalf("refused: %v", err)
				}
				return
			}
			if err == nil {
				t.Fatalf("not refused; want an error naming %q", c.want)
			}
			for _, w := range c.want {
				if !strings.Contains(err.Error(), w) {
					t.Errorf("error %q does not name %q", err, w)
				}
			}
		})
	}
}

// The committed stack.json pins what checkPins compares: a toolchain and exactly one module
// replacing the llm-d router. A record without them would refuse every plugin binary.
func TestCheckPins_TheEmbeddedStackPinsWhatItChecks(t *testing.T) {
	s, err := stack.Parse(stackJSON)
	if err != nil {
		t.Fatal(err)
	}
	info := pluginBinary()
	info.GoVersion = s.Toolchain
	fork, ok := s.Module(stack.RouterFork)
	if !ok {
		t.Fatalf("stack.json pins no %s", stack.RouterFork)
	}
	dep(t, info, stack.RouterModule).Replace.Version = fork.Version
	if err := checkPins(info, s); err != nil {
		t.Fatalf("a plugin binary on the embedded pins is refused: %v", err)
	}
}

// checkBinary decides stock blis before it reads stack.json, so a stock binary is never refused
// over its stack record, and a plugin binary's stack.json must be present and parse.
func TestCheckBinary(t *testing.T) {
	offPins := func() *debug.BuildInfo { i := pluginOnEmbedded(); i.GoVersion = "go1.0.0"; return i }
	cases := []struct {
		name string
		info *debug.BuildInfo
		raw  []byte
		want string // a substring of the error; "": no error
	}{
		{name: "stock blis with a malformed stack.json", info: stockBinary(), raw: []byte("{not json")},
		{name: "stock blis with an empty stack.json", info: stockBinary(), raw: []byte{}},
		{name: "stock blis with the embedded stack.json", info: stockForEmbedded(), raw: stackJSON},
		{name: "plugin binary on the embedded pins", info: pluginOnEmbedded(), raw: stackJSON},
		{name: "plugin binary off the embedded pins", info: offPins(), raw: stackJSON,
			want: "toolchain: built with go1.0.0"},
		{name: "plugin binary with a malformed stack.json", info: pluginOnEmbedded(), raw: []byte("{not json"),
			want: "compiled-in stack.json does not parse (invalid character"},
		{name: "plugin binary with a stack.json of another kind", info: pluginOnEmbedded(), raw: []byte(`{"kind":"Other"}`),
			want: "compiled-in stack.json does not parse (kind \"Other\""},
		{name: "plugin binary with an empty stack.json", info: pluginOnEmbedded(), raw: []byte{},
			want: "carries no stack.json"},
		{name: "plugin binary with no stack.json", info: pluginOnEmbedded(), raw: nil,
			want: "carries no stack.json"},
		{name: "no build information, malformed stack.json", info: nil, raw: []byte("{not json"),
			want: "no module build information"},
		{name: "no main module, malformed stack.json", info: &debug.BuildInfo{GoVersion: pinnedGo}, raw: []byte("{not json"),
			want: "no module build information"},
		{name: "no main module, embedded stack.json", info: &debug.BuildInfo{GoVersion: pinnedGo}, raw: stackJSON,
			want: "no module build information"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			err := checkBinary(c.info, c.raw)
			if c.want == "" {
				if err != nil {
					t.Fatalf("refused: %v", err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), c.want) {
				t.Fatalf("error %v, want one naming %q", err, c.want)
			}
		})
	}
}

// pluginOnEmbedded is a plugin binary's build information on the embedded stack.json's pins.
func pluginOnEmbedded() *debug.BuildInfo {
	i := stockForEmbedded()
	i.Main = debug.Module{Path: pluginModule, Version: "v1.2.0"}
	i.Deps = append(i.Deps, &debug.Module{Path: stack.SimulatorModule, Version: "v0.26.0"})
	return i
}

// mainBuildEnv makes the test binary run Main with the build information it names, so the
// wiring of Main is tested: off-pins refuses, stock runs the command.
const mainBuildEnv = "BLISMAIN_TEST_BUILD"

func TestMain(m *testing.M) {
	switch os.Getenv(mainBuildEnv) {
	case "":
		os.Exit(m.Run())
	case "stock":
		readBuildInfo = stockForEmbedded
	case "off-pins":
		readBuildInfo = func() *debug.BuildInfo {
			i := pluginOnEmbedded()
			i.GoVersion = "go1.0.0"
			return i
		}
	}
	Main()
	os.Exit(0)
}

// stockForEmbedded is stock blis's build information on the embedded stack.json's pins.
func stockForEmbedded() *debug.BuildInfo {
	s, err := stack.Parse(stackJSON)
	if err != nil {
		panic(err)
	}
	fork, _ := s.Module(stack.RouterFork)
	return &debug.BuildInfo{GoVersion: s.Toolchain, Main: debug.Module{Path: stack.SimulatorModule, Version: "(devel)"},
		Deps: []*debug.Module{{Path: stack.RouterModule, Version: "v1.0.0",
			Replace: &debug.Module{Path: stack.RouterFork, Version: fork.Version}}}}
}

// Main refuses a plugin binary off the pins at start-up, before any command runs, and names
// the difference; stock blis runs the command.
func TestMain_RefusesAPluginBinaryOffThePins(t *testing.T) {
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct {
		build    string
		wantExit int
		stderr   string
		stdout   string
	}{
		{build: "off-pins", wantExit: 1, stderr: "toolchain: built with go1.0.0"},
		{build: "stock", wantExit: 0, stdout: `"llm_d"`},
	} {
		t.Run(c.build, func(t *testing.T) {
			cmd := exec.Command(exe, "version", "--json")
			cmd.Env = append(os.Environ(), mainBuildEnv+"="+c.build)
			var out, errOut bytes.Buffer
			cmd.Stdout, cmd.Stderr = &out, &errOut
			err := cmd.Run()
			code := 0
			if ee, ok := err.(*exec.ExitError); ok {
				code = ee.ExitCode()
			} else if err != nil {
				t.Fatal(err)
			}
			if code != c.wantExit {
				t.Fatalf("exit %d, want %d\nstdout:\n%s\nstderr:\n%s", code, c.wantExit, out.String(), errOut.String())
			}
			if !strings.Contains(errOut.String(), c.stderr) {
				t.Errorf("stderr does not name %q:\n%s", c.stderr, errOut.String())
			}
			if !strings.Contains(out.String(), c.stdout) {
				t.Errorf("stdout does not hold %q:\n%s", c.stdout, out.String())
			}
			if c.wantExit != 0 && out.Len() != 0 {
				t.Errorf("a refused binary wrote to stdout:\n%s", out.String())
			}
		})
	}
}
