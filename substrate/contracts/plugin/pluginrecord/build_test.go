package pluginrecord_test

import (
	"archive/zip"
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"gopkg.in/yaml.v3"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/result/pluginrec"
)

// stubModule is a plugin module of its own, example.com/stubplugin: a control-loop plugin whose
// package registers its factory, reports its settings and its evidence.
var stubModule = map[string]string{
	"go.mod": "module example.com/stubplugin\n\ngo 1.24\n\nrequire github.com/inference-sim/inference-sim v0.0.0-00010101000000-000000000000\n",
	"stub.go": `package stubplugin

import (
	"github.com/inference-sim/inference-sim/substrate/contracts/plugin"
	"github.com/inference-sim/inference-sim/substrate/contracts/plugin/pluginrecord"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/coefficient"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/result/pluginrec"
)

type Loop interface{ plugin.Finisher[struct{}] }

var Seam = plugin.NewSeam[Loop, struct{}, struct{}, struct{}]("control_loops", nil)

func init() { Seam.Register("stub", New, struct{}{}) }

type stub struct{}

func New(plugin.Build[struct{}]) (Loop, error)    { return stub{}, nil }
func (stub) Finish() (struct{}, error)            { return struct{}{}, nil }
func (stub) Settings() (plugin.Settings, error)   { return plugin.Settings{}, nil }
func (stub) Evidence() (pluginrecord.Evidence, error) {
	src := []coefficient.Source{{Kind: "model", Cite: "evidence/latency.md", Role: "primary"}}
	return pluginrecord.Evidence{Parameters: []pluginrec.Parameter{{Name: "latency", Value: 2, Units: "s", Method: "measured", Sources: src}},
		Status: &pluginrec.Evidence{Status: "verified", Sources: src, Strength: pluginrec.Strength{Coverage: "a stub", Cases: 1, Sampling: "exhaustive", Bound: "exact"}}}, nil
}
`,
}

// appMain is a plugin binary's main package: it builds the stub's instance through the
// configuration rule, starts the record with the running binary's build, marks the instance
// as having acted, and prints the record.
const appMain = `package main

import (
	"fmt"
	"math/rand"
	"os"

	"gopkg.in/yaml.v3"

	"example.com/stubplugin"
	"github.com/inference-sim/inference-sim/substrate/contracts/plugin"
	"github.com/inference-sim/inference-sim/substrate/contracts/plugin/pluginconfig"
	"github.com/inference-sim/inference-sim/substrate/contracts/plugin/pluginrecord"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/result"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/result/pluginrec"
)

func main() {
	built, err := pluginconfig.Build(stubplugin.Seam, []pluginconfig.Entry{{Seam: "control_loops", Name: "stub"}},
		func(plugin.InstanceID) plugin.Streams {
			return plugin.StreamsFunc(func(string) *rand.Rand { return rand.New(rand.NewSource(1)) })
		}, struct{}{})
	if err != nil {
		fail(err)
	}
	h, err := pluginrecord.HostedOf(built[0])
	if err != nil {
		fail(err)
	}
	h.Upstream = &pluginrec.Upstream{Controller: "a stub", Version: "v1"} // a control loop's host gives it
	rec, err := pluginrecord.Start(pluginrecord.RunningBuild(), []pluginrecord.Hosted{h})
	if err != nil {
		fail(err)
	}
	if err := rec.Acted(h.ID); err != nil {
		fail(err)
	}
	r := &result.Result{}
	if err := rec.Attach(r); err != nil {
		fail(err)
	}
	out, err := yaml.Marshal(r.Plugins)
	if err != nil {
		fail(err)
	}
	os.Stdout.Write(out)
}

func fail(err error) { fmt.Fprintln(os.Stderr, err); os.Exit(1) }
`

// writeProxy serves the stub module at v1.0.0 from a file-system module proxy under dir.
func writeProxy(t *testing.T, dir string) {
	t.Helper()
	v := filepath.Join(dir, "example.com", "stubplugin", "@v")
	if err := os.MkdirAll(v, 0o755); err != nil {
		t.Fatal(err)
	}
	write(t, filepath.Join(v, "list"), "v1.0.0\n")
	write(t, filepath.Join(v, "v1.0.0.info"), `{"Version":"v1.0.0","Time":"2026-12-01T00:00:00Z"}`)
	write(t, filepath.Join(v, "v1.0.0.mod"), stubModule["go.mod"])
	f, err := os.Create(filepath.Join(v, "v1.0.0.zip"))
	if err != nil {
		t.Fatal(err)
	}
	z := zip.NewWriter(f)
	for _, name := range []string{"go.mod", "stub.go"} {
		w, err := z.Create("example.com/stubplugin@v1.0.0/" + name)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := w.Write([]byte(stubModule[name])); err != nil {
			t.Fatal(err)
		}
	}
	if err := z.Close(); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
}

func write(t *testing.T, path, content string) {
	t.Helper()
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
}

// A plugin built as its own module, into a binary of another module that has BLIS as a
// dependency, is recorded from the build information (#2888 §3, Provenance): at a tagged
// version it is that module at that version; replaced by a local directory it is marked so.
// BLIS's own entry is read as a dependency, the main module is recorded as the main module,
// and the not_reproducible build (BLIS is a local directory here, and the main module has no
// version) records the sha256 of the executable that ran.
func TestAPluginBinaryOfAnotherModule(t *testing.T) {
	if testing.Short() {
		t.Skip("builds a binary")
	}
	root, err := filepath.Abs(filepath.Join("..", "..", "..", ".."))
	if err != nil {
		t.Fatal(err)
	}
	// The build is hermetic: it downloads nothing and writes nothing to this machine's module
	// cache. Its own module cache is a fresh directory, filled from the stub's file proxy and,
	// for BLIS's dependencies, from the real cache's download directory read as a second file
	// proxy (GOPROXY=off for anything else).
	goEnv, err := exec.Command("go", "env", "GOMODCACHE").Output()
	if err != nil {
		t.Fatal(err)
	}
	realCache := filepath.Join(strings.TrimSpace(string(goEnv)), "cache", "download")
	stubInRealCache := []string{filepath.Join(strings.TrimSpace(string(goEnv)), "example.com", "stubplugin@v1.0.0"),
		filepath.Join(realCache, "example.com", "stubplugin")}
	for _, p := range stubInRealCache {
		if _, err := os.Stat(p); err == nil {
			t.Fatalf("%s is in this machine's module cache before the test; remove it, or the test cannot show it writes nothing there", p)
		}
	}
	for _, local := range []bool{false, true} {
		name := map[bool]string{false: "tagged", true: "local"}[local]
		t.Run(name, func(t *testing.T) {
			tmp := t.TempDir()
			proxy, app, stubDir := filepath.Join(tmp, "proxy"), filepath.Join(tmp, "app"), filepath.Join(tmp, "stubplugin")
			writeProxy(t, proxy)
			for _, d := range []string{app, stubDir} {
				if err := os.MkdirAll(d, 0o755); err != nil {
					t.Fatal(err)
				}
			}
			for n, c := range stubModule {
				write(t, filepath.Join(stubDir, n), c)
			}
			// The plugin binary's module states BLIS's own requirements, as H3 asks a plugin module
			// to (the router fork's replace included), so its module graph, pruned as BLIS's is,
			// needs only the modules BLIS's own build reads: a cold cache that has built BLIS has
			// them all.
			blisMod, err := os.ReadFile(filepath.Join(root, "go.mod"))
			if err != nil {
				t.Fatal(err)
			}
			gomod := strings.Replace(string(blisMod), "module github.com/inference-sim/inference-sim\n", "module example.com/app\n", 1)
			if gomod == string(blisMod) {
				t.Fatal("BLIS's go.mod does not start with its module line")
			}
			gomod += "\nrequire (\n\texample.com/stubplugin v1.0.0\n\tgithub.com/inference-sim/inference-sim v0.0.0-00010101000000-000000000000\n)\n\n" +
				"replace github.com/inference-sim/inference-sim => " + root + "\n"
			if local {
				gomod += "replace example.com/stubplugin => " + stubDir + "\n"
			}
			blisSum, err := os.ReadFile(filepath.Join(root, "go.sum"))
			if err != nil {
				t.Fatal(err)
			}
			write(t, filepath.Join(app, "go.sum"), string(blisSum))
			write(t, filepath.Join(app, "go.mod"), gomod)
			write(t, filepath.Join(app, "main.go"), appMain)
			bin := filepath.Join(tmp, "app.bin")
			cmd := exec.Command("go", "build", "-o", bin, ".")
			cmd.Dir = app
			cmd.Env = append(os.Environ(), "GOMODCACHE="+filepath.Join(tmp, "modcache"),
				"GOPROXY=file://"+filepath.ToSlash(proxy)+",file://"+filepath.ToSlash(realCache)+",off",
				"GOFLAGS=-mod=mod -modcacherw", "GOSUMDB=off", "GONOSUMDB=", "GONOPROXY=", "GOPRIVATE=",
				"GOWORK=off", "GOTOOLCHAIN=local")
			if out, err := cmd.CombinedOutput(); err != nil {
				t.Fatalf("go build: %v\n%s", err, out)
			}
			for _, p := range stubInRealCache {
				if _, err := os.Stat(p); err == nil {
					t.Errorf("the build wrote %s into this machine's module cache", p)
				}
			}
			out, err := exec.Command(bin).Output()
			if err != nil {
				t.Fatalf("the plugin binary: %v", err)
			}
			if bytes.Contains(out, []byte(root)) || bytes.Contains(out, []byte(stubDir)) {
				t.Errorf("a local replacement's directory is in the record:\n%s", out)
			}
			var pl pluginrec.Record
			if err := yaml.Unmarshal(out, &pl); err != nil {
				t.Fatalf("%v\n%s", err, out)
			}
			data, err := os.ReadFile(bin)
			if err != nil {
				t.Fatal(err)
			}
			sum := sha256.Sum256(data)

			if pl.Build.Main.Path != "example.com/app" || pl.Build.BLIS.Path != blisPath ||
				pl.Build.BLIS.Replace == nil || !pl.Build.BLIS.Replace.Local {
				t.Errorf("build = %+v", pl.Build)
			}
			in := pl.Instances[0]
			want := pluginrec.Module{Path: "example.com/stubplugin", Version: "v1.0.0"}
			if local {
				want.Replace = &pluginrec.ModuleReplace{Local: true}
			}
			if in.ID != "control_loops/stub#0" || in.Package != "example.com/stubplugin" || !moduleEqual(in.Module, want) {
				t.Errorf("instance = %+v, want module %+v", in, want)
			}
			rp := pl.Build.Reproducibility
			var reasons []pluginrec.ReproducibilityReason
			if local {
				reasons = append(reasons, pluginrec.ReproducibilityReason{Reason: pluginrec.ReasonLocalReplacement, Module: "example.com/stubplugin"})
			}
			reasons = append(reasons, pluginrec.ReproducibilityReason{Reason: pluginrec.ReasonLocalReplacement, Module: blisPath},
				pluginrec.ReproducibilityReason{Reason: pluginrec.ReasonUnversionedModule, Module: "example.com/app"})
			if rp.Status != pluginrec.NotReproducible || !slices.Equal(rp.Reasons, reasons) || rp.ExecutableSHA256 != hex.EncodeToString(sum[:]) {
				t.Errorf("reproducibility = %+v, want reasons %+v and the executable's sha256 %x", rp, reasons, sum)
			}
			if len(pl.Sections) == 0 || !slices.Equal(pl.Sections["window"], []string{"control_loops/stub#0"}) {
				t.Errorf("sections = %v", pl.Sections)
			}
		})
	}
}

func moduleEqual(a, b pluginrec.Module) bool {
	if a.Path != b.Path || a.Version != b.Version || (a.Replace == nil) != (b.Replace == nil) {
		return false
	}
	return a.Replace == nil || *a.Replace == *b.Replace
}
