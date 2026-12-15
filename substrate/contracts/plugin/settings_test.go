package plugin_test

import (
	"errors"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/plugin"
)

// configured is a stub that reports its settings (plugin.Configured).
type configured struct {
	stub
	report   plugin.Settings
	panicked bool
}

func (c *configured) Settings() (plugin.Settings, error) {
	if c.panicked {
		panic("settings")
	}
	return c.report, c.fail
}

func buildOne(t *testing.T, p loop) *plugin.Instance[loop, report] {
	t.Helper()
	s := newSeam()
	s.Register("p", func(plugin.Build[host]) (loop, error) { return p, nil }, struct{}{})
	in, err := s.New("p", 0, nil, streams("x"), host{})
	if err != nil {
		t.Fatal(err)
	}
	return in
}

// #2888 H7: an instance reports its settings through Settings, as the caller's own copy.
func TestSettingsReportsTheInstancesSettingsAsACopy(t *testing.T) {
	c := &configured{report: plugin.Settings{Canonical: []byte("a: 1\n"),
		Sources: []plugin.SettingSource{{Setting: "a", Kind: plugin.SourceSchemaDefault}}}}
	in := buildOne(t, c)
	got, err := in.Settings()
	if err != nil {
		t.Fatal(err)
	}
	if string(got.Canonical) != "a: 1\n" || len(got.Sources) != 1 || got.Sources[0].Kind != plugin.SourceSchemaDefault {
		t.Fatalf("Settings() = %+v", got)
	}
	got.Canonical[0], got.Sources[0].Setting = 'b', "b"
	if string(c.report.Canonical) != "a: 1\n" || c.report.Sources[0].Setting != "a" {
		t.Error("changing the report changed the plugin's own")
	}
}

// A plugin that does not report its settings, one whose report fails or panics, and a call
// after Finish are each a *CallError naming the instance and the call "Settings".
func TestSettingsRefusals(t *testing.T) {
	cases := map[string]struct {
		p        loop
		finish   bool
		panicked bool
		want     string
	}{
		"not configured": {p: &stub{}, want: "plugin.Configured"},
		"fails":          {p: &configured{stub: stub{fail: errors.New("bad window")}}, want: "bad window"},
		"panics":         {p: &configured{panicked: true}, panicked: true, want: "settings"},
		"after finish":   {p: &configured{}, finish: true, want: "already finished"},
	}
	for name, c := range cases {
		in := buildOne(t, c.p)
		if c.finish {
			if _, err := in.Finish(); err != nil {
				t.Fatal(err)
			}
		}
		_, err := in.Settings()
		var ce *plugin.CallError
		if !errors.As(err, &ce) {
			t.Errorf("%s: got %v, want a *CallError", name, err)
			continue
		}
		if ce.Call != "Settings" || ce.ID.String() != "control_loops/p#0" || ce.Panicked != c.panicked || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: got %+v (%v), want the call Settings of control_loops/p#0 saying %q", name, ce, err, c.want)
		}
	}
}
