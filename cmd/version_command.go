package cmd

import (
	"fmt"
	"io"
	"runtime/debug"
	"sort"
	"strings"

	"github.com/spf13/cobra"

	"github.com/inference-sim/inference-sim/internal/stack"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/result"
)

// bundledStack is the repository's stack.json compiled into the binary (main.go embeds it):
// the upstream commits this build runs (LIF-6).
var bundledStack []byte

// SetBundledStack installs the compiled-in stack.json. Called once by main.
func SetBundledStack(b []byte) { bundledStack = b }

// buildStack is the compiled-in stack.json, or nil when the build has none (a test binary).
func buildStack() *stack.Stack {
	if bundledStack == nil {
		return nil
	}
	s, err := stack.Parse(bundledStack)
	if err != nil {
		return nil
	}
	return s
}

// llmdCommit is the llm-d commit the router fork is based on, from the compiled-in stack.json,
// or "" for a build that has none.
func llmdCommit() string {
	if s := buildStack(); s != nil {
		return s.Router.Commit
	}
	return ""
}

// engineReport is one engine kind as this build runs it: the engine's own upstream release and
// commit, the release whose engine behaviour the cost model runs (the same pair when the engine's
// rules encode its own release), and the deployment roles the engine can run.
type engineReport struct {
	Kind string `json:"kind"`
	// Version is the upstream release this build runs for Kind, and Commit the commit it names:
	// the pair stack.json records and every Result's engine record states. The engine's rules
	// were ported from this tree.
	Version string `json:"version"`
	Commit  string `json:"commit"`
	// KernelBehaviourVersion is the release whose engine behaviour this build runs for Kind, and
	// KernelBehaviourCommit the commit it names. An engine whose rules encode its own release
	// reports the same pair as Version and Commit; one whose cost model runs a different release
	// names that release.
	KernelBehaviourVersion string `json:"kernel_behaviour_version"`
	KernelBehaviourCommit  string `json:"kernel_behaviour_commit"`
	// Roles are the deployment roles this build can run the kind in: a colocated pool, or one
	// side of a prefill/decode deployment.
	Roles []deployment.Role `json:"roles"`
}

// versionDocument is `blis version --json`'s document. It is the build's identity plus the
// engines it runs: the same facts the text form prints, addressed by name rather than by line.
type versionDocument struct {
	InferenceSim string `json:"inference_sim"`
	Substrate    string `json:"substrate"`
	// Engines is one record per engine kind this build runs, sorted by kind.
	Engines []engineReport `json:"engines"`
	// LLMD is the llm-d release the router fork is based on, and that fork's commit. Absent for
	// a build with no compiled-in stack, which reports the simulator and substrate alone.
	LLMD *versionLLMD `json:"llm_d,omitempty"`
}

// versionLLMD is the llm-d release a build's router fork is based on.
type versionLLMD struct {
	Version    string `json:"version"`
	Commit     string `json:"commit"`
	RouterFork string `json:"router_fork"`
}

var versionJSON bool

var versionCmd = &cobra.Command{
	Use:   "version",
	Short: "Print the commits this build runs and each engine's pins and roles",
	Long: "Print the simulator build, the substrate, the llm-d commit the router is based on, and, " +
		"for every engine kind, the engine's own version and commit beside the release whose engine " +
		"behaviour this build runs and the deployment roles it can run. An engine's version and " +
		"commit are the pair stack.json records and every Result's engine record states (LIF-6); " +
		"the kernel-behaviour pin is the cost model's own where it differs from the engine's tree, " +
		"and an engine whose rules encode its own release reports both pairs equal. A scenario " +
		"states none of them: the build fixes them. A user who needs another upstream commit uses " +
		"the inference-sim release that runs it. With --json the output is " +
		"{\"inference_sim\", \"substrate\", \"engines\": [{\"kind\", \"version\", \"commit\", " +
		"\"kernel_behaviour_version\", \"kernel_behaviour_commit\", \"roles\"}], \"llm_d\"}, with " +
		"one engine record per kind, sorted by kind. The JSON shape is not a published contract " +
		"until a SUB-19 schema under substrate/contracts/spec defines it.",
	Args:         cobra.NoArgs,
	SilenceUsage: true,
	RunE: func(cmd *cobra.Command, _ []string) error {
		info, _ := debug.ReadBuildInfo()
		rev := revisionsFrom(info)
		engines := engineModels()
		if versionJSON {
			return writeJSON(cmd.OutOrStdout(), versionDocumentOf(rev, engines))
		}
		return printVersion(cmd.OutOrStdout(), rev, engines)
	},
}

// versionDocumentOf is the build's identity and engines as `version --json` reports them.
func versionDocumentOf(rev result.Revisions, engines []engineReport) versionDocument {
	out := versionDocument{
		InferenceSim: rev.Simulator,
		Substrate:    rev.Substrate,
		Engines:      engines,
	}
	router := rev.Router
	if router == "" {
		router = "unknown"
	}
	if s := buildStack(); s != nil {
		out.LLMD = &versionLLMD{Version: s.Router.Version, Commit: s.Router.Commit, RouterFork: router}
	}
	return out
}

// printVersion writes the text form. Each engine line keeps the `engine <kind> <version> <commit>`
// shape, with the engine's own pin in the positional columns, and appends the kernel-behaviour
// pin and roles in parentheses, so a caller that reads the release positionally reads the same
// pair a Result's engine record states.
func printVersion(w io.Writer, rev result.Revisions, engines []engineReport) error {
	var b strings.Builder
	fmt.Fprintf(&b, "inference-sim %s\n", rev.Simulator)
	fmt.Fprintf(&b, "substrate %s\n", rev.Substrate)
	for _, e := range engines {
		roles := make([]string, len(e.Roles))
		for i, r := range e.Roles {
			roles[i] = string(r)
		}
		fmt.Fprintf(&b, "engine %s %s %s (kernel behaviour %s %s; roles %s)\n",
			e.Kind, e.Version, e.Commit, e.KernelBehaviourVersion, e.KernelBehaviourCommit,
			strings.Join(roles, ","))
	}
	router := rev.Router
	if router == "" {
		router = "unknown"
	}
	if s := buildStack(); s != nil {
		fmt.Fprintf(&b, "llm-d %s %s (router fork %s)\n", s.Router.Version, s.Router.Commit, router)
	} else {
		fmt.Fprintf(&b, "llm-d unknown (router fork %s)\n", router)
	}
	_, err := io.WriteString(w, b.String())
	return err
}

// engineModels is every engine kind this build runs, sorted by kind. Each engine's build site
// supplies its own record (vllmEngineModel in cmd/engine_build.go, sglangEngineModel in
// cmd/sglang_engine.go), so this function holds no version, commit or role of its own.
func engineModels() []engineReport {
	models := []engineReport{sglangEngineModel(), vllmEngineModel()}
	sort.Slice(models, func(i, j int) bool { return models[i].Kind < models[j].Kind })
	return models
}

func init() {
	versionCmd.Flags().BoolVar(&versionJSON, "json", false, "print JSON")
	rootCmd.AddCommand(versionCmd)
}
