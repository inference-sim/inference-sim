package cmd

// blis run --check and blis replay --check (#3012): the command's whole start-up -- the scenario
// load, the catalog resolve, the deployment adoption and lowering (the MegaMoE refusals among
// them), the pool, topology and capacity gates, the engine build and the router -- and then a
// third evaluator, check, in place of runExact. Both commands check the Result and trace
// paths without writing either output. Run also checks the first workload draw, the
// warm-up against the request cap and the fitness weights. The check stops before the
// first simulated step and prints one check document on standard output instead of a Result:
//
//	{"valid": false, "refusals": ["<the message a full run refuses with>"], "warnings": ["..."]}
//
// A start-up refuses by logrus.Fatalf (CLI errors -> logrus.Fatalf, R1). Under --check a hook on
// the standard logger records the refusal, and its exit function prints the document before the
// process exits, so every refusal site reports the same message a full run prints without being
// edited. The exit status follows `blis schema validate` (schema_commands.go): 0 valid, 1 refused,
// 2 could not run.

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"syscall"

	"github.com/sirupsen/logrus"
	"github.com/spf13/cobra"

	"github.com/inference-sim/inference-sim/sim/cluster"
)

// checkOnly is --check: run the start-up and stop before the first simulated step.
var checkOnly bool

// The exit status of a check, as `blis schema validate` exits.
const (
	checkExitValid       = 0
	checkExitRefused     = 1
	checkExitCouldNotRun = 2
)

// checkDocument is what --check prints on standard output.
type checkDocument struct {
	Valid bool `json:"valid"`
	// Refusals holds the refusal, the message a full run refuses with. A start-up stops at its
	// first refusal, so it holds at most one.
	Refusals []string `json:"refusals"`
	// Warnings holds each warning the start-up logged, in order: the kernel's skipped-rule
	// findings ("skipped rule <rule>: <message>", as a full run logs them) among them.
	Warnings []string `json:"warnings"`
}

// checkRecorder is the logrus hook of a check: it records the start-up's warnings and its refusal.
type checkRecorder struct {
	mu       sync.Mutex
	stdout   io.Writer
	warnings []string
	refusal  string
	// exit is an explicit status for a refusal, taking precedence over inputUnreadable.
	exit    int
	written bool
}

// activeCheck is the recorder of the check this process runs, nil outside --check.
var activeCheck *checkRecorder

func (r *checkRecorder) Levels() []logrus.Level {
	return []logrus.Level{logrus.PanicLevel, logrus.FatalLevel, logrus.WarnLevel}
}

func (r *checkRecorder) Fire(e *logrus.Entry) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	if e.Level == logrus.WarnLevel {
		r.warnings = append(r.warnings, e.Message)
	} else if r.refusal == "" {
		r.refusal = e.Message
	}
	return nil
}

// write prints the check document once on the real standard output.
func (r *checkRecorder) write(valid bool) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.written {
		return
	}
	r.written = true
	doc := checkDocument{Valid: valid, Refusals: []string{}, Warnings: r.warnings}
	if doc.Warnings == nil {
		doc.Warnings = []string{}
	}
	if !valid {
		doc.Refusals = []string{r.refusal}
	}
	// The messages are written as the run's stderr states them: "<" and ">" are not escaped.
	enc := json.NewEncoder(r.stdout)
	enc.SetEscapeHTML(false)
	_ = enc.Encode(doc)
}

// refusedExit is the status a refusal exits with: could not run when a site said so or when the
// refusal is a file the command could not read, refused otherwise.
func (r *checkRecorder) refusedExit() int {
	if r.exit != 0 {
		return r.exit
	}
	if inputUnreadable(r.refusal) {
		return checkExitCouldNotRun
	}
	return checkExitRefused
}

// unreadableMarks are the texts the operating system's errors end with when a named file cannot
// be read (fs.ErrNotExist, fs.ErrPermission and the path errors of a directory).
var unreadableMarks = []string{"no such file or directory", "permission denied", "is a directory", "not a directory"}

// inputUnreadable says whether a refusal is a file the command could not read: it could not run.
func inputUnreadable(msg string) bool {
	for _, m := range unreadableMarks {
		if strings.HasSuffix(msg, m) {
			return true
		}
	}
	return false
}

// checkInputFatalf is logrus.Fatalf for an input the command could not run with (usage, or a file
// that is not there): under --check it exits checkExitCouldNotRun, not checkExitRefused.
func checkInputFatalf(format string, args ...any) {
	checkFatalf(checkExitCouldNotRun, format, args...)
}

func checkFatalf(exit int, format string, args ...any) {
	if activeCheck != nil {
		activeCheck.mu.Lock()
		activeCheck.exit = exit
		activeCheck.mu.Unlock()
	}
	logrus.Fatalf(format, args...)
}

// runCheck runs a command's start-up under --check. A refusal prints the document and exits from
// the logger's exit function, before any deferred step of the start-up runs; a start-up that
// reaches the check evaluator prints {"valid": true} and returns, and the process exits 0.
func runCheck(startup func()) {
	r := &checkRecorder{stdout: os.Stdout}
	std := logrus.StandardLogger()
	// A check that returns leaves the process as it found it (tests run commands in-process).
	stdout, exit, hooks := os.Stdout, std.ExitFunc, logrus.LevelHooks{}
	for l, hs := range std.Hooks {
		hooks[l] = append([]logrus.Hook(nil), hs...)
	}
	defer func() {
		os.Stdout, std.ExitFunc, activeCheck = stdout, exit, nil
		std.ReplaceHooks(hooks)
	}()
	activeCheck = r
	std.AddHook(r)
	std.ExitFunc = func(int) {
		code := r.refusedExit()
		r.write(false)
		os.Exit(code)
	}
	// Standard output carries the check document alone: anything else the start-up prints goes to
	// standard error.
	os.Stdout = os.Stderr
	defer func() {
		if p := recover(); p != nil {
			r.mu.Lock()
			if r.refusal == "" {
				r.refusal = fmt.Sprintf("blis could not complete the check: %v", p)
			}
			r.mu.Unlock()
			r.write(false)
			os.Exit(checkExitCouldNotRun)
		}
	}()
	startup()
	r.write(true)
}

// checkWarnLevel raises the log level to warn under --check, so the document lists every warning
// whatever --log says.
func checkWarnLevel() {
	if checkOnly && !logrus.IsLevelEnabled(logrus.WarnLevel) {
		logrus.SetLevel(logrus.WarnLevel)
	}
}

// checkGeneratorRequests is the request cap a check builds the generated workload with.
const checkGeneratorRequests = 1000

// checkGeneratorCap is the request cap the generated workload is built with: maxRequests, and
// under --check at most checkGeneratorRequests. The lazy generator dry-runs its streaming loop over
// every request up to the cap when it is built (enumerateSurvivingSessionsPerClient,
// sim/workload/stream.go:1306), which is time linear in the cap and no rule: the loop has no exit
// but the cap and the empty heap, and returns no error. Only the generator sees this limit.
// The warm-up check uses the run's actual cap.
func checkGeneratorCap(maxRequests int64) int64 {
	if checkOnly && (maxRequests == 0 || maxRequests > checkGeneratorRequests) {
		return checkGeneratorRequests
	}
	return maxRequests
}

// checkStartup is what the check evaluators of run and replay share: the router built, the
// skipped-rule findings logged as a full run logs them, the cluster's own start-up
// (ClusterSimulator.CheckStartup: what Run refuses before its first event, refused with the text
// the full command gives, failed names its prefix). It runs no simulated step.
func checkStartup(ensureGateway func(), cs *cluster.ClusterSimulator, failed string) {
	ensureGateway()
	warnSkippedRules()
	if err := cs.CheckStartup(); err != nil {
		logrus.Fatalf("%s: %v", failed, err)
	}
}

func checkGoodput() {
	if _, _, _, err := resolveGoodputCLIFlags(goodputSLOTTFT, goodputSLOITL, goodputSLOE2E); err != nil {
		logrus.Fatalf("%v", err)
	}
}

func checkTraceOutput(prefix string) {
	if prefix != "" {
		checkOutputPath(prefix+".yaml", "Trace export failed: writing trace header")
		checkOutputPath(prefix+".csv", "Trace export failed: creating trace data file")
	}
}

func checkResultOutput() {
	if resultOutput != "" {
		checkOutputPath(resultOutput, "--output "+resultOutput)
	}
}

// Report the open error against the original path, as writeResult and ExportTraceV2 do.
// An unwritable output is a refusal even when its error ends like a missing input file.
func checkOutputPath(path, action string) {
	if err := outputWriteAccess(path); err != nil {
		checkFatalf(checkExitRefused, "%s: %v", action, &os.PathError{Op: "open", Path: path, Err: err})
	}
}

// outputWriteAccess checks permissions without creating or truncating the output file.
func outputWriteAccess(path string) error {
	// Bound the walk as filepath.EvalSymlinks does, even if links change under us.
	for range 255 {
		// Stat follows links, so a link cycle fails here. If the target exists,
		// only the file itself needs to be writable.
		info, err := os.Stat(path)
		if err == nil {
			if info.IsDir() {
				return syscall.EISDIR
			}
			return outputFileAccess(path)
		}
		if !errors.Is(err, os.ErrNotExist) {
			return errors.Unwrap(err)
		}

		// Creation needs write and search permission in the target's parent.
		// A dangling link may name a different directory from its own.
		dir, _ := filepath.Split(path)
		target, err := os.Readlink(path)
		if errors.Is(err, os.ErrNotExist) {
			if dir == "" {
				dir = "."
			}
			return outputDirAccess(dir)
		}
		if err != nil {
			return errors.Unwrap(err)
		}
		path = target
		if !filepath.IsAbs(target) {
			path = dir + target
		}
	}
	return syscall.ELOOP
}

// check is the evaluator of blis run --check.
func (s *inferenceSession) check() {
	checkStartup(s.ensureGateway, s.cs, "Simulation failed")
	// Building the source already draws each client's first request.
	if err := s.requestSource.Err(); err != nil {
		logrus.Fatalf("Workload sampler failure: %v", err)
	}
	checkGoodput()
	// Run exports the trace before computing fitness and writing the Result.
	checkTraceOutput(traceOutput)
	if fitnessWeights != "" {
		runFitness(&cluster.RawMetrics{}, fitnessWeights)
	}
	checkResultOutput()
}

// check is the evaluator of blis replay --check.
func (s *replaySession) check() {
	checkStartup(s.ensureGateway, s.cs, "Replay simulation failed")
	checkGoodput()
	// Replay writes the Result before re-exporting its trace.
	checkResultOutput()
	checkTraceOutput(replayTraceOutput)
}

// codedError is an error that exits with its code (Execute) and prints its own message.
type codedError struct {
	err  error
	code exitCode
}

func (e codedError) Error() string   { return e.err.Error() }
func (e codedError) Unwrap() []error { return []error{e.err, e.code} }

// checkRequested says whether the command line asks for --check, for a flag error that stopped
// the parse before the flag was read.
func checkRequested(cmd *cobra.Command) bool {
	f := cmd.Flags().Lookup("check")
	if f == nil {
		return false // a command without a --check flag
	}
	if f.Changed {
		return checkOnly
	}
	for _, a := range os.Args[1:] {
		if a == "--check" || a == "--check=true" {
			return true
		}
	}
	return false
}

// checkFlagError is the flag error of run and replay: under --check it prints the document and
// exits checkExitCouldNotRun; otherwise it is cobra's error.
func checkFlagError(cmd *cobra.Command, err error) error {
	if !checkRequested(cmd) {
		return err
	}
	r := &checkRecorder{stdout: os.Stdout, refusal: err.Error()}
	r.write(false)
	return codedError{err, exitCode(checkExitCouldNotRun)}
}

// warnSkippedRules logs each rule the kernel skipped, with its finding. Each vLLM pool checks the
// whole deployment, so one report covers every pool and instance.
func warnSkippedRules() {
	if kernelOpened == nil {
		return
	}
	for _, finding := range kernelOpened.Provenance().SkippedRuleFindings {
		logrus.Warnf("skipped rule %s: %s", finding.Rule, finding.Message)
	}
}

// errCheckReplications is the refusal of --check with --replications.
var errCheckReplications = errors.New("--check runs the start-up of one run; it does not take replications (--replications or the frame's replications)")

const checkFlagUsage = "Apply every start-up rule (scenario load, catalog resolve, deployment adoption and " +
	"lowering, the capacity gates, the engine build) and stop before the first simulated step. " +
	"Check --output and --trace-output without creating or truncating the requested files. " +
	"Run also checks the first workload draw, the warm-up against the request cap and --fitness-weights. Standard " +
	"output is one JSON document instead of a Result: {\"valid\", \"refusals\": [the message a full run " +
	"refuses with], \"warnings\": [each start-up warning, the skipped-rule findings among them]}. Exit 0 " +
	"valid, 1 refused, 2 could not run (a usage error or a file that cannot be read)."

func init() {
	for _, c := range []*cobra.Command{runCmd, replayCmd} {
		c.Flags().BoolVar(&checkOnly, "check", false, checkFlagUsage) // flag errors: refuseRemovedFlags
	}
}
