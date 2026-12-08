package cmd

// The in-process entry point: evaluate one scenario with blis estimate, run or replay from the
// documents and options the command line takes, and get the bytes the command prints.
//
// It is for a driver that evaluates many points in one process: the catalog and registry are opened
// once, by OpenSession, and each Evaluate reads them instead of loading them again. At the
// command line that load, the process start and the data's decode are most of an estimate (design
// section 8.12 gives the figures; the speed-up is measured by TestSessionSpeedup...). The
// command is the same code path: Evaluate builds the verb's command, runs its Run function, and
// collects what that function writes. Nothing here restates a resolution, a default or a refusal.
//
// What a call does, in order:
//
//  1. It takes the process's evaluation turn. The commands resolve their configuration into package
//     state (the options' variables and the values the start-up adopts: the model, the engine, the
//     kernel opened, the run protocol), and that state is the command's, so two evaluations cannot
//     overlap: concurrent calls queue, each is evaluated alone, and each gives the Result it would
//     give alone. Evaluating in parallel inside one process needs that state moved into a value each
//     call owns (a change to every function the start-up calls); until then a driver that wants
//     cores runs a Session in each of several processes.
//  2. It resets every variable the commands set (resetEvaluationState) and builds the verb's command
//     afresh, which sets every option's variable to its default, so a call starts as a process does
//     and no call sees another's options, adoptions or memo of what it resolved.
//  3. It gives the call a fork of the opened data (load.Data.Fork): the same catalog and registry,
//     and its own record of the entries the call selected, which is what the Result's data section
//     states. A shared record would put one call's lookups in the next call's Result.
//  4. It points logrus at the call's own log and turns a fatal into a returned error: the fatal's
//     message is the cause the command line prints, and the process does not exit.
//
// Exactness of what is shared between calls. Read-only: the opened catalog and registry. Memos,
// which the byte gate holds exact (a run with memos on and off is byte-identical, TestParity...):
// the cost model's balls-in-bins and normal-order tables, which depend on their arguments alone.
// Nothing else survives a call.
//
// The collector. The reduced form's start-up holds the collector off (startGC), which is a
// process-wide setting. An in-process call does not touch it by default (gcManaged is clear): the
// host's other goroutines and the host's own GOGC are the host's to set. SessionOptions.HoldGC
// restores the command line's policy for the length of each call.

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"runtime/debug"
	"strings"

	"github.com/sirupsen/logrus"
	"github.com/spf13/cobra"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"github.com/inference-sim/inference-sim/substrate/load"
)

// Verb names the command an evaluation runs.
type Verb string

// The three evaluating commands.
const (
	VerbEstimate Verb = "estimate"
	VerbRun      Verb = "run"
	VerbReplay   Verb = "replay"
)

// DataOptions name the catalog and registry a Session opens, as --catalog, --registry,
// --catalog-overlay and --registry-overlay do. Empty is the copy embedded in the build (or the
// directory BLIS_CATALOG or BLIS_REGISTRY names, as at the command line).
type DataOptions struct {
	Catalog, Registry                 string
	CatalogOverlays, RegistryOverlays []string
}

// SessionOptions configure OpenSession.
type SessionOptions struct {
	Data DataOptions
	// Defaults and Stack are the repository's defaults.yaml and stack.json, which the binary compiles
	// in (SetBundledDefaults, SetBundledStack). A host that is not the blis binary sets them here so
	// its Results record the build's pins; nil leaves what the process has.
	Defaults, Stack []byte
	// HoldGC keeps the collector off during a reduced-form estimate's start-up, as the command line
	// does, and puts the process's settings back when the call returns. The setting is process-wide,
	// so it changes the collector for the host's other goroutines while the call runs.
	HoldGC bool
}

// Session holds the opened catalog and registry for many evaluations. It is safe for concurrent
// use: calls are evaluated one at a time (see the file comment).
type Session struct {
	opts SessionOptions
	base *load.Data
	key  string
	args []string // the data options, as the options that state them
}

// EvalRequest is one evaluation: the command and the options and documents it takes at the
// command line, after the command's name (--scenario, --scenarios, --concurrency, --frame, ...).
// The data options belong to the Session; one an EvalRequest also states is read as the command
// reads it, and a value other than the Session's opens that data afresh for the call.
type EvalRequest struct {
	Verb Verb
	Args []string
}

// Evaluation is what a call produced.
type Evaluation struct {
	// Stdout is the document the command prints on standard output: the Result, in JSON or, with
	// --format yaml, YAML. For the same inputs it is byte-for-byte what the command line prints.
	Stdout []byte
	// Stderr is what the command prints on standard error besides its log: the --view summary.
	Stderr []byte
	// Log is the command's diagnostics (what the command line prints to standard error through
	// logrus, at the level --log names).
	Log []byte
}

// Refusal is the error of an evaluation the command refuses: Cause is the text the command line
// prints as its fatal message, and the error's text is the same.
type Refusal struct{ Cause string }

func (r *Refusal) Error() string { return r.Cause }

// evaluationTurn is the process's one evaluation at a time: the commands' state is package state.
var evaluationTurn = make(chan struct{}, 1)

// inProcessEvaluation says an evaluation (and not a process that runs one command) is running.
var inProcessEvaluation bool

// OpenSession opens the catalog and registry o names once and returns the Session that evaluates
// against them. A refusal of the data is the error, as it is at the command line.
func OpenSession(ctx context.Context, o SessionOptions) (*Session, error) {
	s := &Session{opts: o}
	s.args = dataArgs(o.Data)
	_, _, err := s.call(ctx, func() error {
		// The build's pins are package state the evaluations read: they are set in the turn, not beside it.
		if o.Defaults != nil {
			SetBundledDefaults(o.Defaults)
		}
		if o.Stack != nil {
			SetBundledStack(o.Stack)
		}
		resetEvaluationState()
		catalogPath, registryPath = o.Data.Catalog, o.Data.Registry
		catalogOverlays, registryOverlays = o.Data.CatalogOverlays, o.Data.RegistryOverlays
		opts := dataOptions()
		s.key = dataKey(opts)
		d, err := openEngineData(opts)
		if err != nil {
			return fmt.Errorf("the catalog and registry: %w", err)
		}
		s.base = d
		return nil
	})
	if err != nil {
		return nil, err
	}
	return s, nil
}

// Close releases the Session's data. A Session is not used after it. It takes the evaluation's turn, so it waits for an
// evaluation that is running and no evaluation reads the data as it is released.
func (s *Session) Close() {
	evaluationTurn <- struct{}{}
	s.base = nil
	<-evaluationTurn
}

// dataArgs are the data options as the options that state them.
func dataArgs(d DataOptions) []string {
	var a []string
	if d.Catalog != "" {
		a = append(a, "--catalog", d.Catalog)
	}
	if d.Registry != "" {
		a = append(a, "--registry", d.Registry)
	}
	for _, o := range d.CatalogOverlays {
		a = append(a, "--catalog-overlay", o)
	}
	for _, o := range d.RegistryOverlays {
		a = append(a, "--registry-overlay", o)
	}
	return a
}

// Evaluate runs req against the Session's data and returns what the command prints. A command that
// refuses returns a *Refusal; a malformed option returns the error the command line prints for it.
// ctx bounds the wait for the evaluation's turn: an evaluation that has started runs to its end.
func (s *Session) Evaluate(ctx context.Context, req EvalRequest) (*Evaluation, error) {
	switch req.Verb {
	case VerbEstimate, VerbRun, VerbReplay:
	default:
		return nil, fmt.Errorf("unknown verb %q: evaluate estimate, run or replay", req.Verb)
	}
	var stdout, stderr bytes.Buffer
	log, _, err := s.call(ctx, func() error {
		if s.base == nil { // read in the turn: Close releases the data in it
			return errors.New("the Session is closed")
		}
		resetEvaluationState()
		openedData, openedFor = s.base.Fork(), s.key
		if s.opts.HoldGC {
			gcManaged = true
			defer restoreGC()
		}
		resultStdout, resultStderr = &stdout, &stderr
		c := newVerbCommand(req.Verb)
		c.SetArgs(append(append([]string{}, s.args...), req.Args...))
		c.SetOut(io.Discard)
		c.SetErr(io.Discard)
		c.SilenceUsage, c.SilenceErrors = true, true
		return c.Execute()
	})
	if err != nil {
		return nil, err
	}
	return &Evaluation{Stdout: stdout.Bytes(), Stderr: stderr.Bytes(), Log: log}, nil
}

// fatalExit is the panic a logrus fatal raises in an evaluation, in place of the process exit.
type fatalExit struct{}

// fatalCapture keeps the message of the last fatal log entry: the cause.
type fatalCapture struct{ cause string }

func (*fatalCapture) Levels() []logrus.Level {
	return []logrus.Level{logrus.FatalLevel, logrus.PanicLevel}
}
func (f *fatalCapture) Fire(e *logrus.Entry) error {
	f.cause = e.Message
	return nil
}

// call runs body as the process's one evaluation: it takes the turn, takes over logrus and the
// result streams, and puts everything back. It returns the log the body wrote.
func (s *Session) call(ctx context.Context, body func() error) (log []byte, _ struct{}, err error) {
	select {
	case evaluationTurn <- struct{}{}:
	case <-ctx.Done():
		return nil, struct{}{}, ctx.Err()
	}
	defer func() { <-evaluationTurn }()

	logger := logrus.StandardLogger()
	var logBuf bytes.Buffer
	capture := &fatalCapture{}
	prevOut, prevExit, prevLevel := logger.Out, logger.ExitFunc, logger.GetLevel()
	prevHooks := logger.ReplaceHooks(make(logrus.LevelHooks))
	prevGC, prevOutStreams := gcManaged, [2]io.Writer{resultStdout, resultStderr}
	logger.SetOutput(&logBuf)
	logger.ExitFunc = func(int) { panic(fatalExit{}) }
	logger.AddHook(capture)
	inProcessEvaluation, gcManaged = true, false
	defer func() {
		logger.SetOutput(prevOut)
		logger.ExitFunc = prevExit
		logger.SetLevel(prevLevel)
		logger.ReplaceHooks(prevHooks)
		inProcessEvaluation, gcManaged = false, prevGC
		resultStdout, resultStderr = prevOutStreams[0], prevOutStreams[1]
		resetEvaluationState()
		log = logBuf.Bytes()
		if r := recover(); r != nil {
			if _, ok := r.(fatalExit); ok {
				cause := capture.cause
				if cause == "" {
					cause = "the command refused with its log level hiding the cause (--log panic)"
				}
				err = &Refusal{Cause: cause}
				return
			}
			err = fmt.Errorf("internal error in the evaluation: %v\n%s", r, strings.TrimSpace(string(debug.Stack())))
		}
	}()
	return nil, struct{}{}, body()
}

// newVerbCommand is a command of the verb with every option declared afresh, which sets each
// option's variable to its default. The variables the other two commands declare are set to their
// defaults too (they are declared first), so a call sees none of an earlier call's.
func newVerbCommand(v Verb) *cobra.Command {
	build := map[Verb]func() *cobra.Command{
		VerbRun: func() *cobra.Command {
			c := &cobra.Command{Use: runCmd.Use, Short: runCmd.Short, Run: runCmd.Run}
			configureRunCmd(c)
			return c
		},
		VerbEstimate: func() *cobra.Command {
			c := &cobra.Command{Use: estimateCmd.Use, Short: estimateCmd.Short, Run: estimateCmd.Run}
			configureEstimateCmd(c)
			return c
		},
		VerbReplay: func() *cobra.Command {
			c := &cobra.Command{Use: replayCmd.Use, Short: replayCmd.Short, Run: replayCmd.Run}
			configureReplayCmd(c)
			return c
		},
	}
	for _, other := range []Verb{VerbRun, VerbEstimate, VerbReplay} {
		if other != v {
			build[other]()
		}
	}
	return build[v]()
}

// resetEvaluationState puts the variables the commands set, other than the options' own, back to
// what a new process has. The options' variables are set by declaring the options (newVerbCommand).
func resetEvaluationState() {
	acceptanceRecord = nil
	adoptedEngines = map[adoptedKey]engine.Engine{}
	adoptedSGLang = nil
	assumptionsReported = false
	blockSizeTokens = 0
	dataParallelism = 0
	dpLoadBalancing = ""
	enableExpertParallel = false
	engineAssumed = nil
	flagGiven = func(string) bool { return false }
	frameDoc, frameRecordedSources, frameSet = nil, nil, nil
	fromResult = nil
	gpu = ""
	kernelDeploymentExperts, kernelDeploymentTopK, kernelDeploymentVocab = 0, 0, 0
	kernelOpened, kernelPDOpened = nil, nil
	longPrefillTokenThreshold = 0
	loraReservedBytesForKV = 0
	maxModelLen, maxNumBatchedTokens, maxNumSeqs = 0, 0, 0
	model = ""
	noEnablePrefixCaching = false
	numSpeculativeTokens = 0
	openedData, openedFor = nil, ""
	poolSpeculation = nil
	preemptionPolicy = ""
	prefixCacheRecords = nil
	prefixHit = kvPrefixHit{}
	resultFlagOverrides, resultInputOptions, resultOptionFiles = nil, nil, nil
	runProto = runProtocol{}
	scenarioDecodeOffload, scenarioOffload = nil, nil
	scenarioEngine = engineRef{}
	scenarioOverrides = nil
	scenarioRouter, scenarioStatesRouter = routerInputs{}, false
	scenarioShape = scenarioShapeT{}
	scheduler = ""
	sequenceState = kvSequenceState{}
	resetSGLangKernels()
	sglangPD = nil
	sloPriorityOverrides = nil
	speculativeMethod = ""
	tensorParallelism = 0
	totalKVBlocks = 0
	workloadAcceptance, workloadResolved = nil, nil
	resetEngineOverrides()
}

// dataKey is the identity of the data options runData compares to know the data it holds is the
// data the options name.
func dataKey(o load.Options) string {
	return fmt.Sprintf("%q", []any{o.Catalog, o.Registry, o.CatalogOverlays, o.RegistryOverlays})
}
