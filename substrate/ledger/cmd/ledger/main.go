// Command ledger generates and checks the data ledger under catalog/ledger/ (design §10.2).
//
//	ledger ingest-inferencex -rows R -partition P [-revision REV] DIR
//	    Generate units/inferencex.jsonl.gz, reports/inferencex.yaml, legacy-map.yaml and
//	    legacy-points.jsonl.gz in DIR from the rows export.sql printed and from the records
//	    sources.yaml pins as supplements, which it fetches from the source's API.
//	ledger ingest-configiq -rows R -data D [-check] DIR
//	    Generate units/configiq.jsonl.gz and reports/configiq.yaml in DIR from the downloaded
//	    configiq revision D (checked against its sources.yaml pins) and the rows
//	    ledger/configiq/export.py printed from it; with -check, require the committed files to
//	    equal them byte for byte (D4).
//	ledger configiq-assets DIR
//	    Print the configiq revision and each file it pins, one per line, for the nightly job.
//	ledger ingest-vllm-perf -rows R -recipes C [-check] DIR
//	    Generate units/vllm-ci-perf.jsonl.gz and its report from the rows and recipes
//	    ledger/vllmperf/export.py printed (checked against their sources.yaml pins).
//	ledger ingest-sglang-nightly -artifacts D [-check] DIR
//	    Generate units/sglang-nightly.jsonl.gz and its report from the pinned artifact zips in D.
//	ledger sglang-nightly-assets DIR
//	    Print each pinned nightly artifact (run, attempt, name, id), one per line.
//	ledger ingest-sglang-traces -listing L [-check] DIR
//	    Generate units/sglang-traces.jsonl.gz and its report from the traces listing
//	    ledger/sglangtraces/export.py printed.
//	ledger check [-release] DIR
//	    Load and check every committed ledger file (D3, D4, D6). With -release, also require
//	    the two published lists a release carries, the fit and anchor lists nonempty.
//	ledger check-generated -rows R -partition P DIR
//	    Regenerate into a scratch directory and require each generated file to equal the
//	    committed one byte for byte (D4).
//	ledger check-base BASE DIR
//	    D4's check against the ledger at the pull request's merge base, including that each
//	    added alias table equals the generated one; D12's: no measurement space version, grid
//	    or submission at the merge base is changed or removed; and VAL-6's: each passing steward
//	    verdict the pull request adds lands values that hash to its pre-registration. BASE and
//	    DIR are catalog/ledger of a substrate tree, whose registry/gates it also reads.
//	ledger validate [-require FILE] [-members FILE] [-base DIR] [-draws FILE] [-approvals FILE] CATALOG [FILE...]
//	    Check the stewardship records, measurement spaces, grids and submitted attempts of
//	    CATALOG, or only FILEs, as validate-catalog does in CI, printing the same lines (LIF-8,
//	    D12). Offline; no secret.
//	ledger grid-status [-times FILE | -configs] CATALOG [GRID...]
//	    Each grid's deadline, its attempts by class and its missing points (D12), or with
//	    -configs its drawn configurations. Offline.
//	ledger attempt -grid G -source S -config C -outcome O -fingerprint FILE -image DIGEST [-data FILE -url URL] [-reason TEXT] -out FILE CATALOG
//	    Append the next numbered attempt at C to a submission file (the reference harness's writer).
//	ledger fit-entry -name N -value V -units U -method M -chip C -fit-units A,B [-validated M] [-rationale TEXT]
//	    Print a registry entry fitted to fit units, with its method and cited units (D1).
//	ledger candidate-hash -chip CHIP SET_FILE
//	    Print the content hash of a steward's candidate values: the set's entries scoped to CHIP.
//	ledger candidate-set -chip CHIP -set NAME -values SHA256 -registry DIR CANDIDATE_SET_FILE
//	    Make DIR, a copy of the release's registry, the one a candidate is scored with: its set
//	    holds only CHIP's entries the candidate's, which must hash to SHA256; print the hash of
//	    the values it then holds (VAL-6).
//	ledger preregister -id ID -chip CHIP -engine ENGINE -out FILE SET_FILE
//	    Write a steward's pre-registration of the candidate in SET_FILE (VAL-6, D12).
//	ledger draw-grids (-release VERSION -commit SHA | -candidate ID) -draws FILE -at TIME [-times FILE] [-issues FILE] -out DIR LEDGER   (seed-holding)
//	    Draw the release grids of the active stewarded chips, or a candidate's grid (D12),
//	    counting the grids drawn so far from the draws record.
//	ledger record-draws -record FILE GRID...
//	    Append drawn grids to the draws record (D12); the record-draws job pushes it.
//	ledger steward-gate -candidate ID -set FILE [-lanes FILE] -times FILE -draws FILE -out FILE LEDGER   (seed-holding)
//	    Write the gate's sealed verdict on a steward's candidate after its grid's deadline (VAL-6).
//	ledger support-inputs -release VERSION=COMMIT [-previous VERSION] (-tree VERSION=DIR... | -repo DIR) [-lowered VERSION=ENGINE,...]... -draws FILE -times FILE [-issues FILE] [-conformance CHIP/ENGINE=RESULT]... [-out FILE] LEDGER
//	    What the substrate holds for each catalog chip and engine's support level at a release
//	    (COV-14): priced, the calibrated condition, the steward, the price changes and the
//	    release and candidate grids with their prospective units and missing points. The
//	    dashboard's scoring computes the level and the stewarded band from it.
//	ledger steward-findings [-registry DIR] [-require FILE] [-conformance RESULT]... LEDGER
//	    The refresh findings the substrate sees by itself (LIF-9): fit_available,
//	    unmatched_entry and coverage_drift. Offline.
//	ledger seal-judgments -dashboard DIR -commit SHA -draws FILE -times FILE [-gates DIR] -out DIR LEDGER   (seed-holding)
//	    Take the dashboard's judgment of each closed release grid from its checkout at SHA and
//	    seal it, for the release (VAL-6 Reach, D12).
//	ledger refresh-items -issues FILE -times FILE [-findings FILE]... CATALOG
//	    The nightly job's refresh items (LIF-9): which to open, one per chip, engine and
//	    trigger, and the window of each open one. Offline.
//	ledger members -current FILE [-previous FILE] -times FILE -today DAY -out FILE
//	    The TeamMembership record of the next night: the teams' members, and who left since.
//	ledger teams CATALOG
//	    Each active stewardship record's team and chips, for the nightly job.
//	ledger carry-forward -issues FILE -times FILE -draws FILE [-judgments DIR] [-gates DIR] [-coefficients DIR] LEDGER   (seed-holding)
//	    The release's check that a chip whose release grid shows a regression carries the last
//	    unregressed release's value for each value its steward proposed since (VAL-6, D12),
//	    from sealed judgments and verdicts.
//	ledger generate-aliases -source S -reason TEXT -out FILE BASE DIR
//	    Generate the alias table that pairs BASE's and DIR's identities for the same records.
//	ledger scan-roles ROOT
//	    Refuse any tracked file under ROOT, other than the published lists, that assigns a role.
//	ledger lint-workflows WORKFLOWS
//	    D7's lint of the seed-holding workflows.
//	ledger release [-times FILE] -out DIR LEDGER   (seed-holding: reads LEDGER_SEED)
//	ledger join [-assign LEDGER [-times FILE]] READS...   (seed-holding with -assign)
//	    -times is the StewardshipTimes input that judges the attempts at drawn grids (D12).
//	ledger partition-prep [-source S] [-require A,B] -out REPORT [-propose FILE] LEDGER READS...
//	    The D2 join report for the move to partition version 2: which units of an anchor-only
//	    source no consumer read under a training role. Reads no seed and assigns no role.
//	ledger check-report REPORT LEDGER
//	    Refuse a seed-holding job's output that names a unit or aggregates fewer than 10 (D7).
//	ledger candidate-units -out FILE LEDGER
//	    List the units a candidate job predicts: every unit not on the published lists.
//	ledger measured-inferencex -rows R -out FILE LEDGER
//	    Write each InferenceX unit's measured values and lane, for the seed-holding jobs.
//	ledger supplement-records -out FILE [-id ID] LEDGER
//	    Fetch the InferenceX records sources.yaml pins as supplements, refuse any whose content
//	    differs from its pin, and write them as a JSON list, exactly as the source served them.
//	    The file is an input for a run, never a committed file (X12).
//	ledger pin-supplement -url U -ids A,B,...
//	    Print the sources.yaml pins (record id and content SHA-256) of those records, for a
//	    ledger owner who adds a supplement.
//	ledger feed -rows R -url U [-url U...] -out DIR LEDGER   (needs the network)
//	    Read the API's feed, reconcile it with the pinned dump's rows (the dump owns the record
//	    ids up to its last, the feed those above; a run on both sides keeps the date its dump
//	    records give it), and write the reconciliation report and the supplements to pin to DIR.
//	    Changes nothing under LEDGER.
//	ledger aggregate -job J -role R -predictions P -candidate SHA -measured M -out FILE LEDGER  (seed-holding)
//	    Reduce a candidate's predictions on the units of role R to aggregates (D7).
//
//	ledger method-error [-registry DIR] [-candidate SHA -out FILE] [-table FILE] [-check FILE]
//	    VAL-5: the typical error of each method, leaving one chip out, per primitive family.
//	ledger transfer-error [-registry DIR] (-out FILE | -check FILE)
//	    VAL-5: the error of the cross-generation transfer rule against roofline, leaving one
//	    generation out; -check requires FILE to equal what the registry and catalog give now.
//
// Exit 0 when everything passes, 1 when a check fails, 2 on misuse.
package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"

	"gopkg.in/yaml.v3"

	validate "github.com/inference-sim/inference-sim/substrate/contracts/check"
	"github.com/inference-sim/inference-sim/substrate/ledger"
	"github.com/inference-sim/inference-sim/substrate/ledger/configiq"
	"github.com/inference-sim/inference-sim/substrate/ledger/inferencex"
	"github.com/inference-sim/inference-sim/substrate/ledger/sglangnightly"
	"github.com/inference-sim/inference-sim/substrate/ledger/sglangtraces"
	"github.com/inference-sim/inference-sim/substrate/ledger/vllmperf"
	"github.com/inference-sim/inference-sim/substrate/validate/steward"
)

func main() { os.Exit(run(os.Args[1:], os.Stdout, os.Stderr)) }

var roleKeys = map[string]ledger.RoleKeyFunc{
	inferencex.SourceID:    inferencex.RoleKey,
	configiq.SourceID:      configiq.RoleKey,
	vllmperf.SourceID:      vllmperf.RoleKey,
	sglangnightly.SourceID: sglangnightly.RoleKey,
	sglangtraces.SourceID:  sglangtraces.RoleKey,
}

type usageError struct{ msg string }

func (u usageError) Error() string { return u.msg }

func run(args []string, stdout, stderr io.Writer) int {
	if len(args) == 0 {
		_, _ = fmt.Fprintln(stderr, "usage: ledger <ingest-inferencex|ingest-configiq|configiq-assets|ingest-vllm-perf|ingest-sglang-nightly|sglang-nightly-assets|ingest-sglang-traces|supplement-records|pin-supplement|feed|check|check-generated|check-base|validate|grid-status|attempt|fit-entry|candidate-hash|candidate-set|preregister|draw-grids|record-draws|steward-gate|support-inputs|steward-findings|seal-judgments|refresh-items|members|teams|carry-forward|generate-aliases|scan-roles|lint-workflows|release|join|partition-prep|check-report|candidate-units|measured-inferencex|aggregate|method-error|transfer-error> ...")
		return 2
	}
	cmds := map[string]func([]string, io.Writer) error{
		"ingest-inferencex":     cmdIngest,
		"ingest-configiq":       cmdIngestConfigiq,
		"configiq-assets":       cmdConfigiqAssets,
		"ingest-vllm-perf":      cmdIngestVLLMPerf,
		"ingest-sglang-nightly": cmdIngestSGLangNightly,
		"sglang-nightly-assets": cmdSGLangNightlyAssets,
		"ingest-sglang-traces":  cmdIngestSGLangTraces,
		"check":                 cmdCheck,
		"check-generated":       cmdCheckGenerated,
		"check-base":            cmdCheckBase,
		"validate":              cmdValidate,
		"grid-status":           cmdGridStatus,
		"attempt":               cmdAttempt,
		"fit-entry":             cmdFitEntry,
		"candidate-hash":        cmdCandidateHash,
		"candidate-set":         cmdCandidateSet,
		"preregister":           cmdPreregister,
		"draw-grids":            cmdDrawGrids,
		"record-draws":          cmdRecordDraws,
		"steward-gate":          cmdStewardGate,
		"support-inputs":        cmdSupportInputs,
		"refresh-items":         cmdRefreshItems,
		"members":               cmdMembers,
		"teams":                 cmdTeams,
		"carry-forward":         cmdCarryForward,
		"seal-judgments":        cmdSealJudgments,
		"steward-findings":      cmdStewardFindings,
		"generate-aliases":      cmdGenerateAliases,
		"scan-roles":            cmdScanRoles,
		"lint-workflows":        cmdLintWorkflows,
		"release":               cmdRelease,
		"join":                  cmdJoin,
		"partition-prep":        cmdPartitionPrep,
		"check-report":          cmdCheckReport,
		"candidate-units":       cmdCandidateUnits,
		"measured-inferencex":   cmdMeasuredInferenceX,
		"supplement-records":    cmdSupplementRecords,
		"pin-supplement":        cmdPinSupplement,
		"feed":                  cmdFeed,
		"aggregate":             cmdAggregate,
		"method-error":          cmdMethodError,
		"transfer-error":        cmdTransferError,
	}
	f, ok := cmds[args[0]]
	if !ok {
		_, _ = fmt.Fprintf(stderr, "ledger: unknown command %q\n", args[0])
		return 2
	}
	if err := f(args[1:], stdout); err != nil {
		_, _ = fmt.Fprintf(stderr, "ledger %s: %v\n", args[0], err)
		var u usageError
		if errors.As(err, &u) {
			return 2
		}
		return 1
	}
	return 0
}

func flags(name string) *flag.FlagSet {
	fs := flag.NewFlagSet(name, flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	return fs
}

func parse(fs *flag.FlagSet, args []string, nargs int, usage string) error {
	if err := fs.Parse(args); err != nil || fs.NArg() != nargs {
		return usageError{"usage: ledger " + usage}
	}
	return nil
}

// fetcher reads the API of a supplement. Tests replace it.
var fetcher = inferencex.HTTPFetcher()

// supplements fetches and checks every supplement the source pins.
func supplements(src *ledger.Source) ([]*inferencex.SupplementData, error) {
	var out []*inferencex.SupplementData
	for _, s := range src.Supplements {
		d, err := inferencex.FetchSupplement(s, fetcher)
		if err != nil {
			return nil, err
		}
		out = append(out, d)
	}
	return out, nil
}

// generate runs the InferenceX ingest and returns each generated file by its path under the
// ledger directory.
func generate(rowsPath, partitionPath, dir string) (map[string][]byte, *inferencex.Report, error) {
	raw, err := os.ReadFile(rowsPath)
	if err != nil {
		return nil, nil, err
	}
	sum := sha256.Sum256(raw)
	sources, err := ledger.LoadSources(dir)
	if err != nil {
		return nil, nil, err
	}
	src := sources.Lookup(inferencex.SourceID)
	if src == nil {
		return nil, nil, fmt.Errorf("%s names no %q source", ledger.FileSources, inferencex.SourceID)
	}
	rows, err := inferencex.ReadRows(bytes.NewReader(raw))
	if err != nil {
		return nil, nil, fmt.Errorf("%s: %w", rowsPath, err)
	}
	supps, err := supplements(src)
	if err != nil {
		return nil, nil, err
	}
	var sr []inferencex.SupplementRows
	for _, d := range supps {
		sr = append(sr, inferencex.SupplementRows{ID: d.ID, Rows: d.Rows})
	}
	units, rep, err := inferencex.IngestWithSupplements(rows, sr, src.Revision.Ref, hex.EncodeToString(sum[:]))
	if err != nil {
		return nil, nil, err
	}
	out := map[string][]byte{}
	var gz bytes.Buffer
	if err := ledger.EncodeUnits(&gz, units); err != nil {
		return nil, nil, err
	}
	out[src.Units] = gz.Bytes()
	if out["reports/"+inferencex.SourceID+".yaml"], err = yamlBytes(rep, "# Generated by `go run ./ledger/cmd/ledger ingest-inferencex`. Do not edit.\n"); err != nil {
		return nil, nil, err
	}

	praw, err := os.ReadFile(partitionPath)
	if err != nil {
		return nil, nil, err
	}
	labels, seed, err := inferencex.ReadPartition(bytes.NewReader(praw))
	if err != nil {
		return nil, nil, err
	}
	psum := sha256.Sum256(praw)
	part := ledger.LegacyPartition{URL: legacyPartitionURL, SHA256: hex.EncodeToString(psum[:]), Seed: seed}
	if part.SHA256 != legacyPartitionSHA256 {
		return nil, nil, fmt.Errorf("%s: sha256 %s, want the pinned partition %s", partitionPath, part.SHA256, legacyPartitionSHA256)
	}
	lm, points := ledger.BuildLegacy(inferencex.SourceID, part, labels, inferencex.PointUnits(rows, units, labels), units, legacyPointsFile)
	if out[ledger.FileLegacyMap], err = yamlBytes(lm, "# The legacy table (design §10.2): each legacy unit's side, FIT or HELD, from the partition\n# drawn before the ledger existed. Sides, not roles. Generated by\n# `go run ./ledger/cmd/ledger ingest-inferencex`. Do not edit.\n"); err != nil {
		return nil, nil, err
	}
	var pts bytes.Buffer
	if err := encodeLines(&pts, points); err != nil {
		return nil, nil, err
	}
	out[legacyPointsFile] = pts.Bytes()
	return out, rep, nil
}

const (
	legacyPartitionURL    = "https://github.com/inference-sim/inference-sim/blob/8e344596c35272e6f505df65c0935aeb5e0000ec/tools/validation/inferencex/partition/partition.v5.json.gz"
	legacyPartitionSHA256 = "90f1df60f5aa9decff7094d035ea44f4b63055e61616d90bcc0dcc30f4891d7e"
	legacyPointsFile      = "legacy-points.jsonl.gz"
)

func encodeLines(w io.Writer, points []ledger.LegacyPoint) error {
	var lines bytes.Buffer
	for _, p := range points {
		b, err := ledger.CanonicalStruct(p)
		if err != nil {
			return err
		}
		lines.Write(b)
		lines.WriteByte('\n')
	}
	return ledger.Gzip(w, lines.Bytes())
}

func yamlBytes(v any, header string) ([]byte, error) {
	var b bytes.Buffer
	b.WriteString(header)
	enc := yaml.NewEncoder(&b)
	enc.SetIndent(2)
	if err := enc.Encode(v); err != nil {
		return nil, err
	}
	if err := enc.Close(); err != nil {
		return nil, err
	}
	return b.Bytes(), nil
}

func cmdIngest(args []string, stdout io.Writer) error {
	fs := flags("ingest-inferencex")
	rows := fs.String("rows", "", "rows printed by ledger/inferencex/export.sql")
	partition := fs.String("partition", "", "the legacy partition, partition.v5.json.gz")
	if err := parse(fs, args, 1, "ingest-inferencex -rows R -partition P DIR"); err != nil {
		return err
	}
	if *rows == "" || *partition == "" {
		return usageError{"-rows and -partition are required"}
	}
	dir := fs.Arg(0)
	files, rep, err := generate(*rows, *partition, dir)
	if err != nil {
		return err
	}
	for _, rel := range sortedKeys(files) {
		p := filepath.Join(dir, filepath.FromSlash(rel))
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			return err
		}
		if err := os.WriteFile(p, files[rel], 0o644); err != nil {
			return err
		}
	}
	_, _ = fmt.Fprintf(stdout, "inferencex: %d records, %d units, %d role keys, %d duplicates, %d merged, %d joined units\n",
		rep.Records, rep.Units, rep.RoleKeys, rep.Duplicates, rep.Merged, rep.JoinedUnits)
	return nil
}

func cmdCheck(args []string, stdout io.Writer) error {
	fs := flags("check")
	release := fs.Bool("release", false, "also require the published lists a release carries, fit and anchor nonempty")
	if err := parse(fs, args, 1, "check [-release] DIR"); err != nil {
		return err
	}
	l, err := ledger.Load(fs.Arg(0), roleKeys)
	if err != nil {
		return err
	}
	if *release {
		if err := ledger.CheckRelease(fs.Arg(0)); err != nil {
			return fmt.Errorf("not releasable: %w", err)
		}
	}
	n := 0
	for _, us := range l.Units {
		n += len(us)
	}
	if n == 0 {
		return errors.New("the ledger holds no unit; a check over nothing passes nothing (X22)")
	}
	_, _ = fmt.Fprintf(stdout, "ledger: %d sources, %d units, partition version %d, seed recorded: %v\n",
		len(l.Sources.Sources), n, l.Config.PartitionVersion, l.Config.Seed.Created())
	return nil
}

func cmdCheckGenerated(args []string, stdout io.Writer) error {
	fs := flags("check-generated")
	rows := fs.String("rows", "", "rows printed by ledger/inferencex/export.sql")
	partition := fs.String("partition", "", "the legacy partition")
	if err := parse(fs, args, 1, "check-generated -rows R -partition P DIR"); err != nil {
		return err
	}
	dir := fs.Arg(0)
	files, _, err := generate(*rows, *partition, dir)
	if err != nil {
		return err
	}
	var errs []error
	for _, rel := range sortedKeys(files) {
		want := files[rel]
		got, err := os.ReadFile(filepath.Join(dir, filepath.FromSlash(rel)))
		if err != nil {
			errs = append(errs, err)
			continue
		}
		if strings.HasSuffix(rel, ".gz") {
			// Compare the content, not the compressor's output.
			if want, err = ledger.Gunzip(want); err == nil {
				got, err = ledger.Gunzip(got)
			}
			if err != nil {
				errs = append(errs, fmt.Errorf("%s: %w", rel, err))
				continue
			}
		}
		if !bytes.Equal(got, want) {
			errs = append(errs, fmt.Errorf("%s differs from the ingest tool's output; regenerate it with ledger ingest-inferencex", rel))
		}
	}
	if err := errors.Join(errs...); err != nil {
		return err
	}
	_, _ = fmt.Fprintf(stdout, "every generated ledger file equals the committed one (%d files)\n", len(files))
	return nil
}

func cmdCheckBase(args []string, stdout io.Writer) error {
	fs := flags("check-base")
	if err := parse(fs, args, 2, "check-base BASE DIR"); err != nil {
		return err
	}
	base, err := ledger.Load(fs.Arg(0), roleKeys)
	if err != nil {
		return fmt.Errorf("the merge base's ledger: %w", err)
	}
	cand, err := ledger.Load(fs.Arg(1), roleKeys)
	if err != nil {
		return err
	}
	gates := func(ledgerDir string) string { return filepath.Join(ledgerDir, "..", "..", "registry", "gates") }
	if err := errors.Join(ledger.CheckAgainstBase(base, cand), ledger.CheckAliasesAgainstBase(base, cand),
		steward.CheckSpacesAgainstBase(filepath.Dir(fs.Arg(0)), filepath.Dir(fs.Arg(1))),
		ledger.CheckLandingsAgainstBase(gates(fs.Arg(0)), gates(fs.Arg(1)), filepath.Join(fs.Arg(1), "..", "..", "registry", "coefficients"), cand.Published[ledger.RoleFit])); err != nil {
		return err
	}
	_, _ = fmt.Fprintln(stdout, "every unit at the merge base keeps its unit_id and role key, or is aliased")
	return nil
}

func cmdScanRoles(args []string, stdout io.Writer) error {
	fs := flags("scan-roles")
	if err := parse(fs, args, 1, "scan-roles ROOT"); err != nil {
		return err
	}
	root := fs.Arg(0)
	out, err := exec.Command("git", "-C", root, "ls-files", "-z").Output()
	if err != nil {
		return fmt.Errorf("git ls-files: %w", err)
	}
	var files []string
	for _, f := range strings.Split(string(out), "\x00") {
		if f != "" && scannable(f) {
			files = append(files, f)
		}
	}
	if len(files) == 0 {
		return errors.New("no files to scan (X22)")
	}
	if err := ledger.CheckNoRoles(root, files, isRoleFixture); err != nil {
		return err
	}
	_, _ = fmt.Fprintf(stdout, "%d files scanned; none assigns a role outside the published lists\n", len(files))
	return nil
}

// scannable selects data files: the role scan reads data, not code that names the roles.
func scannable(f string) bool {
	for _, ext := range []string{".yaml", ".yml", ".json", ".jsonl", ".jsonl.gz", ".csv", ".tsv"} {
		if strings.HasSuffix(f, ext) && !strings.HasPrefix(f, ".github/") {
			return true
		}
	}
	return false
}

// isRoleFixture names the test fixtures that hold roles on purpose, as known-bad inputs.
func isRoleFixture(f string) bool { return strings.HasPrefix(f, "ledger/testdata/roles/") }

func cmdLintWorkflows(args []string, stdout io.Writer) error {
	fs := flags("lint-workflows")
	if err := parse(fs, args, 1, "lint-workflows WORKFLOWS_DIR"); err != nil {
		return err
	}
	n, err := ledger.LintWorkflows(fs.Arg(0))
	if err != nil {
		return err
	}
	_, _ = fmt.Fprintf(stdout, "%d seed-holding jobs: each runs only from main in environment %q, and no candidate job holds the seed\n", n, ledger.SeedEnvironment)
	return nil
}

func seedFromEnv() (string, error) {
	s := os.Getenv("LEDGER_SEED")
	if s == "" {
		return "", errors.New("LEDGER_SEED is not set; only a seed-holding job in the ledger environment has it")
	}
	return s, nil
}

func cmdRelease(args []string, stdout io.Writer) error {
	fs := flags("release")
	out := fs.String("out", "", "directory to write fit.yaml, anchor.yaml and stewarded.yaml into")
	timesPath := fs.String("times", "", "the StewardshipTimes input that judges the attempts at drawn grids")
	if err := parse(fs, args, 1, "release [-times FILE] -out DIR LEDGER"); err != nil {
		return err
	}
	l, a, err := seedAssigner(fs.Arg(0))
	if err != nil {
		return err
	}
	if err := useGrids(a, l, *timesPath); err != nil {
		return err
	}
	lists, err := a.Release(l.Config, l.Units)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(*out, 0o755); err != nil {
		return err
	}
	for r, p := range lists {
		b, err := yamlBytes(p, "# Written by the release job (design §10.2). Do not edit.\n")
		if err != nil {
			return err
		}
		if err := os.WriteFile(filepath.Join(*out, string(r)+".yaml"), b, 0o644); err != nil {
			return err
		}
	}
	if s := a.Stewarded(l.Config, l.Units, lists); s != nil {
		b, err := yamlBytes(s, "# Written by the release job (design §10.2, D12). Do not edit.\n")
		if err != nil {
			return err
		}
		if err := os.WriteFile(filepath.Join(*out, "stewarded.yaml"), b, 0o644); err != nil {
			return err
		}
	}
	_, _ = fmt.Fprintf(stdout, "published %d fit and %d anchor units\n",
		len(lists[ledger.RoleFit].Units), len(lists[ledger.RoleAnchor].Units))
	n, err := a.CountNotProspective(l.Units)
	if err != nil {
		return err
	}
	if n > 0 {
		_, _ = fmt.Fprintf(stdout, "left out %d stewarded units: %s\n", n, ledger.ReasonNotProspective)
	}
	return nil
}

func cmdJoin(args []string, stdout io.Writer) error {
	fs := flags("join")
	assignDir := fs.String("assign", "", "ledger directory; with it, also check each read against the role the seed assigns")
	timesPath := fs.String("times", "", "with -assign: the StewardshipTimes input that judges the attempts at drawn grids")
	if err := fs.Parse(args); err != nil || fs.NArg() == 0 {
		return usageError{"usage: ledger join [-assign LEDGER [-times FILE]] READS..."}
	}
	var records []*ledger.Reads
	for _, p := range fs.Args() {
		raw, err := os.ReadFile(p)
		if err != nil {
			return err
		}
		r, err := ledger.DecodeReads(bytes.NewReader(raw))
		if err != nil {
			return fmt.Errorf("%s: %w", p, err)
		}
		records = append(records, r)
	}
	var assign func(string, string) (ledger.Role, error)
	if *assignDir != "" {
		l, a, err := seedAssigner(*assignDir)
		if err != nil {
			return err
		}
		if err := useGrids(a, l, *timesPath); err != nil {
			return err
		}
		index := map[string]*ledger.Unit{}
		for src, us := range l.Units {
			for i := range us {
				index[src+"/"+us[i].UnitID] = &us[i]
			}
		}
		assign = func(src, id string) (ledger.Role, error) {
			u, ok := index[src+"/"+id]
			if !ok {
				return "", fmt.Errorf("a record reads %s unit %s, which the ledger does not hold", src, id)
			}
			return a.Role(src, u)
		}
	}
	conflicts, err := ledger.Join(records, assign)
	if err != nil {
		return err
	}
	if len(conflicts) > 0 {
		// The count only: naming the units or their roles would publish held members.
		return fmt.Errorf("%d units read under two roles, or under a role the seed does not give them (D2)", len(conflicts))
	}
	n := 0
	for _, r := range records {
		n += len(r.Reads)
	}
	if n == 0 {
		return errors.New("the records hold no read; a join over nothing passes nothing (X22)")
	}
	_, _ = fmt.Fprintf(stdout, "%d records, %d reads: no unit read under two roles\n", len(records), n)
	return nil
}

func cmdCheckReport(args []string, stdout io.Writer) error {
	fs := flags("check-report")
	if err := parse(fs, args, 2, "check-report REPORT LEDGER"); err != nil {
		return err
	}
	raw, err := os.ReadFile(fs.Arg(0))
	if err != nil {
		return err
	}
	l, err := ledger.Load(fs.Arg(1), roleKeys)
	if err != nil {
		return err
	}
	var ids []string
	for _, us := range l.Units {
		for _, u := range us {
			ids = append(ids, u.UnitID)
		}
	}
	if err := ledger.CheckReport(raw, ids); err != nil {
		return err
	}
	var r ledger.Report
	_ = json.Unmarshal(raw, &r)
	_, _ = fmt.Fprintf(stdout, "%d aggregates, each over at least %d units; no unit named\n", len(r.Aggregates), ledger.MinAggregateUnits)
	return nil
}

func sortedKeys[V any](m map[string]V) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

// published reads the two published lists, if the release job has written them.
func published(dir string) (map[string]bool, error) {
	out := map[string]bool{}
	for _, r := range []ledger.Role{ledger.RoleFit, ledger.RoleAnchor} {
		p := filepath.Join(dir, ledger.DirPublished, string(r)+".yaml")
		raw, err := os.ReadFile(p)
		if errors.Is(err, os.ErrNotExist) {
			continue
		}
		if err != nil {
			return nil, err
		}
		var l ledger.Published
		if err := validate.DecodeStrict(p, raw, &l); err != nil {
			return nil, err
		}
		for _, id := range l.Units {
			out[id] = true
		}
	}
	return out, nil
}

// CandidateUnit is one unit a candidate job is handed.
type CandidateUnit struct {
	Source   string         `json:"source"`
	UnitID   string         `json:"unit_id"`
	Identity map[string]any `json:"identity"`
}

func cmdCandidateUnits(args []string, stdout io.Writer) error {
	fs := flags("candidate-units")
	out := fs.String("out", "", "file to write")
	if err := parse(fs, args, 1, "candidate-units -out FILE LEDGER"); err != nil {
		return err
	}
	l, err := ledger.Load(fs.Arg(0), roleKeys)
	if err != nil {
		return err
	}
	pub, err := published(fs.Arg(0))
	if err != nil {
		return err
	}
	var list []CandidateUnit
	for _, src := range sortedKeys(l.Units) {
		for _, u := range l.Units[src] {
			if !pub[u.UnitID] {
				list = append(list, CandidateUnit{Source: src, UnitID: u.UnitID, Identity: u.Identity})
			}
		}
	}
	if len(list) == 0 {
		return errors.New("no unit to predict (X22)")
	}
	b, err := json.Marshal(list)
	if err != nil {
		return err
	}
	if err := os.WriteFile(*out, b, 0o644); err != nil {
		return err
	}
	_, _ = fmt.Fprintf(stdout, "%d units outside the published lists\n", len(list))
	return nil
}

func cmdMeasuredInferenceX(args []string, stdout io.Writer) error {
	fs := flags("measured-inferencex")
	rowsPath := fs.String("rows", "", "rows printed by ledger/inferencex/export.sql")
	out := fs.String("out", "", "file to write")
	if err := parse(fs, args, 1, "measured-inferencex -rows R -out FILE LEDGER"); err != nil {
		return err
	}
	l, err := ledger.Load(fs.Arg(0), roleKeys)
	if err != nil {
		return err
	}
	rawRows, err := os.ReadFile(*rowsPath)
	if err != nil {
		return err
	}
	rows, err := inferencex.ReadRows(bytes.NewReader(rawRows))
	if err != nil {
		return err
	}
	supps, err := supplements(l.Sources.Lookup(inferencex.SourceID))
	if err != nil {
		return err
	}
	for _, d := range supps {
		rows = append(rows, d.Rows...)
	}
	m, err := inferencex.MeasuredValues(rows, l.Units[inferencex.SourceID])
	if err != nil {
		return err
	}
	b, err := json.Marshal(m)
	if err != nil {
		return err
	}
	if err := os.WriteFile(*out, b, 0o600); err != nil {
		return err
	}
	_, _ = fmt.Fprintf(stdout, "measured values for %d units\n", len(m.Values))
	return nil
}

func cmdSupplementRecords(args []string, stdout io.Writer) error {
	fs := flags("supplement-records")
	out := fs.String("out", "", "file to write")
	id := fs.String("id", "", "one supplement; all when empty")
	if err := parse(fs, args, 1, "supplement-records -out FILE [-id ID] LEDGER"); err != nil {
		return err
	}
	if *out == "" {
		return usageError{"-out is required"}
	}
	sources, err := ledger.LoadSources(fs.Arg(0))
	if err != nil {
		return err
	}
	src := sources.Lookup(inferencex.SourceID)
	if src == nil {
		return fmt.Errorf("%s names no %q source", ledger.FileSources, inferencex.SourceID)
	}
	pick := *src
	pick.Supplements = nil
	for _, s := range src.Supplements {
		if *id == "" || s.ID == *id {
			pick.Supplements = append(pick.Supplements, s)
		}
	}
	if len(pick.Supplements) == 0 {
		return fmt.Errorf("no supplement %q in %s", *id, ledger.FileSources)
	}
	supps, err := supplements(&pick)
	if err != nil {
		return err
	}
	var all []json.RawMessage
	for _, d := range supps {
		all = append(all, d.Records...)
	}
	b, err := json.Marshal(all)
	if err != nil {
		return err
	}
	if err := os.WriteFile(*out, append(b, '\n'), 0o644); err != nil {
		return err
	}
	_, _ = fmt.Fprintf(stdout, "%d supplement records, each equal to its pin\n", len(all))
	return nil
}

func cmdPinSupplement(args []string, stdout io.Writer) error {
	fs := flags("pin-supplement")
	url := fs.String("url", "", "the API URL that serves the records")
	idList := fs.String("ids", "", "record ids, comma separated; a-b is a range")
	if err := parse(fs, args, 0, "pin-supplement -url U -ids A,B,A-B"); err != nil {
		return err
	}
	var ids []int64
	for _, part := range strings.Split(*idList, ",") {
		lo, hi, isRange := strings.Cut(strings.TrimSpace(part), "-")
		a, err := strconv.ParseInt(lo, 10, 64)
		if err != nil {
			return usageError{fmt.Sprintf("-ids: %q is not a record id", part)}
		}
		b := a
		if isRange {
			if b, err = strconv.ParseInt(hi, 10, 64); err != nil || b < a {
				return usageError{fmt.Sprintf("-ids: %q is not a range", part)}
			}
		}
		for id := a; id <= b; id++ {
			ids = append(ids, id)
		}
	}
	if *url == "" || len(ids) == 0 {
		return usageError{"-url and -ids are required"}
	}
	pins, err := inferencex.PinSupplement(*url, ids, fetcher)
	if err != nil {
		return err
	}
	for _, p := range pins {
		_, _ = fmt.Fprintf(stdout, "- {id: %d, sha256: %s}\n", p.ID, p.SHA256)
	}
	return nil
}

func cmdAggregate(args []string, stdout io.Writer) error {
	fs := flags("aggregate")
	job := fs.String("job", "", "select or error")
	role := fs.String("role", "", "select or validate")
	predPath := fs.String("predictions", "", "the candidate job's predictions file (untrusted)")
	candidate := fs.String("candidate", "", "head_sha of the Actions run that produced the predictions, from the runs API")
	unitsPath := fs.String("units", "", "the units the candidate was handed (candidate-units, run from main)")
	measPath := fs.String("measured", "", "measured values (measured-inferencex)")
	out := fs.String("out", "", "report to write")
	if err := parse(fs, args, 1, "aggregate -job J -role R -predictions P -candidate SHA -units U -measured M -out FILE LEDGER"); err != nil {
		return err
	}
	pairs := map[string]string{"select": "select", "error": "validate"}
	if pairs[*job] == "" || pairs[*job] != *role {
		return usageError{fmt.Sprintf("-job %q -role %q: the select job reads select units and the error job validate units; no operator-level job reads held units", *job, *role)}
	}
	l, err := ledger.Load(fs.Arg(0), roleKeys)
	if err != nil {
		return err
	}
	seed, err := seedFromEnv()
	if err != nil {
		return err
	}
	a, err := ledger.NewAssigner(l.Config, l.Legacy, roleKeys, seed)
	if err != nil {
		return err
	}
	rawUnits, err := os.ReadFile(*unitsPath)
	if err != nil {
		return err
	}
	var handed []CandidateUnit
	if err := json.Unmarshal(rawUnits, &handed); err != nil {
		return fmt.Errorf("%s: %w", *unitsPath, err)
	}
	want := map[string]bool{}
	for _, u := range handed {
		want[u.Source+"/"+u.UnitID] = true
	}
	pf, err := os.Open(*predPath)
	if err != nil {
		return err
	}
	pred, err := ledger.ReadPredictions(pf, want, *candidate)
	if cerr := pf.Close(); err == nil {
		err = cerr
	}
	if err != nil {
		return err
	}
	rawM, err := os.ReadFile(*measPath)
	if err != nil {
		return err
	}
	var meas ledger.Measured
	if err := json.Unmarshal(rawM, &meas); err != nil {
		return fmt.Errorf("%s: %w", *measPath, err)
	}
	index := map[string]*ledger.Unit{}
	var ids []string
	for src, us := range l.Units {
		for i := range us {
			index[src+"/"+us[i].UnitID] = &us[i]
			ids = append(ids, us[i].UnitID)
		}
	}
	rep, err := ledger.AggregatePredictions(*job, *role, pred, &meas, func(src, id string) (ledger.Role, error) {
		u, ok := index[src+"/"+id]
		if !ok {
			return "", fmt.Errorf("predictions name %s unit %s, which the ledger does not hold", src, id)
		}
		return a.Role(src, u)
	}, func(src, id string) bool {
		_, on := a.LegacySide(src, index[src+"/"+id])
		return on
	})
	if err != nil {
		return err
	}
	b, err := json.MarshalIndent(rep, "", "  ")
	if err != nil {
		return err
	}
	if err := ledger.CheckReport(b, ids); err != nil {
		return err
	}
	if err := os.WriteFile(*out, b, 0o644); err != nil {
		return err
	}
	_, _ = fmt.Fprintf(stdout, "%d aggregates; evaluated: %v\n", len(rep.Aggregates), rep.Evaluated)
	return nil
}

func cmdGenerateAliases(args []string, stdout io.Writer) error {
	fs := flags("generate-aliases")
	source := fs.String("source", "", "source id")
	reason := fs.String("reason", "", "why identities changed")
	out := fs.String("out", "", "alias table to write, under DIR/aliases/")
	if err := parse(fs, args, 2, "generate-aliases -source S -reason TEXT -out FILE BASE DIR"); err != nil {
		return err
	}
	if *source == "" || *reason == "" || *out == "" {
		return usageError{"-source, -reason and -out are required"}
	}
	base, err := ledger.Load(fs.Arg(0), roleKeys)
	if err != nil {
		return fmt.Errorf("the merge base's ledger: %w", err)
	}
	cand, err := ledger.Load(fs.Arg(1), roleKeys)
	if err != nil {
		return err
	}
	t, err := ledger.GenerateAliases(*source, *reason, base.Units[*source], cand.Units[*source])
	if err != nil {
		return err
	}
	if len(t.Alias) == 0 {
		_, _ = fmt.Fprintln(stdout, "every unit keeps its unit_id and role key; no alias table is needed")
		return nil
	}
	b, err := yamlBytes(t, "# Generated by `go run ./ledger/cmd/ledger generate-aliases`. Do not edit.\n")
	if err != nil {
		return err
	}
	if err := os.WriteFile(*out, b, 0o644); err != nil {
		return err
	}
	_, _ = fmt.Fprintf(stdout, "%d aliases written to %s\n", len(t.Alias), *out)
	return nil
}
