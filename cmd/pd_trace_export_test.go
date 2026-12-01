package cmd

import (
	"fmt"
	"math"
	"path/filepath"
	"testing"

	"github.com/inference-sim/inference-sim/sim/workload"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/result"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/trace"
)

func TestPDPeerTraceExportReportsClientOutcomes(t *testing.T) {
	dir := t.TempDir()
	control := filepath.Join(dir, "control")
	common := []string{"--scenario", "pd-p2p.yaml", "--scenarios", "../examples/capabilities",
		"--num-instances", "3", "--prefill-instances", "2", "--decode-instances", "1", "--seed", "1",
		"--horizon", "30000000"}
	stdout, stderr, err := runKernelCLI(t, append([]string{"run", "--rate", "2", "--num-requests", "6",
		"--trace-output", control}, common...)...)
	if err != nil {
		t.Fatalf("P2P run: %v\n%s", err, lastLines(stderr, 5))
	}
	controlResult := parseResult(t, stdout)
	if controlResult.Requests.Completed != 6 {
		t.Fatalf("control should complete 6 requests: %+v", controlResult.Requests)
	}
	controlTrace, err := workload.LoadTraceV2(control+".yaml", control+".csv")
	if err != nil {
		t.Fatal(err)
	}
	t.Run("run exports the decoder's observations", func(t *testing.T) {
		checkPeerTraceOutcomes(t, controlResult, controlTrace)
	})

	// Shorten one request's deadline to midway through its measured response.
	// This guarantees a timeout with a partial response if output pacing is unchanged.
	var deadline int64
	for _, row := range controlResult.RequestRows {
		if row.ID == "request_0" && row.TTFTUs != nil && row.E2EUs != nil {
			deadline = row.ArrivalUs + (*row.TTFTUs+*row.E2EUs)/2
		}
	}
	if deadline == 0 || controlTrace.Records[0].RequestID != 0 {
		t.Fatal("missing the control request's observations")
	}
	inputOutputBudget := controlTrace.Records[0].OutputTokens
	controlTrace.Records[0].DeadlineUs = deadline
	input := filepath.Join(dir, "deadline")
	if err := workload.ExportTraceV2(&controlTrace.Header, controlTrace.Records, input+".yaml", input+".csv"); err != nil {
		t.Fatal(err)
	}
	out := filepath.Join(dir, "replayed")
	stdout, stderr, err = runKernelCLI(t, append([]string{"replay", "--trace-header", input + ".yaml", "--trace-data", input + ".csv",
		"--trace-output", out}, common...)...)
	if err != nil {
		t.Fatalf("P2P replay: %v\n%s", err, lastLines(stderr, 5))
	}
	replayedResult := parseResult(t, stdout)
	if replayedResult.Requests.Completed != 5 || replayedResult.Requests.TimedOut != 1 {
		t.Fatalf("replay should complete 5 requests and time out 1: %+v", replayedResult.Requests)
	}
	replayedTrace, err := workload.LoadTraceV2(out+".yaml", out+".csv")
	if err != nil {
		t.Fatal(err)
	}
	t.Run("replay exports completions and a timeout", func(t *testing.T) {
		checkPeerTraceOutcomes(t, replayedResult, replayedTrace)
		if replayedTrace.Records[0].OutputTokens != inputOutputBudget {
			t.Errorf("timeout changed the planned output length from %d to %d",
				inputOutputBudget, replayedTrace.Records[0].OutputTokens)
		}
	})
}

func TestPDPeerTraceExportAtHorizonUsesDeliveredChunks(t *testing.T) {
	const scenario = "pd-p2p.yaml"
	const decodeEngine = "  - role: decode\n    nodes: 1\n    parallel: {tp: 8, pp: 1, dp: 1, enable_expert_parallel: false}\n    engine:\n"
	grouped := exampleVariant(t, scenario, decodeEngine, decodeEngine+"      stream_interval: 1000\n")

	run := func(dir string) workload.TraceRecord {
		t.Helper()
		out := filepath.Join(t.TempDir(), "trace")
		stdout, stderr, err := runKernelCLI(t, "run", "--scenario", scenario, "--scenarios", dir,
			"--num-instances", "3", "--prefill-instances", "2", "--decode-instances", "1",
			"--seed", "1", "--rate", "2", "--num-requests", "1", "--horizon", "1000000",
			"--output-tokens", "690", "--output-tokens-stdev", "0", "--output-tokens-min", "690", "--output-tokens-max", "690",
			"--trace-output", out)
		if err != nil {
			t.Fatalf("P2P run: %v\n%s", err, lastLines(stderr, 5))
		}
		rows := parseResult(t, stdout).RequestRows
		if len(rows) != 1 || rows[0].Fate != result.FateInFlightAtHorizon {
			t.Fatalf("expected an in-flight request at the cutoff: %+v", rows)
		}
		tr, err := workload.LoadTraceV2(out+".yaml", out+".csv")
		if err != nil {
			t.Fatal(err)
		}
		if len(tr.Records) != 1 || tr.Records[0].Status != trace.StatusIncomplete || tr.Records[0].FirstChunkTimeUs == 0 {
			t.Fatalf("expected one incomplete trace row with its first chunk: %+v", tr.Records)
		}
		return tr.Records[0]
	}

	control := run("../examples/capabilities")
	if control.LastChunkTimeUs <= control.FirstChunkTimeUs {
		t.Fatalf("control emitted no later chunks: %+v", control)
	}
	got := run(grouped)
	if got.FirstChunkTimeUs != control.FirstChunkTimeUs || got.LastChunkTimeUs != got.FirstChunkTimeUs {
		t.Errorf("only the first chunk should have arrived at %d us, got first=%d last=%d",
			control.FirstChunkTimeUs, got.FirstChunkTimeUs, got.LastChunkTimeUs)
	}
}

func TestPDTraceExportUsesClientChunksWithSpeculativeDecoding(t *testing.T) {
	const scenario = "deepseek-v4.1-flash-h100-1p1d-dspark5.yaml"
	out := filepath.Join(t.TempDir(), "trace")
	stdout, stderr, err := runKernelCLI(t, "run", "--scenarios", pdScenarios, "--scenario", scenario,
		"--num-instances", "2", "--prefill-instances", "1", "--decode-instances", "1",
		"--num-requests", "1", "--rate", "1", "--seed", "5", "--horizon", "30000000",
		"--output-tokens", "13", "--output-tokens-stdev", "0", "--output-tokens-min", "13", "--output-tokens-max", "13",
		"--speculative-acceptance-rate", "1", "--trace-output", out)
	if err != nil {
		t.Fatalf("P/D run: %v\n%s", err, lastLines(stderr, 5))
	}
	res := parseResult(t, stdout)
	if len(res.RequestRows) != 1 || res.RequestRows[0].Fate != result.FateCompleted {
		t.Fatalf("expected one completed request: %+v", res.RequestRows)
	}
	row := res.RequestRows[0]
	gaps := res.Metrics["icl_mean_ms"]
	if row.TTFTUs == nil || gaps.Samples == 0 || gaps.Samples >= row.OutputTokens-1 {
		t.Fatalf("expected multiple client chunks with more than one token in a chunk: %+v; gap stats %+v", row, gaps)
	}
	tr, err := workload.LoadTraceV2(out+".yaml", out+".csv")
	if err != nil {
		t.Fatal(err)
	}
	if len(tr.Records) != 1 {
		t.Fatalf("expected one trace row: %+v", tr.Records)
	}
	first := row.ArrivalUs + *row.TTFTUs
	// A completed row can account for output processing separately. The trace ends at the
	// last client chunk, so sum the client's gaps rather than using the row's E2E.
	last := first + int64(math.Round(gaps.Value*float64(gaps.Samples)*1000))
	rec := tr.Records[0]
	if rec.Status != trace.StatusOK || rec.FirstChunkTimeUs != first || rec.LastChunkTimeUs != last {
		t.Errorf("want client chunks at %d..%d us, got status=%q first=%d last=%d",
			first, last, rec.Status, rec.FirstChunkTimeUs, rec.LastChunkTimeUs)
	}
}

func checkPeerTraceOutcomes(t *testing.T, r *result.Result, tr *workload.TraceV2) {
	t.Helper()
	byID := make(map[string]result.RequestRow, len(r.RequestRows))
	for _, row := range r.RequestRows {
		byID[row.ID] = row
	}
	if len(tr.Records) != len(byID) {
		t.Fatalf("export has %d rows for %d requests", len(tr.Records), len(byID))
	}
	for _, rec := range tr.Records {
		id := fmt.Sprintf("request_%d", rec.RequestID)
		row, ok := byID[id]
		if !ok {
			t.Fatalf("trace contains an unknown request %s", id)
		}
		if rec.InputTokens+rec.PrefixLength != row.PromptTokens {
			t.Errorf("%s trace prompt has %d tokens, want %d", id, rec.InputTokens+rec.PrefixLength, row.PromptTokens)
		}
		switch row.Fate {
		case result.FateCompleted:
			if rec.Status != trace.StatusOK || row.TTFTUs == nil || row.E2EUs == nil ||
				rec.FirstChunkTimeUs != row.ArrivalUs+*row.TTFTUs || rec.LastChunkTimeUs != row.ArrivalUs+*row.E2EUs {
				t.Errorf("%s completed in Result, but trace status=%q first=%d last=%d", id,
					rec.Status, rec.FirstChunkTimeUs, rec.LastChunkTimeUs)
			}
		case result.FateTimedOut:
			if row.TTFTUs == nil || row.OutputTokens == 0 {
				t.Fatalf("%s timed out before emitting any token, so partial timing is untested", id)
			}
			if rec.Status != trace.StatusTimeout || rec.FirstChunkTimeUs != row.ArrivalUs+*row.TTFTUs ||
				rec.LastChunkTimeUs < rec.FirstChunkTimeUs || rec.LastChunkTimeUs > rec.DeadlineUs {
				t.Errorf("%s timed out after emitting tokens, but trace status=%q first=%d last=%d deadline=%d", id,
					rec.Status, rec.FirstChunkTimeUs, rec.LastChunkTimeUs, rec.DeadlineUs)
			}
		default:
			t.Errorf("%s unexpected fate %s", id, row.Fate)
		}
	}
}
