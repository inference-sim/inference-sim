package cmd

import (
	"fmt"
	"io"
	"math"
	"os"

	"github.com/spf13/cobra"
	"gopkg.in/yaml.v3"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/result"
	"github.com/inference-sim/inference-sim/substrate/decision"
	"github.com/inference-sim/inference-sim/substrate/load"
)

// `blis front figures` prints the seven case figures of the decision stage for Result documents (design §15.3, SIM-19). It is the
// one function `blis front` itself calls (caseFiguresOf), exposed so that the training table's writer (substrate/tools/frontfit)
// computes a row's figures by the same code as the stage that reads them: training and use cannot diverge (#2776).

var frontFiguresCmd = &cobra.Command{
	Use:   "figures [RESULT...] [--model NAME]... [--chip NAME]...",
	Short: "Print the case figures the decision stage derives from Result documents",
	Long: "For each Result (or refusal document that states its input and frame), print m_tot and m_act (logs of the model's total and active parameters in billions, " +
		"counted from the catalog's graph), c_hbm (GB), c_bw (TB/s) and c_fp8 (dense PFLOP/s) of the chip's catalog entry, and lisl and losl (logs of the workload's mean input and " +
		"output lengths), exactly as `blis front` derives them. A figure that cannot be derived is an error naming it; an agentic replay has no fixed length and prints null. " +
		"--model and --chip name catalog entries instead of Results and print the model's and the chip's figures alone: what the training table's writer writes for a model and a chip.",
	SilenceUsage: true,
	RunE: func(cmd *cobra.Command, args []string) error {
		if len(figuresModels)+len(figuresChips) > 0 {
			if len(args) > 0 {
				return fmt.Errorf("front figures: give Result files, or --model and --chip, not both")
			}
			return runFrontFiguresOfNames(cmd.OutOrStdout(), figuresModels, figuresChips)
		}
		return runFrontFigures(cmd.OutOrStdout(), args)
	},
}

var (
	figuresModels []string
	figuresChips  []string
)

func init() {
	frontFiguresCmd.Flags().StringArrayVar(&figuresModels, "model", nil, "a catalog model to print m_tot and m_act of (repeatable)")
	frontFiguresCmd.Flags().StringArrayVar(&figuresChips, "chip", nil, "a catalog chip to print c_hbm, c_bw and c_fp8 of (repeatable)")
	registerCatalogFlag(frontFiguresCmd)
	frontCmd.AddCommand(frontFiguresCmd)
}

// frontFigures is the output of `blis front figures`: the figures by the Result's name. A null is a figure with no value (an agentic replay's lengths).
type frontFigures struct {
	Kind   string                         `json:"kind"`
	Points map[string]map[string]*float64 `json:"points"`
}

func runFrontFigures(w io.Writer, files []string) error {
	if len(files) == 0 {
		return fmt.Errorf("front figures: give at least one Result file")
	}
	data, err := frontCatalog(modelsOf(files)...)
	if err != nil {
		return fmt.Errorf("front figures: %w", err)
	}
	out := frontFigures{Kind: "CaseFigures", Points: map[string]map[string]*float64{}}
	for _, file := range files {
		name, fig, err := figuresOfFile(file, data)
		if err != nil {
			return fmt.Errorf("front figures: %s: %w", file, err)
		}
		if _, dup := out.Points[name]; dup {
			return fmt.Errorf("front figures: two documents name the point %q", name)
		}
		m := map[string]*float64{}
		for i, v := range fig.Values() {
			if !math.IsNaN(v) {
				v := v
				m[figureKeys[i]] = &v
			} else {
				m[figureKeys[i]] = nil
			}
		}
		out.Points[name] = m
	}
	return writeJSON(w, out)
}

// frontNamedFigures is the output of `blis front figures --model --chip`.
type frontNamedFigures struct {
	Kind   string                        `json:"kind"`
	Models map[string]map[string]float64 `json:"models,omitempty"`
	Chips  map[string]map[string]float64 `json:"chips,omitempty"`
}

func runFrontFiguresOfNames(w io.Writer, models, chips []string) error {
	data, err := frontCatalog(models...)
	if err != nil {
		return fmt.Errorf("front figures: %w", err)
	}
	out := frontNamedFigures{Kind: "NamedCaseFigures", Models: map[string]map[string]float64{}, Chips: map[string]map[string]float64{}}
	for _, name := range models {
		g, err := data.Model(name)
		if err != nil {
			return fmt.Errorf("front figures: model %q is not in the catalog: %w", name, err)
		}
		mTot, mAct, err := decision.LogParameters(g)
		if err != nil {
			return fmt.Errorf("front figures: model %q: %w", name, err)
		}
		out.Models[name] = map[string]float64{"m_tot": mTot, "m_act": mAct}
	}
	for _, name := range chips {
		c, err := data.Chip(name)
		if err != nil {
			return fmt.Errorf("front figures: chip %q is not in the catalog: %w", name, err)
		}
		f, err := decision.ChipFiguresOf(c)
		if err != nil {
			return fmt.Errorf("front figures: %w", err)
		}
		out.Chips[name] = map[string]float64{"c_hbm": f.HBMGB, "c_bw": f.BWTBs, "c_fp8": f.FP8PFlops}
	}
	return writeJSON(w, out)
}

var figureKeys = []string{"m_tot", "m_act", "c_hbm", "c_bw", "c_fp8", "lisl", "losl"}

// figuresOfFile reads a Result, or a refusal document that carries the input and frame of the Result it would have been, and derives its figures.
func figuresOfFile(path string, data *load.Data) (string, decision.CaseFigures, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return "", decision.CaseFigures{}, err
	}
	var head refusal
	if err := yaml.Unmarshal(raw, &head); err != nil {
		return "", decision.CaseFigures{}, fmt.Errorf("not a Result or a refusal document: %w", err)
	}
	if head.Kind == "Refusal" {
		var cfg refusalConfiguration
		if err := yaml.Unmarshal(raw, &cfg); err != nil {
			return "", decision.CaseFigures{}, err
		}
		fig, err := caseFiguresOf(data, &cfg.Input, &cfg.Frame, nil)
		return head.Name, fig, err
	}
	var r result.Result
	if err := result.Unmarshal(raw, &r); err != nil {
		return "", decision.CaseFigures{}, fmt.Errorf("not a Result this build reads: %w", err)
	}
	fig, err := caseFiguresOf(data, &r.Input, &r.Frame, r.RequestRows)
	return r.Name, fig, err
}
